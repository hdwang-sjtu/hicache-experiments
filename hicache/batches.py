"""独立等长请求的整批 prefill 测量。每个测量窗口独占服务，GPU 计时归整批。"""
from itertools import groupby
import json
import math
import re
import statistics
import time
import uuid

from hicache.benchmark import check_reused_prefix, digest, prepare_prefix, profile_window, validate
from hicache.metrics import check_state, graph_error, metric_delta

BATCH_FIELDS = (
    "prefix_length", "suffix_length", "batch_size", "group", "attempt", "request_id",
    "prefill_forward_gpu_ms", "single_forward_gpu_ms", "new_tokens",
    "gpu_tokens_per_second", "client_latency_ms", "server_first_token_ms",
    "prefill_forward_passes", "prefill_graph_passes", "prefill_eager_passes",
    "forwards", "members", "valid", "invalid_reason",
)
PREFILL = re.compile(r"Prefill batch(?: \[\d+\])?, #new-seq: (\d+), #new-token: (\d+),")


def independent_inputs(tokenizer, cases, manifest, size):
    """替换前缀的首个普通 token；不依赖模型词表编号或聊天模板。"""
    unit = manifest["prefix_unit"]
    markers = list(dict.fromkeys(unit))
    if len(markers) < size:
        special = set(tokenizer.all_special_ids)
        markers = list(dict.fromkeys([*markers, *sorted(set(tokenizer.get_vocab().values()) - special)]))
    if len(markers) < size:
        raise ValueError("词表中没有足够多的普通 token 来区分各请求")
    manifest["batch_first_tokens"] = markers[:size]
    groups = []
    prefixes = {}
    for case, entry in zip(cases, manifest["cases"]):
        p = len(case["prefix"])
        if p not in prefixes:
            prefixes[p] = [[token, *case["prefix"][1:]] for token in markers[:size]]
        members = [dict(prefix=prefix, suffix=case["suffix"]) for prefix in prefixes[p]]
        entry["member_sha256"] = [digest(c["prefix"] + c["suffix"]) for c in members]
        groups.append(members)
    return groups


def read_forwards(log, offset, tokens):
    """从发送前的字节偏移读取本轮调度记录；容器日志跟随进程可能略晚发布。"""
    deadline = time.monotonic() + 5
    while True:
        with log.open("rb") as stream:
            stream.seek(offset)
            steps = [(int(b), int(n)) for b, n in PREFILL.findall(stream.read().decode(errors="replace"))]
        total = sum(n for _, n in steps)
        if total == tokens:
            return steps
        if total > tokens or time.monotonic() >= deadline:
            raise RuntimeError(f"Prefill batch 日志与本轮计算量不符：{steps}，期望 {tokens} tokens")
        time.sleep(.05)


def prepare_members(client, cases):
    client.flush()
    for case in cases:
        prepare_prefix(client, case, flush=False)
    # 所有前缀均驻留后再记池基线，准备中途的占用不能用来检查后续释放。
    return client.wait_cache(cases[0]["prefix"])


def measure(client, cases, group, baseline, log, stage):
    reader = client.rank_metrics
    p, s, size = len(cases[0]["prefix"]), len(cases[0]["suffix"]), len(cases)
    tokens = size * (p + s if group == "cold" else s)
    if group == "cold":
        client.flush()
    for c in cases:
        state = client.wait_cache(c["prefix"])
        check_state(state, group, p, reader.tp)
    if client.environment:
        client.environment.wait_ready()
    before = reader.snapshot(stage + ":before")
    offset = log.stat().st_size
    prompts = [c["prefix"] + c["suffix"] for c in cases]
    # 一次 /generate 发送整组 token IDs；实际 forward 形状以调度日志为准。
    window = uuid.uuid4().hex
    with profile_window(client, client.profile_dir and stage == "measure-batch", window):
        result, latency, ids = client.generate(prompts[0] if size == 1 else prompts, 1, stage,
                                               skip_cache_insert=baseline is not None)
        request_window = client.last_request_window
    errors, members = [], []
    if client.environment:
        env = client.environment.evaluate(request_window)
        if not env["environment_valid"]:
            errors.append(env["environment_reason"])
    responses = [result] if size == 1 else result
    ordered_ids = [ids] if size == 1 else ids
    by_id = {r["meta_info"]["id"]: r for r in responses}
    if len(responses) != size or len(set(ordered_ids)) != size or set(by_id) != set(ordered_ids):
        raise RuntimeError("批量响应与请求 ID 不对应")
    for rid in ordered_ids:
        response = by_id[rid]
        problems, hits = validate(response, p, s, 1, group)
        errors.extend(problems)
        output = response.get("output_ids")
        if not isinstance(output, list) or len(output) != 1 or type(output[0]) is not int:
            errors.append("缺少生成 token ID")
        members.append(dict(id=rid, device_hits=hits.get("device"), output=output,
                            ttft_ms=response["meta_info"]["first_token_latency"] * 1000))
    for c in cases:
        after = client.wait_cache(c["prefix"])
        if baseline is not None:
            check_reused_prefix(client, c, baseline, after)
    steps = read_forwards(log, offset, tokens)
    if tokens <= reader.chunk and steps != [(size, tokens)]:
        errors.append(f"预期一次 {size} 请求的 forward，实测 {steps}")
    timing = reader.finish(before, stage, window, p=p, s=s, group=group, state=state,
                           batch_size=size, observed_passes=len(steps))
    error = graph_error(reader.last_deltas, client.prefill_graph)
    if error and stage != "reference":
        errors.append(error)
    gpu_ms = timing["prefill_forward_gpu_ms"]
    return dict(request_id=window, members=members, forwards=steps, client_latency_ms=latency,
                new_tokens=tokens, gpu_tokens_per_second=tokens * 1000 / gpu_ms,
                single_forward_gpu_ms=gpu_ms if steps == [(size, tokens)] else None,
                server_first_token_ms=statistics.median(m["ttft_ms"] for m in members),
                **{k: timing[k] for k in BATCH_FIELDS if k in timing}), errors


def run_batches(client, all_cases, args, writer, file, log):
    """先收齐同一 P 的 cold 样本，再准备独立前缀；每一轮轮换 B 的起点。"""
    sizes = args.batch_sizes
    for p, group_cases in groupby(all_cases, key=lambda members: len(members[0]["prefix"])):
        by_suffix = list(group_cases)
        references = {}
        if "cold" not in args.groups and "l1" in args.groups:
            # 保留原有输出正确性检查：准备 L1 前为同形状录一次 cold 参考输出。
            for cases in by_suffix:
                for size in sizes:
                    row, errors = measure(client, cases[:size], "cold", None, log, "reference")
                    if errors:
                        raise RuntimeError(f"Cold reference: {errors}")
                    references[len(cases[0]["suffix"]), size] = [m["output"] for m in row["members"]]
        for group in ("cold", "l1"):
            if group not in args.groups:
                continue
            baseline = prepare_members(client, by_suffix[0]) if group == "l1" and args.prefix_reuse else None
            for cases in by_suffix:
                s = len(cases[0]["suffix"])
                valid = dict.fromkeys(sizes, 0)
                for turn in range(args.warmup_rounds + args.max_attempts):
                    attempt = turn - args.warmup_rounds + 1
                    stage = "measure-batch" if attempt > 0 else "warmup-batch"
                    start = turn % len(sizes)
                    for size in sizes[start:] + sizes[:start]:
                        if valid[size] >= args.repeats:
                            continue
                        selected = cases[:size]
                        if group == "l1" and baseline is None:
                            prepare_members(client, selected)
                        row, errors = measure(client, selected, group, baseline, log, stage)
                        outputs = [m["output"] for m in row["members"]]
                        if not errors and outputs != references.setdefault((s, size), outputs):
                            errors.append("相同输入的输出 token 与 cold 参考不一致")
                        if attempt <= 0:
                            if errors:
                                raise RuntimeError(f"p{p}_s{s} B{size} {group} 预热失败：{errors}")
                            continue
                        row.update(prefix_length=p, suffix_length=s, group=group, batch_size=size,
                                   attempt=attempt, valid=not errors, invalid_reason="; ".join(errors),
                                   members=json.dumps(row["members"]), forwards=json.dumps(row["forwards"]))
                        writer.writerow(row)
                        file.flush()
                        valid[size] += not errors
                        print(f"p{p}_s{s} B{size} {group}: valid {valid[size]}/{args.repeats}, "
                              f"GPU {row['prefill_forward_gpu_ms']:.2f} ms, forwards {row['forwards']}"
                              + (f", {errors}" if errors else ""), flush=True)
                    if all(n == args.repeats for n in valid.values()):
                        break
                else:
                    raise RuntimeError(f"p{p}_s{s} {group} 有效重复不足：{valid}")


def verify_batch(row, records, graph_mode):
    """用已归档的逐 rank 差值和调度形状复核本次批量请求。"""
    p, s, size = (int(row[k]) for k in ("prefix_length", "suffix_length", "batch_size"))
    compute = size * (p + s if row["group"] == "cold" else s)
    hits = p if row["group"] == "l1" else 0
    record = records[row["request_id"]]
    steps = json.loads(row["forwards"])
    members = json.loads(row["members"])
    if (len(members) != size or len({m["id"] for m in members}) != size
            or any(m["device_hits"] != hits for m in members)
            or sum(n for b, n in steps) != compute
            or any(not 1 <= b <= size or n <= 0 for b, n in steps)):
        raise RuntimeError("整批输入、命中或调度与配置不符")
    expected = dict(record["expected"], p=p, s=s, group=row["group"], batch_size=size,
                    observed_passes=len(steps))
    single = steps == [[size, compute]]
    if compute <= expected["chunk"] and not single:
        raise RuntimeError("未观测到整批的单次 forward")
    before = {int(k): v for k, v in record["before"].items()}
    after = {int(k): v for k, v in record["after"].items()}
    deltas = metric_delta(before, after, **expected)
    gpu_ms = max(d["seconds"] for d in deltas.values()) * 1000
    if (set(deltas) != set(range(record["tp"])) or graph_error(deltas, graph_mode)
            or not math.isclose(gpu_ms, float(row["prefill_forward_gpu_ms"]))):
        raise RuntimeError("整批 GPU 指标与归档不符")
    if "single_forward_gpu_ms" in row:
        value = row["single_forward_gpu_ms"]
        measured = value not in ("", None)
        if measured != single or (measured and not math.isclose(float(value), gpu_ms)):
            raise RuntimeError("单次 forward 时间与调度形状不符")
