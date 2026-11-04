#!/usr/bin/env python3
"""原生 SGLang 多卡 L1 总控；不加载相邻源码或 L2 补丁。"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
import traceback
import urllib.error
import uuid

import run_experiment as driver
from prepare_runtime import cache_lock, model_inventory, prepare_model, write_json
from run_all import ensure_port_free, named, TaskInterrupted

PROJECT = Path(__file__).resolve().parent
DEFAULT_CONTEXT = 16384
DEFAULT_CHUNK_LIMIT = 32768
CONTEXT_ALIGNMENT = 2048
CACHE_ENV = {'HF_HOME': 'huggingface', 'XDG_CACHE_HOME': 'xdg', 'MPLCONFIGDIR': 'matplotlib',
             'TRITON_CACHE_DIR': 'triton', 'TORCH_EXTENSIONS_DIR': 'torch-extensions',
             'TORCHINDUCTOR_CACHE_DIR': 'torchinductor', 'FLASHINFER_WORKSPACE_BASE': 'flashinfer',
             'SGLANG_CACHE_DIR': 'sglang', 'SGLANG_JIT_CACHE_DIR': 'sglang-jit'}
FIELDS = ['case', 'group', 'attempt', 'request_id', 'prefix_length', 'suffix_length',
          'cached_tokens', 'computed_tokens', 'num_retractions', 'output_ids',
          'client_latency_ms', 'prefill_forward_gpu_ms', 'valid', 'invalid_reason']
METRICS = {
    ('sglang:forward_execution_seconds_total', 'category', 'extend'): 'seconds',
    ('sglang:cuda_graph_passes_total', 'mode', 'prefill_none'): 'passes',
    ('sglang:realtime_tokens_total', 'mode', 'prefill_compute'): 'compute',
    ('sglang:prefill_effective_tokens_total', 'mode', 'device_hit'): 'device',
    ('sglang:prefill_effective_tokens_total', 'mode', 'host_hit'): 'host',
    ('sglang:prefill_effective_tokens_total', 'mode', 'storage_hit'): 'storage',
    ('sglang:prefill_effective_tokens_total', 'mode', 'input'): 'input',
}


class PendingMetrics(RuntimeError):
    pass


def parse_metrics(text, tp, ep=1):
    """严格解析所有 rank；绝不把缺失指标当零。"""
    if ep not in (1, tp):
        raise ValueError('本入口仅支持 EP=1 或 EP=TP')
    result = {rank: {} for rank in range(tp)}
    for line in text.splitlines():
        match = re.fullmatch(r'([\w:]+)\{(.*)\}\s+(\S+)(?:\s+\S+)?', line)
        if not match or match[1] not in {k[0] for k in METRICS}:
            continue
        labels = dict(re.findall(r'(\w+)="((?:\\.|[^"\\])*)"', match[2]))
        keys = [v for (name, label, value), v in METRICS.items()
                if name == match[1] and labels.get(label) == value]
        if not keys:
            continue
        rank = int(labels.get('tp_rank', '-1'))
        if rank not in result:
            raise RuntimeError(f'意外 TP rank {rank}')
        expected_ep_rank = rank if ep == tp else 0
        if (labels.get('pp_rank') != '0' or labels.get('dp_rank', '0') != '0'
                or labels.get('moe_ep_rank') != str(expected_ep_rank)):
            raise RuntimeError(f'PP/DP 或 EP rank 与 TP={tp}/EP={ep} 不符：{labels}')
        key, value = keys[0], float(match[3])
        if key in result[rank] or not math.isfinite(value) or value < 0:
            raise RuntimeError(f'重复或非法指标 rank={rank} {key}={value}')
        if key != 'seconds' and not value.is_integer():
            raise RuntimeError(f'非整数计数 rank={rank} {key}')
        result[rank][key] = value
    missing = {r: sorted(set(METRICS.values()) - v.keys()) for r, v in result.items()
               if set(v) != set(METRICS.values())}
    if missing:
        raise PendingMetrics(f'缺少 rank/指标：{missing}')
    return result


def metric_delta(before, after, compute, cached, *, expected_passes=1):
    expected = dict(passes=expected_passes, compute=compute, input=compute, device=cached, host=0, storage=0)
    deltas = {}
    pending = []
    for rank in before:
        delta = {k: after[rank][k] - before[rank][k] for k in before[rank]}
        deltas[rank] = delta
        for key, wanted in expected.items():
            if delta[key] < 0 or delta[key] > wanted:
                raise RuntimeError(f'rank={rank} {key} 增量应为 {wanted}，实际 {delta[key]}')
            if delta[key] != wanted:
                pending.append(f'rank={rank} {key}={delta[key]} expected={wanted}')
        if delta['seconds'] < 0:
            raise RuntimeError('GPU 累计时间倒退')
        if delta['seconds'] <= 0:
            pending.append(f'rank={rank} GPU 时间尚未发布')
    if pending:
        raise PendingMetrics('; '.join(pending))
    return deltas


def settle_metrics(fetch, tp, timeout, before=None, compute=None, cached=None,
                   stable_seconds=.4, poll=.05, ep=1, expected_passes=1):
    """先等待所有计数/事件发布，再要求完整快照稳定；不发送额外推理刷新指标。"""
    deadline = time.monotonic() + timeout
    previous = None
    since = time.monotonic()
    reason = '尚无指标'
    while True:
        try:
            snapshot = parse_metrics(fetch(), tp, ep)
            if before is not None:
                metric_delta(before, snapshot, compute, cached, expected_passes=expected_passes)
            now = time.monotonic()
            if snapshot != previous:
                previous, since = snapshot, now
            if now - since >= stable_seconds:
                return snapshot
        except PendingMetrics as exc:
            previous = None
            since = time.monotonic()
            reason = str(exc)
        if time.monotonic() >= deadline:
            raise TimeoutError(f'等待完整指标超时：{reason}')
        time.sleep(poll)


def validate_response(response, length, cached, rid):
    meta = response.get('meta_info', {})
    expected = dict(id=rid, prompt_tokens=length, completion_tokens=1,
                    cached_tokens=cached, num_retractions=0)
    errors = [f'{k}: expected {v}, got {meta.get(k)}' for k, v in expected.items() if meta.get(k) != v]
    details = meta.get('cached_tokens_details')
    if cached and (not isinstance(details, dict) or details.get('device') != cached
                   or details.get('host') != 0 or details.get('storage', 0) != 0):
        errors.append(f'L1 分层命中异常：{details}')
    output = response.get('output_ids')
    if not isinstance(output, list) or len(output) != 1:
        errors.append('缺少单 token output_ids')
    if errors:
        raise RuntimeError('; '.join(errors))
    return meta


def inspect_model(path):
    """索引/大小 + safetensors header 边界检查，不声称已做全权重哈希。"""
    path = Path(path).resolve()
    inventory = model_inventory(path)
    if any(path.rglob('*.incomplete')):
        raise ValueError('模型目录存在未完成下载文件')
    weights = sorted(path.glob('*.safetensors'))
    if not weights:
        raise ValueError('本入口需要 safetensors 权重')
    index = path / 'model.safetensors.index.json'
    mapping = json.loads(index.read_text())['weight_map'] if index.exists() else None
    tensor_names = set()
    for weight in weights:
        with weight.open('rb') as f:
            prefix = f.read(8)
            if len(prefix) != 8:
                raise ValueError(f'无效 safetensors header: {weight.name}')
            size = struct.unpack('<Q', prefix)[0]
            if not 0 < size < min(weight.stat().st_size, 100_000_000):
                raise ValueError(f'无效 safetensors header 长度: {weight.name}')
            header = json.loads(f.read(size))
        end = weight.stat().st_size - 8 - size
        for name, tensor in header.items():
            if name == '__metadata__':
                continue
            start, stop = tensor['data_offsets']
            if not 0 <= start < stop <= end or name in tensor_names:
                raise ValueError(f'损坏或重复 tensor: {name}')
            if mapping and mapping.get(name) != weight.name:
                raise ValueError(f'tensor 与分片索引不一致: {name}')
            tensor_names.add(name)
    if mapping and tensor_names != set(mapping):
        raise ValueError('分片中缺少索引指定的 tensor')
    revisions = set()
    metadata = path / '.cache/huggingface/download'
    for item in metadata.glob('*.metadata'):
        first = item.read_text().splitlines()[0]
        if re.fullmatch('[0-9a-f]{40}', first):
            revisions.add(first)
    config = json.loads((path / 'config.json').read_text())
    text_config = config.get('text_config', config)
    if config.get('quantization_config', text_config.get('quantization_config', {})).get('quant_method') != 'fp8':
        raise ValueError('模型配置必须声明 FP8 权重')
    return dict(path=str(path), files=inventory, weight_bytes=sum(w.stat().st_size for w in weights),
                revision=next(iter(revisions)) if len(revisions) == 1 else None,
                revision_evidence='local HF metadata (not full content hash)',
                config_sha256=hashlib.sha256((path / 'config.json').read_bytes()).hexdigest(),
                model_type=text_config.get('model_type'), state_chunk_size=text_config.get('mamba_chunk_size', 64))


def resolve_model(args):
    if args.model_dir:
        result = inspect_model(args.model_dir)
        if args.revision and args.revision != result['revision']:
            raise ValueError('--revision 与本地模型 metadata 不符或本地 revision 未知')
        return dict(result, repo=args.model, source='local-readonly', reused=True)
    from huggingface_hub import HfApi
    cache = args.data_dir / 'cache/models' / args.model.replace('/', '--')
    with cache_lock(cache / 'resolve.lock'):
        ref = cache / 'resolved.json'
        if args.revision:
            revision = args.revision
        elif ref.exists():
            revision = json.loads(ref.read_text())['revision']
        else:
            revision = HfApi().model_info(args.model).sha
        if not re.fullmatch('[0-9a-f]{40}', revision):
            revision = HfApi().model_info(args.model, revision=revision).sha
        prepared = prepare_model(cache / revision, args.model, revision)
        result = inspect_model(prepared['path'])
        write_json(ref, dict(repo=args.model, revision=revision))
    return dict(result, repo=args.model, revision=revision, source='huggingface', reused=prepared['reused'])


def resolve_capacity(args):
    """为最大 P+S 及单 token 输出留空间；小矩阵保留既有默认值。"""
    required = max(args.prefix_lengths) + max(args.suffix_lengths) + 1
    if args.context_length is None:
        args.context_length = max(DEFAULT_CONTEXT,
                                  ((required + CONTEXT_ALIGNMENT - 1) // CONTEXT_ALIGNMENT)
                                  * CONTEXT_ALIGNMENT)
    if args.max_total_tokens is None:
        args.max_total_tokens = max(32768, args.context_length)
    if args.context_length < required:
        raise ValueError(f'P+S+1={required} 超过 --context-length={args.context_length}')
    if args.max_total_tokens < required:
        raise ValueError(f'P+S+1={required} 超过 --max-total-tokens={args.max_total_tokens}')
    if args.chunked_prefill_size is None:
        args.chunked_prefill_size = min(args.context_length, DEFAULT_CHUNK_LIMIT)
    if max(args.suffix_lengths) > args.chunked_prefill_size:
        raise ValueError(f'最大 S={max(args.suffix_lengths)} 超过 chunk={args.chunked_prefill_size}；'
                         '正式 L1 需一次 Forward，请显式增大 --chunked-prefill-size（不超过 context-length）')
    if args.chunked_prefill_size > args.context_length:
        raise ValueError('--chunked-prefill-size 不能超过 context-length')
    if args.chunked_prefill_size < required - 1 and args.chunked_prefill_size % 256:
        raise ValueError('分块 Prefill 的 chunk 必须为 256 的整数倍，以对齐混合模型 checkpoint')
    return required


def server_command(args, model, identity):
    return [sys.executable, '-I', '-m', 'sglang.launch_server',
            '--model-path', str(model), '--served-model-name', identity,
            '--host', '127.0.0.1', '--port', str(args.port), '--tp-size', str(args.tp),
            '--ep-size', str(args.ep),
            '--pp-size', '1', '--dp-size', '1', '--dtype', 'bfloat16', '--kv-cache-dtype', 'bfloat16',
            '--context-length', str(args.context_length), '--chunked-prefill-size', str(args.chunked_prefill_size),
            '--max-prefill-tokens', str(args.context_length), '--max-running-requests', '1',
            '--max-total-tokens', str(args.max_total_tokens), '--mem-fraction-static', str(args.mem_fraction),
            '--disable-cuda-graph', '--enable-metrics', '--enable-metrics-for-all-schedulers',
            '--return-output-ids', '--random-seed', '0',
            '--mamba-radix-cache-strategy', 'extra_buffer', '--mamba-track-interval', '256',
            '--skip-server-warmup']


def dependencies(no_plot):
    # Install only missing lightweight packages, with --no-deps. Never upgrade runtime.
    required = {'huggingface_hub': 'huggingface_hub', 'transformers': None, 'sglang': None}
    if not no_plot:
        required['matplotlib'] = 'matplotlib'
    missing = [m for m in required if importlib.util.find_spec(m) is None]
    if any(required[m] is None for m in missing):
        raise RuntimeError(f'镜像缺少运行时 {missing}；请在 SGLang dev 环境中运行')
    if missing:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps',
                        *[required[m] for m in missing]], check=True)
    for module in required:
        __import__(module)
    from transformers import AutoTokenizer  # Resolve lazy imports before starting a GPU service.


def stop_process(process, grace=15):
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
    # A failed launcher can leave workers in its process group.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class L1Job:
    def __init__(self, args):
        self.args = args
        self.root = args.data_dir / 'results' / args.run_id
        self.identity = 'native-l1-' + uuid.uuid4().hex
        self.url = f'http://127.0.0.1:{args.port}'
        self.process = None
        self.rows = []
        self.state = dict(status='running', phase='preflight', run_id=args.run_id,
                          started_utc=datetime.now(timezone.utc).isoformat(), identity=self.identity)

    def phase(self, phase):
        self.state['phase'] = phase
        write_json(self.root / 'run.json', self.state)
        print(f'[{phase}] {self.root}', flush=True)

    def runtime(self, env):
        code = '''import json, importlib.metadata, sglang, torch, subprocess
from pathlib import Path
root=Path(sglang.__file__).resolve().parents[2]
def git(*args):
 try: return subprocess.check_output(['git','-c','safe.directory='+str(root),'-C',str(root),*args],stderr=subprocess.DEVNULL,text=True).strip()
 except Exception: return None
print(json.dumps(dict(sglang=sglang.__version__,module=sglang.__file__,torch=torch.__version__,cuda=torch.version.cuda,transformers=importlib.metadata.version('transformers'),source_commit=git('rev-parse','HEAD'),source_diff=git('diff','--stat'),gpus=[dict(index=i,name=torch.cuda.get_device_name(i),memory=torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())])))'''
        result = json.loads(subprocess.check_output([sys.executable, '-I', '-c', code], env=env, text=True))
        if len(result['gpus']) < self.args.tp:
            raise RuntimeError('可见 GPU 少于 TP')
        result['image_reference'] = os.environ.get('L1_IMAGE_REFERENCE', 'unknown: record externally')
        result['nvidia_smi'] = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,driver_version,memory.used,memory.total', '--format=csv'], text=True)
        write_json(self.root / 'runtime.json', result)

    def wait_ready(self, client):
        deadline = time.monotonic() + self.args.ready_timeout
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(f'服务启动失败：exit={self.process.returncode}，见 server.log')
            try:
                client.request('/ready', parse_json=False)
                info, _ = client.request('/server_info')
                if info.get('served_model_name') != self.identity:
                    raise RuntimeError('端口服务身份不符')
                write_json(self.root / 'server-info.json', info)
                self.check_server(info)
                return
            except RuntimeError as exc:
                if 'control /ready' not in str(exc):
                    raise
            except (ConnectionError, TimeoutError):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError('服务启动超时')
            time.sleep(.5)

    def check_server(self, info):
        expected = dict(tp_size=self.args.tp, ep_size=self.args.ep, pp_size=1, dp_size=1,
                        moe_dp_size=1, attn_dp_size=1, dtype='bfloat16',
                        kv_cache_dtype='bfloat16', context_length=self.args.context_length,
                        chunked_prefill_size=self.args.chunked_prefill_size,
                        max_prefill_tokens=self.args.context_length,
                        max_total_tokens=self.args.max_total_tokens,
                        enable_metrics=True, enable_metrics_for_all_schedulers=True,
                        disable_cuda_graph=True, disable_radix_cache=False, enable_hierarchical_cache=False,
                        mamba_radix_cache_strategy='extra_buffer', mamba_track_interval=256,
                        max_running_requests=1)
        for key, value in expected.items():
            if info.get(key) != value:
                raise RuntimeError(f'服务参数 {key}: expected {value}, got {info.get(key)}')
        if info.get('speculative_algorithm') is not None or info.get('enable_dp_attention'):
            raise RuntimeError('不支持推测解码或 DP attention')
        if info.get('enable_prefill_cuda_graph'):
            raise RuntimeError('Prefill CUDA Graph 必须关闭')
        if info.get('enable_dynamic_chunking'):
            raise RuntimeError('不支持动态 chunk：准备/Cold 的 Forward 次数需按固定 chunk 校验')
        required = max(self.args.prefix_lengths) + max(self.args.suffix_lengths) + 1
        capacity = info.get('max_total_num_tokens')
        if type(capacity) is not int or capacity < required:
            raise RuntimeError(f'实际 KV token 容量不足或未知：需要 {required}，实际 {capacity}')
        grid = math.lcm(int(info['page_size']), self.model['state_chunk_size'])
        if any(p % grid for p in self.args.prefix_lengths):
            raise RuntimeError(f'P 未对齐原生混合缓存 checkpoint grid={grid}')
        if self.args.chunked_prefill_size < required - 1 and self.args.chunked_prefill_size % grid:
            raise RuntimeError(f'chunk 未对齐原生混合缓存 checkpoint grid={grid}')
        self.state['checkpoint'] = dict(page_size=info['page_size'], state_chunk_size=self.model['state_chunk_size'],
                                        prefill_grid=grid, decode_track_interval=info['mamba_track_interval'])
        self.state['parallelism'] = dict(tp=self.args.tp, ep=self.args.ep, pp=1, dp=1)
        self.state['capacity'] = dict(required_tokens=required, context_length=self.args.context_length,
                                      chunked_prefill_size=self.args.chunked_prefill_size,
                                      requested_max_total_tokens=self.args.max_total_tokens,
                                      actual_max_total_tokens=capacity)
        self.phase('server_ready')

    def metrics(self, stage, before=None, compute=None, cached=None, *, expected_passes=1):
        return settle_metrics(lambda: self.client.request('/metrics', stage=stage, parse_json=False)[0],
                              self.args.tp, self.args.metrics_timeout, before, compute, cached, ep=self.args.ep,
                              expected_passes=expected_passes)

    def request(self, ids, cached, stage, *, allow_chunking=False):
        compute = len(ids) - cached
        chunk = self.args.chunked_prefill_size
        if not allow_chunking and compute > chunk:
            raise RuntimeError('正式 L1 新计算量超过 chunk，无法保证一次 Forward')
        passes = (compute + chunk - 1) // chunk if allow_chunking else 1
        before = self.metrics(stage + ':before')
        response, latency, rid = self.client.generate(ids, 1, stage)
        # Preserve completed rank deltas even if response/output validation later fails.
        after = self.metrics(stage + ':after', before, compute, cached, expected_passes=passes)
        deltas = metric_delta(before, after, compute, cached, expected_passes=passes)
        record = dict(stage=stage, request_id=rid, expected_passes=passes,
                      before=before, after=after, deltas=deltas)
        self.rank_log.write(json.dumps(record) + '\n')
        self.rank_log.flush()
        for rank, delta in deltas.items():
            self.rank_writer.writerow(dict(stage=stage, request_id=rid, tp_rank=rank,
                                           moe_ep_rank=rank if self.args.ep == self.args.tp else 0,
                                           expected_passes=passes, forward_ms=delta['seconds'] * 1000, **delta))
        self.rank_csv.flush()
        validate_response(response, len(ids), cached, rid)
        return response, latency, rid, max(d['seconds'] * 1000 for d in deltas.values())

    def sample(self, case, stage):
        self.client.flush()
        self.request(case['prefix'], 0, stage + ':prepare', allow_chunking=True)
        return self.request(case['prefix'] + case['suffix'], len(case['prefix']), stage)

    def measure(self):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.model['path'], local_files_only=True)
        cases = driver.make_cases(tokenizer, self.args.prefix_lengths, self.args.suffix_lengths, driver.TEXT)
        write_json(self.root / 'inputs.json', cases)
        # Seed lazy Prometheus series and drain its events before any test baseline.
        self.phase('bootstrap')
        self.client.flush()
        response, _, rid = self.client.generate(cases[0]['prefix'], 1, 'bootstrap')
        validate_response(response, len(cases[0]['prefix']), 0, rid)
        self.metrics('bootstrap:drain')
        self.phase('measuring')
        with (self.root / 'samples.csv').open('w', buffering=1) as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            for case in cases:
                self.client.flush()
                cold, *_ = self.request(case['prefix'] + case['suffix'], 0, case['id'] + ':cold', allow_chunking=True)
                warm, *_ = self.sample(case, case['id'] + ':warmup')
                if cold['output_ids'] != warm['output_ids']:
                    raise RuntimeError(f"{case['id']} Cold/L1 预热输出不一致；保留 responses.jsonl 调查")
                for attempt in range(1, self.args.repeats + 1):
                    row = dict(case=case['id'], group='l1', attempt=attempt,
                               prefix_length=len(case['prefix']), suffix_length=len(case['suffix']), valid=False)
                    try:
                        response, latency, rid, gpu = self.sample(case, case['id'] + f':measure:{attempt}')
                        meta = response['meta_info']
                        row.update(request_id=rid, cached_tokens=meta['cached_tokens'],
                                   computed_tokens=meta['prompt_tokens'] - meta['cached_tokens'],
                                   num_retractions=meta['num_retractions'], output_ids=json.dumps(response['output_ids']),
                                   client_latency_ms=latency, prefill_forward_gpu_ms=gpu)
                        if response['output_ids'] != cold['output_ids']:
                            raise RuntimeError('Cold/L1 正式输出不一致；保留原始响应调查')
                        row['valid'] = True
                        print(f"{case['id']} {attempt}/{self.args.repeats}: max-rank Forward={gpu:.3f} ms, HTTP={latency:.3f} ms", flush=True)
                    except Exception as exc:
                        row['invalid_reason'] = str(exc)
                        raise
                    finally:
                        writer.writerow(row)
                        f.flush()
                        self.rows.append(row)
                        self.summarize()

    def summarize(self):
        if not self.rows:
            return
        rows = [dict.fromkeys(FIELDS, '') | row | {'valid': str(row['valid'])} for row in self.rows]
        config = dict(arguments=dict(prefix_lengths=self.args.prefix_lengths, suffix_lengths=self.args.suffix_lengths,
                                     groups=['l1'], repeats=self.args.repeats))
        summaries = driver.summarize_rows(rows, config, ['prefill_forward_gpu_ms', 'client_latency_ms'])
        with (self.root / 'summary.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)

    def verify(self):
        with (self.root / 'samples.csv').open() as f:
            rows = list(csv.DictReader(f))
        counts = Counter((int(r['prefix_length']), int(r['suffix_length'])) for r in rows if r['valid'] == 'True')
        wanted = {(p, s): self.args.repeats for p in self.args.prefix_lengths for s in self.args.suffix_lengths}
        if dict(counts) != wanted:
            raise RuntimeError(f'样本数未达标：{counts}')
        ranks = [json.loads(line) for line in (self.root / 'rank-metrics.jsonl').read_text().splitlines()]
        by_id = {r['request_id']: r for r in ranks}
        for row in rows:
            record = by_id[row['request_id']]
            if record.get('expected_passes', 1) != 1:
                raise RuntimeError('正式 L1 归档必须期望恰好一次 Forward')
            before = {int(k): v for k, v in record['before'].items()}
            after = {int(k): v for k, v in record['after'].items()}
            if set(before) != set(range(self.args.tp)) or set(after) != set(before):
                raise RuntimeError('归档 rank 不完整')
            delta = metric_delta(before, after, int(row['suffix_length']), int(row['prefix_length']))
            if not math.isclose(max(v['seconds'] * 1000 for v in delta.values()), float(row['prefill_forward_gpu_ms'])):
                raise RuntimeError('汇总与逐 rank GPU 时间不符')
        self.state['validation'] = dict(valid_samples=sum(counts.values()), combinations=len(counts), ranks=self.args.tp)
        if not self.args.no_plot:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for ax, key, label in zip(axes, ['prefill_forward_gpu_ms', 'client_latency_ms'],
                                      ['Max TP rank Forward stream interval (ms)', 'Client HTTP latency (ms)']):
                groups = [[float(r[key]) for r in rows if (int(r['prefix_length']), int(r['suffix_length'])) == pair]
                          for pair in wanted]
                ax.boxplot(groups, tick_labels=[f'P={p}\nS={s}' for p, s in wanted])
                ax.set_ylabel(label)
                ax.grid(axis='y', alpha=.2)
            fig.suptitle(f'{self.args.model} TP={self.args.tp} EP={self.args.ep} — L1 only')
            fig.tight_layout()
            fig.savefig(self.root / 'timing.png', dpi=160)
            plt.close(fig)

    def run(self):
        self.root.mkdir(parents=True, exist_ok=False)
        handlers = {}
        def interrupted(signum, frame):
            raise TaskInterrupted(signum)
        try:
            for sig in (signal.SIGTERM, signal.SIGINT):
                handlers[sig] = signal.signal(sig, interrupted)
            self.phase('dependencies')
            for key, folder in CACHE_ENV.items():
                directory = self.args.data_dir / 'cache' / folder
                directory.mkdir(parents=True, exist_ok=True)
                os.environ[key] = str(directory)
            os.environ['NO_PROXY'] = os.environ.get('NO_PROXY', '') + ',127.0.0.1,localhost'
            write_json(self.root / 'config.json', {k: str(v) if isinstance(v, Path) else v for k, v in vars(self.args).items()})
            code = self.root / 'code'
            code.mkdir()
            for name in ('run_l1.py', 'run_l1.sh', 'run_experiment.py', 'prepare_runtime.py', 'run_all.py', 'serve_config.py'):
                shutil.copyfile(PROJECT / name, code / name)
            self.state['code_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code.iterdir()}
            dependencies(self.args.no_plot)
            ensure_port_free('127.0.0.1', self.args.port)
            self.phase('preparing_model')
            self.model = resolve_model(self.args)
            write_json(self.root / 'model.json', self.model)
            env = dict(os.environ)
            env.pop('PYTHONPATH', None)
            env.update(SGLANG_ENABLE_METRICS_DEVICE_TIMER='1', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1',
                       HF_DATASETS_OFFLINE='1', NO_PROXY=env.get('NO_PROXY', '') + ',127.0.0.1,localhost')
            self.runtime(env)
            command = server_command(self.args, self.model['path'], self.identity)
            write_json(self.root / 'launch.json', dict(command=command,
                       environment={k: env[k] for k in ('SGLANG_ENABLE_METRICS_DEVICE_TIMER', *CACHE_ENV)},
                       timing_semantics='native CUDA Forward stream interval; includes communication/waits; max TP rank'))
            self.phase('starting')
            with (self.root / 'server.log').open('w') as log, (self.root / 'responses.jsonl').open('w', buffering=1) as events, (self.root / 'rank-metrics.jsonl').open('w', buffering=1) as rank_log, (self.root / 'rank-metrics.csv').open('w', buffering=1) as rank_csv:
                self.rank_log = rank_log
                self.rank_csv = rank_csv
                self.rank_writer = csv.DictWriter(rank_csv, fieldnames=['stage', 'request_id', 'tp_rank', 'moe_ep_rank', 'expected_passes', 'forward_ms', *METRICS.values()])
                self.rank_writer.writeheader()
                self.client = driver.Client(self.url, self.args.timeout, events)
                # Keep readiness calls short; generation timeout is restored after readiness.
                self.client.timeout = 2
                ensure_port_free('127.0.0.1', self.args.port)
                self.process = subprocess.Popen(command, cwd=self.root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                self.state['server_pid'] = self.process.pid
                self.phase('waiting_ready')
                self.wait_ready(self.client)
                self.client.timeout = self.args.timeout
                self.measure()
                self.phase('verifying')
                self.verify()
            self.state.update(status='complete', exit_code=0)
        except BaseException as exc:
            code = 128 + exc.signum if isinstance(exc, TaskInterrupted) else 1
            self.state.update(status='interrupted' if isinstance(exc, (TaskInterrupted, KeyboardInterrupt)) else 'failed',
                              error=str(exc), failed_phase=self.state['phase'], exit_code=code)
            (self.root / 'error.txt').write_text(traceback.format_exc())
            print(traceback.format_exc(), file=sys.stderr, flush=True)
        finally:
            for sig in handlers:
                signal.signal(sig, signal.SIG_IGN)
            self.phase('cleanup')
            try:
                stop_process(self.process)
                self.state['service_cleaned'] = True
            except Exception as exc:
                self.state.update(status='failed', exit_code=1, cleanup_error=str(exc))
            self.state['finished_utc'] = datetime.now(timezone.utc).isoformat()
            self.phase('finished')
            for sig, old in handlers.items():
                signal.signal(sig, old)
        return self.state['exit_code']


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='Qwen/Qwen3.5-35B-A3B-FP8')
    p.add_argument('--model-dir', type=Path)
    p.add_argument('--revision', help='HF commit/tag；首次解析后固定缓存 revision')
    p.add_argument('--tp', type=int, choices=(2, 4), default=2)
    p.add_argument('--ep', type=int, choices=(1, 2, 4), default=1,
                   help='MoE expert parallelism；仅支持 1 或与 TP 相同，复用 TP 的 GPU')
    p.add_argument('--data-dir', type=Path, default=Path('/data'))
    p.add_argument('--prefix-lengths', nargs='+', type=driver.positive_length, default=[2048, 8192])
    p.add_argument('--suffix-lengths', nargs='+', type=driver.positive_length, default=[128, 512])
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--run-id')
    p.add_argument('--port', type=int, default=39183)
    p.add_argument('--mem-fraction', type=float, default=.8)
    p.add_argument('--context-length', type=driver.positive_length,
                   help='默认按最大 P+S+1 向上对齐 2048，至少 16384；同时设置 Prefill budget')
    p.add_argument('--chunked-prefill-size', type=driver.positive_length,
                   help='默认 min(context-length, 32768)，长 Prefill 自动按 32K 分块；可显式覆盖，必须不小于最大 S')
    p.add_argument('--max-total-tokens', type=driver.positive_length,
                   help='KV token 容量上限；默认 max(32768, context-length)，必须容纳最大 P+S+1')
    p.add_argument('--ready-timeout', type=float, default=1200)
    p.add_argument('--timeout', type=float, default=180)
    p.add_argument('--metrics-timeout', type=float, default=30)
    p.add_argument('--no-plot', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    args.data_dir = args.data_dir.expanduser().resolve()
    if args.model_dir:
        args.model_dir = args.model_dir.expanduser().resolve()
    args.run_id = named(args.run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid.uuid4().hex[:8])
    if args.ep not in (1, args.tp):
        raise ValueError('本入口仅支持 EP=1 或 EP=TP')
    if (args.repeats < 1 or not 0 < args.port < 65536 or not .1 <= args.mem_fraction <= .95
            or min(args.timeout, args.ready_timeout, args.metrics_timeout) <= 0):
        raise ValueError('重复次数、端口、显存比例或超时参数无效')
    if len(set(args.prefix_lengths)) != len(args.prefix_lengths) or len(set(args.suffix_lengths)) != len(args.suffix_lengths):
        raise ValueError('P/S 长度不可重复')
    if any(p % 256 for p in args.prefix_lengths):
        raise ValueError('P 必须为 256 的整数倍，确保混合模型 checkpoint 对齐')
    required = resolve_capacity(args)
    if args.dry_run:
        print(json.dumps(dict(model_source=str(args.model_dir) if args.model_dir else 'HF download/cache',
                              output=str(args.data_dir / 'results' / args.run_id),
                              required_tokens=required, context_length=args.context_length,
                              chunked_prefill_size=args.chunked_prefill_size,
                              max_total_tokens=args.max_total_tokens,
                              command=server_command(args, args.model_dir or '<resolved-model>', '<unique-service-id>'),
                              samples=len(args.prefix_lengths)*len(args.suffix_lengths)*args.repeats), indent=2))
        return 0
    return L1Job(args).run()


if __name__ == '__main__':
    sys.exit(main())
