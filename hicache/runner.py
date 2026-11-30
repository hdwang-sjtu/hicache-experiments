#!/usr/bin/env python3
"""实例内一键任务：准备固定源码/模型 → 开服务 → 测试 → 校验结果 → 清理服务。"""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from http.client import RemoteDisconnected
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

from hicache.prepare import cache_lock, docker_model_mount, write_json
from hicache.metrics import metric_delta, graph_error
from hicache.metadata import snapshot_code
from hicache import config as serve_config

PROJECT = Path(__file__).resolve().parents[1]
# 路径与服务地址由总控掌握；诊断 Profiler/遥测仍使用独立 Driver。
TEST_OPTIONS = {
    "prefix-lengths", "suffix-lengths", "batch-sizes", "groups", "output-length", "repeats", "max-attempts",
    "warmup-rounds", "seed", "timeout", "ready-timeout", "no-plot", "gpu-timing", "note", "text-file", "prefix-reuse",
}


def named(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("名称只能包含字母、数字、点、下划线和连字符")
    return name


def test_arguments(settings):
    """复用 Driver 的 argparse 类型；不复制它的长度解析和默认值。"""
    parser, actions = serve_config.build_run_parser()
    argv = []
    for key, value in settings.items():
        option = "--" + key
        action = actions[key]
        if action.nargs == 0:
            if type(value) is not bool:
                raise ValueError(f"{key} 必须是 true/false")
            if isinstance(action, argparse.BooleanOptionalAction):
                argv.append(option if value else '--no-' + key)
            elif value:
                argv.append(option)
        elif action.nargs == "+":
            if not isinstance(value, list) or not value:
                raise ValueError(f"{key} 必须是非空列表")
            argv.extend([option, *map(str, value)])
        else:
            if not isinstance(value, (str, int, float)) or isinstance(value, bool):
                raise ValueError(f"{key} 必须是标量")
            argv.extend([option, str(value)])
    try:
        args = parser.parse_args(["--tokenizer", "/placeholder", "--output-dir", "/placeholder", *argv])
        serve_config.normalize_run_args(parser, args)
    except SystemExit as exc:
        raise ValueError("实验配置中的 Driver 参数无效") from exc
    return argv, args


def ensure_port_free(host, port):
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        # 允许上一轮已关闭连接的 TIME_WAIT；仍不能绑定正在监听的服务。
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as exc:
            raise RuntimeError(f"服务端口不可用 {host}:{port}；不复用或停止已有服务") from exc


def verify_results(directory, expected):
    import csv
    required = ["config.json", "inputs.json", "responses.jsonl", "samples.csv", "summary.csv"]
    if not expected.no_plot:
        required.append("latency.png")
        if expected.gpu_timing:
            required.append("timing.png")
    for name in required:
        if not (directory / name).is_file() or (directory / name).stat().st_size == 0:
            raise RuntimeError(f"缺少结果文件：{name}")
    config = json.loads((directory / "config.json").read_text())
    if config.get("status") != "complete":
        raise RuntimeError("Driver 没有报告 complete")
    sizes = getattr(expected, "batch_sizes", [1])
    batched = max(sizes) > 1
    if not batched and expected.prefix_reuse and any(g != 'cold' for g in expected.groups):
        # 独立核对实际请求数，不能只相信配置里声明了复用。
        prepared = Counter()
        with (directory / 'responses.jsonl').open() as events:
            for line in events:
                event = json.loads(line)
                if event.get('path') == '/generate' and event.get('stage') == 'prepare':
                    prepared[event['response']['meta_info']['prompt_tokens']] += 1
        if prepared != Counter({p: 1 for p in expected.prefix_lengths}):
            raise RuntimeError(f'复用模式应每个 P 只准备一次，实际：{dict(prepared)}')
    wanted = {(p, s, group, b): expected.repeats for p in expected.prefix_lengths
              for s in expected.suffix_lengths for group in expected.groups for b in sizes}
    counts = Counter()
    records = {}
    if expected.gpu_timing:
        path = directory / "rank-metrics.jsonl"
        if not path.is_file():
            raise RuntimeError("缺少逐 rank 指标归档")
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record["request_id"] in records:
                raise RuntimeError("重复的逐 rank 请求记录")
            records[record["request_id"]] = record
        required.append("rank-metrics.jsonl")
    with (directory / "samples.csv").open() as file:
        for row in csv.DictReader(file):
            if row["valid"] == "True":
                if not batched and expected.prefix_reuse and row['group'] != 'cold' and row.get('prefix_reuse') != 'True':
                    raise RuntimeError('命中样本未记录启用前缀复用')
                if expected.gpu_timing and not batched:
                    record = records[row["request_id"]]
                    before = {int(k): v for k, v in record["before"].items()}
                    after = {int(k): v for k, v in record["after"].items()}
                    if set(before) != set(range(record["tp"])):
                        raise RuntimeError("归档缺少 TP rank")
                    delta = metric_delta(before, after, **record["expected"])
                    error = graph_error(delta, row.get('prefill_graph'))
                    if error:
                        raise RuntimeError(error)
                    value = max(v["seconds"] for v in delta.values()) * 1000
                    if not math.isclose(value, float(row["prefill_forward_gpu_ms"])):
                        raise RuntimeError("CSV 与逐 rank 计时不符")
                size = int(row.get("batch_size", 1))
                p, s = int(row["prefix_length"]), int(row["suffix_length"])
                if batched:
                    from hicache.batches import verify_batch
                    verify_batch(row, records, config["benchmark_modes"]["prefill_graph"])
                counts[(p, s, row["group"], size)] += 1
    if dict(counts) != wanted:
        raise RuntimeError(f"有效样本未满足实验配置：{dict(counts)}")
    return dict(valid_samples=sum(counts.values()), combinations=len(counts), files=required)


class TaskInterrupted(Exception):
    def __init__(self, signum):
        self.signum = signum
        super().__init__(f"收到信号 {signal.Signals(signum).name}")


class MemoryMonitor:
    """Sample startup and request peaks; sampled NVML values are not allocation maxima."""
    def __init__(self, root, state):
        self.root, self.state = root, state
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.peaks = {}

    def run(self):
        with (self.root / "gpu-memory.jsonl").open("a", buffering=1) as log:
            while not self.stop.is_set():
                record = dict(utc=datetime.now(timezone.utc).isoformat(), phase=self.state["phase"])
                try:
                    output = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
                         "--format=csv,noheader,nounits"], text=True, stderr=subprocess.PIPE, timeout=5)
                    gpus = []
                    for line in output.splitlines():
                        index, uuid_value, used, total, util = [v.strip() for v in line.split(",")]
                        value = dict(index=int(index), uuid=uuid_value, used_mib=int(used), total_mib=int(total), utilization=int(util))
                        gpus.append(value)
                        self.peaks[uuid_value] = max(self.peaks.get(uuid_value, 0), value["used_mib"])
                    record["gpus"] = gpus
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    record["error"] = str(exc)
                log.write(json.dumps(record) + "\n")
                self.stop.wait(.5)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=7)
        self.state["sampled_gpu_peak_mib"] = self.peaks


class Job:
    """一轮实验的资源所有者：解析 → 冻结 → 准备 → 启动 → 测量 → 清理。

    初始化只做参数检查，不下载、不创建结果目录。execute 才产生副作用；
    无论在哪一步失败，都保留当前记录并清理本轮拥有的进程/容器。
    服务内的实际缓存容量与命中由 Driver 再验收，不能用配置值代替实测。
    """

    def __init__(self, args, project=PROJECT, environ=None):
        self.project = Path(project)
        self.args = args
        self.env = dict(os.environ if environ is None else environ)
        profile = serve_config.read_profile(args.experiment, self.project / "configs/experiments")
        self.experiment_path, _, self.experiment = profile
        settings = self.experiment["test"]
        if settings.keys() - TEST_OPTIONS:
            raise ValueError(f"test 仅支持这些 Driver 参数：{sorted(TEST_OPTIONS)}")
        if not {"prefix-lengths", "suffix-lengths", "groups", "repeats"} <= settings.keys():
            raise ValueError("实验需显式指定 prefix-lengths、suffix-lengths、groups、repeats")
        for key in ("prefix_lengths", "suffix_lengths", "batch_sizes", "groups", "repeats", "no_plot", "prefix_reuse"):
            value = getattr(args, key, None)
            if value is not None:
                settings[key.replace("_", "-")] = value
        self.test_argv, self.test = test_arguments(settings)
        self.lock = json.loads((self.project / "configs/runtime.lock.json").read_text())
        if getattr(args, "image", None):
            self.lock["image"] = args.image
        if getattr(args, "source_repository", None):
            self.lock["sglang_repository"] = args.source_repository
        patch = self.project / self.lock["patch"]
        if hashlib.sha256(patch.read_bytes()).hexdigest() != self.lock["patch_sha256"]:
            raise ValueError("版本锁中的补丁哈希不匹配")
        self.cache = Path(self.env.get("HICACHE_CACHE_DIR", str(self.project / ".cache"))).expanduser().resolve()
        local = getattr(args, "model_dir", None) or self.env.get("MODEL_DIR")
        self.model = Path(local).expanduser().resolve() if local else None
        for key, env_key in dict(tp="TP", ep="EP", context_length="CONTEXT_LENGTH",
                                max_total_tokens="MAX_TOTAL_TOKENS", chunked_prefill_size="CHUNKED_PREFILL_SIZE",
                                mem_fraction="MEM_FRACTION", hicache_size="HICACHE_SIZE", gpu="GPU", port="PORT").items():
            if getattr(args, key, None) is not None:
                self.env[env_key] = str(getattr(args, key))
        for option in ("load_format", "routing", "prefill_graph"):
            if getattr(args, option, None) is not None:
                self.experiment["server"][option.replace("_", "-")] = getattr(args, option)
        self.resolution = serve_config.resolve(profile, args.runtime, [], self.env, resolve_model=False)
        server = self.resolution["server"]
        if self.experiment['model']['repo'] == 'deepseek-ai/DeepSeek-V4-Flash':
            if server.get('enable-hierarchical-cache') or 'l2' in self.test.groups:
                raise ValueError('DeepSeek V4 第一版仅支持无 HiCache 的 cold/L1')
            if server.get('ep-size', 1) != 1 or server.get('page-size') != 256:
                raise ValueError('DeepSeek V4 FP4 实验需要 EP=1、page-size=256')
        hybrid = "mamba-radix-cache-strategy" in server
        device_experiment = (not server.get('enable-hierarchical-cache')
                             and server.get('enable-hicache-experiment'))
        batch_size = max(self.test.batch_sizes)
        if hybrid or device_experiment or batch_size > 1:
            required = max(self.test.prefix_lengths) + max(self.test.suffix_lengths) + self.test.output_length
            defaults = {"context-length": max(16384, ((required + 2047) // 2048) * 2048)}
            defaults["max-total-tokens"] = max(32768, defaults["context-length"])
            if batch_size > 1:
                page = server.get("page-size", 1)
                per_request = ((required + page - 1) // page) * page
                pool = batch_size * per_request
                defaults["max-total-tokens"] = max(defaults["max-total-tokens"], ((pool + 2047) // 2048) * 2048)
            for key, value in defaults.items():
                variable = "CONTEXT_LENGTH" if key == "context-length" else "MAX_TOTAL_TOKENS"
                if variable not in self.env:
                    server[key] = max(server.get(key) or 0, value)
            if "CHUNKED_PREFILL_SIZE" not in self.env:
                server["chunked-prefill-size"] = min(server["context-length"], 32768)
            if (self.test.output_length != 1 or not self.test.gpu_timing
                    or (hybrid and not server.get("enable-hierarchical-cache"))):
                raise ValueError("缓存实验要求 GPU timing 和单 token 输出；Qwen3.5 仍需 HiCache")
            if device_experiment and 'l2' in self.test.groups:
                raise ValueError('仅 GPU 缓存实验不支持 L2')
            if batch_size > 1 and server["max-total-tokens"] < pool:
                raise ValueError(f"整批 KV 容量不足：需要至少 {pool} 个 token 槽")
            if min(server["context-length"], server["max-total-tokens"]) < required:
                raise ValueError("实际配置容量必须至少为 P+S+1")
            chunk = server["chunked-prefill-size"]
            grid = 256 if hybrid else server.get('page-size', 1)
            if grid < 1 or chunk <= 0 or (batch_size == 1 and chunk > server["context-length"]) or chunk % grid:
                raise ValueError(f"chunk 必须为 {grid} 的正整数倍且不超过 context")
            if max(self.test.suffix_lengths) > chunk:
                raise ValueError("S 超过 chunk；L1/L2 后缀要求一次 Forward")
            if any(p % grid for p in self.test.prefix_lengths):
                raise ValueError(f"前缀需按 {grid} 对齐")
            if batch_size > 1 and "l1" in self.test.groups and batch_size * max(self.test.suffix_lengths) > chunk:
                raise ValueError("一次 L1 合批需要 batch_size × S 不超过 chunk")
            server["max-prefill-tokens"] = max(server["context-length"], chunk)
        tp, ep = server.get("tp-size", 1), server.get("ep-size", 1)
        if tp not in (1, 2, 4) or ep not in (1, tp):
            raise ValueError("支持 TP=1/2/4、EP=1 或 EP=TP")
        serve_config.configure_graph(server, settings)
        self.test_argv += ["--prefill-graph", server["cuda-graph-backend-prefill"]]
        self.host, self.port = server.get("host", "127.0.0.1"), int(server.get("port", 39081))
        if self.host not in ("127.0.0.1", "localhost", "0.0.0.0", "::", "::1") or not 0 < self.port < 65536:
            raise ValueError("一键任务只启动当前主机服务，请使用 loopback 或通配监听地址及有效端口")
        client_host = "[::1]" if ":" in self.host else "127.0.0.1"
        self.url = f"http://{client_host}:{self.port}"
        # 尽早检查可判断的参数，避免下载完模型才发现 8K 输入配了 4K 上下文。
        for p in self.test.prefix_lengths:
            for s in self.test.suffix_lengths:
                if p + s + self.test.output_length > int(server["context-length"]):
                    raise ValueError("实验输入和输出超过服务配置的总上下文")
        if "l2" in self.test.groups and not server.get("enable-hierarchical-cache"):
            raise ValueError("L2 实验需要开启 HiCache")
        if self.test.gpu_timing and not serve_config.boolean(self.resolution["environment"].get("SGLANG_ENABLE_METRICS_DEVICE_TIMER", "0"), "GPU timing"):
            raise ValueError("实验要求 GPU 计时，但服务配置没有启用它")
        self.run_id = named(args.run_id or self.env.get("RUN_ID") or
                            (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + args.experiment))
        self.root = Path(self.env.get("RESULTS_DIR", str(self.project / "results"))).expanduser().resolve() / self.run_id
        self.code = self.root / "code"
        self.python = self.env.get("PYTHON_BIN", sys.executable)
        self.identity = "hicache-job-" + uuid.uuid4().hex
        self.env.update(RESULTS_DIR=str(self.root), RUN_ID="server",
                        CONTAINER_NAME=self.identity, IMAGE=self.lock["image"], PYTHONUNBUFFERED="1",
                        GIT_TERMINAL_PROMPT="0", PYTHON_BIN=self.python)
        # 用绝对 Python 路径执行总控时，宿主机包装脚本也使用该解释器所在环境。
        self.env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + self.env.get("PATH", os.defpath)
        self.env["NO_PROXY"] = self.env.get("NO_PROXY", "") + ",127.0.0.1,localhost,::1"
        self.active_processes = []
        self.threads = []
        self.server = None
        self.state = dict(status="initializing", phase="initializing", run_id=self.run_id,
                          experiment=args.experiment, runtime=args.runtime,
                          started_utc=datetime.now(timezone.utc).isoformat(),
                          expected_image=self.lock["image"], image_verified=False,
                          service_identity=self.identity, base_url=self.url)

    def phase(self, name):
        self.state["phase"] = name
        write_json(self.root / "run.json", self.state)
        print(f"[{name}] {self.root}", flush=True)

    def snapshot(self):
        """执行冻结副本，保证长实验期间编辑工作区不会混入本轮结果。"""
        self.code.mkdir()
        self.state["code_sha256"] = snapshot_code(self.code, self.project)
        # 两个归档名沿用既有结果格式，内容取自生成本轮配置时读取的原文。
        for name in ("serve-original.yaml", "experiment.yaml"):
            (self.root / name).write_bytes(self.resolution["source_text"].encode("utf-8"))
        write_json(self.root / "resolved-experiment.json", self.experiment)
        write_json(self.root / "runtime.lock.json", self.lock)
        shutil.copyfile(self.project / self.lock["patch"], self.root / "sglang.patch")
        if "text-file" in self.experiment["test"]:
            path = Path(self.experiment["test"]["text-file"]).expanduser()
            if not path.is_absolute():
                path = self.experiment_path.parent / path
            shutil.copyfile(path, self.root / "input.txt")
            position = self.test_argv.index("--text-file") + 1
            self.test_argv[position] = "/results/input.txt" if self.args.runtime == "docker" else str(self.root / "input.txt")
        self.state["status"] = "running"
        self.phase("preflight")

    def start(self, command, log_name):
        process = subprocess.Popen(command, cwd=self.code, env=self.env, start_new_session=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        self.active_processes.append(process)
        self.state.setdefault("processes", []).append(dict(pid=process.pid, command=command, log=log_name))
        write_json(self.root / "run.json", self.state)

        def copy_output():
            with process.stdout, (self.root / log_name).open("a", buffering=1) as file:
                for line in process.stdout:
                    # 服务入口已写 server/server.log，不再复制完整模型加载日志。
                    if log_name != "server-launch.log":
                        file.write(line)
                    print(line, end="", flush=True)
        thread = threading.Thread(target=copy_output, daemon=True)
        thread.start()
        self.threads.append(thread)
        return process

    def wait(self, process, timeout=None, watch_server=False):
        started = time.monotonic()
        while process.poll() is None:
            if watch_server and self.server.poll() is not None:
                raise RuntimeError(f"测试途中服务退出：{self.server.returncode}")
            if timeout is not None and time.monotonic() - started > timeout:
                raise TimeoutError(f"子进程超时（{timeout} 秒），见任务日志")
            time.sleep(.1)
        self.stop_process(process, grace=0)
        if process.returncode:
            raise RuntimeError(f"子进程退出码 {process.returncode}，见任务日志")

    def command(self, argv, log="prepare.log", timeout=1800):
        self.wait(self.start(argv, log), timeout)

    def prepare(self):
        """准备独立于测量计时；最终模型路径以 HF/本地检查的返回值为准。"""
        if self.args.runtime == "docker":
            self.phase("preparing_image")
            if subprocess.run(["docker", "image", "inspect", self.lock["image"]], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=30).returncode:
                self.command(["docker", "pull", self.lock["image"]])
            self.state["actual_image_id"] = subprocess.check_output(
                ["docker", "image", "inspect", self.lock["image"], "--format", "{{.Id}}"], text=True, timeout=30).strip()
            self.state["image_verified"] = True
        else:
            # 使用实际运行的 Python 检查依赖；不假设实例一定来自期望的镜像。
            modules = ["torch", "transformers", "huggingface_hub"]
            if not self.test.no_plot:
                modules.append("matplotlib")
            probe = "import importlib.util; names=" + repr(modules) + "; missing=[x for x in names if importlib.util.find_spec(x) is None]; assert not missing, 'Missing dependencies: '+str(missing)"
            self.command([self.python, "-c", probe])
        self.phase("preparing_source")
        self.command([sys.executable, "-m", "hicache.prepare", "source", "--cache", str(self.cache / "sglang"),
                      "--lock", str(self.root / "runtime.lock.json"), "--patch", str(self.root / "sglang.patch"),
                      "--output", str(self.root / "source.json")])
        self.state["source"] = json.loads((self.root / "source.json").read_text())
        self.env["SGLANG_DIR"] = self.state["source"]["path"]
        self.phase("preparing_model")
        model_command = [sys.executable, "-m", "hicache.prepare", "model",
                         "--repo", self.experiment["model"]["repo"],
                         "--revision", self.experiment["model"]["revision"],
                         "--load-format", self.resolution["server"]["load-format"],
                         "--output", str(self.root / "model.json")]
        if self.model is not None:
            model_command += ["--directory", str(self.model)]
        self.command(model_command, timeout=7200)
        self.state["model"] = json.loads((self.root / "model.json").read_text())
        self.model = Path(self.state["model"]["path"]).resolve()
        self.env["MODEL_DIR"] = str(self.model)

    def wait_ready(self):
        deadline = time.monotonic() + self.test.ready_timeout
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while True:
            if self.server.poll() is not None:
                raise RuntimeError(f"服务启动失败，退出码 {self.server.returncode}")
            try:
                with opener.open(self.url + "/health", timeout=2) as response:
                    healthy = response.status == 200
                if healthy:
                    with opener.open(self.url + "/server_info", timeout=2) as response:
                        info = json.load(response)
                    # 使用原生 served-model-name 确认身份，不会误测端口上恰好出现的其他服务。
                    if info.get("served_model_name") != self.identity:
                        raise RuntimeError("就绪端口上的服务不属于本任务，拒绝发送测试请求")
                    write_json(self.root / "server-ready.json", info)
                    return
            except (urllib.error.URLError, TimeoutError, RemoteDisconnected):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"服务在 {self.test.ready_timeout} 秒内未就绪")
            time.sleep(.2)

    def driver_command(self):
        if self.args.runtime == "docker":
            cid = self.container_id()
            if not cid:
                raise RuntimeError("没有本次容器 ID")
            return ["docker", "exec", "--user", f"{os.getuid()}:{os.getgid()}", cid,
                    "python3", "/experiment/run_experiment.py", "run", "--base-url", self.url,
                    "--tokenizer", docker_model_mount(self.model)[1], "--output-dir", "/results/samples",
                    "--server-artifacts", "/results/server", *self.test_argv]
        return [self.python, str(self.code / "run_experiment.py"), "run", "--base-url", self.url,
                "--tokenizer", str(self.model), "--output-dir", str(self.root / "samples"),
                "--server-artifacts", str(self.root / "server"), *self.test_argv]

    def container_id(self):
        path = self.root / "server/container.id"
        if not path.is_file():
            return None
        cid = path.read_text().strip()
        if not re.fullmatch(r"[a-f0-9]{12,64}", cid):
            raise RuntimeError("本次容器 ID 记录无效")
        return cid

    def cleanup(self):
        # 子进程各有独立进程组；信号不会发给用户的 shell 或其他实验。
        errors = []
        if self.args.runtime == "docker":
            try:
                cid = self.container_id()
                if cid:
                    try:
                        subprocess.run(["docker", "stop", "--time", "15", cid], capture_output=True, timeout=30)
                    finally:
                        removed = subprocess.run(["docker", "rm", "--force", cid], capture_output=True, text=True, timeout=30)
                        if removed.returncode and "No such" not in removed.stderr:
                            raise RuntimeError("无法确认本次容器已删除：" + removed.stderr.strip())
            except Exception as exc:
                errors.append(str(exc))
        # 已结束的准备进程已及时退休，不能在数小时后再向旧 PID 发信号。
        for process in list(reversed(self.active_processes)):
            try:
                self.stop_process(process)
            except Exception as exc:
                errors.append(str(exc))
        for thread in self.threads:
            thread.join(timeout=5)
        if errors:
            raise RuntimeError("; ".join(errors))

    def stop_process(self, process, grace=15):
        if process not in self.active_processes:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)
        self.active_processes.remove(process)

    def execute(self):
        # 创建目录失败不会触碰旧任务，后续异常才进入本次任务的清理路径。
        self.root.parent.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(exist_ok=False)
        locks = ExitStack()
        previous_handlers = {}
        monitor = None
        exit_code = 1
        def interrupted(signum, _frame):
            raise TaskInterrupted(signum)
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[signum] = signal.signal(signum, interrupted)
            self.snapshot()
            locks.enter_context(cache_lock(self.cache / "locks" / f"port-{self.port}.lock"))
            ensure_port_free(self.host, self.port)
            self.prepare()
            ensure_port_free(self.host, self.port)
            self.phase("starting_server")
            monitor = MemoryMonitor(self.root, self.state)
            monitor.thread.start()
            launcher = "serve.sh" if self.args.runtime == "native" else "launch_server.sh"
            # CLI/环境/YAML 已在初始化时合并；模型下载后补入实际路径。
            # 启动器只执行这份最终配置，避免环境变量覆盖自适应容量等已校验值。
            resolution = self.resolution
            resolution["model_directory"] = str(self.model)
            resolution["server"]["model-path"] = (
                docker_model_mount(self.model)[1] if self.args.runtime == "docker" else str(self.model))
            resolution["cli_args"] = ["--served-model-name", self.identity]
            resolution["server_yaml"] = serve_config.yaml_module().safe_dump(resolution["server"], sort_keys=False)
            frozen = self.root / "resolved-serve.json"
            write_json(frozen, resolution)
            self.server = self.start(["bash", str(self.code / launcher), "--resolved-profile", str(frozen)],
                                     "server-launch.log")
            self.wait_ready()
            self.phase("testing")
            self.wait(self.start(self.driver_command(), "driver.log"), watch_server=True)
            self.phase("validating")
            self.state["validation"] = verify_results(self.root / "samples", self.test)
            exit_code = 0
        except TaskInterrupted as exc:
            self.state.update(status="interrupted", error=str(exc), failed_phase=self.state["phase"])
            exit_code = 128 + exc.signum
        except Exception as exc:
            self.state.update(status="failed", error=str(exc), failed_phase=self.state["phase"])
            print(f"任务失败：{exc}", file=sys.stderr, flush=True)
        finally:
            for signum in previous_handlers:
                signal.signal(signum, signal.SIG_IGN)
            try:
                self.phase("cleanup")
                self.cleanup()
            except Exception as exc:
                self.state["cleanup_error"] = str(exc)
                if exit_code == 0:
                    self.state.update(status="failed", failed_phase="cleanup")
                    exit_code = 1
            if monitor is not None:
                monitor.close()
            locks.close()
            if exit_code == 0:
                self.state["status"] = "complete"
            self.state.update(phase="finished", exit_code=exit_code, finished_utc=datetime.now(timezone.utc).isoformat())
            write_json(self.root / "run.json", self.state)
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
            print(f"任务 {self.state['status']}，结果：{self.root}", flush=True)
        return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", help="configs/experiments 下的配置名")
    parser.add_argument("--runtime", choices=["native", "docker"], default="native")
    parser.add_argument("--run-id", help="本轮独立目录名，不能覆盖已有任务")
    parser.add_argument("--dry-run", action="store_true", help="只检查配置和显示任务，不联网、不启动、不写目录")
    parser.add_argument("--list-experiments", action="store_true")
    parser.add_argument("--model-dir", help="完整模型目录：检查并补齐；省略时使用 HF 默认缓存")
    parser.add_argument("--image", help="Docker 镜像覆盖；记录实际 image ID")
    parser.add_argument("--source-repository", help="固定基线的 Git 来源，可使用本地仓库离线准备")
    parser.add_argument("--load-format", choices=("dummy", "auto"), help="默认 dummy；auto 下载/加载真实权重")
    parser.add_argument("--routing", choices=("round-robin", "original"), help="默认 round-robin")
    parser.add_argument("--prefill-graph", choices=("breakable", "disabled"), help="默认 breakable；桶由 P/S 自动生成")
    parser.add_argument("--prefix-reuse", action=argparse.BooleanOptionalAction, default=None,
                        help="默认复用 P；--no-prefix-reuse 每次重新准备")
    parser.add_argument("--gpu", help="GPU 编号列表，例如 0,1,2,3")
    parser.add_argument("--port", type=int)
    parser.add_argument("--tp", type=int, choices=[1, 2, 4])
    parser.add_argument("--ep", type=int, choices=[1, 2, 4])
    parser.add_argument("--batch-sizes", nargs="+", type=serve_config.positive_length)
    parser.add_argument("--prefix-lengths", nargs="+", type=serve_config.positive_length)
    parser.add_argument("--suffix-lengths", nargs="+", type=serve_config.positive_length)
    parser.add_argument("--groups", nargs="+", choices=["cold", "l1", "l2"])
    parser.add_argument("--repeats", type=serve_config.positive_length)
    parser.add_argument("--context-length", type=serve_config.positive_length)
    parser.add_argument("--max-total-tokens", type=serve_config.positive_length)
    parser.add_argument("--chunked-prefill-size", type=serve_config.positive_length)
    parser.add_argument("--mem-fraction", type=float)
    parser.add_argument("--hicache-size", type=int, help="每 rank 的主机缓存整数 GB")
    parser.add_argument("--no-plot", action="store_true", default=None)
    args = parser.parse_args()
    if args.list_experiments:
        print("\n".join(p.stem for p in sorted((PROJECT / "configs/experiments").glob("*.yaml"))))
        return 0
    if not args.experiment:
        parser.error("需要实验配置名")
    job = Job(args)
    if args.dry_run:
        print(json.dumps(dict(experiment=job.experiment, runtime=args.runtime, expected_image=job.lock["image"],
                              source_base=job.lock["sglang_base"], patch_sha256=job.lock["patch_sha256"],
                              model_directory=str(job.model) if job.model is not None else None,
                              model_location="specified" if job.model is not None else "huggingface-default-cache",
                              result_directory=str(job.root),
                              server=job.resolution["server"], test_args=job.test_argv), ensure_ascii=False, indent=2))
        return 0
    return job.execute()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"任务配置错误：{exc}", file=sys.stderr)
        sys.exit(1)
