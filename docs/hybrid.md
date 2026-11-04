# Qwen3.5 混合缓存实验

本入口比较相同 token 输入的 Cold、GPU L1 和 CPU L2 恢复，覆盖 FULL KV 与 MAMBA/Gated DeltaNet 状态。
本地 `Qwen3.5-35B-A3B-FP8` 已实测通过；当前限定单卡 `TP=PP=DP=1`、纯文本输入、单并发、输出 1 token，P 按 256 对齐。
122B 等需要多卡的部署仍不能使用这版实验，其他 Qwen3.5 型号也需分别验收。

## 本机运行

在本工作区执行：

```bash
python3 scripts/run_hybrid_local.py \
  --model-dir /state/partition/hdwang/models/Qwen3.5-35B-A3B-FP8 \
  --prefix-lengths 2k 4k --suffix-lengths 128 512 --repeats 3
```

默认使用本地 `lmsysorg/sglang:dev`、GPU 0，以及相邻 `../sglang-hicache-qwen35` 源码；可通过 `--image`、`--gpu`、`--source-dir` 覆盖。
选定 GPU 不空闲时会拒绝运行。`--run-id` 可指定新目录名，省略时生成 UTC 时间与随机后缀。
包装脚本把运行快照放到 `/tmp/hicache-hybrid/<run-id>/`，避免 Docker daemon 无法访问 NFS 私有目录的问题；模型只读挂载，结束后结果归档到工程的 `results/hybrid/<run-id>/`。
源码与模型在启动前已由用户提供，这个入口不下载模型、不修改原始模型文件。

## 已有环境或云容器

工程的补丁已包含混合实验扩展。没有相邻源码时，用现有准备工具取得固定基线并应用补丁：

```bash
python3 -m pip install -r requirements-launch.txt
python3 prepare_runtime.py source --cache .cache/sglang \
  --lock configs/runtime.lock.json --patch patches/sglang-hicache-experiment.patch \
  --output .cache/source.json
```

将 `.cache/source.json` 中的 `path` 传入 `--source-dir`，在已具备 SGLang 推理依赖的环境中运行：

```bash
python3 run_hybrid_job.py \
  --model-dir /models/Qwen3.5-35B-A3B-FP8 \
  --source-dir /path/to/prepared/sglang \
  --output-dir /data/results/qwen35-001 \
  --prefix-lengths 2k 4k --suffix-lengths 128 512 --repeats 3
```

总控启动配套 SGLang、等待健康检查并核对服务身份，然后启动 Driver；成功或失败都会清理本轮子进程。
本版服务参数固定为上下文 8192、chunk 8192、KV 容量 16384、静态显存比例 0.92、HiCache 2 GB、状态池 32 槽；实验 P+S+1 必须在上下文内。
权重使用模型自身的 FP8 配置，KV 为 BF16，线性状态按模型配置。CUDA Graph 关闭，保留默认 overlap。
总控使用当前环境的可见 GPU；本机 Docker 包装只暴露所选的一张卡。云实例停止计费及结果回传由部署侧处理。

## 如何得到可信的三组结果

- Cold：清空缓存后直接测量 P+S。
- L1：清空后仅请求 P，并输出 1 token；确认 P 结束位置的 KV 和线性状态都在 GPU，且 CPU 备份完成，再测量 P+S。
- L2：按 L1 准备，统一预检所有相关 KV/状态的备份、锁与传输状态，再调用缓存原有逐出逻辑释放 GPU 副本，保留 CPU 副本。核对两类 allocator 的释放量后测量 P+S。

混合状态不能在任意 token 位置切片，所以必须保存 P 的精确 checkpoint。缺失 checkpoint、未完成备份、仍有锁引用或额外共享分支时，控制接口会拒绝逐出。
每个长度组合先运行一次三组预热，随后收集正式样本；每次都重新清空和准备缓存。
所有组使用相同输入和确定性采样，输出 token 必须与本组合的 Cold 参考一致。

Driver 分别读取 `pool=kv` 和 `pool=mamba` 的恢复计数，并校验总字节数：

```text
恢复字节数 = KV token 数 × 每 token KV 字节 + 状态副本数 × 每状态字节
```

L2 必须实际恢复状态。当前上游路径会恢复树 checkpoint 和请求 CoW 副本，实测为 2 份；解析允许 1 或 2 份，并按实际数量检查字节数。
Cold/L1 的两类恢复计数、字节和时间必须为零。GPU forward 时间以及 H2D 时间均为流区间，可能包含等待并重叠，不能相加解释为请求时间。

## 输出和代码

- `run.json`：任务状态；`server-info.json`、`server.log`：真实配置与服务日志。
- `samples/config.json`：Driver 状态及参数；`inputs.json`：输入；`responses.jsonl`：包括缓存控制状态在内的原始 HTTP 证据。
- `samples/attempts.jsonl`：预热、正式样本和失败尝试；`samples.csv`、`summary.csv`、`latency.png`：正式样本、有效样本汇总和图表。
- 本机包装还保存 `outer.json`、相对记录提交的 `source.patch` 和 `code/`，容器被删除后仍保留结果。

[run_hybrid.py](../run_hybrid.py) 实现采样和验证，[run_hybrid_job.py](../run_hybrid_job.py) 编排当前环境进程，[scripts/run_hybrid_local.py](../scripts/run_hybrid_local.py) 处理本机 Docker 与归档。
原有 FULL-KV Driver 继续用于原实验；它不会自动选择本入口。

## 已完成验收

2026-11-05，使用本地 `Qwen3.5-35B-A3B-FP8`、RTX 6000 Ada 48 GB、镜像 ID `sha256:a1dc7080e3aa146f5d6ef1744f973b0591d8760d694f19badd9adce6f3fc6303`：

- 先导 P=2048/S=128：三组各 1 个有效正式样本。
- P={2048,4096}、S={128,512}：三组各重复 3 次，共 36 个正式样本全部有效，跨组输出一致。
- 缓存树 GPU 回归 8 项通过，包含原有 FULL-KV 的 5 项，以及混合状态逐出/重复逐出、缺失备份或锁定状态拒绝、非 checkpoint 前缀拒绝。
- CPU 回归覆盖指标缺失/重复/非零 rank、隐藏状态回载、缺失 checkpoint 和长度预检；原有部署及总控回归通过。

原始结果：[小矩阵](../results/hybrid/qwen35-hybrid-matrix-v1/)、[先导](../results/hybrid/qwen35-hybrid-v1/)。这些目录由 Git 忽略，需单独保留。
这次没有验证 TP=2/4、跨卡同步、长上下文矩阵、多模态输入或其他 Qwen3.5 权重。
