# Qwen3.5 多卡 L1：本机与 Vast

`run_l1.sh` 是独立的原生 L1 入口，在已经安装 SGLang 的环境（例如官方 dev 容器）内执行。它不下载 SGLang 源码、不应用 L2 补丁、不升级 Torch/CUDA；旧 `run_all.py`、`serve.sh` 和 L2 实验保持原行为。

本机 35B TP=2 已完成两轮默认 12 样本矩阵，原始证据和实际镜像版本见 [真实验收记录](experiments/2026-11-04-qwen35-native-l1.md)。

云端 EP 与服务容量配置已移植；本机 EP=1/2 小点和 EP=2 的 32K 前缀用例均通过，见 [移植验收记录](experiments/2026-11-04-ep-capacity-port.md)。

122B 在本机四张 RTX 6000 Ada 上的未分块基线（TP=4、EP=4、P=128K、S=2048）：模型加载和自动容量检查通过，但首个长前缀 bootstrap 请求在 MoE 临时张量分配处 OOM，未进入 L1 正式采样。详见 [128K 失败实测记录](experiments/2026-11-05-qwen122b-tp4-ep4-128k.md)；自动扩大容量不代表长 Prefill 的运行显存一定足够。

随后仅调整 `--mem-fraction` 追加四轮：0.75、0.70、0.69 仍 OOM，0.68 的实际 KV 容量降至 111751 tokens，低于所需的 133121。详见 [静态显存比例扫描](experiments/2026-11-05-qwen122b-memfrac-sweep.md)，含完整运行期显存采样。

新增独立 `--chunked-prefill-size` 后，保持显存比例 0.8，本机同一 122B 四卡用例在 32K、64K chunk 下均通过，各取得 1 个正式有效样本。准备与 Cold 分块，正式命中后的 2048-token suffix 仍为一次 Forward。详见 [分块 Prefill 验收](experiments/2026-11-05-qwen122b-chunked-prefill.md)；32K 本次采样显存余量更大，可作为长输入实验起点。

## 一条命令

```bash
bash run_l1.sh \
  --model Qwen/Qwen3.5-35B-A3B-FP8 \
  --model-dir /models/Qwen3.5-35B-A3B-FP8 \
  --tp 2 --data-dir /data
```

本地目录只读校验和使用，不复制权重。校验配置/tokenizer、索引全部分片、safetensors header 及 tensor 边界；这不是全权重 SHA256 校验。revision 若不能从本地 HF metadata 唯一确定则记为 unknown，不猜测。

省略 `--model-dir` 从 Hugging Face 下载至 `/data/cache/models/`。首次解析远端 revision 后固定保存，后续复用同一 revision；`--revision <commit或tag>` 可显式选择其他版本。下载缓存有文件锁、结构校验和完成标记，部分下载失败可以再次补齐。下载准备阶段不计入推理时间。

```bash
bash run_l1.sh --model Qwen/Qwen3.5-122B-A10B-FP8 --tp 4 --data-dir /data
# 只读预览：不联网、不装依赖、不创建目录、不启动 GPU。
bash run_l1.sh --model Qwen/Qwen3.5-122B-A10B-FP8 --tp 2 --dry-run
# 最小验收点
bash run_l1.sh --model-dir /models/Qwen3.5-35B-A3B-FP8 \
  --prefix-lengths 2048 --suffix-lengths 128 --repeats 1 --run-id pilot-001
```

默认 P=`2048 8192`、S=`128 512`、每组合 3 个正式样本，共 12 个。`--run-id` 默认 UTC 时间加随机后缀；已存在目录直接拒绝，失败也不覆盖。还支持 `--port`（默认 39183）、`--timeout`、`--ready-timeout`、`--metrics-timeout` 和 `--mem-fraction`。P 需为 256 的倍数；就绪后进一步核对实际 page size 与混合模型状态网格。

### EP 与服务长度配置

`--ep` 默认 1，支持 EP=1 或 EP=TP：`--tp 2 --ep 2` 使用同两张 GPU；`--tp 4 --ep 4` 使用四张 GPU。当前不接受 TP=4/EP=2。PP、普通 DP、Attention DP、MoE DP 均为 1。EP 改变 MoE 专家的分布，不放宽缓存命中或实际计算量的检查；各 rank 的 EP 标签必须符合所选拓扑。MoE backend 沿用镜像的自动选择，配置保存在 `server-info.json`（可能仍显示 `auto`），实际 kernel 路径结合 `server.log` 核对；后端不支持所选 EP 时会失败，不自动切换并混合实验结果。

16K 是此前的小矩阵服务设置，不是模型原生上下文上限。以下参数分别控制总容量和每次 Prefill 的计算量，仍服从模型的原生长度限制，不修改模型文件或 RoPE：

| 参数 | 默认行为 |
|---|---|
| `--context-length` | 最大 P+S+1 向上对齐 2048，至少为 16384；同时设置 `max-prefill-tokens` |
| `--max-total-tokens` | `max(32768, context_length)`；这是请求的 KV token 容量上限，启动后还需核验实际容量 |
| `--chunked-prefill-size` | 默认 `min(context_length, 32768)`，长 Prefill 自动按 32K 分块；显式参数优先，可指定 64k 等值。必须不小于最大 S、不大于 context-length；发生分块时须为 256 的倍数，并通过实际 checkpoint 网格检查 |

上下文与 KV 上限都必须容纳最大 P+S+1；启动后 `/server_info` 的实际 `max_total_num_tokens` 缺失或不足也会拒绝采样。默认小矩阵仍使用 16384-token 上下文与 chunk、32768-token KV 上限。例如 P=32768、S=512 需要 33281 tokens，默认上下文和 KV 上限为 34816，chunk 为 32768。分块依据是实际未缓存的 Prefill 计算量：请求总长度超过 32K、但命中前缀后 S 不超过 32K 时，正式 L1 仍只需一次 Forward。

例如 P=128K、S=2048 时，不传 chunk 参数即使用 32K：前缀准备 4 次 Forward、Cold 对照 5 次，命中 P 后的正式 suffix 请求仍为 1 次；上下文和 KV 上限仍自动设置为 135168。显式传入 `--chunked-prefill-size 64k` 时，对应准备 2 次、Cold 3 次、正式 1 次。每个请求的原始指标保留预期和实际 Forward 次数，准备与 Cold 的累计时间不进入正式统计。固定 chunk 才能检查这些次数，因此不接受动态分块；S 超过所选 chunk 时明确报错，需显式增大 chunk，不能自动改变正式 L1 的单次 Forward 计时语义。

```bash
# Vast 两卡 EP=2 最小用例；没有 --model-dir 时下载或复用固定版本缓存。
bash run_l1.sh --model Qwen/Qwen3.5-122B-A10B-FP8 --tp 2 --ep 2 \
  --data-dir /data --prefix-lengths 2048 --suffix-lengths 128 --repeats 1
# 先只读预览长输入对应的容量与完整启动参数。
bash run_l1.sh --model Qwen/Qwen3.5-122B-A10B-FP8 --tp 2 --ep 2 \
  --prefix-lengths 32k --suffix-lengths 512 --repeats 1 --dry-run
# 默认按 32K 分块长前缀；目标 GPU 仍需实测，不能由 dry-run 判断显存够用。
bash run_l1.sh --model Qwen/Qwen3.5-122B-A10B-FP8 --tp 4 --ep 4 \
  --prefix-lengths 128k --suffix-lengths 2048 --repeats 1 --dry-run
```

入口检查依赖，只安装缺少的 `huggingface_hub` / `matplotlib`，使用 `--no-deps`。SGLang/Transformers 需由镜像提供；不自动替换运行时。`--no-plot` 可用于诊断，正式验收应保留默认绘图。

## 计时与有效性

- 单请求、单并发，TP=2/4，EP=1 或 EP=TP，PP=DP=1；FP8 权重按模型配置加载，计算与 KV 为 BF16。HiCache、推测解码和 CUDA Graph 关闭，保留原生混合模型 radix cache，`extra_buffer`，decode 状态追踪间隔 256。
- 总上下文和预算采用上面的服务长度设置，chunk 可独立缩小；默认小矩阵为 16384，KV token 上限 32768，显存比例默认 0.8。每个请求生成恰好 1 token，不因 EOS 提前停止。
- 每组合先跑 Cold 正确性对照和一次 L1 预热。每个 L1 样本清缓存，先请求 P，再请求 P+S。前缀准备、指标等待、Cold 和预热均不进入正式统计。
- 响应必须满足 request ID 对应、命中恰为 P、GPU device 命中 P、host/storage 命中 0、无回撤、输出 token 与 Cold 一致。预填充状态 checkpoint 的网格取实际 page size 与模型 state chunk 的最小公倍数；响应命中与真实计算计数还需同时通过，不能只依赖长度对齐。
- 启用原生 `SGLANG_ENABLE_METRICS_DEVICE_TIMER=1` 与 `--enable-metrics-for-all-schedulers`。先用 bootstrap 请求初始化懒创建指标，再等待所有 rank 发布完整稳定快照。准备和测量的每个请求前后分别读 `/metrics`。
- 每 rank 的 `cuda_graph_passes_total{mode="prefill_none"}` 增量：正式 L1 和 L1 预热必须为 1，准备/Cold 必须为新计算 token 数除以 chunk 后向上取整；`realtime_tokens_total{mode="prefill_compute"}` 和 `prefill_effective_tokens_total{mode="input"}` 增量必须等于完整请求的新计算量（L1 为 S）；L1 的 device_hit 增量为 P，准备/Cold 为 0，host/storage 均为 0。计数和时间可能异步发布，等待全部 rank 到齐并稳定 0.4 秒才使用差值；请求内部继续分块不算外部前缀缓存命中。
- 每 rank 保存 `forward_execution_seconds_total{category="extend"}` 前后值与差值，汇总取各 rank 最大值。它是 CUDA Forward 流区间，包含通信/等待，不是纯 kernel 时间，也不是多卡时间之和。HTTP 延迟另外保存。
- 缺指标、计数多增/倒退、前缀重算、超时和输出不一致均失败并保存证据，不降级为 HTTP 计时，不挑选较快样本，也不自动重试覆盖异常。修复原因后使用新 run ID。

这里的计算 token 数是 SGLang 调度器的逻辑计数，并非逐 kernel 的独立证明；只 Extend S 个新 token 时，全注意力层仍需读取历史 KV，线性注意力层仍使用缓存状态。串行请求和独占服务使指标差值能对应请求，但本流程不证明共享主机没有系统级干扰。3 次重复用于流程验收，不足以代表稳定的性能分布。

## 文件、失败与清理

每轮在 `/data/results/<run-id>/` 保存：

| 文件 | 内容 |
|---|---|
| `run.json` | 状态、失败阶段、有效样本数、清理结果；服务就绪后保存 TP/EP 与请求/实际容量 |
| `runtime.json` / `launch.json` / `server-info.json` | 实际运行时版本、GPU、命令、解析后服务参数 |
| `model.json` / `config.json` / `inputs.json` | 模型 revision 与结构清单、任务参数、精确输入 IDs |
| `responses.jsonl` | 所有控制、生成和原始 Prometheus 响应，含阶段与时间 |
| `rank-metrics.jsonl` / `rank-metrics.csv` | 每请求所有 rank 的计数与时间原值/差值；包含 `expected_passes` 与已验证的 `moe_ep_rank`，原始标签保存在 `responses.jsonl` |
| `samples.csv` / `summary.csv` / `timing.png` | 逐样本、Median/P95（线性插值）、GPU/HTTP 图 |
| `server.log` / `error.txt` / `code/` | 服务日志、失败 traceback、执行代码快照 |

仅终态 `status=complete`、`service_cleaned=true` 且有效样本数满足矩阵才通过。失败早于测量时不会有 CSV/图。SIGINT/SIGTERM 保留状态，并只停止本次新建的服务进程组。SIGKILL/主机断电不能保证执行清理，应查看状态与容器后再运行。

## 本机：开发目录与运行目录分开

开发 worktree 放在原项目旁边：`/home/hdwang/Workspace/sglang_prj/hicache-experiments-vast-l1`，分支 `feat/vast-prefill-l1`。不改变原项目的 `main`。

本机 NFS 路径曾被 Docker daemon 拒绝挂载。包装脚本将代码快照放到本地磁盘，模型直接只读挂载，不移动开发目录：

```bash
python3 scripts/run_l1_local.py --run-id local-matrix-001
# 默认物理 GPU 2、3；最小用例：
python3 scripts/run_l1_local.py --run-id local-pilot-001 -- \
  --prefix-lengths 2048 --suffix-lengths 128 --repeats 1
# 新参数通过 -- 透传；默认仍选择物理 GPU 2、3。
python3 scripts/run_l1_local.py --run-id local-ep2-long-001 -- \
  --ep 2 --prefix-lengths 32k --suffix-lengths 512 --repeats 1
```

默认运行根目录 `/tmp/hicache-l1-runtime`；其中 `data/` 复用编译/模型缓存，`tasks/<run-id>/project/` 是每轮代码快照。可用 `--runtime-dir /state/partition/hdwang/hicache-l1-runtime` 指定更持久的本地磁盘。`/tmp` 可能随主机清理或重启丢失，包装脚本在容器退出后自动将结果归档回 worktree 的 `results/native-l1/<run-id>/`。原始结果同时留在运行目录，容器删除不删除 bind mount。

包装脚本重新检查 GPU 空闲、固定本次实际镜像 ID、只清理创建的容器，并在 `outer.json` 记录镜像摘要、物理 GPU 与 Git 状态。GPU 不空闲时拒绝启动，不停止其他任务。内层 `run_l1.sh` 无法自行证明外层镜像摘要，直接运行时请另外记录镜像，或通过 `L1_IMAGE_REFERENCE` 提供。

## Vast：待目标平台验收

122B 的 [TP=2 配置](../configs/l1/qwen35-122b-tp2.json) 和 [TP=4 配置](../configs/l1/qwen35-122b-tp4.json) 都标为 **pending**。本机 35B 双卡验收不替代 122B 在每卡 96 GB RTX PRO 6000 Blackwell 上的容量、内核兼容性和性能验收。本轮不创建/租赁实例，不发布仓库。

1. 创建实例时核对 GPU 型号、每卡显存、卡数和磁盘空间，选择 `lmsysorg/sglang:dev`、SSH 模式。记录实际镜像摘要；`dev` 会变化，不能把同名标签当成相同环境。有关启动字段见 [Vast Template Settings](https://docs.vast.ai/guides/templates/template-settings)。
2. 挂载实际持久卷到 `/data`，用 `df -h /data` 核对。模型权重、下载临时空间和编译缓存都需预留空间。仅命名为 `/data` 不会自动成为持久卷。普通容器存储会随实例销毁删除；Vast 本地卷可保留，但绑定同一物理主机，见 [Vast Storage Types](https://docs.vast.ai/guides/instances/storage/types)。
3. 在本地打包已提交项目并上传（替换 HOST/PORT，使用实例页面给出的 SSH 地址）：

```bash
git archive --format=tar.gz --output=/tmp/hicache-l1-project.tar.gz HEAD
scp -P PORT /tmp/hicache-l1-project.tar.gz root@HOST:/data/
ssh -p PORT root@HOST
mkdir -p /data/project
tar -xzf /data/hicache-l1-project.tar.gz -C /data/project
cd /data/project
bash run_l1.sh --model Qwen/Qwen3.5-122B-A10B-FP8 --tp 4 --data-dir /data
```

TP=2 只修改 `--tp 2`，仍需重新验收。实例内直接调用入口，不需要 Docker 套 Docker。第一次先跑一个 P/S 点，确认日志/计数/输出正确后再跑默认矩阵。

4. 项目已上传且验证可执行后，可在 On-start Script 使用以下内容。使用 `nohup` 启动独立总控，日志与结果都留在卷内；实例重启时生成新 run ID：

```bash
mkdir -p /data/launcher-logs
cd /data/project
nohup bash run_l1.sh --model Qwen/Qwen3.5-122B-A10B-FP8 --tp 4 --data-dir /data \
  > /data/launcher-logs/latest.log 2>&1 < /dev/null &
```

需要从自有仓库自动拉取时，将下面示例中的地址与 **完整 commit SHA** 填好后，再接上述启动段。脚本不发布仓库，也不处理交互登录。私有仓库认证按实际账户安全配置，不把 token 写入项目或模板：

```bash
set -eu
L1_REPO_URL='填写自己的仓库地址'
L1_COMMIT='填写完整提交SHA'
L1_PROJECT="/data/checkouts/$L1_COMMIT"
if [ ! -d "$L1_PROJECT/.git" ]; then
  git clone --no-checkout "$L1_REPO_URL" "$L1_PROJECT"
fi
git -C "$L1_PROJECT" fetch origin "$L1_COMMIT"
git -C "$L1_PROJECT" checkout --detach "$L1_COMMIT"
cd "$L1_PROJECT"
nohup bash run_l1.sh --model Qwen/Qwen3.5-122B-A10B-FP8 --tp 4 --data-dir /data \
  > /data/l1-launch.log 2>&1 < /dev/null &
```

5. 检查 `/data/results/<run-id>/run.json`，先取回完整证据再销毁实例。总控只清理推理服务，不停止云实例计费：

```bash
scp -P PORT -r root@HOST:/data/results ./vast-l1-results
```

## CPU 验证

```bash
bash -n run_l1.sh
python3 run_experiment.py self-test
python3 -m unittest discover -s tests -v
```

测试覆盖 TP=2/4、EP=1/TP 的标签与延迟指标、缺 rank、前缀重算、重复 Forward、计数回退、服务长度/实际 KV 容量边界、包装脚本参数透传、只读预览、模型缺片、启动失败、信号清理与目录防覆盖，并运行原有回归。CPU 测试不能替代真实 GPU 测量。
