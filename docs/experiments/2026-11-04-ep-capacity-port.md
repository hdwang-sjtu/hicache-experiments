# 2026-11-04：云端 EP 与服务容量配置移植验收

[使用说明](../l1-vast.md) · [实验索引](README.md)

## 结果

从 `../hicache-l1-from-cloud-20261104T121303Z` 移植 EP 与长输入配置到 `feat/vast-prefill-l1`，保留云端源文件和原项目 `main`。云端只修改了总控与测试两个文件，未附运行结果。

新增参数 `--ep`、`--context-length`、`--max-total-tokens`，默认仍为 TP=2/EP=1、原 12 样本矩阵。16K 是原实验的服务配置上限；自动调整长度不修改模型文件、原生上下文限制或 RoPE。EP 仅接受 1 或 TP，不支持 TP=4/EP=2。

29 项 CPU 测试全部通过，包含原有回归；旧 Driver `self-test`、Bash 语法和 Git whitespace 检查通过。本机新建三个 dev 容器，分别完成下列用例，每例 1 个正式有效样本：

| 运行目录 | TP / EP | P / S | 上下文 / 实际 KV 容量 | 有效样本 | rank 0 / rank 1 Forward（ms） | HTTP（ms） |
|---|---|---|---|---|---|---|
| [ep-port-20261104-ep1-p2k](../../results/native-l1/ep-port-20261104-ep1-p2k/) | 2 / 1 | 2048 / 128 | 16384 / 32768 | 1/1 | 151.143 / 149.847 | 169.789 |
| [ep-port-20261104-ep2-p2k](../../results/native-l1/ep-port-20261104-ep2-p2k/) | 2 / 2 | 2048 / 128 | 16384 / 32768 | 1/1 | 182.623 / 181.023 | 201.307 |
| [ep-port-20261104-ep2-p32k](../../results/native-l1/ep-port-20261104-ep2-p32k/) | 2 / 2 | 32768 / 512 | 34816 / 34816 | 1/1 | 162.143 / 160.220 | 198.868 |

三个 `run.json` 均为 `complete`、`exit_code=0`、`service_cleaned=true`。运行时间分别为 20:31:31–20:33:48、20:34:09–20:36:40、20:37:15–20:39:31（Asia/Shanghai）。容器均已删除，物理 GPU 2、3 最后显存约 11 MiB、利用率 0%。

## 命中与计时证据

每次正式请求均先清缓存并独立准备 P。Cold 与预热均不进入正式统计。两个 rank 都必须同时满足：

- `device=P`，`compute=input=S`，`passes=1`，`host=storage=0`。
- 响应 `cached_tokens=P`、`prompt_tokens=P+S`、`num_retractions=0`，生成的单 token 与本配置的 Cold 对照一致。
- EP=1 时两个 rank 的 `moe_ep_rank` 均为 0；EP=2 时分别为 0、1。

32K 用例的实际增量为每 rank `device=32768`、`compute=input=512`、`passes=1`。所需容量为 P+S+1=33281，自动对齐后的服务上下文、Prefill chunk、Prefill 预算及 KV 上限均为 34816，服务报告的实际 KV 容量也是 34816。

独立审计读取原始 Prometheus 文本与 HTTP 响应，对照逐 rank JSONL/CSV、样本 CSV、输出 token 和最大 rank 时间，并逐文件比较宿主归档与容器 bind mount 结果。三个用例均通过，证据在各目录的 `independent-audit.json`；[复核脚本](../../results/native-l1/audit/audit_ep_port.py) 与 [移植来源记录](../../results/native-l1/audit/ep-port-provenance.json) 另存于审计目录。

这是 SGLang 调度与缓存语义下的逻辑 token 校验，不是逐 kernel 的独立证明。Forward 时间为 CUDA 流区间，可含通信、状态复制和等待；汇总取 rank 最大值。每例仅一次正式样本，且共享主机其他 GPU 有任务运行，不能据此比较 EP 性能。

## 实际环境与来源

- 运行代码提交：`adf0aaae4db3569e19a349a42491502bdfdf1846`；三个运行快照的 Git status 均为空。
- 本地 runner SHA256：`b806c7b7f0c64e9faa37a36a33b01673c47201e2918bf22d773ceff3c02f96f1`。
- 云端原始 runner SHA256：`38f744a74bda7b710c5e378c822aedb387e2ea7e6b5c2e44d78c8532dd747c23`。
- 镜像 ID：`sha256:a1dc7080e3aa146f5d6ef1744f973b0591d8760d694f19badd9adce6f3fc6303`；摘要 `lmsysorg/sglang@sha256:b4323a896f349d43a267c419c0267538b06c64a73110a0d0fd87496234df5dcd`。
- 镜像内原生 SGLang：`0.0.0.dev1+g797af7170`，源码提交 `797af7170f34dd4cb9e397e0038c52371ef5e050`，源码 diff 为空；Torch `2.14.1+cu130`、CUDA 13.0、Transformers `5.19.0`。
- 模型：本地只读 `Qwen/Qwen3.5-35B-A3B-FP8`，HF metadata revision `9d1823d2dee688a6b25e77009dc727688c44936e`，配置原生 `max_position_embeddings=262144`。
- GPU：物理 2、3，两张 NVIDIA RTX 6000 Ada Generation，每卡 49140 MiB；未使用占用中的 GPU 1。
- 服务配置：BF16 计算与 KV、FP8 权重，PP/DP/Attention DP/MoE DP=1，单请求；HiCache、推测解码和 CUDA Graph 关闭。
- MoE 配置保留 `moe_runner_backend=auto`、`moe_a2a_backend=none`；`server-info.json` 中的 `auto` 不代表某个固定 kernel，细节见各轮服务日志。

移植除云端改动外，还要求指标显式包含 EP rank、用整数计算长度对齐，并补充了容量边界、不同 rank 计数/事件延迟、EP 下额外计算/Forward、只读预览及 Docker 包装脚本透传测试。原有命中、实际计算量和输出对照检查没有放宽；旧 L2 入口文件内容不变。

## 复现

在当前项目目录执行，包装脚本默认选择物理 GPU 2、3，运行编号需为新名称：

```bash
python3 scripts/run_l1_local.py --run-id ep1-small-new -- \
  --ep 1 --prefix-lengths 2048 --suffix-lengths 128 --repeats 1
python3 scripts/run_l1_local.py --run-id ep2-small-new -- \
  --ep 2 --prefix-lengths 2048 --suffix-lengths 128 --repeats 1
python3 scripts/run_l1_local.py --run-id ep2-long-new -- \
  --ep 2 --prefix-lengths 32768 --suffix-lengths 512 --repeats 1
```

本轮外层还显式使用 `--image` 固定为上述镜像 ID。原始结果保存在 `/tmp/hicache-l1-runtime/data/results/`，容器退出后归档到项目 `results/native-l1/`；结果不入 Git。

本轮只对 35B 做真实 GPU 验收。TP=4/EP=4 的指标与参数路径通过 CPU 测试，四卡 GPU 和 122B 的 EP=2/4 仍需对应平台验收，未从云端代码包推断通过。
