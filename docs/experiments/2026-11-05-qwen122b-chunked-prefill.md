# 2026-11-05：122B 四卡 128K+2048 分块 Prefill 验收

[使用说明](../l1-vast.md) · [实验索引](README.md) · [未分块 OOM 基线](2026-11-05-qwen122b-tp4-ep4-128k.md) · [显存比例扫描](2026-11-05-qwen122b-memfrac-sweep.md)

## 结果：32K 与 64K chunk 均通过

本机四张 RTX 6000 Ada，`Qwen/Qwen3.5-122B-A10B-FP8`、TP=4、EP=4、P=131072、S=2048、生成 1 token。保留默认显存比例 0.8、BF16 KV、原生混合前缀缓存、相同镜像及输入，只将长请求的 Prefill 分为 32K 或 64K chunk；两轮各收集 1 个正式有效 L1 样本。

**两种 chunk 都完成了 bootstrap、Cold、前缀准备、L1 预热及正式采样，未再出现基线的 OOM。正式请求在每个 rank 上均命中 131072 tokens、新计算 2048 tokens、恰好一次 Forward，无回撤、无 host/storage 命中，输出与 Cold 一致。**

| chunk | 前缀准备 Forward 次数 | Cold Forward 次数 | 正式 L1 Forward 次数 | 正式 GPU 时间（max rank，ms） | HTTP（ms） | 运行期最高采样显存（每卡最大值） |
|---|---:|---:|---:|---:|---:|---:|
| 32K / 32768 | 4 | 5 | 1 | 365.351 | 443.738 | 41963 MiB，约 40.98 GiB |
| 64K / 65536 | 2 | 3 | 1 | 435.728 | 519.550 | 47335 MiB，约 46.23 GiB |

这是两次功能验收，每个配置只有一个正式样本，不用于判断性能优劣或稳定的延迟分布。32K 在这次实测中显存余量更大，适合作为后续长输入矩阵的起点。

## 入口与校验变化

新增 `--chunked-prefill-size`，默认仍等于自动计算的 `context-length`，保留旧用法。显式指定较小 chunk 后，上下文、`max-prefill-tokens` 和请求的 KV 上限仍为 135168；两轮服务报告的实际 KV 容量也均为 135168，覆盖 P+S+1=133121。

准备与 Cold 按新计算 token 数除以 chunk 后向上取整，严格检查每个 rank 的 Forward 次数和完整请求的逻辑计算量。内部后续 chunk 不计作新的外部缓存命中。L1 预热及正式采样继续要求每个 rank 恰好一次 Forward；suffix 大于 chunk 的配置、分块边界不对齐、动态 chunk 均拒绝，未放宽命中 P、计算 S、无回撤、输出对照及指标完整性检查。

`rank-metrics.jsonl` 和 CSV 增加 `expected_passes`，保留所有请求的原始计数与时间差。准备/Cold 的时间是多次 Forward 的累计流区间，不进入正式 L1 汇总。bootstrap 现在显式记录运行阶段，并校验生成响应，便于定位失败；仍使用完整 P 初始化指标，没有另加独立小输入 GPU 用例。

34 项 CPU 回归通过，覆盖新分块预算、末尾不足一个 chunk、延迟 rank、准备/Cold 计数、正式 L1 多余 Forward/重算拒绝、宿主参数透传及原有回归。原有 Driver self-test、Bash 语法与 Git whitespace 检查通过；HTTP mock 测试在沙箱 socket 限制导致失败后，于沙箱外重跑全套通过。

## 原始证据与独立复核

| 配置 | 本地运行时间（2026-11-05，Asia/Shanghai） | 原始结果 |
|---|---|---|
| 32K chunk | 02:27:58–02:31:50 | [chunk32k](../../results/native-l1/qwen122b-tp4-ep4-p128k-s2048-chunk32k-20261105-001/) |
| 64K chunk | 02:32:23–02:36:17 | [chunk64k](../../results/native-l1/qwen122b-tp4-ep4-p128k-s2048-chunk64k-20261105-001/) |

[汇总与审计脚本](../../results/native-l1/chunk-comparison-20261105-001/) 包含 `summary.json`、CSV、完整 GPU 监控、`audit_chunk.py` 和 CPU 验证记录。各轮 `independent-audit.json` 单独保存复核结果。

独立审计直接解析 `responses.jsonl` 中的原始 Prometheus 文本与 HTTP 响应，对照逐 rank JSONL/CSV 的前后值和差值，验证：

- bootstrap 的累计 compute/input 为 131072，Forward 次数分别为 4/2，所有命中为 0。
- Cold 的 compute/input 为 133120、device hit 为 0，Forward 次数分别为 5/3。
- 两次前缀准备的 compute/input 为 131072、device hit 为 0，Forward 次数分别为 4/2。
- L1 预热和正式请求的 device hit 为 131072、compute/input 为 2048、Forward 次数为 1；四个 TP/EP rank 均齐全，host/storage 为 0。
- 输出单 token 均为 `[3274]`，本配置的 Cold、L1 预热和正式结果一致；两种 chunk 的正式输出也相同。
- 正式 `prefill_forward_gpu_ms` 等于四个 rank 的时间差最大值，HTTP 时间与原始响应事件一致。

正式逐 rank Forward 时间为：

| chunk | rank 0（ms） | rank 1（ms） | rank 2（ms） | rank 3（ms） |
|---|---:|---:|---:|---:|
| 32K | 365.351 | 361.945 | 362.816 | 361.313 |
| 64K | 435.728 | 433.484 | 432.858 | 432.568 |

两轮模型清单与未分块基线一致，`inputs.json` 逐字节一致。容器 bind mount 的原始产物与宿主归档逐文件一致，代码快照哈希与运行记录一致。正式时间是原生 CUDA Forward 流区间，包含通信和等待，不是纯 kernel 时间；计算量检查属于 SGLang 调度器的逻辑计数，不是逐 kernel 的独立证明。

## 环境、监控与复现

- 运行代码提交：`b9f5a079a00ca16a94dc4dbf123b6a9bcec04916`；两个运行快照的 Git status 均为空。
- runner SHA256：`15d26c8416862bddd5db3a90c25b44777e0e79857ddabcf5f7e3c3ba434ed47f`。
- 固定镜像 ID：`sha256:a1dc7080e3aa146f5d6ef1744f973b0591d8760d694f19badd9adce6f3fc6303`，摘要同未分块基线。
- SGLang `0.0.0.dev1+g797af7170`，源码提交 `797af7170f34dd4cb9e397e0038c52371ef5e050`；Torch `2.14.1+cu130`、CUDA 13.0、Transformers 5.19.0。
- 模型 revision：`a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9`，本地只读挂载；四张物理 GPU 为 0、1、2、3，每卡 `nvidia-smi` 报告 49140 MiB。
- PP、普通 DP、Attention DP、MoE DP 均为 1；HiCache、CUDA Graph、推测解码关闭；MoE backend 配置保持 `auto` / `none`。

监控在服务启动前确认可用，以目标 0.5 秒间隔采样，覆盖两轮全过程及清理后状态，共 1068 组采样、0 次错误。32K 的 GPU 0/1/2/3 采样最高值为 41963/41963/41915/41915 MiB；64K 为 47335/47335/47287/47287 MiB。采样值是实际峰值的下界，不能称为 CUDA allocator 精确高水位。

两轮均以 `status=complete`、`exit_code=0`、`service_cleaned=true` 结束。最终查询确认实验容器均已删除，四卡恢复 11 MiB、利用率 0%；证据在各轮及汇总目录中的 `docker-cleanup.json`。

本机复现 32K chunk；改为 `64k` 即测试另一配置，省略运行编号会自动生成新名称：

```bash
python3 scripts/run_l1_local.py \
  --model Qwen/Qwen3.5-122B-A10B-FP8 \
  --model-dir /state/partition/hdwang/models/Qwen3.5-122B-A10B-FP8 \
  --gpus 0,1,2,3 \
  --image sha256:a1dc7080e3aa146f5d6ef1744f973b0591d8760d694f19badd9adce6f3fc6303 -- \
  --ep 4 --prefix-lengths 128k --suffix-lengths 2048 --repeats 1 \
  --chunked-prefill-size 32k --mem-fraction 0.8 \
  --ready-timeout 1800 --timeout 1200 --metrics-timeout 120
```

已有 SGLang 环境内使用 `bash run_l1.sh`，传入相同实验参数及 `--tp 4` 即可。Vast 上需先更新项目代码；本机四张 Ada 的结果不替代两张或四张 PRO 6000 上的实际验收。
