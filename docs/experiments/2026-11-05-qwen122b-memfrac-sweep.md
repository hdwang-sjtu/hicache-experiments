# 2026-11-05：122B 四卡 128K+2048 的静态显存比例扫描

[首轮 0.80 实测](2026-11-05-qwen122b-tp4-ep4-128k.md) · [使用说明](../l1-vast.md) · [实验索引](README.md)

后续将 chunk 与总上下文分开配置，在显存比例 0.8 下已完成 [32K/64K chunk 成功验收](2026-11-05-qwen122b-chunked-prefill.md)。本页仍记录只调整显存比例的四轮失败结果。

## 结果

在首轮 `mem-fraction=0.80` OOM 后，保持模型、四张 GPU、TP=4、EP=4、P=131072、S=2048、生成 1 token 和单次 Prefill Forward 设置不变，追加测试 0.75、0.70、0.69、0.68。没有运行独立小输入用例，也没有修改测量代码。

**四轮都未通过。前三轮仍在完整前缀的 bootstrap Prefill 中 OOM；0.68 在发起生成请求前，因实际 KV 容量不足而被校验拒绝。没有配置进入 Cold 对照、L1 预热或正式采样，有效样本均为 0。**

| mem-fraction | 实际 KV 容量（tokens） | 每卡 Mamba slots | 每卡 Mamba 状态缓存（约 GiB） | OOM 时每卡空闲显存（GiB） | 结果 |
|---|---:|---:|---:|---|---|
| 0.80，首轮历史结果 | 135168 | 105 | 3.80 | 约 0.97–1.02 | bootstrap OOM，需再分配 6 GiB |
| 0.75 | 135168 | 74 | 2.69 | 2.08–2.13 | bootstrap OOM，需再分配 6 GiB |
| 0.70 | 135168 | 43 | 1.58 | 3.19–3.24 | bootstrap OOM，需再分配 6 GiB |
| 0.69 | 133819 | 37 | 1.36 | 3.43–3.48 | bootstrap OOM，需再分配 6 GiB |
| 0.68 | 111751 | 31 | 1.14 | 未运行生成请求 | KV 容量小于所需的 133121 |

降低静态比例确实释放了显存。0.80 到 0.70 的主要变化是 Mamba 状态缓存每卡减少约 2.22 GiB；Attention KV 池仍被请求的 135168-token 上限限制，因此不会释放整整 10% 的 GPU 显存。0.69 的实际 KV 容量只比最低需求多 698 tokens，仍无法分配所需临时张量；0.68 已装不下目标输入。

这组离散实测没有找到仅靠降低 `mem-fraction` 即可通过的配置，不能据此声称所有运行配置都不可能。后续若继续探索，需要考虑长 Prefill 的动态张量分配及后端行为；改变分块或缓存设置时应重新定义、验证计时边界，不得将失败样本改记为成功。

## 可复核证据

汇总及完整监控保存在 [memfrac-sweep-20261105-001](../../results/native-l1/memfrac-sweep-20261105-001/)。其中 `summary.json` / `summary.csv` 汇总各轮结果，`comparison-verification.json` 记录与首轮的逐项比较，`monitor_memfrac.py` / `audit_memfrac.py` 保留本次监控和复核脚本。

| mem-fraction | 本地时间（Asia/Shanghai） | 原始结果 |
|---|---|---|
| 0.75 | 01:46:43–01:48:50 | [mf075](../../results/native-l1/qwen122b-tp4-ep4-p128k-s2048-mf075-20261105-001/) |
| 0.70 | 01:49:11–01:51:19 | [mf070](../../results/native-l1/qwen122b-tp4-ep4-p128k-s2048-mf070-20261105-001/) |
| 0.69 | 01:51:42–01:54:00 | [mf069](../../results/native-l1/qwen122b-tp4-ep4-p128k-s2048-mf069-20261105-001/) |
| 0.68 | 01:54:20–01:56:18 | [mf068](../../results/native-l1/qwen122b-tp4-ep4-p128k-s2048-mf068-20261105-001/) |

每轮保留 `run.json`、模型与运行时元数据、源码快照、完整服务日志、`memfrac-audit.json`、`gpu-monitor.csv` 和 `memory-log-excerpt.txt`。前三轮四个 rank 都在 Triton MoE 的 `intermediate_cache3` 处尝试分配 6 GiB 失败，表层 HTTP 错误为连接断开。0.68 的错误明确为“需要 133121，实际 111751”，该轮没有生成请求或 OOM 栈。

前三轮 `failed_phase=server_ready`，真实失败请求阶段由 traceback 确认为 `bootstrap`；0.68 的失败阶段为容量检查。原始状态未修改。所有原始结果逐文件比对宿主归档与容器 bind mount，一致；执行代码哈希一致；与首轮相比任务参数仅改变 `mem_fraction` 和运行编号，模型与实际运行时一致，已构造的精确输入也一致。

## 显存监控与清理

这次在启动首个容器前确认宿主 NVML 可访问，并持续以目标 0.5 秒间隔采样四张卡，覆盖全部四轮及清理后的状态。共 1240 组采样，监控错误为 0；各轮最大实际采样间隔约 0.80–1.10 秒。

| mem-fraction | GPU 0 / 1 / 2 / 3 的采样最高占用（MiB） |
|---|---|
| 0.75 | 46385 / 46385 / 46337 / 46337 |
| 0.70 | 45249 / 45249 / 45201 / 45201 |
| 0.69 | 47951 / 47567 / 44959 / 45983 |
| 0.68 | 33563 / 33563 / 33539 / 33539 |

这些是宿主采样到的峰值下界，不是 CUDA allocator 的精确高水位；采样峰值与 OOM 异常内的空闲显存对应不同时间点，不能当作同一个内存快照，也不能要求峰值随静态比例单调下降。0.68 没有执行生成，不能拿它的较低占用代表成功长 Prefill 的峰值。

四轮均为 `status=failed`、`exit_code=1`、`service_cleaned=true`。每轮结束后四卡恢复至 11 MiB、利用率 0%；最终 Docker 查询确认四个实验容器都已删除，见汇总目录及各轮中的 `docker-cleanup.json`。模型目录、原项目 `main` 和旧实验结果均未改动。

## 环境与复现

运行提交为 `f8f74cd`，每轮代码快照的 Git status 都为空；runner SHA256 仍为 `b806c7b7f0c64e9faa37a36a33b01673c47201e2918bf22d773ceff3c02f96f1`。使用与首轮相同的固定 dev 镜像、SGLang `0.0.0.dev1+g797af7170`、Torch `2.14.1+cu130`、CUDA 13.0、BF16 KV，以及模型 revision `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9`。

以下示例重现 0.70；其他轮仅替换 `--mem-fraction`，运行编号由入口自动生成：

```bash
python3 scripts/run_l1_local.py \
  --model Qwen/Qwen3.5-122B-A10B-FP8 \
  --model-dir /state/partition/hdwang/models/Qwen3.5-122B-A10B-FP8 \
  --gpus 0,1,2,3 \
  --image sha256:a1dc7080e3aa146f5d6ef1744f973b0591d8760d694f19badd9adce6f3fc6303 -- \
  --ep 4 --prefix-lengths 128k --suffix-lengths 2048 --repeats 1 \
  --mem-fraction 0.70 --ready-timeout 1800 --timeout 1200 --metrics-timeout 120
```

服务上下文、Prefill chunk、预算和请求的 KV 上限均保持 135168；PP、普通 DP、Attention DP、MoE DP 均为 1。详细环境及临时张量形状解释沿用首轮记录。这些结果仍限定于本机四张 RTX 6000 Ada，不替代两张 PRO 6000 的实际验收。
