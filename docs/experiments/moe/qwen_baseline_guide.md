# Qwen MoE 基线使用说明

> 更新日期：2026-12-05。目标是验证真实专家路由已接入 HBFSim；当前结果不是完整模型的实测推理性能。

## 输入与运行范围

- 路由：`data/moe/raw/0.json`。一条请求，25 个 Prefill Token、128 个 Decode 步、94 层、每层 128 个专家、每次选 8 个。路由文件不含 Token ID、到达时间和 GPU 算子时间。
- 模型元数据：`data/moe/raw/qwen3_235b_fp8_metadata/`。只下载了配置、张量索引和一个分片头；专家字节数按已核对形状、FP8 权重、F32 scale 和 4 KiB 打包假设生成。
- 系统：`configs/systems/server-hbm128-hbf512.cfg`；默认 HBF 场景使用 4 GiB HBM 权重缓冲和 1 MiB 块。

## 先检查完整模型能否放置

```bash
python3 reports/moe/qwen_full_capacity.py \
  --out out/你自己命名的-full-capacity.json
```

当前静态检查结果见 `out/experiment-3c-qwen-20261202-full-capacity-final.json`：94 层产生 14,382 条路由决策，模型对象占 236,488,818,688 字节（约 220.25 GiB）。原 128 GiB HBM 的 `all-hbm` 放置失败；HBF 权重加 4 GiB HBM 缓冲的静态放置通过。该文件只证明输入与放置检查；完整 94 层的最小运行结果见下一节。

## 完整 94 层的最小运行验收

已运行 25 个 Prefill Token 加 1 个 Decode 步，仅选择可放置的 HBF 权重场景：

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 94 --decode-steps 1 \
  --scenarios weights-hbf-staged --out out/你自己命名的-full94-1d
python3 reports/moe/qwen_scale_audit.py out/你自己命名的-full94-1d \
  --out out/你自己命名的-full94-1d/scale_audit.json
```

已有结果在 `out/experiment-3c-qwen-20261202-full94-1d/`。两批次均完成，
94 层 × 2 批次的路由、权重字节数、KV 增长、层间依赖及 HBF→D2D→HBM
搬运字节守恒检查全部通过；最终 KV 已释放，容量不变量通过。Prefill 批次
95.545 ms，首个 Decode 批次 23.205 ms，均为当前假设下的仿真关键路径。
此次关闭了模型推导的激活流量；完整模型尚无 HBM 常驻对照。

## 复现已运行的基线

下面是 16 层、32 个 Decode 步的深度截取实验；Prefill 仍完整执行 25 个 Token。每次使用新的 `--out` 目录，命令会拒绝覆盖旧结果。

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 16 --decode-steps 32 \
  --out out/你自己命名的-16l32d
python3 reports/moe/qwen_scale_audit.py out/你自己命名的-16l32d \
  --out out/你自己命名的-16l32d/scale_audit.json
python3 reports/moe/qwen_cache_audit.py out/你自己命名的-16l32d \
  --out out/你自己命名的-16l32d/cache_audit.csv \
  --roles-out out/你自己命名的-16l32d/cache_roles.csv
```

已运行结果在 `out/experiment-3c-qwen-20261202-scale-16l32d/`。看 `workflow.json` 核对输入、配置、命令和源码哈希；看 `comparison.csv` 读取各批次延迟、KV/专家读取、HBF 装入与缓存命中；看 `scale_audit.json` 确认路由和依赖检查；看 `cache_audit.csv` 查看逐批缓存复演。第一个 Decode 批次在 `comparison.csv` 中是 `batch=1`，`batch=0` 为 Prefill。

## 目前能得出的结论

真实路由已决定每个 Token、每层访问哪些专家。权重对象、旧 KV 读取、新 KV 写入及层间依赖均进入仿真；2、8、16 层样本已运行，16 层/32 步两种场景各 528 个“层 × 批次”检查通过。当前 4 GiB 缓冲下，16 层样本出现零权重缓存命中，按归档访问顺序独立复演的计数与模拟器一致。

这些是**接入正确性和当前配置下的仿真结果**。计算时间仍采用假定 GPU 吞吐率；默认实验没有实测 HBM 中间张量访问、真实 Token ID、跨 GPU 通信或预取。截取层数以外的层没有进入计时，结果不能作为完整 Qwen 的 TPOT。要研究真实性能，需另行测量并校准这些输入。

## 专家规律与缓存容量对照（2026-12-05）

完整 `0.json` 的 P1/P2/P3 统计在 `out/moe-patterns-20261205/`，包含
5 个 CSV、输入及代码哈希清单和 6 张图。统计与绘图分别执行：

```bash
python3 reports/moe/qwen_patterns.py --out out/你自己命名的-patterns
# 绘图需要 matplotlib；仿真与统计本身不需要。
MPLCONFIGDIR=/tmp/hbfsim-mpl python3 reports/moe/qwen_patterns_plot.py out/你自己命名的-patterns
```

P1 分别统计 Prefill/Decode 各层的所有专家（包括未激活专家）；激活频率的
分母是该阶段有效 Token 数。Top 10%/20% 的专家数量向上取整。
P2 只在同请求同层 Decode 中计算；无有效 Token 对时输出空值。
P3 是无序、不同专家对，包含零计数，概率分母为有效 Token 数。

`Derived from trace`：Decode 各层 max/mean 激活比平均为 10.97，
Top 10%（13 个）专家平均贡献 51.63% 激活；Token 距离 1/2/4/8/16
的平均重叠召回率分别为 36.77%/30.38%/31.11%/29.01%/29.36%。
这些是单请求样本结果；非单调变化不应解释成普遍的距离衰减规律。
共激活图的代表层预先固定为第 0 层，不按结果挑选。

H2/H3 使用同一系统、16 层和前 8 个 Decode 步，完整执行 25 Token Prefill，
固定 1 MiB 块与 LRU，未启用预取或 activation coverage。结果如下：

| 路由 | 缓存 GiB | Decode 权重字节命中率 | Decode HBF 装入 GiB | 平均 Decode 批次 ms |
| --- | ---: | ---: | ---: | ---: |
| Real | 4 | 0.00% | 35.92 | 4.9601 |
| Real | 8 | 75.80% | 8.70 | 1.6329 |
| Real | 16 | 89.14% | 3.91 | 1.0572 |
| Fixed | 8 | 93.53% | 2.33 | 0.9339 |
| Shuffled，seed=1 | 8 | 72.47% | 9.89 | 1.7838 |

`Measured in simulator`：命中率是**所有权重角色的请求字节命中率**，
并非专家选择命中率或单独的专家缓存命中率。HBF 装入量是逻辑 HBF 路径的
权重读取量，不是包含 FTL 放大的 NAND 物理字节。批次时间为假定计算模型下
的关键路径，不是实测 TPOT，也不是请求 P95。以上汇总仅含 Decode，
但缓存状态由先执行的 Prefill 建立，未在阶段边界清空。

容量实验在 `out/moe-h2-20261205-{4g,8g,16g}/`；路由实验在
`out/moe-h3-20261205-{fixed,shuffled}-8g-r2/`。
不带 `r2` 的 H3 目录为中断运行，不进入分析。
最终审计及 CSV 在 `out/moe-comparison-20261205-verified/`。

复现单组容量或路由实验，选择新的输出目录：

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 16 --decode-steps 8 \
  --scenarios weights-hbf-staged --cache-bytes 8589934592 --chunk-bytes 1048576 \
  --route-mode real --seed 1 --out out/你自己命名的-run
```

容量组使用 4294967296、8589934592、17179869184 字节；路由组固定
8589934592 字节，分别指定 `real`、`fixed`、`shuffled`。
Fixed 对每层重复本次 Decode 前缀的首个专家集合；Shuffled 只在本次执行
的 8 步前缀中打乱完整专家集合，保留请求、层、Token 位置和 Prefill。
因此保持前缀内热度和同 Token 共激活多重集，不能先打乱全部 128 步再截取。

```bash
python3 reports/moe/qwen_patterns_compare.py \
  out/moe-h2-20261205-4g out/moe-h2-20261205-8g out/moe-h2-20261205-16g \
  out/moe-h3-20261205-fixed-8g-r2 out/moe-h3-20261205-shuffled-8g-r2 \
  --out out/你自己命名的-comparison
ctest --test-dir build --output-on-failure -R 'qwen_|toy_moe'
```

汇总前逐组核对原始路由（含指定转换）、操作依赖、容量、字节守恒及独立
块级 LRU 复演；同时检查输入、计算配置和布局除缓存容量外一致。
当前相关 CTest 10 项全部通过。

证据支持：当前访问顺序下，4 GiB 零命中并不意味着路由没有复用，增大缓存
可以明显减少 HBF 装入；8 步样本中原始顺序比一次打乱顺序的命中率高。
后者只有一个种子和很短前缀，不能声称统计显著或跨任务成立。
容量扫描不是同容量缓存策略优化，也没有证明 LRU 最优。

物理资源部分仍需后续实验：HBF 逻辑映射由 `src/host/hbf_controller.*`
管理，设备物理页到 bank/channel 的查询在 `src/physical/hbf/hbf_device.cpp`。
HBF 的 bank 对应配置的 Plane，但必须经过实际放置和映射追踪，不能从专家
热度直接推导 Plane 利用率。本轮未测共激活导致的 Plane 冲突，未实现布局
优化，未验证 Ready-Plane 策略收益。

## 128 步扩展：容量、角色归因与多种子对照

矩阵集中配置在 `configs/experiments/qwen_patterns_128.json`：16 层、完整
128 步 Decode、1 MiB 块、Real 的 4/8/16 GiB、Fixed 的 8 GiB，
以及 8 GiB Shuffled 的种子 1–5。每组保留完整 Prefill，不清空缓存；
原始请求与系统配置沿用前述基线。三组并发只影响实验运行耗时，不改变
每个独立仿真进程的模拟资源或事件。

```bash
python3 workloads/moe/qwen/patterns_sweep.py \
  --config configs/experiments/qwen_patterns_128.json \
  --out out/你自己命名的-128-matrix
python3 reports/moe/qwen_patterns_compare.py \
  out/你自己命名的-128-matrix/real-4g \
  out/你自己命名的-128-matrix/real-8g \
  out/你自己命名的-128-matrix/real-16g \
  out/你自己命名的-128-matrix/fixed \
  out/你自己命名的-128-matrix/shuffled-s1 \
  out/你自己命名的-128-matrix/shuffled-s2 \
  out/你自己命名的-128-matrix/shuffled-s3 \
  out/你自己命名的-128-matrix/shuffled-s4 \
  out/你自己命名的-128-matrix/shuffled-s5 \
  --startup-decode-steps 16 --out out/你自己命名的-128-analysis
MPLCONFIGDIR=/tmp/hbfsim-mpl python3 reports/moe/qwen_patterns_system_plot.py \
  out/你自己命名的-128-analysis
```

矩阵根目录保存配置、逐组命令及日志；分析目录在每组完整仿真通过路由、
依赖、容量和独立 LRU 审计后，才输出以下统计：

- `comparison.csv`：逐组总权重与专家权重命中率、HBF 装入量、批次时间，
  以及改变的 Decode 专家集合位置数。
- `role_batches.csv`、`role_summary.csv`：逐批和分段的 Attention、Router、
  专家、输出头、Embedding、最终归一化的请求、命中、未命中与装入字节。
- `decode_batches.csv`、`segment_summary.csv`：Decode 逐批和分段指标。
  第 1–16 步为启动段，第 17–128 步为后续段，不预先宣称后续已达稳态。
- `route_locality.csv`：各组各层在距离 1/2/4/8/16 的专家重叠与 Jaccard。
- `shuffle_seed_summary.csv`：五个种子的均值、最小值、最大值和样本标准差。
  这是固定请求上打乱种子的波动，不是跨请求总体的置信区间。

角色归因是 `Derived from trace`：依据实际归档操作顺序复演块级 LRU，
总计逐批与模拟器回执核对；并非新增硬件角色计数器。逻辑需求字节与缓存
装入字节分别报告，Embedding 的小范围需求可能触发整块装入。

本轮完整矩阵位于 `out/moe-patterns-128-20261205/`，最终结果使用其
`analysis/` 目录；`completed-cases-preflight/`、`shuffle-preflight/`
只是运行中对已完成子集的检查，不作为完整矩阵结果。
九组各 129 个批次（1 Prefill + 128 Decode）全部完成，并通过逐组审计；
相关 CTest 11 项全部通过。以下装入量及时间均只汇总 Decode：

| 路由 | 缓存 GiB | 总权重字节命中率 | 专家权重字节命中率 | HBF 装入 GiB | 平均批次 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real | 4 | 0.00% | 0.00% | 574.696 | 4.95948 |
| Real | 8 | 75.62% | 51.64% | 140.199 | 1.63962 |
| Real | 16 | 91.08% | 82.25% | 51.398 | 0.96627 |
| Fixed | 8 | 99.60% | 99.45% | 2.442 | 0.66744 |
| Shuffled，五种子范围 | 8 | 70.68%–71.12% | 41.78%–42.66% | 166.085–168.617 | 1.85659–1.87654 |

`Derived from trace`：本次保留的前 16 层中，Real 在距离 1 的平均专家
重叠召回率为 35.53%，五个 Shuffled 种子为 23.22%–24.37%；完整
专家集合多重集、热度及同 Token 共激活均保持不变。因而本对照确实降低了
相邻 Token 的重叠，而非仅依赖“随机打乱应该破坏局部性”的假设。
这与前文完整 94 层的 36.77% 是不同层数范围，不能直接混用。

`Measured in simulator`：五个种子都产生更多 HBF 读取、较低专家命中率和
更长的模拟批次时间；证据支持当前请求、当前 16 层和 8 GiB LRU 配置下，
原始时间顺序带来了缓存收益。它不证明路由不可预测，不证明所有任务一致，
也不代表新缓存算法优于 LRU。

`Derived from trace`：8 GiB 的专家命中率在启动段为 56.49%，后续段为
50.95%；16 GiB 则分别为 80.03% 和 82.57%。不宜将启动收益直接外推
后续行为，也不能只因段平均接近就宣称已经达到稳态。16 GiB 中 Attention
及 Router 权重命中率约 99.90%、输出头为 100%，专家仍有约 51.14 GiB
的 Decode 装入需求；这说明剩余读取主要来自专家，而非固定权重反复装入。

本轮未增加模拟器核心接口。尚未测量专家布局导致的 Plane 冲突；H1 仍需
实际地址与资源事件关联。GPU 时间仍含 Roofline 假设，不能将表中批次时间
当作硬件测量或完整 Qwen 的 TPOT。

## H1 默认布局的物理读取负载审计

ServeLoop 的 `HbfSimExecutor` 透传 `hbf_physical_heatmap` 与
`hbf_physical_heatmap_bins` 至已有 `SimulationSession` 接口；默认关闭。
需要同步提交相邻 ServeLoop checkout 的 `serveloop/hbfsim.py` 修改。
本轮未修改 HBFSim 核心。

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 16 --decode-steps 128 \
  --scenarios weights-hbf-staged --cache-bytes 8589934592 \
  --physical-heatmap-bins 1024 --out out/你自己命名的-h1
python3 reports/moe/qwen_plane_load.py out/你自己命名的-h1 \
  --out out/你自己命名的-h1/plane-analysis
MPLCONFIGDIR=/tmp/hbfsim-mpl python3 reports/moe/qwen_plane_plot.py \
  out/你自己命名的-h1/plane-analysis
```

完整运行在 `out/moe-h1-default-20261205/`。当前系统有 4 stacks ×
16 channels × 1 die × 16 planes = 1024 Plane，1024 个等宽物理地址
区间恰好与 Plane 边界一致；分析器拒绝将其他粒度冒充 Plane。
逐批物理读取字节之和与 HBF 回执一致，129 批次无遗漏。
路由、依赖和容量审计通过，开启热图的 `comparison.csv` 与原 8 GiB
Real 基线逐字节相同；相关 CTest 12 项通过。

`Measured in simulator`：Decode 累计物理读取字节的最大/平均资源负载比：

| 资源 | 数量 | 最大/平均读取字节比 |
| --- | ---: | ---: |
| Stack | 4 | 1.000018 |
| Channel | 64 | 1.009964 |
| Die | 64 | 1.009964 |
| Plane | 1024 | 1.011763 |

这些是所有物理 HBF 读取的资源分布（包括映射元数据），不是专家单独的
资源热度，也不是忙碌率。Plane 物理地址编号遵循设备的
`bank_for_page` / `channel_for_page` 层级；逻辑页仍经过 host FTL 映射，
没有将逻辑地址取模当成物理 Plane。

现有热图提供每个批次结束时的区间字节增量，没有专家身份、逐 Plane
忙碌区间或排队事件。默认布局未出现明显的累计读取字节集中，因此本轮
没有据此实现布局优化；这不排除批次内部的瞬时竞争。共激活是否造成真实
冲突、布局是否改善排队，仍未验证。
