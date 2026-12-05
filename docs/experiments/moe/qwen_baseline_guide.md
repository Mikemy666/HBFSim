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

## 瞬时资源事件探针

新增默认关闭的 `--resource-events`，通过 ServeLoop 透传至
`SimulationSession(hbf_resource_events=...)`。要求同步使用支持该参数的
ServeLoop 与 HBFSim；原有热图选项保持独立。

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 1 --decode-steps 1 \
  --scenarios weights-hbf-staged --resource-events --out out/你自己命名的-events
python3 reports/moe/qwen_resource_events.py out/你自己命名的-events \
  --out out/你自己命名的-events/resource-analysis
```

探针在 `out/moe-resource-probe-20261205-on/`，关闭观测的同输入对照在
`out/moe-resource-probe-20261205-off/`。两组 `comparison.csv` 完全一致。
一层、完整 25 Token Prefill 和一步 Decode 已产生约 3.5 GiB JSONL，
故未直接扩展至 128 步。事件定义见
[可观测性参考](../../reference/observability.md#opt-in-hbf-resource-events)。

`span_work.csv` 按批次、资源和事件汇总次数及时间之和；
`decode_array_busy.csv` 只对 Decode 的同一阵列资源服务区间取并集。
Prefill 仅流式汇总工作量，不保留全部区间。资源粒度为 Subarray，不能
将同 Plane 多个 Subarray 的忙碌时长直接相加后当成 Plane 利用率。
`wait_subarray` 为实际阵列等待，但等待来自哪些专家、是否由共激活造成，
仍需将前端操作与 native transaction ID 建立显式对应，不能仅凭等待量归因。

`Measured in simulator`：该一步 Decode 记录到 12,806 个 `wait_subarray`
区间，等待工作量之和约 236.262 ms；这是大量并行页请求的时长总和，
不是该步延迟、GPU Stall 或关键路径占比。Decode 服务区间覆盖 1024 个
Subarray 资源。当前探针证明可观测的瞬时阵列等待存在，尚未证明专家
共激活是成因。MoE 与接口相关 CTest 13 项通过。

## 专家事务关联与 Decode 批次筛选

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 1 --decode-steps 1 \
  --scenarios weights-hbf-staged --resource-events --resource-batch 1 \
  --out out/你自己命名的-contention
python3 reports/moe/qwen_expert_contention.py out/你自己命名的-contention \
  --batch 1 --out out/你自己命名的-contention/analysis
```

本次结果在 `out/moe-expert-contention-20261205/`。原 Prefill 仍正常执行，
但只为首个 Decode 生成资源事件。文件由全采样探针的约 3.5 GiB 降为
约 67 MiB，`comparison.csv` 与关闭观测的相同输入完全一致。

ServeLoop 的 `hbf_read_origins` 表将 canonical 操作/对象关联至实际 HBF
读取事务；分析逐行核对操作身份、每条事件的事务归属及装入字节守恒。
8 个选中专家中，5 个没有 HBF 装入，3 个分别装入 18,882,560 字节、
各对应 19 个读取事务。命中专家不能被算作本批 HBF 竞争请求。

`Derived from simulator resource events`：专家 Subarray 等待工作量中，
与同专家服务重叠约 88.704 ms（37.54%），与其他专家服务重叠约
147.558 ms（62.46%）。分母是当前批次专家请求的 Subarray 等待工作量，
不是批次耗时、请求数或关键路径。分析按同一 Subarray 对等待/服务区间
求交，检查服务区间不相交，并单列无法由记录服务覆盖的等待。

这些是同资源时间重叠分解，并非反事实因果归因：并不能宣称分散布局能
消除 62.46% 的延迟。页级 Subarray 并行、缓存过滤和请求调度都影响结果；
当前仅有一层、一个 Decode Token，未验证其他层、容量或布局。
元数据按 native span source 分类，其他权重角色和未覆盖等待单独报告。
`expert_traffic.csv` 保存专家需求与实际 HBF 装入，
`expert_wait_overlap.csv` 保存逐专家重叠类别及等待工作量。

## 两层与不同 Decode 步的竞争探针

进一步运行两层模型，在完整 Prefill 后分别执行到 Decode 1、4、16 步，
每组仅采集其最后一批事件，容量保持默认 4 GiB、块大小 1 MiB。
目录为 `out/moe-contention-2l-b{1,4,16}-20261205/`；逐组分析在 `analysis/`，
跨探针汇总在 `out/moe-contention-probes-20261205/`。
不同步的路由和缓存状态不同，这些是描述性样本，不是布局优化的成对对照。

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 2 --decode-steps 16 \
  --scenarios weights-hbf-staged --resource-events --resource-batch 16 \
  --out out/你自己命名的-b16
python3 reports/moe/qwen_expert_contention.py out/你自己命名的-b16 \
  --batch 16 --out out/你自己命名的-b16/analysis
python3 reports/moe/qwen_contention_summary.py \
  out/moe-contention-2l-b1-20261205 out/moe-contention-2l-b4-20261205 \
  out/moe-contention-2l-b16-20261205 --out out/你自己命名的-probe-summary
MPLCONFIGDIR=/tmp/hbfsim-mpl python3 reports/moe/qwen_contention_plot.py \
  out/你自己命名的-probe-summary
```

`Derived from simulator resource events`：

| Decode 步 | 层 | 8 专家中发生 HBF 装入数 | Subarray 等待工作量 ms | 与其他专家服务重叠比例 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0 | 4 | 428.745 | 71.71% |
| 1 | 1 | 1 | 22.782 | 0% |
| 4 | 0 | 7 | 1222.963 | 81.95% |
| 4 | 1 | 1 | 23.117 | 0% |
| 16 | 0 | 1 | 31.301 | 0% |
| 16 | 1 | 0 | 0 | 无分母 |

第 16 步第 0 层约 0.026 ms 的等待未被当前批次记录服务覆盖，单列为
`uncovered_work_ns`，没有强行归入专家。按完整对象身份区分专家，
`expert_pair_overlap.csv` 另外区分同层其他专家与跨层专家；本次没有跨层
专家服务重叠。所有专家等待的重叠类别之和均与记录等待工作量守恒。

现有证据表明，同资源上的跨专家服务重叠在多个专家实际 HBF miss 时存在；
缓存可将一些层或步骤的 HBF 专家请求减少到一个或零个，从而改变竞争形态。
不能据此推断热度导致累计 Plane 热点，也不能将重叠百分比当作布局可消除
的时间。默认映射已广泛条带化，下一步布局/调度机制实验需保持同一逻辑
路由和缓存过滤后的需求，并比较关键路径与各资源等待，而非追求某一预设趋势。

## 并发与逐专家串行的诊断对照

新增 `--expert-issue concurrent|serial` 与 `--issue-batch ID`。串行仅对指定
Decode 批次生效，同层下一专家的 HBF fill 等待前一专家的 HBM 消费读取
完成；不是只串行 NAND 服务。缓存命中专家也有消费完成边界，跨层不额外
串联。默认并发，Prefill 和之前 Decode 不受干预。策略位于
`workloads/moe/qwen/issue_policy.py`，复用 placement 的 projection observer，
在缓存映射完成后只增加事务依赖，不改变原 canonical 计算/路由 DAG。

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 2 --decode-steps 4 \
  --scenarios weights-hbf-staged --resource-events --resource-batch 4 \
  --expert-issue concurrent --issue-batch 4 --out out/你自己命名的-concurrent
python3 workloads/moe/qwen/closed_loop.py --layers 2 --decode-steps 4 \
  --scenarios weights-hbf-staged --resource-events --resource-batch 4 \
  --expert-issue serial --issue-batch 4 --out out/你自己命名的-serial
python3 reports/moe/qwen_issue_compare.py \
  out/你自己命名的-concurrent out/你自己命名的-serial \
  --batch 4 --out out/你自己命名的-issue-comparison
```

实际运行在 `out/moe-issue-{concurrent,serial}-20261205/`；最终成对比较在
`out/moe-issue-comparison-20261205-final/`。每组的 `analysis/` 由前述
`qwen_expert_contention.py --batch 4` 生成。输入、canonical 操作、缓存
状态、装入字节、HBF 事务来源和所有事务 payload 完全相同；串行组仅有
133 个 HBF 读取事务增加依赖，之前所有批次完成回执完全一致。

| 第 4 个 Decode 批次指标 | Concurrent | Serial |
| --- | ---: | ---: |
| HBF 读取字节 | 152,109,056 | 152,109,056 |
| 批次耗时 ms | 0.356434 | 0.401771 |
| 最后专家完成 HBM 消费读取，相对批次起点 ms | 0.191709 | 0.237046 |
| HBF scheduler 排队工作量 ms | 2037.492 | 334.614 |
| 专家 Subarray 等待工作量 ms | 1246.081 | 193.960 |
| 与其他专家服务重叠的等待工作量 ms | 1002.248 | 0 |

`Measured in simulator`：该诊断减少了等待工作量，却让批次耗时增加约
12.72%。`Derived from simulator resource events`：跨专家服务重叠在串行组
消失，仍有同专家等待，约 0.0017 ms 未覆盖等待单独保留。
这说明当前默认并发虽产生资源竞争，仍利用并行缩短完成时间。不能把资源
等待量直接换算为可优化的关键路径收益，或宣称任意布局优化都无效。

当前只有两层、一个干预批次，串行边界包含 HBM 消费完成；这不是生产
调度器、NAND-only 消融或完整 GPU 性能测量。专家完成观测由原生
`observe` 返回；前端回执明确记录干预模式、批次、增加边数及语义。
相关 MoE CTest 15 项及新增 issue-policy 测试通过。

## 第 1、4、16 步的成对串行诊断

保持两层、4 GiB、1 MiB 块、完整 Prefill，每组只干预最后一个 Decode
批次。第 4 步复用上一节已完成的两组；新增目录为
`out/moe-issue-b{1,16}-{concurrent,serial}-20261205/`。汇总与输入哈希在
`out/moe-issue-multistep-20261205/`。复现时将上一节两条运行命令中的
`--decode-steps`、`--resource-batch`、`--issue-batch` 同时设为 1 或 16，
对每对调用 `qwen_issue_compare.py --batch ID`。

| Decode 步 | 两层实际 HBF miss 专家数 / 16 | 默认批次 ms | 串行批次 ms | 变慢 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.361135 | 0.373556 | 3.44% |
| 4 | 8 | 0.356434 | 0.401771 | 12.72% |
| 16 | 1 | 0.238670 | 0.246050 | 3.09% |

`Measured in simulator`：三对均通过输入、placement、canonical DAG、缓存
状态、读取地址/字节、事务 payload 和前序批次完成回执相同的检查；只允许
目标批次 HBF read 增加依赖。比较器也检查完成结果与专家完成观测完整性。
第 1/4/16 步 HBF scheduler 排队工作量由约 1275.05/2037.49/59.55 ms
降至 978.79/334.61/48.62 ms，但批次均变慢。

第 16 步只有一个专家实际装入，仍因串行策略等待前一个缓存命中专家的 HBM
消费完成而变慢约 7.38 us。因此本诊断包含缓存命中消费依赖的代价，不是
跨专家 HBF 竞争的纯因果估计。多个 miss 的步骤出现更大的变慢也不能从这
三个样本推导一般的 miss 数量与性能关系。下一步若需分离此混杂因素，应
新增“仅串联实际 miss 专家 HBF fill 完成”的独立对照，不修改当前策略语义。

新增比较器测试覆盖目标批次不匹配与 placement 改变的拒绝行为；专家关系、
汇总、issue 策略与比较器的 4 项定向 CTest 全部通过。此次未修改物理核心。

## 仅实际 miss 专家装入串行的消融

`--expert-issue miss-only` 只串联同层实际发出 HBF fill 的专家：下一 miss
专家的 HBF read 等待上一 miss 专家**所有 HBM install write** 完成。
缓存命中专家不加入链，专家消费 read 不是串行边界；原保守 `serial` 语义
保持不变。实现从现有 HBF→D2D→HBM write 依赖图识别安装完成节点，
不修改核心或缓存替换行为。每个下一专家 read 依赖上一专家的全部安装节点。

复现沿用上一节两层第 1/4/16 步命令，指定 `--expert-issue miss-only`，
三个步数参数保持一致；与对应 concurrent 组调用 `qwen_issue_compare.py`。
实际新增目录为 `out/moe-issue-b{1,4,16}-miss-only-20261205/`，最终汇总
在 `out/moe-issue-miss-only-20261205/`，`three_way.csv` 包含三种模式。

| Decode 步 | Concurrent ms | 保守 Serial ms | Miss-only ms | Miss-only 相对默认变慢 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.361135 | 0.373556 | 0.374228 | 3.63% |
| 4 | 0.356434 | 0.401771 | 0.388560 | 9.01% |
| 16 | 0.238670 | 0.246050 | 0.238670 | 0% |

`Measured in simulator`：三组都通过相同请求、路由、缓存状态、HBF 地址和
字节、事务 payload 及前序批次回执的成对检查。Miss-only 分别改变
57/114/0 个 HBF read 的依赖，第 16 步 TX 内容和 `comparison.csv` 与
默认组完全相同。这验证单个实际 miss 时新策略没有添加无关消费依赖。
第 1/4 步 HBF scheduler 等待工作量分别从 1275.05/2037.49 ms 降到
779.24/300.88 ms，批次仍变慢。因此“减小竞争等待不等于缩短完成时间”
在移除缓存命中消费串联后仍成立，但范围仅限本请求的两层选定步骤。

第 1 步 Miss-only 略慢于保守 Serial，依赖约束减少不保证共享资源的贪心
排程耗时单调改善。不能将两种串行时间直接相减，当成缓存命中依赖的独立
因果贡献。Miss-only 仍串联完整 HBF→HBM 装入，包含链路和安装服务，
不是纯 NAND-only 干预。相关闭环、策略和比较器 4 项定向 CTest 通过。

## Miss 专家装入并发窗口 2/4

增加 `--expert-issue window-2|window-4`。每层按原 miss 专家顺序建立固定
通道，第 i 个 miss 专家等待第 i-W 个 miss 专家的全部 HBM install write；
缓存命中专家跳过。W=1 即现有 miss-only。这限制最多 W 个装入组活跃，
但不是任意完成后补位的动态调度器，固定通道可能发生队首等待。
单元测试覆盖通道依赖、跨层隔离、跳过缓存命中、所有安装片段及非法窗口。

复现第 1/4 步时沿用上节参数，改为 `--expert-issue window-2` 或
`window-4`，保持 `--issue-batch` 与 Decode 末步一致。窗口组未开启
`--resource-events`，保留原生完成计数与专家终点 `observe`，减少磁盘开销。
与现有默认组比较允许诊断开关不同，但请求、缓存、payload 和之前批次
完成回执必须相同。此前观测开关的结果不变性已单独验证。
实际输出为 `out/moe-window-b{1,4}-w{2,4}-20261205/`，成对汇总在
`out/moe-window-comparison-20261205/`。

| Decode 步 | 策略 | HBF 排队工作量 ms | 批次 ms |
| --- | --- | ---: | ---: |
| 1 | Concurrent | 1275.048 | 0.361135 |
| 1 | Window 2 | 974.026 | 0.361135 |
| 1 | Window 4 | 1275.048 | 0.361135 |
| 4 | Concurrent | 2037.492 | 0.356434 |
| 4 | Window 2 | 579.619 | 0.356434 |
| 4 | Window 4 | 1430.595 | 0.356434 |

`Measured in simulator`：四组成对控制检查通过。Window 2 降低排队工作量，
但批次耗时与最后专家 HBM 消费完成时间均不变；Window 4 也无加速。
第 1 步每层 miss 数不超过 4，Window 4 没有额外边，属于无干预对照。
这些结果不构成性能优化收益，也未测功耗、队列占用或资源节省；不能仅凭
等待工作量下降声称更高能效或吞吐。后续不应继续只为降低等待量调参。


## 阶段交付入口

统一研究报告见 [experiment_moe_patterns_hbf.md](../experiment_moe_patterns_hbf.md)，
组会材料见 [meeting_summary.md](../meeting_summary.md)。历史回执统一指标可用
`python3 reports/moe/qwen_final_metrics.py out/moe-patterns-128-20261205 --out out/新目录`
导出；P95 未记录时为空，不从批次时长替代。原程序哈希变化会使历史 scale
审计明确拒绝，版本复现应使用新结果目录而非更改历史 provenance。


## P4 阶段相关性补充

当前单请求的 Prefill–Decode 专家热度与候选覆盖见
[最终报告 P4 补充](../experiment_moe_patterns_hbf.md#p4-补充prefilldecode-热度与候选覆盖)。
`python3 reports/moe/qwen_phase_similarity.py --out out/新目录` 输出统计和
Prefill-only 候选，`reports/moe/qwen_phase_plot.py` 单独绘图。支持平均并列秩，
零方差相关返回空值；候选边界并列按专家 ID 确定并记录。仅离线覆盖率，
不新增预测器、预取或消费 Deadline 假设。跨层统计已补充，见最终报告。


跨层 P4 入口：`reports/moe/qwen_cross_layer.py --out out/新目录`。
训练/评估采用 Decode 前后各 64 步，输出条件激活概率和 held-out 覆盖率；
`reports/moe/qwen_cross_layer_plot.py` 单独绘图。结果及边界见最终报告。
