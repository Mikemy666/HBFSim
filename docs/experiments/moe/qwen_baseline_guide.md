# Qwen MoE 基线使用说明

> Status: Experimental
> Last reviewed: 2026-12-07

> 更新日期：2026-12-06。目标是验证真实专家路由已接入 HBFSim；当前结果不是完整模型的实测推理性能。

## 输入与运行范围

- 路由：`data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/0.json`。一条请求，25 个 Prefill Token、128 个 Decode 步、94 层、每层 128 个专家、每次选 8 个。路由文件不含 Token ID、到达时间和 GPU 算子时间。
- 模型元数据：`data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/metadata/`。只下载了配置、张量索引和一个分片头；专家字节数按已核对形状、FP8 权重、F32 scale 和 4 KiB 打包假设生成。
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


## 画像与 HBF 对照入口

结果、指标定义和适用边界统一见[实验报告](../experiment_moe_patterns_hbf.md)，
多模型样本、指标定义与结论范围见[实验报告](../experiment_moe_patterns_hbf.md)，当前待办见[临时todo](../../temp/组会todo.md)。

每次运行使用新的输出目录。历史程序哈希变化时，不修改旧workflow绕过校验。

## 专家规律与缓存容量对照（2026-12-05）

```bash
python3 reports/moe/qwen_patterns.py --out out/你自己命名的-patterns
# 绘图需要 matplotlib；仿真与统计本身不需要。
MPLCONFIGDIR=/tmp/hbfsim-mpl python3 reports/moe/qwen_patterns_plot.py out/你自己命名的-patterns
```

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 16 --decode-steps 8 \
  --scenarios weights-hbf-staged --cache-bytes 8589934592 --chunk-bytes 1048576 \
  --route-mode real --seed 1 --out out/你自己命名的-run
```

```bash
python3 reports/moe/qwen_patterns_compare.py \
  out/moe-h2-20261205-4g out/moe-h2-20261205-8g out/moe-h2-20261205-16g \
  out/moe-h3-20261205-fixed-8g-r2 out/moe-h3-20261205-shuffled-8g-r2 \
  --out out/你自己命名的-comparison
ctest --test-dir build --output-on-failure -R 'qwen_|toy_moe'
```

## 128 步扩展：容量、角色归因与多种子对照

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

## H1 默认布局的物理读取负载审计

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 16 --decode-steps 128 \
  --scenarios weights-hbf-staged --cache-bytes 8589934592 \
  --physical-heatmap-bins 1024 --out out/你自己命名的-h1
python3 reports/moe/qwen_plane_load.py out/你自己命名的-h1 \
  --out out/你自己命名的-h1/plane-analysis
MPLCONFIGDIR=/tmp/hbfsim-mpl python3 reports/moe/qwen_plane_plot.py \
  out/你自己命名的-h1/plane-analysis
```

## 瞬时资源事件探针

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 1 --decode-steps 1 \
  --scenarios weights-hbf-staged --resource-events --out out/你自己命名的-events
python3 reports/moe/qwen_resource_events.py out/你自己命名的-events \
  --out out/你自己命名的-events/resource-analysis
```

## 专家事务关联与 Decode 批次筛选

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 1 --decode-steps 1 \
  --scenarios weights-hbf-staged --resource-events --resource-batch 1 \
  --out out/你自己命名的-contention
python3 reports/moe/qwen_expert_contention.py out/你自己命名的-contention \
  --batch 1 --out out/你自己命名的-contention/analysis
```

## 两层与不同 Decode 步的竞争探针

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

## 并发与逐专家串行的诊断对照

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

固定并发窗口是按miss顺序建立的静态通道，不是Ready-Plane调度；降低等待工作量不等于关键路径加速。
资源事件需使用支持对应参数的ServeLoop，不能将Subarray等待求和当作批次延迟或Plane利用率。

## 复用距离与同容量角色分区

默认 `--nonexpert-cache-bytes 0` 继续使用原统一LRU。正值在同一
`--cache-bytes`总数据预算内划出非专家LRU池，剩余槽位供专家LRU；
两池冷启动，沿用原生HBF→D2D→HBM安装/消费与槽位读者fence。
分区可能留下不能借用的空闲槽并损害专家命中，不是增加HBM或预加载。
已有模型kind用于分类；控制CPU及元数据硬件开销未校准。

```bash
python3 reports/moe/qwen_reuse_distance.py --out out/你命名的-distance
python3 reports/moe/qwen_reuse_results.py out/你命名的-distance \
  --native-roots out/moe-order-validation-20261206 out/moe-order-capacity-4g-20261206 out/moe-order-capacity-16g-20261206 \
  --out out/你命名的-distance-summary
python3 workloads/moe/qwen/partition_sweep.py \
  --config configs/experiments/qwen_cache_partition.json --out out/你命名的-partition
python3 reports/moe/qwen_cache_partition_compare.py out/你命名的-partition \
  --projection out/moe-partition-projection-90request-20261206 --out out/你命名的-partition-audit
```

比较器逐项检查原始输入、同总数据容量/静态布局、全部canonical操作和依赖，
再独立复演统一/每池LRU并核对原生回执；`--projection`需对应同一预留大小。
`qwen_cache_audit.py`同时支持这两种明确策略，不对未知策略静默使用LRU。
结果和正负适用范围统一见[实验报告](../experiment_moe_patterns_hbf.md)。

请求扩展与留出诊断使用以下固定配置；每次输出目录必须是新目录：

```bash
python3 workloads/moe/qwen/order_validation.py \
  --config configs/experiments/qwen_order_request_expansion.json --out out/你命名的-order-expansion
python3 workloads/moe/qwen/order_validation.py \
  --config configs/experiments/qwen_order_validation.json --shuffle-seeds 1 \
  --out out/你命名的-current-anchors
python3 reports/moe/qwen_order_population.py out/你命名的-order-expansion \
  --prior out/你命名的-current-anchors --out out/你命名的-native-population
python3 workloads/moe/qwen/partition_sweep.py \
  --config configs/experiments/qwen_cache_partition_expansion.json --out out/你命名的-partition-expansion
python3 reports/moe/qwen_cache_partition_compare.py out/你命名的-partition-expansion \
  --baseline-root out/你命名的-order-expansion \
  --projection out/moe-partition-projection-90request-20261206 --out out/你命名的-partition-expansion-audit
```

描述符留出配置为`qwen_descriptor_partition_holdout.json`，粗分区直接对照为
`qwen_coarse_partition_holdout.json`；4GiB容量复制为`qwen_coarse_partition_holdout_4g.json`。
分区runner实际总容量读取`cache_capacities_gib`并归档每条命令；其中继承的`cache_bytes`不用于分区runner。
留出统一缓存参考也必须使用相同请求和实际容量：例如代数10，`closed_loop.py --input data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/10.json --layers 16 --decode-steps 128 --scenarios weights-hbf-staged --cache-bytes 4294967296 --out out/你命名的-baseline/algebra-10-real`。
8GiB参考将容量改为8589934592，其他参数不变；按对应配置requests清单逐个执行后，比较器用`--baseline-root`指定参考父目录。
`--projection`只能用于同一预留大小，固定3GiB预测不能用于描述符2309MiB分区。

`cache_warmup.py 已审计比较目录 --out 新目录`输出前16/后续Decode分段，以及全部逐批次/逐角色流量差。
分段不重置缓存，不把后段称为已证稳态；`lifetime.csv`定位最后一个装入差异批次。
`native_source_audit.py 矩阵目录... --out 新JSON`检查已归档运行时代码、原始数据、配置和原生二进制的当前哈希，
报告脚本快照变化另列，不能把这份选定模块快照称为完整环境锁定。

统计补充入口：`order_seed_sensitivity.py --out 新目录`计算全90请求额外种子2/3的精确逻辑流量，
`pair_chain_sensitivity.py --out 新目录`检查有限随机链长度/种子，
`phase_window_reliability.py --out 新目录`检查同长度时间/随机分窗。
这些入口均保留请求边界，不把随机种子或Token当作额外请求；结果不能替代原生时延实验。

## 阶段研究的统计收尾（不开发优化策略）

以下入口只读取固定路由/统计归档，不修改ServeLoop、HBF模型或缓存策略。每次选择新的输出目录。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 reports/moe/conditional_crossfit.py --out out/你命名的-conditional-crossfit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 reports/moe/pair_rank_stability.py --out out/你命名的-pair-ranks
python3 reports/moe/request_subset_stability.py --out out/你命名的-subset-check
python3 reports/moe/conditional_fold_sensitivity.py --out out/你命名的-folds
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 reports/moe/phase_support_sensitivity.py --out out/你命名的-phase-support
python3 reports/moe/phase_hotset_ties.py --out out/你命名的-phase-ties
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 reports/moe/phase_label_sensitivity.py --out out/你命名的-phase-labels
```

默认锁定清单为`out/moe-four-model-temporal-order-20261206/manifest.json`；可用`--selection`明确指定同契约清单。
`pair_rank_stability.py`读取既有三模型Top8、首/中/末层的NPZ请求计数，Llama Top1不进入pair统计。
`request_subset_stability.py`读取既有逐请求CSV，不重新采Token；其随机子集范围仅描述固定池，不证明样本充分性。
`phase_hotset_ties.py`输出最低ID并列规则、独立随机并列期望、精确可达上下界；上下界不是置信区间。
`phase_support_sensitivity.py`保留共同观察源行下全部/并集/交集目标单元的相关；交集使用两阶段信息，不能替代主估计。
`pair_request_bootstrap.py --draws 5000 --out 新目录`提高请求重采样端点精度；`pair_bootstrap_plot.py 结果目录`从CSV读取实际draw数，拒绝混合draw数。
增加重采样次数不解决非线性排名区间偏差，不声明覆盖校准。

绘图使用已声明分析依赖环境：

```bash
MPLCONFIGDIR=/tmp/hbfsim-mpl python3 reports/moe/research_validation_plot.py \
  --conditional out/你命名的-conditional-crossfit --pairs out/你命名的-pair-ranks \
  --subsets out/你命名的-subset-check --folds out/你命名的-folds --out out/你命名的-validation-figures
MPLCONFIGDIR=/tmp/hbfsim-mpl python3 reports/moe/phase_validation_plot.py \
  --ties out/你命名的-phase-ties --support out/你命名的-phase-support \
  --labels out/你命名的-phase-labels --out out/你命名的-phase-figures
```

## 原始目标补充实验：布局、物理竞争与候选成本

三臂布局矩阵：固定3条评估请求，另一条固定请求的Prefill训练共激活布局，16层/128步/8GiB。
配置与命令启动前归档，并保存runtime_source.zip；`--observe-hbf-batch '*'`记录每条HBF父读取的arrival/start/finish。
需要已声明analysis依赖（numpy；绘图另需matplotlib），ServeLoop只读复用。运行须使用新输出路径。

```bash
python3 workloads/moe/qwen/layout_sweep.py \
  --config configs/experiments/qwen_layout_affinity_controls.json \
  --out out/你自己命名的-layout-matrix
python3 reports/moe/qwen_layout_audit.py out/你自己命名的-layout-matrix \
  --batch 16 --out out/你自己命名的-layout-audit
# 对matrix.json中的每个run执行：
python3 reports/moe/qwen_expert_contention.py out/你自己命名的-layout-matrix/algebra-10-default \
  --batch 16 --out out/你自己命名的-contention/algebra-10-default
python3 reports/moe/qwen_plane_load.py out/你自己命名的-layout-matrix/algebra-10-default \
  --out out/你自己命名的-plane/algebra-10-default
# 全部9个run完成上述归约后：
python3 reports/moe/qwen_layout_pair_impact.py out/你自己命名的-layout-matrix \
  --audit out/你自己命名的-layout-audit --contention out/你自己命名的-contention \
  --out out/你自己命名的-pair-impact
python3 reports/moe/qwen_prefetch_feasibility.py --out out/你自己命名的-prefetch-cost
python3 reports/moe/hotspot_window_drift.py --out out/你自己命名的-window-drift
python3 reports/moe/qwen_hbf_impact_figures.py \
  --audit out/你自己命名的-layout-audit --planes out/你自己命名的-plane \
  --prefetch out/你自己命名的-prefetch-cost --windows out/你自己命名的-window-drift \
  --out out/你自己命名的-figures
```

既有结果：`out/moe-layout-affinity-controls-20261207/`、`out/moe-layout-affinity-audit-20261207/`、
`out/moe-layout-pair-impact-20261207/`、`out/moe-prefetch-feasibility-verified-20261207/`、`out/moe-hotspot-window-drift-20261207/`。
布局审计严格核对逐批DAG、缓存状态、非专家地址、专家extent集合；实际user array页事件逐事务/Plane核验映射。
P95采用父请求finish−arrival的nearest-rank定义，缺arrival的旧观察不补造P95。
离线候选成本依赖既有锁定selection和独立复用距离基线；不是原生预取或及时性实验。
