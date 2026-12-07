# Report catalog

> Status: Current
> Last reviewed: 2026-09-29

This directory contains generic summary comparison and visualization tools.
They consume validated summaries; they do not run or modify the physical model.

| File | Responsibility |
| --- | --- |
| `compare.py` | Compare two summary JSON files while excluding declared provenance drift |
| `address_heatmap.py` | Render one validated address-heatmap domain set |
| `time_breakdown.py` | Produce long-form timing CSV and Markdown |
| `time_dashboard.py` | Produce a self-contained interactive timing dashboard |
| `moe/toy_moe_summary.py` | Export read counts, read bytes, latency and bandwidth for read-only toy MoE comparisons |
| `moe/qwen_summary.py` | Export per-batch Qwen depth-ablation latency, logical traffic, physical weight fills, cache reuse and native parent-transaction metrics |
| `moe/qwen_layer_ledger.py` | 校验并展示真实路由下单层 Decode 的访存、计算依赖和中间张量流量 |
| `moe/qwen_scale_audit.py` | 校验扩规模 Qwen 运行中每个 token、每层的路由、专家权重、KV 增长和层间依赖 |
| `moe/qwen_cache_audit.py` | 按归档权重访问顺序复演 HBF 权重缓存，核对命中、装入和淘汰计数 |
| `moe/qwen_phase_similarity.py` | Prefill-only 候选、含并列秩的阶段热度相关性、Decode 覆盖率与字节预算 |
| `moe/qwen_meeting_deck.py` | 从指定真实结果生成11页离线组会HTML，嵌入图表并保存来源哈希 |
| `moe/qwen_delivery_bundle.py` | 打包轻量证据快照，逐文件校验哈希并列出排除文件；不冒充完整复现包 |
| `moe/qwen_final_metrics.py` | 从已完成矩阵回执导出请求数加权延迟与有明确时间分母的带宽；未归档的 P95 留空 |
| `moe/qwen_full_capacity.py` | 静态检查完整 94 层路由输入和当前 HBM/HBF 放置容量，不执行完整仿真 |

Every renderer validates its input schema and refuses ambiguous scenario
selection.

`python3 -m hbfsim show RUN --format markdown` covers the common case of a
comparison table; the renderers here are for timing dashboards, heatmaps and
long-form CSV. The plotting extras (`pip install -e ".[analysis]"`) are needed
only by the renderers that draw figures.

HBF host zone management and automatic per-run wear reports are documented in
[host HBF management](../docs/reference/host-hbf-management.md). Reports show
physical P/E history and workload increments separately; GC copies include
host roundtrip cost.

<details>
<summary>File index additions</summary>

- [hbf_wear.py](hbf_wear.py)

</details>

## MoE research modules

| File | Responsibility |
| --- | --- |
| `moe/multimodel_audit.py` | Audit selected uploaded model variants before statistical normalization. |
| `moe/pooled_expert_pairs.py` | Pool request prefixes by task/layer; diagnose pair sparsity against nulls. |
| `moe/qwen_admission_replay.py` | Offline admission ablation; never reports native timing or physical fills. |
| `moe/qwen_contention_plot.py` | Plot descriptive wait overlap; bars do not represent critical-path delay. |
| `moe/qwen_contention_summary.py` | Summarize selected probes without treating unequal steps as paired speedups. |
| `moe/qwen_cross_layer.py` | Export P4 adjacent-layer conditionals without simulator timing claims. |
| `moe/qwen_cross_layer_plot.py` | Plot chronological held-out cross-layer/token candidate coverage. |
| `moe/qwen_expert_contention.py` | Attribute observed service overlaps, without equating overlap to causality. |
| `moe/qwen_issue_compare.py` | Fail-closed comparison of dependency-only expert issue interventions. |
| `moe/qwen_multirequest.py` | Validate the complete selected dataset before profiling individual requests. |
| `moe/qwen_order_results.py` | Join audited native order/capacity controls with predefined route statistics. |
| `moe/qwen_pattern_metrics.py` | Numerical reductions of audited cache and routing records. |
| `moe/qwen_patterns.py` | Export P1/P2/P3 from the strict existing Qwen parser. |
| `moe/qwen_patterns_compare.py` | Compare audited runs without mixing logical demand and HBF fill traffic. |
| `moe/qwen_patterns_plot.py` | Plot archived numerical statistics; requires matplotlib only for rendering. |
| `moe/qwen_patterns_system_plot.py` | Render audited capacity, per-role, temporal and shuffle-seed comparisons. |
| `moe/qwen_phase_plot.py` | Render phase correlation and coverage from archived P4 statistics. |
| `moe/qwen_physical_audit.py` | Audit physical observability from archived causal Qwen completions. |
| `moe/qwen_plane_load.py` | Conserve actual physical-read heatmap deltas into hierarchical byte loads. |
| `moe/qwen_plane_plot.py` | Plot physical byte loads, without labeling them utilization or queue delay. |
| `moe/qwen_request_transfer.py` | Evaluate fixed expert hotsets on independent requests, in both directions. |
| `moe/qwen_resource_events.py` | Stream native resource diagnostics; distinguish wait work from busy unions. |
| `moe/qwen_transfer_plot.py` | Render request-transfer coverage and preserve individual target variation. |
| `moe/temporal_order.py` | Separate decode order effects from fixed expert popularity on locked samples. |
| `moe/temporal_order_plot.py` | Plot order effects with request intervals, retaining all task/model strata. |
| `moe/three_model_observations.py` | Configuration-checked routing observations, optional Llama text architecture and explicit Top1 pair exclusion. |
| `moe/conditional_observations.py` | Request-level conditional CDFs and phase-matrix correlations on locked samples. |
| `moe/pooled_expert_pairs_plot.py` | Pair concentration bars, pooled CDFs and predeclared physical-layer heatmaps. |
| `moe/qwen_order_plot.py` | Grouped native HBF bars with explicit seed ranges and a route/storage bridge. |
| `moe/conditional_observations_plot.py` | Conditional CDF and phase-correlation plots with aggregation kept explicit. |
| `moe/pooled_conditionals.py` | Task-level conditional matrices to expose request-level finite-sample effects. |
| `moe/hotset_transfer.py` | Two-fold request-held-out task hotsets; no target-decode information in ranks. |
| `moe/hotset_transfer_plot.py` | Grouped held-out hotset coverage, including unfavorable transfer directions. |
| `moe/pair_request_bootstrap.py` | Nonlinear pooled pair-concentration uncertainty on predeclared layers. |
| `moe/phase_length_sensitivity.py` | Equal-length phase matrices vs within-decode temporal controls, per request. |
| `moe/qwen_cache_partition_compare.py` | Audit identical-demand unified vs partitioned native cache experiments. |
| `moe/qwen_order_population.py` | Request-level native order effects over a fixed first-ten-per-task subset. |
| `moe/qwen_partition_projection.py` | Fixed-role partition traffic on all locked requests; native counters audited separately. |
| `moe/qwen_reuse_distance.py` | Exact stack-distance capacity curves from the existing Qwen compiler. |
| `moe/qwen_reuse_plot.py` | Request intervals, counterexamples and exact-LRU capacity sensitivity. |
| `moe/qwen_reuse_results.py` | Reduce exact logical capacity curves and reconcile them with native receipts. |
| `moe/pair_bootstrap_plot.py` | Request-bootstrap intervals for nonlinear pooled pair concentration. |
| `moe/phase_sensitivity_plot.py` | Equal-length cross-phase and within-decode correlations, never timing claims. |
| `moe/cache_partition_plot.py` | Native cache-policy benefits, negative outcomes and stranded data capacity. |
| `moe/cache_policy_population.py` | Combine audited same-budget cache interventions with paired request intervals. |
| `moe/cache_policy_population_plot.py` | Paired-request native policy benefits and costs with all counterexamples. |
| `moe/cache_warmup.py` | Independently replay native policy counters and separate startup, later and per-batch effects. |
| `moe/cache_warmup_plot.py` | Startup/later diagnostic bars retaining all held-out request outcomes. |
| `moe/qwen_order_population_plot.py` | Native order effects over thirty fixed requests, with paired request intervals and all dots. |
| `moe/pair_chain_sensitivity.py` | Seed/length sensitivity of finite margin-preserving pair controls, with archived-count reproduction. |
| `moe/pair_chain_plot.py` | Predeclared-layer pair bars with actual finite-chain seed/length ranges. |
| `moe/cache_marginal_value.py` | Per-request logical backing traffic saved per added cache byte, separated by weight role. |
| `moe/native_source_audit.py` | Require current runtime/input/native hashes across every completed matrix; disclose changed non-runtime report snapshots. |
| `moe/phase_window_reliability.py` | Same-size chronological/random actual-transition split diagnostic with disjoint pair indices. |
| `moe/order_seed_sensitivity.py` | Additional exact logical shuffle seeds over all90 requests, averaging within request and reconciling archived native counters. |
| `moe/depth_capacity_sensitivity.py` | Fixed held-out9 depth32 logical reuse-distance capacity diagnostic. |
| `moe/depth_capacity_results.py` | Join depth32 native audits and exact logical counters, keeping single-request timing scope explicit. |
| `moe/depth_capacity_plot.py` | Logical depth/capacity bars and single-request native timing, with populations explicitly separated. |
| `moe/conditional_crossfit.py` | Crossfit source/target conditional ranks versus same-budget target popularity on independent requests. |
| `moe/pair_rank_stability.py` | Exact leave-one-request-out pair influence and pair ranks tested on other requests. |
| `moe/request_subset_stability.py` | Random-subset and fixed-prefix sensitivity within the recorded pool, without claiming sample sufficiency. |
| `moe/research_validation_plot.py` | Conditional/pair held-out diagnostics and fixed-pool subset distributions. |
| `moe/phase_support_sensitivity.py` | Stage support overlap and conditional/joint rank sensitivity with all/union/intersection target masks. |
| `moe/phase_hotset_ties.py` | Exact attainable phase hotset-overlap bounds and independent tie-choice expectation, retaining zero-count slots. |
| `moe/phase_validation_plot.py` | Phase support and hotset tie range diagnostics with post-hoc masks explicitly labeled. |
| `moe/phase_label_sensitivity.py` | Random phase labels on original transition/pair records with actual phase lengths; descriptive reference, no calibrated p-value. |
| `moe/conditional_fold_sensitivity.py` | Ten fixed random training partitions and architecture-defined representative layers; all seeds retained, no selection. |

| `moe/hotspot_window_drift.py` | Complete 32-token hotspot windows against pool-preserving full-set shuffle controls. |
| `moe/qwen_layout_audit.py` | Verify address-only contrasts, native page/resource mapping and parent latency distributions. |
| `moe/qwen_layout_pair_impact.py` | Join same-token coactivation, cache-filtered physical sharing and wait/service overlaps. |
| `moe/qwen_prefetch_feasibility.py` | Prefill candidate bytes, finite-capacity LRU displacement and extra backing reads; no deadline claims. |
| `moe/qwen_hbf_impact_figures.py` | Export audited layout/resource/candidate-cost bars and window-drift heatmap. |
