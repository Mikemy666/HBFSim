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
