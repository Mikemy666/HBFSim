# Workload catalog

> Status: Current
> Last reviewed: 2026-09-29

Workload code produces and inspects the memory-access traces that the
reference runner replays. It never changes physical timing or picks a result:
a trace is a list of accesses, and the simulator decides what they cost.

| Module | Responsibility |
| --- | --- |
| `synthetic/generate.py` | Deterministic sequential, random, strided and hotspot traces with explicit read/write mixes and semantic labels |
| `moe/toy/generate_toy_moe_trace.py` | Deterministic expert routing, fixed expert addresses and trace validation |
| `moe/toy/toy_moe_experiment.py` | Archive a validated MoE trace and replay identical inputs under reference placements |
| `moe/qwen/routing.py` | Parse and validate the real Qwen request JSON without modifying input; preserve source locations |
| `moe/qwen/model_bytes.py` | Audit FP8 expert matrices and FP32 scale storage against pinned config/index/header snapshots |
| `moe/qwen/inspect_routing.py` | Export routing CSV, expert counts, source metadata and byte accounting; no memory simulation |
| `moe/qwen/adapter.py` | Convert audited Qwen tensor identities/bytes and real routing into ServeLoop model/request/router contracts |
| `moe/qwen/compiler.py` | Add coarse KV producer dependencies to the existing ServeLoop compiler |
| `moe/qwen/closed_loop.py` | Run a depth ablation with real prefill/decode routes, compute barriers, KV growth and bounded HBF-to-HBM staging |
| `trace_analysis.py` | Spans, locality, reuse distance and size distributions of any trace, including TiB-scale span traces counted by interval |
| `quality.py` | Fail-closed qualification of a trace against declared footprint, span-inflation, reuse and working-set expectations |

```bash
python3 workloads/synthetic/generate.py --output out/hot.trace --pattern hotspot \
  --pages 700 --ops 20000 --read-percent 0 --hot-page-percent 10 --hot-access-percent 90 --seed 1
python3 workloads/trace_analysis.py out/hot.trace
python3 -m hbfsim run --system 4hbm-4hbf --policy none --overlay endurance-regime-scaled \
  --trace out/hot.trace --scenarios all-hbf
```

The trace format is documented in [Extending HBFSim](../docs/guides/extending.md#2-workloads)
and the [workload replay guide](../docs/guides/workload-replay.md); the
[design-space recipes](../docs/guides/design-space.md) show which workload
fits which question. Real LLM-serving traffic, with continuous batching and
paged KV caches, comes from [ServeLoop](../docs/guides/serveloop.md), which
drives the engine directly instead of writing a trace.

## MoE experiments

MoE workload code lives in `moe/`, summary exporters in `reports/moe/`, tests
in `tests/python/moe/`, and records in `docs/experiments/moe/`.
The synthetic Experiment 3B scripts live in `moe/toy/`.

```bash
python3 workloads/moe/toy/generate_toy_moe_trace.py --output out/moe_toy.trace
python3 workloads/moe/toy/generate_toy_moe_trace.py --validate-only
python3 workloads/moe/toy/toy_moe_experiment.py --trace out/moe_toy.trace
```

The generator refuses existing output files; use `--validate-only` for the
input already generated, or choose a new `--output` path. Replay creates a
fresh result directory. The [Experiment 3B record](../docs/experiments/moe/experiment_3b.md)
defines the synthetic workload, metrics and limitations.

Real routing samples are kept locally under `data/moe/raw/`; normalized
routing tables belong under `data/moe/processed/`. Dataset contents are ignored
by Git; only directory placeholders are tracked. Parsers must treat raw samples
as inputs and write their results separately. Generated memory traces,
simulation results and plots belong under `out/`.

Inspect the locally downloaded Qwen request using official metadata snapshots:

```bash
python3 workloads/moe/qwen/inspect_routing.py \
  --input data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/0.json \
  --model-metadata data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/metadata \
  --out data/moe/processed/qwen3_abstract_algebra_0
```

The metadata directory contains `config.json`, `model.safetensors.index.json`,
`first_shard.header.json`, `source.json` and `header_source.json`. The source
manifests record immutable model URLs, SHA-256, byte sizes and the shard-header
byte range; no model weight payload is needed. Inspection checks their hashes
before use and refuses existing output directories. Output includes `routing.csv`,
`expert_counts.csv`, `routing_metadata.json` and `model_bytes.json`.

The parser identifies the first entry as prefill and subsequent entries as
decode according to the dataset card. It preserves the expert selection order
without treating it as GPU load order. Every JSON layer must match the all-MoE
model configuration; null/missing layers and duplicate keys fail explicitly.
FP8 expert tensors and FP32 scales are checked in the sampled shard header;
shapes of uninspected shards are not claimed verified. Packed-expert and
separate-tensor page alignment are reported as alternative logical layouts,
not measured GPU accesses. BF16 KV precision is a separately labeled assumption.

Run the first two layers through complete prefill and four decode iterations:

```bash
python3 workloads/moe/qwen/closed_loop.py
```

The companion ServeLoop checkout defaults to `../ServeLoop`; `SERVELOOP_ROOT`
selects another checkout. `--help` lists the layer/decode prefix, timing,
cache capacity, system/overlay and output controls. Compute reuses ServeLoop's
989 TFLOP/s and 0.6 efficiency defaults as an assumed reference; it is not
FP8 kernel calibration. Both scenarios share the same model and routes:
`all-hbm` and `weights-hbf-staged` (all weights HBF-backed, a bounded 4 GiB
HBM chunk cache, KV in HBM). The existing LRU implementation uses 1 MiB
load slots; this is a logical staging policy, not a measured GPU cache.
完成仿真后，可以查看第一个 Decode Token 的第 0 层：

```bash
python3 reports/moe/qwen_layer_ledger.py out/EXPERIMENT_3C_RUN \
  --out out/EXPERIMENT_3C_LAYER_LEDGER
```

账本会核对原始路由、归档模型与编译后的依赖关系，并注明 QKV、Router、专家
计算的时间估计。中间张量流量可选择使用 ServeLoop 已有的模型推导方案：

```bash
python3 workloads/moe/qwen/closed_loop.py --activation-coverage model-derived \
  --out out/NEW_QWEN_COVERAGE_RUN
```

这个方案假设 16 位中间张量、融合 Attention 与专家算子，不包含实测 GPU 缓存命中率。
未加该参数时，中间张量 HBM 流量在账本里记为“未知”；两种口径应使用不同结果目录。
Output includes `inputs/`, `workflow.json`, per-scenario `result.json`,
per-batch canonical DAG/wire transactions/completions and `comparison.csv`.
The [Experiment 3C record](../docs/experiments/moe/experiment_3c.md) describes
the scope and metrics. Reducing model depth also reduces compute and capacity;
these timings cannot be presented as full Qwen TPOT.

## MoE research modules

| File | Responsibility |
| --- | --- |
| `moe/analysis/expert_pairs.py` | Coactivation controls with explicit token degrees and expert marginals. |
| `moe/analysis/routing_audit.py` | Strict structural audit; null layers are reported, never renumbered. |
| `moe/analysis/temporal_order.py` | Finite-population permutation controls; never pair tokens across requests. |
| `moe/qwen/cross_layer.py` | Adjacent-layer activation conditionals and chronological held-out coverage. |
| `moe/qwen/fetch_routing_set.py` | Fetch only explicitly selected routing JSON at an immutable dataset revision. |
| `moe/qwen/issue_policy.py` | Diagnostic issue-order interventions after cache placement is resolved. |
| `moe/qwen/order_validation.py` | Run a locked independent-request order matrix through the existing pipeline. |
| `moe/qwen/patterns.py` | Phase-separated routing statistics; no storage timing assumptions. |
| `moe/qwen/patterns_sweep.py` | Execute the declared capacity and controlled-route matrix, archiving logs. |
| `moe/qwen/phase_similarity.py` | Prefill-only rankings evaluated on decode; no future data in candidates. |
| `moe/qwen/route_transform.py` | Controlled routes preserve phases and move only whole decode expert sets. |
| `moe/analysis/conditionals.py` | Activation conditionals with explicit row mass and zero-row conventions. |
| `moe/analysis/hotsets.py` | Deterministic hotset ranks and held-out coverage with explicit ties. |
| `moe/analysis/reuse_distance.py` | Exact chunk LRU stack distance, independent of cache capacity and timing. |
| `moe/qwen/cache_partition.py` | Fixed-budget expert/non-expert partition using existing native cache fills. |
| `moe/qwen/partition_sweep.py` | Execute a fixed-budget role-partition matrix with archived exact commands. |

| `moe/qwen/layout_control.py` | Equal-extent expert address interventions with separate-request Prefill affinity training. |
| `moe/qwen/layout_sweep.py` | Locked native layout matrix with commands and runtime source/binary archive. |
| `moe/qwen/physical_layout.py` | Dense zero-origin image plane projection, valid only before HBF writes/remapping. |
