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
  --input data/moe/raw/0.json \
  --model-metadata data/moe/raw/qwen3_235b_fp8_metadata \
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
