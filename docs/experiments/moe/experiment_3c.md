# Experiment 3C: Qwen real-route closed-loop baseline

> Status: Experimental
> Last reviewed: 2026-12-02

## Goal and scope

Connect validated Qwen expert choices to named weight objects, causal compute
and memory operations, physical HBF/HBM transactions and archived statistics.
This is the first executable integration baseline. It is not a calibrated
Qwen GPU simulator or a paper-ready end-to-end performance claim.

The default experiment retains layers 0–1 and the first four decode entries.
It executes all 25 prefill tokens of those layers before decode, so KV state is
created by execution. Embedding, final norm and LM head remain in the ablated
model. The other 92 layers contribute no timing or capacity; there is no
extrapolation to the full model. A decode prefix selects what is simulated,
not merely which completed samples are included in the analysis.

## Workload and model evidence

Original input: `data/moe/raw/0.json`, 3,035,165 bytes, SHA-256
`19f09986b8288d1bc09fb356f1df8199f1fbe348c5670a7324a79189f294e149`.
The file contains one prefill entry and 128 decode entries, 94 layers,
128 experts per layer and Top-8 selections. The first-entry phase convention
comes from the dataset description; the JSON has no explicit phases, request
arrival timestamps, token IDs or router probabilities.

Pinned model metadata under `data/moe/raw/qwen3_235b_fp8_metadata/` records
Qwen/Qwen3-235B-A22B-FP8 revision
`39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`. Config, full tensor index and
the first shard's header are digest checked. Actual expert tensor shapes and
dtypes are checked in that header; uninspected shard shapes are derived from
the homogeneous config, not claimed individually verified.

An expert contains three FP8 matrices totaling 18,874,368 bytes and three F32
scale tensors totaling 4,608 bytes. This experiment chooses a packed expert
object, padded to 18,882,560 bytes at 4 KiB alignment. It does not claim that
packing is the GPU's measured layout. Router and LM head storage follows the
config's BF16 quantization exclusions, not the FP8 expert rule. All non-expert
tensor identities must match the index; their shapes and storage are derived
from config and quantization rules rather than verified by downloaded headers.
BF16 KV requires 2,048 bytes per token per layer.

## Code organization and execution path

| File | Responsibility |
| --- | --- |
| [routing.py](../../../workloads/moe/qwen/routing.py) | Strict original-format parser, token/layer identities and source locations |
| [model_bytes.py](../../../workloads/moe/qwen/model_bytes.py) | Expert byte audit against immutable metadata snapshots |
| [inspect_routing.py](../../../workloads/moe/qwen/inspect_routing.py) | Offline full-request routing inspection in `data/moe/processed/` |
| [adapter.py](../../../workloads/moe/qwen/adapter.py) | Audited model objects and ServeLoop request/router contracts |
| [compiler.py](../../../workloads/moe/qwen/compiler.py) | Reuse the ServeLoop compiler, with explicit KV producer dependency correction |
| [closed_loop.py](../../../workloads/moe/qwen/closed_loop.py) | Assemble, execute, conserve transfer bytes and archive evidence |
| [qwen_summary.py](../../../reports/moe/qwen_summary.py) | Read archived batches and export `comparison.csv` |
| [test_qwen_closed_loop.py](../../../tests/python/moe/test_qwen_closed_loop.py) | Model, route, compute/KV DAG and native staging contracts |

`adapter.build_model/build_traces` → `QwenCompiler` →
`ServeLoopPlacement.map_batch` → `HbfSimExecutor` →
`hbfsim_client.SimulationSession.submit` → native `build/hbfsim` →
physical completion → `ServeLoopEngine` schedules the next iteration.
No HBFSim C++ or companion ServeLoop source changes are required.

## Dependencies and compute assumptions

Compute reuses ServeLoop's `RooflineTimingProvider`: the default reference is
989 TFLOP/s with efficiency 0.6. These are the existing H100 SXM BF16 reference
defaults, not measured FP8 kernel performance. The FLOP ledger covers matrix
operations and causal attention; GPU launches, elementwise kernels,
dequantization cost and distributed communication are absent.

Each layer loads attention/router weights and old KV before its coarse
attention/router compute. Selected experts cannot issue before that layer's
`routing_ready` barrier, despite the routes being available offline. The FFN
compute waits for selected weights. New KV writes wait for the local
attention/router producer; the current token's K/V is assumed local during
attention. Existing-prefix reads do not depend on that new write. This is a
coarse conservative producer boundary, not a QKV/attention kernel schedule.
Batch completion joins the tail and all KV writes. `prefetch_depth=0` removes
speculative cross-layer overlap from this baseline.

There is one request at time zero. Full prefill is one batch; its output is
the first emitted token. Four decode iterations therefore require ServeLoop
`output_tokens=5`, processing input token indices 25–28 after prefill indices
0–24. Missing token IDs use ServeLoop's explicitly labeled SHA-256 surrogate
embedding rows. Prefill reads each selected expert once per batch/layer, so
many token activations can share a weight load.

## Simulation setup and reproduction

The default companion checkout is `../ServeLoop`; set `SERVELOOP_ROOT` to
select another checkout. The runner archives hashes of the Python source
modules actually used, the native executable, original input and system configs.

```bash
python3 workloads/moe/qwen/closed_loop.py --help
python3 workloads/moe/qwen/closed_loop.py \
  --out out/experiment-3c-qwen-20261202-closed-loop
```

The recorded command above has already run. Choose a new output path when
repeating it; existing results are protected. Default system:
`configs/systems/server-hbm128-hbf512.cfg`, no overlays.

| Scenario | Weight storage | Weight consumption | KV |
| --- | --- | --- | --- |
| `all-hbm` | Preinstalled HBM objects | HBM reads | Incrementally allocated HBM blocks |
| `weights-hbf-staged` | Preinstalled HBF logical objects | Bounded 4 GiB HBM cache; 1 MiB chunk slots | Incrementally allocated HBM blocks |

Staging reuses ServeLoop's existing address-based chunk LRU. Every miss issues
HBF read → per-stack D2D link transfer → HBM installation → HBM consumer read.
Slot replacement waits for previous readers. No new cache optimization is
implemented. All weights, including embedding/head, use this policy; cache
hit/fill bytes must not be interpreted as expert-only traffic. The HBF flash
mapping is preinstalled; initial model loading is excluded. Cache state starts
cold and persists across prefill and decode. HBM cache, KV and runtime reserve
have separate finite capacity accounting.

Run inputs live in `inputs/`; each scenario has `placement.json`, `result.json`
and `batches/0000/…` containing canonical operations, wire transactions, remap
receipt and native completion. Original datasets remain in `data/moe/raw/`.

## Actual simulation results

Recorded directory: `out/experiment-3c-qwen-20261202-closed-loop`.
Both scenarios completed five iterations without preemption. These are modeled
durations for the two-layer ablation, including its embedding/head:

| Scenario | Prefill batch ms | Mean decode iteration ms | Total simulated duration ms |
| --- | ---: | ---: | ---: |
| `all-hbm` | 0.626650 | 0.224187 | 1.523396 |
| `weights-hbf-staged` | 4.459495 | 0.338311 | 5.812740 |

In the staged run, the four decode iterations loaded 160.0742, 127.0547,
91.0391 and 145.0625 MiB from HBF respectively. HBM cache hits occurred after
prefill. These observations establish execution and reuse under the stated
policy; they do not establish optimal cache size, a GPU bottleneck or full-model
performance. A single request and four decode iterations do not characterize a
population tail latency.

`comparison.csv` provides one row per iteration: context, input tokens, critical
path latency, logical read operation/byte counts, expert/KV traffic, compute
duration sum, HBF fills, D2D bytes, HBM installs and cache hits. Logical read
operations describe whole semantic objects, not 4 KiB NAND reads. Native HBF
parent-transaction mean latency and effective bandwidth are copied from the
native receipt; parent extents depend on chunking. P95 is not available in that
aggregate receipt and is not invented. These metrics are not directly
comparable to Experiment 3B's open-loop 4 KiB request latencies. The CSV avoids
presenting the native scheduler's ablated TTFT/TPOT fields as full Qwen results.

第一个 Decode Token 的第 0 层可以单独核对：

```bash
python3 reports/moe/qwen_layer_ledger.py \
  out/experiment-3c-qwen-20261202-closed-loop \
  --out out/experiment-3c-layer0-decode0-ledger
```

生成的 `ledger.json` 与 `ledger.md` 会核对原始路由、8 个选中专家的权重、
模型字节数、Prefill 写入的 KV，以及计算和访存之间的依赖。这个 Token 的第 0 层
读取 Attention 权重 71,340,032 字节、已有 KV 51,200 字节、Router 权重
1,048,576 字节和专家权重 151,060,480 字节，并写入 2,048 字节的新 KV。
路由就绪前和专家阶段的计算屏障分别是 243.524 ns、508.915 ns；这些数字来自
假定的计算吞吐率，并非实测 GPU 算子时间。基础方案将中间张量流量明确记为未知。

可以另外运行已有 ServeLoop 规则推导的中间张量访存方案：

```bash
python3 workloads/moe/qwen/closed_loop.py --activation-coverage model-derived \
  --out out/experiment-3c-qwen-20261202-operator-order
python3 reports/moe/qwen_layer_ledger.py \
  out/experiment-3c-qwen-20261202-operator-order \
  --out out/experiment-3c-layer0-operator-ledger-final-zh
```

该方案已实际完成两种权重放置场景。第一个 Decode 批次，两层合计新增模型推导的
HBM 中间张量读取 994,200 字节、写入 1,584,512 字节；第 0 层分别包含
Attention/QKV 中间张量 205,320 字节、Router 结果和中间张量 9,280 字节、
专家中间张量 426,048 字节。它假设 16 位中间张量、融合 Attention 和专家
算子，并按每个算子声明的张量读写计费；没有实测 GPU 缓存命中与指令重复访问。

逐算子账本还会核对主要输出张量的字节数，以及每个算子的“输入读完成 → 假定计算
完成 → 输出写入”依赖。原先将计算时间集中在层级屏障，可能让输出写入过早；当前
把相同的理论计算时间分配到 QKV、Attention、输出投影、Router 和专家矩阵乘的
算子屏障。其他算子暂按零计算时间处理。这是执行次序修正，不是实测算子时间。

同一条路由的第一个 Decode 批次，对比结果如下。时间是批次关键路径，不是单次
访存延迟；基础方案的中间张量流量未知。

| 权重放置 | 基础方案 ms | 模型推导流量 ms | 增量 ms | 新增 HBM 中间张量读/写 |
| --- | ---: | ---: | ---: | ---: |
| `all-hbm` | 0.224189 | 0.227777 | 0.003588 | 994,200 / 1,584,512 B |
| `weights-hbf-staged` | 0.361135 | 0.364724 | 0.003589 | 994,200 / 1,584,512 B |

数据分别来自基础方案与本次方案的 `comparison.csv`。HBF 场景仍读取同样的
选中专家权重；这组增量只代表当前模型假设下增加 HBM 中间张量访问和修正依赖
后的结果，不能用于估计真实 GPU 的误差。

## Validation

Eight new tests cover byte accounting/BF16 exclusions, invalid tensor coverage,
decode prefix boundaries and ordering, selected experts, KV producer DAG
dependencies, prefill expert deduplication, compute parameter sensitivity and
native execution of both placements. The native synthetic fixture checks
growing KV context, source immutability, cache reuse, released KV allocations,
and byte conservation across HBF reads, D2D and HBM installs. Archived wire
edges additionally verify the HBF → D2D → installation → consumer chain.
Synthetic test fixtures are not empirical model evidence.

```bash
cmake -S . -B build
ctest --test-dir build -R '^(qwen_.*|toy_moe_.*|project_structure_contract|serveloop_frontend_contracts)$' --output-on-failure
```

The Qwen closed-loop contract uses the native `hbfsim` transaction executable,
and carries the existing `serveloop` label and checkout fixture. The older
`hbfsim-reference` replay executable does not implement the same session CLI.

## 局限与下一步

现在可以核对真实路由、专家权重字节数、KV 增长、HBF 到 HBM 的搬运以及仿真完成
反馈；首个 Decode 的第 0 层还有逐算子读写和关键张量大小账本。
中间张量方案提供一组可重复的访存敏感性假设，并非 GPU 缓存或算子执行实测。
实际 FP8 算子耗时、张量分块地址、指令重复访问、张量并行和专家并行通信仍需
进一步建模和校准。当前逐算子屏障的时间按理论 FLOPs 分配；要研究真实的计算访存
重叠，需要测量 GPU 算子时间与张量生产、消费顺序，并校准 HBM 请求次数。

下一步为 Qwen FP8 形状采集匹配的算子计时与访存数据，替换理论时间和张量访存
假设。随后扩大层数和 Decode 长度，核查容量并观察各 HBF 设备
的排队与冲突。完整 Qwen 路由专家权重约需 211.6 GiB，超过默认系统的
128 GiB HBM：完整层数的 `all-hbm` 对照需要明确选用另一种容量或拓扑，
不能悄悄增加容量，也不能把省略的层当作零耗时。
