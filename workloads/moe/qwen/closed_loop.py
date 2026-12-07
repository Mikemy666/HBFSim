#!/usr/bin/env python3
"""Run a real-route Qwen depth ablation through ServeLoop and HBFSim."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SERVELOOP_ROOT = Path(os.environ.get("SERVELOOP_ROOT", ROOT.parent / "ServeLoop")).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(SERVELOOP_ROOT))

SCENARIOS = ("all-hbm", "weights-hbf-staged")


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def artifact(path: Path) -> dict:
    data = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def run_scenario(*, output: Path, scenario: str, simulator: Path, system_paths: list[Path],
                 model, requests, router, run_config: dict, cache_bytes: int, chunk_bytes: int,
                 coverage_config: dict | None = None, physical_heatmap_bins: int = 0, resource_events: bool = False, resource_batch: str | None = None, expert_issue: str = "concurrent", issue_batch: str | None = None, nonexpert_cache_bytes: int = 0, expert_layout: str = 'default', observe_hbf_batch: str | None = None, layout_affinity=None) -> dict:
    """Reuse the scheduler, physical remapper, bounded cache and session runtime."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unsupported scenario: {scenario}")
    from hbfsim_client.simulation_session import ResolvedSystemConfig
    from serveloop.engine import ServeLoopEngine
    from serveloop.hbfsim import HbfSimExecutor
    from serveloop.io import run_config_from_dict
    from workloads.moe.qwen.issue_policy import DiagnosticPlacement
    from serveloop.run import derive_placement, hbm_stripe_bytes
    from workloads.moe.qwen.compiler import QwenCompiler, QwenCoverageCompiler

    models = {model.model_id: model}
    system = ResolvedSystemConfig.load(system_paths).resolve(simulator)
    spec = derive_placement(system=system, models=models, preset=(
        "all-hbm" if scenario == "all-hbm" else "weights-hbf-kv-hbm"))
    if scenario == "weights-hbf-staged":
        spec = replace(spec, model_weight_tiers={model.model_id: "hbf_cached_hbm"},
                       hbm_model_cache_bytes=cache_bytes, model_load_chunk_bytes=chunk_bytes)
    placement_type=DiagnosticPlacement
    partition_args={}
    if nonexpert_cache_bytes:
        if scenario!='weights-hbf-staged':raise ValueError('cache partition requires staged scenario alone')
        from workloads.moe.qwen.cache_partition import PartitionedPlacement
        placement_type=PartitionedPlacement
        partition_args['nonexpert_cache_bytes']=nonexpert_cache_bytes
    if expert_layout!='default' or observe_hbf_batch is not None:
        if nonexpert_cache_bytes:raise ValueError('layout control cannot mix partition intervention')
        from workloads.moe.qwen.layout_control import LayoutControlPlacement
        placement_type=LayoutControlPlacement
        partition_args.update(expert_layout=expert_layout,observe_hbf_batch=observe_hbf_batch,layout_affinity=layout_affinity)
    placement = placement_type(**partition_args, issue_mode=expert_issue, issue_batch=issue_batch, models=models, spec=spec, hbf_geometry=system.hbf_geometry,
                                   hbm_stripe_bytes=hbm_stripe_bytes(system), router=router)
    policy, timing, prefetch = run_config_from_dict(run_config)
    compiler_type = QwenCoverageCompiler if coverage_config is not None else QwenCompiler
    compiler = compiler_type(models=models, request_trace=requests, router=router,
                             timing=timing, prefetch_depth=prefetch,
                             **({"config": coverage_config} if coverage_config is not None else {}))
    output.mkdir()
    (output / "batches").mkdir()
    write_json(output / "placement.json", spec.canonical())
    if nonexpert_cache_bytes:
        write_json(output/'cache_partition.json',dict(nonexpert_cache_bytes=nonexpert_cache_bytes,
            expert_cache_bytes=cache_bytes-nonexpert_cache_bytes,total_cache_bytes=cache_bytes,
            metadata='static model object kind; no route lookahead; two disjoint LRUs using existing fill/install/read fences'))

    if hasattr(placement,'layout_records'):
        write_json(output/'expert_layout.json',dict(mode=expert_layout,records=placement.layout_records,
            semantics='equal-size immutable expert extents permuted only; nonexpert addresses,capacity,cache slots and logical demand unchanged'))

    def archive(batch, mapped, completion):
        overhead = mapped.receipt["policy_overhead"]
        fill = overhead["hbf_weight_fill_bytes"]
        if (completion["result"] != "pass"
                or fill != completion["by_target"]["HBF_LOGICAL"]["bytes"]
                or fill != completion["by_target"]["D2D_HBF_TO_HBM"]["bytes"]
                or fill != overhead["hbm_weight_install_bytes"]):
            raise ValueError("native completion or HBF -> D2D -> HBM byte conservation failed")
        directory = output / "batches" / f"{batch.schedule.batch_id:04d}"
        directory.mkdir()
        write_json(directory / "canonical.json", batch.canonical())
        with (directory / "transactions.txt").open("x") as stream:
            stream.write(mapped.begin_line() + "\n")
            stream.writelines(mapped.protocol_payload_chunks())
            stream.write(f"END {mapped.batch_id}\n")
        write_json(directory / "remap.json", dict(mapped.receipt))
        write_json(directory / "completion.json", dict(completion))
        print(f"{scenario}: batch {batch.schedule.batch_id} finished at "
              f"{completion['blocking_finish_ns'] / 1e6:.3f} ms", flush=True)

    executor = HbfSimExecutor(simulator_path=simulator, system_config_paths=system_paths,
                              placement=placement, on_batch_completed=archive,
                              hbf_physical_heatmap=(output / "physical_heatmap.jsonl"
                                  if physical_heatmap_bins else None),
                              hbf_physical_heatmap_bins=physical_heatmap_bins,
                              hbf_resource_events=output / "resource_events.jsonl" if resource_events else None,
                              hbf_resource_batch=resource_batch)
    try:
        result = ServeLoopEngine(models=models, request_trace=requests, compiler=compiler,
                                 executor=executor, policy=policy).run()
    finally:
        executor.close()
    experiment = {"schema": "hbfsim.qwen_closed_loop.v1", "scenario": scenario,
                  "scope": "depth ablation; modeled service timings; not full-model TPOT",
                  "serveloop": result, "final_execution": executor.final_receipt()}
    write_json(output / "result.json", experiment)
    return experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/0.json")
    parser.add_argument("--model-metadata", type=Path, default=ROOT / "data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/metadata")
    parser.add_argument("--layers", type=int, default=2, help="first N layers; fewer than 94 is a depth ablation")
    parser.add_argument("--decode-steps", type=int, default=4, help="decode prefix after the complete prefill")
    parser.add_argument("--route-mode", choices=("real", "fixed", "shuffled"), default="real",
                        help="transform decode routes only; prefill remains unchanged")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--expert-issue", choices=("concurrent", "serial", "miss-only", "window-2", "window-4"), default="concurrent")
    parser.add_argument("--issue-batch", help="batch for issue diagnostic and expert completion observation")
    parser.add_argument("--resource-batch", help="native batch ID to trace; 0 prefill, 1 first decode")
    parser.add_argument("--resource-events", action="store_true", help="opt-in full HBF resource spans; small probes only")
    parser.add_argument("--physical-heatmap-bins", type=int, default=0,
                        help="opt-in physical HBF address heatmap; staged scenario only")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--system", type=Path, default=ROOT / "configs/systems/server-hbm128-hbf512.cfg")
    parser.add_argument("--overlay", type=Path, action="append", default=[])
    parser.add_argument("--simulator", type=Path, default=ROOT / "build/hbfsim")
    parser.add_argument("--cache-bytes", type=int, default=4 * 1024**3, help="bounded HBM weight cache; staged case only")
    parser.add_argument("--chunk-bytes", type=int, default=1024**2, help="existing LRU cache slot/load granularity")
    parser.add_argument('--nonexpert-cache-bytes',type=int,default=0,
                        help='0: unified LRU; positive: fixed non-expert pool inside the SAME total cache budget')
    parser.add_argument("--peak-tflops", type=float, default=None, help="default: ServeLoop DEFAULT_PEAK_TFLOPS (989)")
    parser.add_argument("--efficiency", type=float, default=None, help="default: ServeLoop DEFAULT_EFFICIENCY (0.6)")
    parser.add_argument("--activation-coverage", choices=("off", "model-derived"), default="off",
                        help="modeled external activation traffic; no measured GPU cache or kernel timing")
    parser.add_argument("--out", type=Path, default=None, help="output directory; refuses existing results")
    parser.add_argument('--expert-layout',choices=['default','expert-interleaved','prefill-affinity'],default='default')
    parser.add_argument('--layout-profile',type=Path,help='separate training request; only its prefill fits the static affinity control')
    parser.add_argument('--observe-hbf-batch',help='retain HBF parent arrival/start/finish for one batch or * for all')
    args = parser.parse_args(argv)
    if (args.expert_layout=='prefill-affinity') != (args.layout_profile is not None):
        parser.error('prefill-affinity alone requires layout-profile')
    if args.layout_profile is not None and args.layout_profile.resolve()==args.input.resolve():
        parser.error('layout training request must differ from evaluation request')
    if args.observe_hbf_batch is not None and args.observe_hbf_batch not in {'*',*(str(i) for i in range(args.decode_steps+1))}:
        parser.error('observe-hbf-batch must identify a simulated batch or *')
    if (args.expert_layout!='default' or args.observe_hbf_batch is not None) and (args.scenarios!=['weights-hbf-staged'] or args.nonexpert_cache_bytes):
        parser.error('layout/parent observation control requires staged unified cache alone')
    if args.nonexpert_cache_bytes and (args.scenarios!=['weights-hbf-staged']
            or not 0<args.nonexpert_cache_bytes<args.cache_bytes
            or args.nonexpert_cache_bytes % args.chunk_bytes):
        parser.error('non-expert partition requires staged scenario and positive whole-slot pools within total cache')
    if not (SERVELOOP_ROOT / "serveloop/__init__.py").is_file():
        parser.error(f"ServeLoop checkout missing: {SERVELOOP_ROOT}; set SERVELOOP_ROOT")
    if args.expert_issue != "concurrent" and args.issue_batch is None:
        parser.error("serial issue requires issue-batch")
    if args.issue_batch is not None and args.issue_batch not in {str(i) for i in range(1,args.decode_steps+1)}:
        parser.error("issue-batch must identify a decode batch")
    if args.resource_batch is not None:
        if not args.resource_events:
            parser.error("resource-batch requires resource-events")
        if args.resource_batch not in {str(i) for i in range(args.decode_steps + 1)}:
            parser.error("resource-batch must identify a simulated batch")
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("scenarios must be unique")
    if args.physical_heatmap_bins < 0 or (args.physical_heatmap_bins and args.scenarios != ["weights-hbf-staged"]):
        parser.error("physical heatmap requires nonnegative bins and staged scenario alone")
    from hbfsim.runner import prepare_output_directory
    from serveloop.io import run_config_from_dict
    from serveloop.run import DEFAULT_PEAK_TFLOPS, DEFAULT_EFFICIENCY, default_run_config
    from workloads.moe.qwen.adapter import build_model, build_traces
    from workloads.moe.qwen.model_bytes import load_model_audit
    from workloads.moe.qwen.routing import parse_routing
    from reports.moe.qwen_summary import write_summary

    audit = load_model_audit(args.model_metadata)
    config = json.loads((args.model_metadata / "config.json").read_text())
    index = json.loads((args.model_metadata / "model.safetensors.index.json").read_text())
    model = build_model(config, index, audit, layers=args.layers)
    layout_affinity=None
    if args.layout_profile is not None:
        from workloads.moe.qwen.layout_control import prefill_affinity
        layout_affinity=prefill_affinity(args.layout_profile,layers=args.layers,experts=config['num_experts'],total_layers=config['num_hidden_layers'])
    sample = parse_routing(args.input, request_id="sample_0", num_layers=config["num_hidden_layers"],
                           num_experts=config["num_experts"], top_k=config["num_experts_per_tok"])
    from workloads.moe.qwen.route_transform import transform
    # Shuffle only the simulated prefix, so each comparison preserves its multiset.
    sample = replace(sample, records=tuple(r for r in sample.records
                     if r.phase == "prefill" or r.phase_token_index < args.decode_steps))
    sample = transform(sample, args.route_mode, args.seed)
    requests, router = build_traces(sample, model, decode_steps=args.decode_steps)
    run_config = default_run_config(timing="roofline", prefetch_depth=0,
                                    peak_tflops=DEFAULT_PEAK_TFLOPS if args.peak_tflops is None else args.peak_tflops,
                                    efficiency=DEFAULT_EFFICIENCY if args.efficiency is None else args.efficiency)
    # A single prefill batch preserves the dataset's phase boundary and avoids
    # accidentally changing expert reuse through a different chunking policy.
    run_config["scheduler"].update(max_batch_requests=1, max_batch_tokens=sample.prefill_tokens,
                                    prefill_chunk_tokens=sample.prefill_tokens)
    run_config_from_dict(run_config)
    output = prepare_output_directory(args.out, "experiment-3c")
    inputs = output / "inputs"
    inputs.mkdir()
    for name, value in (("model", model.canonical()), ("requests", requests.canonical()),
                        ("router", router.canonical()), ("run_config", run_config), ("model_audit", audit)):
        write_json(inputs / f"{name}.json", value)
    paths = [args.system.resolve(), *(path.resolve() for path in args.overlay)]
    sources = [*sorted((ROOT / "workloads/moe/qwen").glob("*.py")),
               *sorted((ROOT / "reports/moe").glob("*.py")),
               *sorted((SERVELOOP_ROOT / "serveloop").glob("*.py")),
               *sorted((ROOT / "hbfsim_client").glob("*.py"))]
    write_json(output / "workflow.json", {
        "argv": [sys.executable, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)],
        "cwd": str(Path.cwd()), "raw_source": artifact(args.input),
        "simulator": artifact(args.simulator), "system_configs": [artifact(path) for path in paths],
        "source_modules": [artifact(path) for path in sources],
        "scenarios": args.scenarios, "original_layers": sample.num_layers, "simulated_layers": args.layers,
        "activation_coverage": args.activation_coverage,
        "route_mode": args.route_mode, "seed": args.seed,
        "nonexpert_cache_bytes": args.nonexpert_cache_bytes,
        "expert_layout": args.expert_layout, "observe_hbf_batch": args.observe_hbf_batch,
        "layout_profile": None if args.layout_profile is None else artifact(args.layout_profile),
        "physical_heatmap_bins": args.physical_heatmap_bins,
        "expert_issue": args.expert_issue, "issue_batch": args.issue_batch,
        "resource_events": args.resource_events, "resource_batch": args.resource_batch,
        "prefill_tokens": sample.prefill_tokens, "decode_steps": args.decode_steps,
        "assumptions": {
            "compute": "ServeLoop roofline; default H100 SXM BF16 peak reference; not measured FP8 kernels",
            "depth": "retained layers plus embedding/final norm/head; omitted layers have no timing; no full-model TPOT",
            "kv": "BF16; old prefix read once per layer; current KV stays local until post-router publication",
            "embedding": "missing real token IDs; explicit ServeLoop SHA256 surrogate rows",
            "traffic": "weights once per batch/layer/unique expert; packed 4KiB objects including padding",
            "timing": "coarse attention/router then expert FFN; no oracle expert prefetch; prefetch_depth=0",
            "staging": "all weights HBF-backed; bounded chunk LRU; HBF -> D2D -> HBM write -> HBM read",
            "not_modeled": "dequantization, launch overhead, TP/EP communication, real GPU operator timing",
            "activation_coverage": ("none" if args.activation_coverage == "off"
                                    else "ServeLoop model-derived external tensor footprints; 16-bit activations, fused kernels, no measured GPU cache"),
        },
    })
    for scenario in args.scenarios:
        run_scenario(output=output / scenario, scenario=scenario, simulator=args.simulator.resolve(),
                     system_paths=paths, model=model, requests=requests, router=router, run_config=run_config,
                     cache_bytes=args.cache_bytes, chunk_bytes=args.chunk_bytes,
                     coverage_config=config if args.activation_coverage == "model-derived" else None,
                     physical_heatmap_bins=args.physical_heatmap_bins, resource_events=args.resource_events, resource_batch=args.resource_batch, expert_issue=args.expert_issue, issue_batch=args.issue_batch, nonexpert_cache_bytes=args.nonexpert_cache_bytes, expert_layout=args.expert_layout, observe_hbf_batch=args.observe_hbf_batch, layout_affinity=layout_affinity)
    write_summary(output)
    print(output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
