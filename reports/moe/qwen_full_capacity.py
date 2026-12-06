#!/usr/bin/env python3
"""静态核对完整 Qwen 路由、模型对象与当前 HBM/HBF 放置容量。"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, os.environ.get("SERVELOOP_ROOT", str(ROOT.parent / "ServeLoop")))

from hbfsim_client.simulation_session import ResolvedSystemConfig
from serveloop.contracts import ServeLoopError
from serveloop.placement import ServeLoopPlacement
from serveloop.run import derive_placement, hbm_stripe_bytes
from workloads.moe.qwen.adapter import build_model, build_traces
from workloads.moe.qwen.model_bytes import load_model_audit
from workloads.moe.qwen.routing import parse_routing


def inspect(*, raw: Path, metadata: Path, system_path: Path, simulator: Path,
            cache_bytes: int) -> dict:
    audit = load_model_audit(metadata)
    config = json.loads((metadata / "config.json").read_text())
    index = json.loads((metadata / "model.safetensors.index.json").read_text())
    model = build_model(config, index, audit, layers=config["num_hidden_layers"])
    sample = parse_routing(raw, request_id="sample_0", num_layers=config["num_hidden_layers"],
                           num_experts=config["num_experts"], top_k=config["num_experts_per_tok"])
    requests, router = build_traces(sample, model, decode_steps=sample.decode_tokens)
    system = ResolvedSystemConfig.load([system_path]).resolve(simulator)
    models = {model.model_id: model}
    object_bytes = sum(item.bytes for item in model.memory_objects)
    outcomes = []
    for scenario, preset in (("all-hbm", "all-hbm"),
                             ("weights-hbf-staged", "weights-hbf-kv-hbm")):
        spec = derive_placement(system=system, models=models, preset=preset)
        if scenario == "weights-hbf-staged":
            spec = replace(spec, model_weight_tiers={model.model_id: "hbf_cached_hbm"},
                           hbm_model_cache_bytes=cache_bytes, model_load_chunk_bytes=1024**2)
        try:
            placement = ServeLoopPlacement(models=models, spec=spec,
                                           hbf_geometry=system.hbf_geometry,
                                           hbm_stripe_bytes=hbm_stripe_bytes(system), router=router)
        except ServeLoopError as error:
            if "exceed HBM" not in str(error) and "exceed configured HBF" not in str(error):
                raise
            outcomes.append({"scenario": scenario, "fits": False, "reason": str(error),
                             "hbm_capacity_bytes": spec.hbm_capacity_bytes,
                             "hbf_capacity_bytes": spec.hbf_capacity_bytes,
                             "hbm_runtime_reserve_bytes": spec.hbm_runtime_reserve_bytes,
                             "hbm_weight_cache_bytes": spec.hbm_model_cache_bytes,
                             "hbm_available_after_reserve_bytes": spec.hbm_capacity_bytes - spec.hbm_runtime_reserve_bytes,
                             "minimum_weight_shortfall_bytes": max(0, object_bytes -
                                 (spec.hbm_capacity_bytes - spec.hbm_runtime_reserve_bytes))
                             if scenario == "all-hbm" else None})
            continue
        outcomes.append({"scenario": scenario, "fits": True,
                         "hbm_capacity_bytes": spec.hbm_capacity_bytes,
                         "hbf_capacity_bytes": spec.hbf_capacity_bytes,
                         "hbm_runtime_reserve_bytes": spec.hbm_runtime_reserve_bytes,
                         "hbm_weight_cache_bytes": spec.hbm_model_cache_bytes,
                         "hbm_static_bytes": placement.hbm_static_bytes,
                         "hbf_allocation_bytes": placement.hbf_allocation_bytes,
                         "hbm_kv_capacity_bytes": placement.hbm_kv_end - placement.hbm_kv_begin})
    return {"schema": "hbfsim.qwen_full_capacity.v1", "source_sha256": sample.source_sha256,
            "model_id": model.model_id, "layers": model.num_layers,
            "prefill_tokens": sample.prefill_tokens, "decode_steps": sample.decode_tokens,
            "router_decisions": len(router.decisions), "request_count": len(requests.requests),
            "model_object_bytes": object_bytes,
            "model_object_count": len(model.memory_objects), "scenarios": outcomes,
            "scope": "静态输入与放置检查；未运行完整模型仿真"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/0.json")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/metadata")
    parser.add_argument("--system", type=Path, default=ROOT / "configs/systems/server-hbm128-hbf512.cfg")
    parser.add_argument("--simulator", type=Path, default=ROOT / "build/hbfsim")
    parser.add_argument("--cache-bytes", type=int, default=4 * 1024**3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = inspect(raw=args.raw, metadata=args.metadata, system_path=args.system,
                     simulator=args.simulator, cache_bytes=args.cache_bytes)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
