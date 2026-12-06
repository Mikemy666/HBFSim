#!/usr/bin/env python3
"""Validate every archived Qwen layer/token against the original routing file."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from workloads.moe.qwen.routing import parse_routing
from hbfsim_client.simulation_session import ResolvedSystemConfig


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def audit_run(run: Path, raw: Path) -> dict:
    workflow = read(run / "workflow.json")
    system_configs = workflow["system_configs"]
    if len(system_configs) != 1:
        raise ValueError("scale audit currently requires one archived system config")
    system = Path(system_configs[0]["path"])
    payload = system.read_bytes()
    if hashlib.sha256(payload).hexdigest() != system_configs[0]["sha256"]:
        raise ValueError("system config changed since the run")
    simulator = Path(workflow["simulator"]["path"])
    if hashlib.sha256(simulator.read_bytes()).hexdigest() != workflow["simulator"]["sha256"]:
        raise ValueError("simulator binary changed since the run")
    system_geometry = ResolvedSystemConfig.load([system]).resolve(simulator)
    hbm_capacity = system_geometry.hbm_capacity_bytes
    hbf_capacity = system_geometry.logical_hbf_capacity_bytes
    model = read(run / "inputs/model.json")
    request = read(run / "inputs/requests.json")["requests"]
    if len(request) != 1 or not workflow["scenarios"]:
        raise ValueError("scale audit requires one request and at least one scenario")
    request_id = request[0]["request_id"]
    sample = parse_routing(raw, request_id=request_id,
                           num_layers=workflow["original_layers"],
                           num_experts=len(model["layers"][0]["expert_weight_bytes"]),
                           top_k=model["layers"][0]["top_k"])
    if hashlib.sha256(raw.read_bytes()).hexdigest() != workflow["raw_source"]["sha256"]:
        raise ValueError("raw routing input changed")
    if workflow.get("route_mode", "real") != "real":
        from workloads.moe.qwen.route_transform import transform
        sample = replace(sample, records=tuple(r for r in sample.records
                         if r.phase == "prefill" or r.phase_token_index < workflow["decode_steps"]))
        sample = transform(sample, workflow["route_mode"], workflow["seed"])
    expected = {(row.model_token_index, row.layer_id): tuple(row.expert_ids)
                for row in sample.records if row.layer_id < len(model["layers"])}
    archived = read(run / "inputs/router.json")["decisions"]
    selected = {key: choices for key, choices in expected.items()
                if key[0] < sample.prefill_tokens + workflow["decode_steps"]}
    if {(row["token_index"], row["layer"]): tuple(row["experts"]) for row in archived} != selected:
        raise ValueError("archived router differs from source")

    signatures = []
    scenario_rows = []
    for scenario in workflow["scenarios"]:
        result = read(run / scenario / "result.json")
        if result["serveloop"]["result"] != "pass" or not all(
                result["final_execution"]["placement"]["final_invariants"].values()):
            raise ValueError(f"{scenario}: execution or final capacity invariant failed")
        placement = read(run / scenario / "placement.json")
        if placement["hbm_capacity_bytes"] != hbm_capacity:
            raise ValueError(f"{scenario}: HBM capacity differs from archived system config")
        if scenario == "weights-hbf-staged" and placement["hbf_capacity_bytes"] != hbf_capacity:
            raise ValueError("staged HBF capacity differs from archived system config")
        batch_signatures = []
        kv_reads = []
        kv_writes = []
        for batch in result["serveloop"]["batches"]:
            batch_id = batch["schedule"]["batch_id"]
            if batch["physical_completion"]["result"] != "pass":
                raise ValueError(f"{scenario} batch {batch_id}: physical execution failed")
            overhead = batch["remap"]["policy_overhead"]
            fill = overhead["hbf_weight_fill_bytes"]
            targets = batch["physical_completion"]["by_target"]
            if (fill != targets["HBF_LOGICAL"]["bytes"]
                    or fill != targets["D2D_HBF_TO_HBM"]["bytes"]
                    or fill != overhead["hbm_weight_install_bytes"]):
                raise ValueError(f"{scenario} batch {batch_id}: HBF/D2D/HBM byte conservation failed")
            canonical = read(run / scenario / "batches" / f"{batch_id:04d}" / "canonical.json")
            item = canonical["schedule"]["slices"]
            if len(item) != 1:
                raise ValueError("expected one request per batch")
            item = item[0]
            ops = canonical["operations"]
            audit = canonical["audit"]
            by_id = {op["id"]: op for op in ops}

            def depends(consumer: dict, producer: dict) -> bool:
                pending, visited = list(consumer["dependencies"]), set()
                while pending:
                    identifier = pending.pop()
                    if identifier == producer["id"]:
                        return True
                    if identifier not in visited:
                        visited.add(identifier)
                        pending.extend(by_id[identifier]["dependencies"])
                return False

            route_sig = []
            for layer_id, layer in enumerate(model["layers"]):
                role = lambda name: [op for op in ops if op["role"] == name
                                     and audit[op["id"]].get("layer") == layer_id]
                expert_reads = role("moe/routed_expert_weights")
                actual = tuple(audit[op["id"]]["expert"] for op in expert_reads)
                choices = []
                for token in range(item["token_begin"], item["token_begin"] + item["token_count"]):
                    choices.extend(expected[token, layer_id])
                if set(actual) != set(choices) or len(actual) != len(set(choices)):
                    raise ValueError(f"{scenario} batch {batch_id} layer {layer_id}: wrong experts")
                if any(op["bytes"] != layer["expert_weight_bytes"][audit[op["id"]]["expert"]]
                       for op in expert_reads):
                    raise ValueError("expert read size differs from model")
                old = role("attention/kv_read")
                new = role("attention/kv_write")
                weights = role("attention/weights")
                router_weights = role("moe/router_weights")
                if (len(weights) != 1 or weights[0]["bytes"] != layer["attention_weight_bytes"]
                        or len(router_weights) != 1
                        or router_weights[0]["bytes"] != layer["router_weight_bytes"]):
                    raise ValueError(f"{scenario} batch {batch_id} layer {layer_id}: wrong dense weights")
                old_bytes = sum(op["bytes"] for op in old)
                new_bytes = sum(op["bytes"] for op in new)
                expected_old = (item["context_tokens_before"] * layer["kv_bytes_per_token"]
                                if item["phase"] == "decode" else 0)
                if old_bytes != expected_old or new_bytes != item["token_count"] * layer["kv_bytes_per_token"]:
                    raise ValueError(f"{scenario} batch {batch_id} layer {layer_id}: wrong KV growth")
                if len(new) != 1 or new[0]["offset"] != item["token_begin"] * layer["kv_bytes_per_token"]:
                    raise ValueError(f"{scenario} batch {batch_id} layer {layer_id}: wrong KV append offset")
                kv_reads.append(old_bytes)
                kv_writes.append(new_bytes)
                ready = next(op for op in ops if op["role"] == f"layer/{layer_id}/routing_ready")
                complete = next(op for op in ops if op["role"] == f"layer/{layer_id}/compute")
                if any(not depends(op, ready) for op in (*expert_reads, *new)) or any(
                        not depends(complete, op) for op in expert_reads):
                    raise ValueError(f"{scenario} batch {batch_id} layer {layer_id}: broken dependency")
                if layer_id + 1 < len(model["layers"]):
                    following = next(op for op in ops if op["role"] == "attention/weights"
                                     and audit[op["id"]].get("layer") == layer_id + 1)
                    if not depends(following, complete):
                        raise ValueError("next layer starts before current layer completes")
                route_sig.append((layer_id, actual, old_bytes, new_bytes))
            batch_signatures.append((item["phase"], item["token_begin"], item["token_count"], route_sig))
        signatures.append(batch_signatures)
        scenario_rows.append({"scenario": scenario, "batches": len(batch_signatures),
                              "checked_layer_batches": len(batch_signatures) * len(model["layers"]),
                              "kv_read_bytes": sum(kv_reads), "kv_write_bytes": sum(kv_writes),
                              "hbm_capacity_bytes": placement["hbm_capacity_bytes"],
                              "hbf_capacity_bytes": placement["hbf_capacity_bytes"]})
    if any(signature != signatures[0] for signature in signatures[1:]):
        raise ValueError("scenarios used different routes or KV traffic")
    return {"source_sha256": sample.source_sha256, "layers": len(model["layers"]),
            "decode_steps": workflow["decode_steps"], "scenarios": scenario_rows,
            "checks": "pass"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/0.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit_run(args.run, args.raw)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
