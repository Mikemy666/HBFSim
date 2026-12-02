"""Export per-iteration Qwen ablation metrics from archived execution evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def write_summary(root: Path) -> Path:
    """Batch latency is a critical-path duration, not per-request P95 latency."""
    workflow = json.loads((root / "workflow.json").read_text())
    rows = []
    for scenario in workflow["scenarios"]:
        result = json.loads((root / scenario / "result.json").read_text())
        for batch in result["serveloop"]["batches"]:
            identifier = batch["schedule"]["batch_id"]
            directory = root / scenario / "batches" / f"{identifier:04d}"
            canonical = json.loads((directory / "canonical.json").read_text())
            completion = json.loads((directory / "completion.json").read_text())
            remap = json.loads((directory / "remap.json").read_text())
            ops = canonical["operations"]
            elapsed = completion["blocking_finish_ns"] - completion["batch_origin_ns"]
            overhead = remap["policy_overhead"]
            cache = remap["state_after"]["weight_cache"]
            hbf_reads = completion["transaction_latency_by_target"]["HBF_LOGICAL"]["read"]
            slices = canonical["schedule"]["slices"]
            if len(slices) != 1 or elapsed <= 0:
                raise ValueError("summary requires one request per batch and positive elapsed time")
            reads = [op for op in ops if op["op"] == "R"]
            activation_reads = sum(op["bytes"] for op in ops if op["role"] == "activation_coverage/R")
            activation_writes = sum(op["bytes"] for op in ops if op["role"] == "activation_coverage/W")
            rows.append({
                "scenario": scenario, "batch": identifier, "phase": slices[0]["phase"],
                "context_before": slices[0]["context_tokens_before"],
                "input_tokens": slices[0]["token_count"], "batch_latency_ns": elapsed,
                "logical_read_operations": len(reads), "logical_read_bytes": sum(op["bytes"] for op in reads),
                "expert_read_bytes": sum(op["bytes"] for op in reads if op["role"] == "moe/routed_expert_weights"),
                "kv_read_bytes": sum(op["bytes"] for op in reads if op["role"] == "attention/kv_read"),
                "kv_write_bytes": sum(op["bytes"] for op in ops if op["role"] == "attention/kv_write"),
                "modeled_activation_read_bytes": activation_reads,
                "modeled_activation_write_bytes": activation_writes,
                "compute_duration_sum_ns": sum(op["duration_ns"] for op in ops),
                "hbf_weight_fill_bytes": overhead["hbf_weight_fill_bytes"],
                "d2d_hbf_to_hbm_bytes": completion["by_target"]["D2D_HBF_TO_HBM"]["bytes"],
                "hbm_weight_install_bytes": overhead["hbm_weight_install_bytes"],
                "weight_cache_hit_bytes": 0 if cache is None else cache["batch_counters"].get("hit_bytes", 0),
                "hbf_parent_read_transactions": hbf_reads["transactions"],
                "hbf_parent_mean_latency_ns": hbf_reads["mean_latency_ns"],
                "hbf_effective_logical_GBps": hbf_reads["effective_logical_GBps"],
            })
    destination = root / "comparison.csv"
    with destination.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return destination
