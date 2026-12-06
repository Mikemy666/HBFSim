#!/usr/bin/env python3
"""Qwen model, route, producer dependencies and native staged-execution contracts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from workloads.moe.qwen.closed_loop import artifact, run_scenario, write_json  # noqa: E402
from workloads.moe.qwen.adapter import build_model, build_traces  # noqa: E402
from workloads.moe.qwen.compiler import QwenCompiler, QwenCoverageCompiler  # noqa: E402
from workloads.moe.qwen.model_bytes import audit_model  # noqa: E402
from workloads.moe.qwen.routing import parse_routing  # noqa: E402
from tests.python.moe.test_qwen_model_bytes import model_fixture  # noqa: E402
from tests.python.moe.test_qwen_routing import request_fixture  # noqa: E402
from reports.moe.qwen_summary import write_summary  # noqa: E402
from reports.moe.qwen_layer_ledger import build_ledger, render_markdown  # noqa: E402
from reports.moe.qwen_scale_audit import audit_run  # noqa: E402
from reports.moe.qwen_cache_audit import inspect as inspect_cache  # noqa: E402
from reports.moe.qwen_full_capacity import inspect as inspect_full_capacity  # noqa: E402
from serveloop.contracts import BatchSlice, RooflineTimingProvider, ScheduledBatch  # noqa: E402
from serveloop.run import default_run_config  # noqa: E402

SIMULATOR = ROOT / "build/hbfsim"


def serving_fixture():
    """Synthetic two-layer checkpoint identities, including BF16 exclusions."""
    config, index, header = model_fixture()
    config.update(num_attention_heads=64, vocab_size=256, tie_word_embeddings=False,
                  attention_bias=False, torch_dtype="bfloat16")
    excluded = ["lm_head"]
    non_experts = ["lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"]
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        excluded.extend(f"{prefix}.{name}" for name in (
            "input_layernorm", "post_attention_layernorm", "mlp.gate"))
        non_experts.extend(f"{prefix}.{name}.weight" for name in (
            "input_layernorm", "post_attention_layernorm", "mlp.gate",
            "self_attn.q_norm", "self_attn.k_norm"))
        non_experts.extend(f"{prefix}.self_attn.{name}_proj.{suffix}"
                           for name in ("q", "k", "v", "o")
                           for suffix in ("weight", "weight_scale_inv"))
    config["quantization_config"]["modules_to_not_convert"] = excluded
    index["weight_map"].update({name: "first.safetensors" for name in non_experts})
    return config, index, audit_model(config, index, header)


class QwenClosedLoopTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / "raw.json"
        self.raw.write_text(json.dumps(request_fixture()))
        self.sample = parse_routing(self.raw, request_id="test_0", num_layers=2, num_experts=4, top_k=2)
        self.config, self.index, self.audit = serving_fixture()
        self.model = build_model(self.config, self.index, self.audit, layers=2)
        self.requests, self.router = build_traces(self.sample, self.model, decode_steps=2)

    def compile(self, *, phase="decode", peak=989.0):
        prefill = phase == "prefill"
        scheduled = ScheduledBatch(batch_id=0, model_id=self.model.model_id, not_before_ns=0,
                                   slices=(BatchSlice(request_id="test_0", token_begin=0 if prefill else 2,
                                                      token_count=2 if prefill else 1,
                                                      context_tokens_before=0 if prefill else 2,
                                                      emits_output=True, phase=phase),))
        return QwenCompiler(models={self.model.model_id: self.model}, request_trace=self.requests,
                            router=self.router, timing=RooflineTimingProvider(peak_tflops=peak, efficiency=.6),
                            prefetch_depth=0).compile(scheduled)

    def test_checkpoint_bytes_keep_router_head_and_scales_distinct(self):
        self.assertEqual(self.model.layers[0].expert_weight_bytes, (18882560,) * 4)
        self.assertEqual(self.model.layers[0].router_weight_bytes, 32768)
        self.assertEqual(self.model.embedding_bytes, 2097152)
        self.assertEqual(self.model.lm_head_bytes, 2097152)
        self.assertEqual(self.model.layers[0].attention_weight_bytes, 71340032)
        self.assertEqual(self.model.layers[0].kv_bytes_per_token, 2048)
        self.assertEqual(self.model.layers[0].pre_routing_flops_per_token, 142639104)

    def test_full_model_static_capacity_boundary(self):
        report = inspect_full_capacity(
            raw=ROOT / "data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/0.json",
            metadata=ROOT / "data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/metadata",
            system_path=ROOT / "configs/systems/server-hbm128-hbf512.cfg",
            simulator=SIMULATOR, cache_bytes=4 * 1024**3)
        self.assertEqual(report["layers"], 94)
        self.assertEqual(report["router_decisions"], (25 + 128) * 94)
        self.assertEqual([row["fits"] for row in report["scenarios"]], [False, True])
        self.assertEqual(report["scenarios"][1]["hbf_allocation_bytes"],
                         report["model_object_bytes"])

    def test_bad_quantization_or_unaccounted_tensor_fails(self):
        self.index["weight_map"]["model.layers.0.unexpected.weight"] = "first.safetensors"
        with self.assertRaisesRegex(ValueError, "coverage"):
            build_model(self.config, self.index, self.audit, layers=2)
        self.index["weight_map"].pop("model.layers.0.unexpected.weight")
        self.config["quantization_config"]["modules_to_not_convert"].remove("lm_head")
        with self.assertRaisesRegex(ValueError, "exclusion"):
            build_model(self.config, self.index, self.audit, layers=2)

    def test_window_keeps_prefill_and_does_not_drop_last_decode(self):
        self.assertEqual(self.requests.requests[0].processed_input_tokens, 4)
        self.assertEqual(self.requests.requests[0].output_tokens, 3)
        self.assertEqual(len(self.router.decisions), 8)
        self.assertEqual([row.key for row in self.router.decisions], sorted(row.key for row in self.router.decisions))
        golden = {(0, 0): (3, 1), (0, 1): (1, 0), (1, 0): (0, 2), (1, 1): (2, 3),
                  (2, 0): (2, 1), (2, 1): (3, 0), (3, 0): (0, 3), (3, 1): (1, 2)}
        for row in self.router.decisions:
            self.assertEqual(row.experts, golden[row.token_index, row.layer])
        shallow = build_model(self.config, self.index, self.audit, layers=1)
        request, routes = build_traces(self.sample, shallow, decode_steps=1)
        self.assertEqual(len(routes.decisions), 3)
        self.assertEqual(request.requests[0].output_tokens, 2)
        self.assertTrue(all(row.layer == 0 for row in routes.decisions))

    def test_out_of_range_windows_fail(self):
        for count in (0, 3):
            with self.assertRaises(ValueError):
                build_traces(self.sample, self.model, decode_steps=count)
        for layers in (0, 3):
            with self.assertRaises(ValueError):
                build_model(self.config, self.index, self.audit, layers=layers)

    def test_dependencies_require_router_and_kv_producer_without_cycle(self):
        canonical = self.compile()
        by_role = {op.role: op for op in canonical.operations if op.is_barrier}
        for op in canonical.operations:
            info = canonical.audit[op.id]
            if op.role in ("attention/kv_write", "moe/routed_expert_weights"):
                producer = by_role[f"layer/{info['layer']}/routing_ready"]
                self.assertIn(producer.id, op.dependencies)
                self.assertGreater(producer.duration_ns, 0)
            elif op.role == "attention/kv_read":
                self.assertEqual(op.bytes, 4096)  # two existing BF16 KV tokens
                writers = {item.id for item in canonical.operations if item.role == "attention/kv_write"}
                self.assertTrue(writers.isdisjoint(op.dependencies))
        expert_pairs = [(canonical.audit[op.id]["layer"], canonical.audit[op.id]["expert"])
                        for op in canonical.memory_operations if op.role == "moe/routed_expert_weights"]
        self.assertEqual(expert_pairs, [(0, 1), (0, 2), (1, 0), (1, 3)])
        self.assertEqual(canonical.operations[-1].role, "batch/complete")
        self.assertIn(by_role["layer/0/compute"].id, by_role["layer/1/routing_ready"].dependencies)

    def test_prefill_deduplicates_experts_and_has_no_old_prefix_read(self):
        canonical = self.compile(phase="prefill")
        self.assertFalse(any(op.role == "attention/kv_read" for op in canonical.operations))
        self.assertEqual(sum(op.role == "moe/routed_expert_weights" for op in canonical.operations), 8)
        self.assertEqual(sum(op.bytes for op in canonical.operations if op.role == "attention/kv_write"), 8192)

    def test_compute_knob_changes_duration_not_memory_or_routes(self):
        normal, slower = self.compile(), self.compile(peak=494.5)
        self.assertAlmostEqual(sum(op.duration_ns for op in slower.operations),
                               2 * sum(op.duration_ns for op in normal.operations))
        self.assertEqual(normal.logical_bytes, slower.logical_bytes)
        self.assertEqual(normal.router_trace_sha256, slower.router_trace_sha256)

    def test_model_derived_temporary_traffic_preserves_routing_and_kv(self):
        scheduled = ScheduledBatch(batch_id=1, model_id=self.model.model_id, not_before_ns=0,
                                   slices=(BatchSlice(request_id="test_0", token_begin=2, token_count=1,
                                                      context_tokens_before=2, emits_output=True, phase="decode"),))
        baseline = self.compile()
        covered = QwenCoverageCompiler(
            config=self.config, models={self.model.model_id: self.model},
            request_trace=self.requests, router=self.router,
            timing=RooflineTimingProvider(peak_tflops=989, efficiency=.6),
            prefetch_depth=0).compile(scheduled)
        self.assertEqual(sum(op.bytes for op in baseline.operations
                             if op.role == "attention/kv_read"),
                         sum(op.bytes for op in covered.operations
                             if op.role == "attention/kv_read"))
        self.assertEqual(sum(op.bytes for op in baseline.operations
                             if op.role == "attention/kv_write"),
                         sum(op.bytes for op in covered.operations
                             if op.role == "attention/kv_write"))
        self.assertEqual([covered.audit[op.id]["expert"] for op in covered.operations
                          if op.role == "moe/routed_expert_weights"],
                         [baseline.audit[op.id]["expert"] for op in baseline.operations
                          if op.role == "moe/routed_expert_weights"])
        modeled = [op for op in covered.operations if op.role.startswith("activation_coverage/")]
        self.assertTrue(modeled)
        self.assertEqual({op.object_id for op in modeled}, {f"workspace/{self.model.model_id}"})
        self.assertTrue(any(op.role == "activation_coverage/W" for op in modeled))
        self.assertGreater(covered.logical_bytes, baseline.logical_bytes)
        self.assertEqual(sum(op.duration_ns for op in covered.operations),
                         sum(op.duration_ns for op in baseline.operations))

    def test_model_derived_traffic_runs_through_native_hbm(self):
        config = default_run_config(timing="roofline", peak_tflops=989, efficiency=.6, prefetch_depth=0)
        config["scheduler"].update(max_batch_requests=1, max_batch_tokens=2, prefill_chunk_tokens=2)
        write_json(self.root / "workflow.json", {
            "scenarios": ["all-hbm"], "original_layers": 2,
            "activation_coverage": "model-derived",
            "raw_source": {"sha256": hashlib.sha256(self.raw.read_bytes()).hexdigest()},
        })
        (self.root / "inputs").mkdir()
        for name, value in (("model", self.model.canonical()),
                            ("requests", self.requests.canonical()),
                            ("router", self.router.canonical())):
            write_json(self.root / "inputs" / f"{name}.json", value)
        write_json(self.root / "inputs/model_audit.json", self.audit)
        result = run_scenario(output=self.root / "modeled", scenario="all-hbm", simulator=SIMULATOR,
                              system_paths=[ROOT / "configs/systems/server-hbm128-hbf512.cfg"],
                              model=self.model, requests=self.requests, router=self.router,
                              run_config=config, cache_bytes=512 * 1024**2, chunk_bytes=1024**2,
                              coverage_config=self.config)
        self.assertEqual(result["serveloop"]["result"], "pass")
        batch = result["serveloop"]["batches"][1]
        audit = json.loads((self.root / "modeled/batches/0001/canonical.json").read_text())
        self.assertGreater(sum(op["bytes"] for op in audit["operations"]
                               if op["role"].startswith("activation_coverage/")), 0)
        self.assertEqual(batch["physical_completion"]["by_target"]["HBM"]["bytes"],
                         batch["logical_bytes"])
        ledger = build_ledger(self.root, self.raw, scenario="modeled", batch_id=1, layer_id=0)
        self.assertEqual(ledger["causal_checks"], "pass")
        self.assertEqual([row["simulated"] for row in ledger["rows"]], [True] * 10)
        self.assertGreater(sum(row["bytes"] for row in ledger["rows"]
                               if row["storage"] == "HBM workspace"), 0)
        self.assertTrue(ledger["operator_rows"])
        path = self.root / "modeled/batches/0001/canonical.json"
        original = path.read_text()
        corrupted = json.loads(original)
        for operation in corrupted["operations"]:
            detail = corrupted["audit"][operation["id"]]
            if detail.get("operator") == "router_logits" and operation["op"] == "W":
                operation["bytes"] += 4
                break
        path.write_text(json.dumps(corrupted))
        with self.assertRaisesRegex(ValueError, "tensor output size"):
            build_ledger(self.root, self.raw, scenario="modeled", batch_id=1, layer_id=0)
        path.write_text(original)

    def test_native_closed_loop_staging_and_kv_growth(self):
        config = default_run_config(timing="roofline", peak_tflops=989, efficiency=.6, prefetch_depth=0)
        config["scheduler"].update(max_batch_requests=1, max_batch_tokens=2, prefill_chunk_tokens=2)
        before = self.raw.read_bytes()
        write_json(self.root / "workflow.json", {
            "scenarios": ["all-hbm", "weights-hbf-staged"], "original_layers": 2,
            "decode_steps": 2,
            "system_configs": [artifact(ROOT / "configs/systems/server-hbm128-hbf512.cfg")],
            "simulator": artifact(SIMULATOR),
            "raw_source": {"sha256": hashlib.sha256(before).hexdigest()},
        })
        (self.root / "inputs").mkdir()
        for name, value in (("model", self.model.canonical()),
                            ("requests", self.requests.canonical()),
                            ("router", self.router.canonical())):
            write_json(self.root / "inputs" / f"{name}.json", value)
        for scenario in ("all-hbm", "weights-hbf-staged"):
            result = run_scenario(output=self.root / scenario, scenario=scenario, simulator=SIMULATOR,
                                  system_paths=[ROOT / "configs/systems/server-hbm128-hbf512.cfg"],
                                  model=self.model, requests=self.requests, router=self.router,
                                  run_config=config, cache_bytes=512 * 1024**2, chunk_bytes=1024**2,
                                  physical_heatmap_bins=1024 if scenario == "weights-hbf-staged" else 0,
                                  resource_events=scenario == "weights-hbf-staged",
                                  resource_batch="0" if scenario == "weights-hbf-staged" else None)
            if scenario == "weights-hbf-staged":
                events = [json.loads(line) for line in
                          (self.root / scenario / "physical_heatmap.jsonl").read_text().splitlines()]
                self.assertEqual(events[0]["bins"], 1024)
                with (self.root / scenario / "resource_events.jsonl").open() as stream:
                    header = json.loads(next(stream))
                    self.assertEqual(header["schema"], "hbfsim.hbf_resource_events.v1")
                    spans = [json.loads(line) for line in stream]
                self.assertTrue(spans)
                self.assertEqual({r["batch"] for r in spans}, {"0"})
                remap = json.loads((self.root / scenario / "batches/0000/remap.json").read_text())
                origins = {r["transaction_id"]: r for r in remap["hbf_read_origins"]}
                self.assertTrue(all(r["transaction"] in origins for r in spans))
                self.assertEqual(sum(r["bytes"] for r in origins.values()),
                                 remap["policy_overhead"]["hbf_weight_fill_bytes"])
                self.assertTrue(all(r["end_ns"] >= r["start_ns"] for r in spans))
                self.assertTrue(any(r["category"] == "flash_array" for r in spans))
                self.assertTrue(all(r["transaction"].startswith("mapped/") for r in spans))

                for event in events[1:]:
                    if event["kind"] == "batch":
                        completion = json.loads((self.root / scenario / "batches" /
                            f"{int(event['event']):04d}" / "completion.json").read_text())
                        self.assertEqual(sum(event["read"]),
                                         completion["device_delta"]["hbf"]["physical_read_bytes"])
            batches = result["serveloop"]["batches"]
            self.assertEqual(len(batches), 3)
            self.assertEqual([b["schedule"]["slices"][0]["context_tokens_before"] for b in batches], [0, 2, 3])
            self.assertEqual([b["schedule"]["slices"][0]["token_count"] for b in batches], [2, 1, 1])
            self.assertTrue(all(result["final_execution"]["placement"]["final_invariants"].values()))
            for batch in batches:
                physical = batch["physical_completion"]
                self.assertEqual(physical["result"], "pass")
                overhead = batch["remap"]["policy_overhead"]
                fill = overhead["hbf_weight_fill_bytes"]
                self.assertEqual(fill, physical["by_target"]["HBF_LOGICAL"]["bytes"])
                self.assertEqual(fill, physical["by_target"]["D2D_HBF_TO_HBM"]["bytes"])
                self.assertEqual(fill, overhead["hbm_weight_install_bytes"])
                if scenario == "all-hbm":
                    self.assertEqual(fill, 0)
            if scenario == "weights-hbf-staged":
                self.assertGreater(batches[0]["remap"]["policy_overhead"]["hbf_weight_fill_bytes"], 0)
                # This fixture fits the cache; later exact expert addresses reuse it.
                self.assertEqual(batches[1]["remap"]["policy_overhead"]["hbf_weight_fill_bytes"], 0)
                directory = self.root / scenario / "batches/0000"
                lines = (directory / "transactions.txt").read_text().splitlines()
                self.assertEqual(lines[-1], "END 0")
                wire = [dict(field.split("=", 1) for field in line.split()[1:])
                        for line in lines if line.startswith("TX ")]
                by_id = {row["id"]: row for row in wire}
                installs = set()
                for row in wire:
                    dependencies = row["deps"].split(",")
                    if row["target"] == "D2D_HBF_TO_HBM":
                        self.assertTrue(all(by_id[key]["target"] == "HBF_LOGICAL" for key in dependencies))
                    elif row["target"] == "HBM" and row["op"] == "W":
                        if any(key in by_id and by_id[key]["target"] == "D2D_HBF_TO_HBM" for key in dependencies):
                            installs.add(row["id"])
                self.assertTrue(installs)
                self.assertTrue(any(row["target"] == "HBM" and row["op"] == "R"
                                    and installs.intersection(row["deps"].split(",")) for row in wire))
        with write_summary(self.root).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(audit_run(self.root, self.raw)["checks"], "pass")
        workflow = json.loads((self.root / "workflow.json").read_text())
        workflow["scenarios"] = ["weights-hbf-staged"]
        workflow_path = self.root / "workflow.json"
        original_workflow = workflow_path.read_text()
        try:
            workflow_path.write_text(json.dumps(workflow))
            self.assertEqual(audit_run(self.root, self.raw)["checks"], "pass")
        finally:
            workflow_path.write_text(original_workflow)
        cache_rows, role_rows = inspect_cache(self.root)
        for batch in cache_rows:
            roles = [r for r in role_rows if r["batch"] == batch["batch"]]
            for key in ("requested_bytes", "hit_bytes", "fill_bytes"):
                self.assertEqual(sum(r[key] for r in roles), batch[key])
        self.assertEqual(len(cache_rows), 3)
        self.assertEqual(cache_rows[1]["hit_bytes"],
                         json.loads((self.root / "weights-hbf-staged/batches/0001/remap.json")
                                    .read_text())["state_after"]["weight_cache"]["batch_counters"].get("hit_bytes", 0))
        self.assertEqual(len(rows), 6)
        self.assertEqual([int(row["kv_read_bytes"]) for row in rows[:3]], [0, 8192, 12288])
        self.assertEqual([int(row["kv_write_bytes"]) for row in rows[:3]], [8192, 4096, 4096])
        ledger = build_ledger(self.root, self.raw, scenario="weights-hbf-staged", batch_id=1, layer_id=0)
        self.assertEqual(ledger["causal_checks"], "pass")
        self.assertEqual(ledger["selected_experts_source_order"], [2, 1])
        self.assertEqual(next(row["bytes"] for row in ledger["rows"] if row["step"] == "old K/V"), 4096)
        self.assertIn("未知", render_markdown(ledger))
        path = self.root / "weights-hbf-staged/batches/0001/canonical.json"
        archived = path.read_text()
        tampered = json.loads(archived)
        for row in tampered["operations"]:
            if row["role"] == "attention/kv_read" and tampered["audit"][row["id"]]["layer"] == 0:
                row["bytes"] += 2048
        path.write_text(json.dumps(tampered))
        with self.assertRaisesRegex(ValueError, "traffic differs"):
            build_ledger(self.root, self.raw, scenario="weights-hbf-staged", batch_id=1, layer_id=0)
        path.write_text(archived)
        self.assertEqual(self.raw.read_bytes(), before)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulator", type=Path, default=SIMULATOR)
    args, remaining = parser.parse_known_args()
    SIMULATOR = args.simulator.resolve()
    unittest.main(argv=[sys.argv[0], *remaining])
