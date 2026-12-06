#!/usr/bin/env python3
"""Audit one archived Qwen decode layer against its source route and model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from workloads.moe.qwen.routing import parse_routing


def build_ledger(run: Path, raw: Path, *, scenario: str, batch_id: int, layer_id: int) -> dict:
    """Fail if route, byte counts, KV history or causal edges disagree."""
    inputs = run / "inputs"
    model = json.loads((inputs / "model.json").read_text())
    request = json.loads((inputs / "requests.json").read_text())["requests"]
    if len(request) != 1:
        raise ValueError("ledger requires exactly one request")
    request = request[0]
    route = json.loads((inputs / "router.json").read_text())["decisions"]
    schedule_path = run / scenario / "batches" / f"{batch_id:04d}" / "canonical.json"
    canonical = json.loads(schedule_path.read_text())
    schedule = canonical["schedule"]
    if schedule["kind"] != "decode" or len(schedule["slices"]) != 1:
        raise ValueError("ledger requires one decode token")
    token = schedule["slices"][0]["token_begin"]
    context = schedule["slices"][0]["context_tokens_before"]
    if token != context or layer_id < 0 or layer_id >= len(model["layers"]):
        raise ValueError("invalid token context or model layer")
    workflow = json.loads((run / "workflow.json").read_text())
    sample = parse_routing(raw, request_id=request["request_id"],
                           num_layers=workflow["original_layers"],
                           num_experts=len(model["layers"][layer_id]["expert_weight_bytes"]),
                           top_k=model["layers"][layer_id]["top_k"])
    source = [record for record in sample.records
              if record.model_token_index == token and record.layer_id == layer_id]
    if len(source) != 1 or source[0].phase != "decode":
        raise ValueError("source route is missing or ambiguous")
    choices = source[0].expert_ids
    selected = [row for row in route if row["request_id"] == request["request_id"]
                and row["token_index"] == token and row["layer"] == layer_id]
    if len(selected) != 1 or tuple(selected[0]["experts"]) != choices:
        raise ValueError("archived route differs from raw JSON")
    if sample.source_sha256 != workflow["raw_source"]["sha256"]:
        raise ValueError("raw JSON digest differs from the experiment input")

    layer = model["layers"][layer_id]
    operations = canonical["operations"]
    audit = canonical["audit"]
    by_id = {row["id"]: row for row in operations}

    def named(role: str) -> list[dict]:
        return [row for row in operations if row["role"] == role
                and audit[row["id"]].get("layer") == layer_id]

    def single(role: str) -> dict:
        rows = named(role)
        if len(rows) != 1:
            raise ValueError(f"expected one {role} for layer {layer_id}")
        return rows[0]

    attention = single("attention/weights")
    kv_read = single("attention/kv_read")
    router = single("moe/router_weights")
    kv_write = single("attention/kv_write")
    def barrier(role: str) -> dict:
        matches = [row for row in operations if row["role"] == role]
        if len(matches) != 1:
            raise ValueError(f"expected one {role}")
        return matches[0]

    ready = barrier(f"layer/{layer_id}/routing_ready")
    memory_done = barrier(f"layer/{layer_id}/memory_complete")
    compute = barrier(f"layer/{layer_id}/compute")
    experts = named("moe/routed_expert_weights")
    actual_experts = [audit[row["id"]]["expert"] for row in experts]
    if (sorted(actual_experts) != sorted(choices) or len(experts) != len(choices)
            or attention["bytes"] != layer["attention_weight_bytes"]
            or kv_read["bytes"] != context * layer["kv_bytes_per_token"]
            or router["bytes"] != layer["router_weight_bytes"]
            or kv_write["bytes"] != layer["kv_bytes_per_token"]
            or kv_write["offset"] != token * layer["kv_bytes_per_token"]
            or any(row["bytes"] != layer["expert_weight_bytes"][audit[row["id"]]["expert"]]
                   for row in experts)):
        raise ValueError("compiled layer traffic differs from model or selected experts")

    def depends(consumer: dict, producer: dict) -> bool:
        pending = list(consumer["dependencies"])
        seen = set()
        while pending:
            identifier = pending.pop()
            if identifier == producer["id"]:
                return True
            if identifier not in seen:
                seen.add(identifier)
                pending.extend(by_id[identifier]["dependencies"])
        return False

    if not all(depends(ready, op) for op in (attention, kv_read, router)):
        raise ValueError("router-ready barrier does not wait for its inputs")
    if not depends(kv_write, ready) or any(depends(kv_read, op) for op in named("attention/kv_write")):
        raise ValueError("new KV producer/read ordering is invalid")
    if not all(depends(op, ready) and depends(memory_done, op) for op in experts):
        raise ValueError("selected experts are not gated by routing and layer memory completion")
    if not depends(compute, memory_done):
        raise ValueError("expert compute starts before selected weight completion")
    if layer_id + 1 < len(model["layers"]):
        next_weights = next(row for row in operations
                            if row["role"] == "attention/weights"
                            and audit[row["id"]].get("layer") == layer_id + 1)
        if not depends(next_weights, compute):
            raise ValueError("next layer starts before previous layer compute")

    if batch_id != 1 or token != request["prompt_tokens"]:
        raise ValueError("this ledger audits the first decode after complete prefill")
    previous = json.loads((run / scenario / "batches" / "0000" / "canonical.json").read_text())
    old_kv = [row for row in previous["operations"] if row["role"] == "attention/kv_write"
              and previous["audit"][row["id"]]["layer"] == layer_id]
    if sum(row["bytes"] for row in old_kv) != context * layer["kv_bytes_per_token"]:
        raise ValueError("prior batches do not account for the expected KV context")

    placement = json.loads((run / scenario / "placement.json").read_text())
    tier = placement["model_weight_tiers"][model["model_id"]]
    if tier not in ("hbm", "hbf_cached_hbm"):
        raise ValueError("unsupported archived weight placement")
    weight_path = "HBM resident" if tier == "hbm" else "HBF-backed, bounded HBM staging"
    coverage = [row for row in operations if row["role"].startswith("activation_coverage/")
                and audit[row["id"]].get("call", "").startswith(f"layer/{layer_id}/")]
    mode = workflow.get("activation_coverage", "off")
    if (mode == "model-derived") != bool(coverage):
        raise ValueError("archived temporary traffic disagrees with the declared coverage mode")
    attention_ops = {"rmsnorm", "qkv_projection", "qk_head_norm", "rope", "kv_store_source",
                     "fused_attention", "output_projection", "fused_add_rmsnorm"}
    router_ops = {"router_logits", "router_topk"}
    expert_ops = {"moe_dispatch", "expert_gate_up", "expert_silu_and_mul",
                  "expert_down", "moe_combine"}
    grouped = {}
    operator_rows = []
    if coverage:
        by_call = {}
        for row in coverage:
            by_call.setdefault(audit[row["id"]]["call"], []).append(row)
        operator_barriers = {row["role"]: row for row in operations if row["role"].endswith("/compute")}
        for call, accesses in by_call.items():
            operator = audit[accesses[0]["id"]]["operator"]
            reads = [row for row in accesses if row["op"] == "R"]
            writes = [row for row in accesses if row["op"] == "W"]
            calculation = operator_barriers.get(call + "/compute")
            if any(not all(depends(write, read) for read in reads) for write in writes):
                raise ValueError(f"operator output can precede its input: {call}")
            if calculation and (not all(depends(calculation, read) for read in reads)
                                or not all(depends(write, calculation) for write in writes)):
                raise ValueError(f"operator output can precede compute: {call}")
            operator_rows.append({
                "call": call, "operator": operator,
                "reads": [{"tensor": audit[row["id"]]["observed_object"], "bytes": row["bytes"]}
                          for row in reads],
                "writes": [{"tensor": audit[row["id"]]["observed_object"], "bytes": row["bytes"]}
                           for row in writes],
                "compute_duration_ns": 0.0 if calculation is None else calculation["duration_ns"],
            })
        dimensions = json.loads((inputs / "model_audit.json").read_text())["dimensions"]
        hidden, intermediate, head_dim = (dimensions[key] for key in
                                          ("hidden_size", "moe_intermediate_size", "head_dim"))
        head_flops = layer["attention_flops_per_context_token"]
        if head_flops % (4 * head_dim):
            raise ValueError("attention FLOPs do not identify an integer number of heads")
        heads = head_flops // (4 * head_dim)
        expected_outputs = {
            ("qkv_projection", "qkv"): 2 * heads * head_dim + layer["kv_bytes_per_token"],
            ("router_logits", "router_logits"): 4 * len(layer["expert_weight_bytes"]),
            ("router_topk", "route_ids"): 4 * layer["top_k"],
            ("router_topk", "route_weights"): 4 * layer["top_k"],
            ("moe_dispatch", "dispatch"): 2 * hidden * layer["top_k"],
            ("expert_gate_up", "expert_gate_up"): 4 * intermediate * layer["top_k"],
            ("expert_silu_and_mul", "expert_silu"): 2 * intermediate * layer["top_k"],
            ("expert_down", "expert_output"): 2 * hidden * layer["top_k"],
        }
        actual_outputs = {(row["operator"], tensor["tensor"]): tensor["bytes"]
                          for row in operator_rows for tensor in row["writes"]}
        if any(actual_outputs.get(key) != size for key, size in expected_outputs.items()):
            raise ValueError("modeled tensor output size differs from Qwen geometry")
        for title, names, producer in (
            ("attention/QKV temporary tensors", attention_ops, ready),
            ("router result and temporary tensors", router_ops, ready),
            ("expert intermediate tensors", expert_ops, compute),
        ):
            relevant = [row for row in coverage if audit[row["id"]]["operator"] in names]
            if set(audit[row["id"]]["operator"] for row in relevant) != names:
                raise ValueError(f"incomplete modeled temporary coverage: {title}")
            if not all(depends(producer, row) for row in relevant):
                raise ValueError(f"temporary traffic lacks its producer dependency: {title}")
            if title == "expert intermediate tensors" and not all(
                    depends(row, memory_done) for row in relevant):
                raise ValueError("expert temporary traffic starts before selected weights are ready")
            grouped[title] = {
                "step": title, "bytes": sum(row["bytes"] for row in relevant),
                "read_bytes": sum(row["bytes"] for row in relevant if row["op"] == "R"),
                "write_bytes": sum(row["bytes"] for row in relevant if row["op"] == "W"),
                "storage": "HBM workspace", "simulated": True,
                "evidence": "ServeLoop 按 16 位中间张量推导；假设算子融合，未做 GPU 缓存校准",
            }
        if sum(row["bytes"] for row in coverage) != sum(group["bytes"] for group in grouped.values()):
            raise ValueError("unclassified layer activation traffic")
    operator_time = {"pre": sum(row["compute_duration_ns"] for row in operator_rows
                                 if row["operator"] in attention_ops | router_ops),
                     "expert": sum(row["compute_duration_ns"] for row in operator_rows
                                   if row["operator"] in expert_ops)}

    def temporary(title: str) -> dict:
        return grouped.get(title, {"step": title, "bytes": None, "storage": "undetermined",
                                    "simulated": False,
                                    "evidence": "尚需明确 GPU 算子和中间张量访存模型"})

    rows = [
        {"step": "attention weights", "bytes": attention["bytes"], "storage": weight_path,
         "simulated": True, "evidence": "由模型对象生成，字节数已核对"},
        {"step": "old K/V", "bytes": kv_read["bytes"], "storage": "HBM KV blocks",
         "simulated": True, "evidence": "按 BF16、已有上下文各读一次计算"},
        temporary("attention/QKV temporary tensors"),
        {"step": "QKV, attention and router compute", "bytes": None, "storage": "compute barrier",
         "duration_ns": ready["duration_ns"] + operator_time["pre"], "simulated": True,
         "evidence": "理论计算量除以假定吞吐率，尚无算子实测校准"},
        {"step": "new K/V", "bytes": kv_write["bytes"], "storage": "HBM KV blocks",
         "simulated": True, "evidence": "等待本层 Attention/Router 计算及路由就绪"},
        {"step": "router weights", "bytes": router["bytes"], "storage": weight_path,
         "simulated": True, "evidence": "由模型对象生成，字节数已核对"},
        temporary("router result and temporary tensors"),
        {"step": "selected expert weights", "bytes": sum(row["bytes"] for row in experts),
         "storage": weight_path, "simulated": True, "evidence": "只读取选中专家，等待路由完成"},
        temporary("expert intermediate tensors"),
        {"step": "expert FFN arithmetic", "bytes": None, "storage": "compute barrier",
         "duration_ns": compute["duration_ns"] + operator_time["expert"], "simulated": True,
         "evidence": "理论计算量除以假定吞吐率"},
    ]
    return {"schema": "hbfsim.qwen_layer_ledger.v1", "source_sha256": sample.source_sha256,
            "scenario": scenario, "batch_id": batch_id, "token_index": token,
            "context_tokens": context, "layer_id": layer_id, "selected_experts_source_order": list(choices),
            "compiled_expert_read_order": actual_experts, "causal_checks": "pass",
            "note": ("中间张量 HBM 流量采用 16 位数据与融合算子的假设，未经过 GPU 缓存实测。"
                     if coverage else "未建模的中间张量流量未知，不能视为零。")
                    + "计算时间使用假定吞吐率。",
            "rows": rows, "operator_rows": operator_rows}


def render_markdown(report: dict) -> str:
    """Present exact simulated traffic beside missing implementation choices."""
    names = {
        "attention weights": "Attention 权重", "old K/V": "已有 KV 缓存",
        "attention/QKV temporary tensors": "Attention/QKV 中间张量",
        "QKV, attention and router compute": "QKV、Attention 与 Router 计算",
        "new K/V": "新 KV 写入", "router weights": "Router 权重",
        "router result and temporary tensors": "Router 结果与中间张量",
        "selected expert weights": "选中专家权重", "expert intermediate tensors": "专家中间张量",
        "expert FFN arithmetic": "专家 FFN 计算",
    }
    lines = [
        "# Qwen 首次 Decode：单层访存账本", "",
        f"Token {report['token_index']}，第 {report['layer_id']} 层；"
        f"已有上下文 {report['context_tokens']} 个 Token。", "",
        "原始路由中的专家顺序：" + "、".join(map(str, report["selected_experts_source_order"])) + "。", "",
        "| 步骤 | 已进入仿真 | 字节数 | 计算时间 ns | 存储位置与依据 |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in report["rows"]:
        storage = {"HBM resident": "HBM 常驻", "HBF-backed, bounded HBM staging": "HBF 权重，经有限 HBM 缓冲",
                   "HBM KV blocks": "HBM KV 缓存", "HBM workspace": "HBM 中间张量区",
                   "compute barrier": "计算屏障", "undetermined": "尚未确定"}[row["storage"]]
        lines.append(f"| {names[row['step']]} | {'是' if row['simulated'] else '否'} | "
                     f"{row['bytes'] if row['bytes'] is not None else '未知'} | "
                     f"{row.get('duration_ns', '—')} | {storage}；{row['evidence']} |")
    lines.extend(["", "已检查的路由、字节数及依赖关系均通过。", "", report["note"], ""])
    if report["operator_rows"]:
        lines.extend(["", "## 逐算子中间张量账本", "",
                      "以下是模型推导的 HBM 张量访问量。读写次数来自算子声明，已经核对关键输出张量大小。", "",
                      "| 算子 | 读取张量及字节数 | 写入张量及字节数 | 假定计算时间 ns |",
                      "| --- | --- | --- | ---: |"])
        for row in report["operator_rows"]:
            inputs = "、".join(f"{item['tensor']} {item['bytes']}" for item in row["reads"]) or "无"
            outputs = "、".join(f"{item['tensor']} {item['bytes']}" for item in row["writes"]) or "无"
            lines.append(f"| {row['operator']} | {inputs} | {outputs} | {row['compute_duration_ns']:.3f} |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--raw", type=Path, default=Path("data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/0.json"))
    parser.add_argument("--scenario", default="weights-hbf-staged")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="new output directory for ledger JSON and Markdown")
    args = parser.parse_args()
    report = build_ledger(args.run, args.raw, scenario=args.scenario,
                          batch_id=args.batch, layer_id=args.layer)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "ledger.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (args.out / "ledger.md").write_text(render_markdown(report))
    print(args.out.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
