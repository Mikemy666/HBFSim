"""Audit Qwen FP8 expert storage against config, index and a shard header."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re


PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
EXPERT_TENSOR = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)")


def audit_model(config: dict, index: dict, header: dict) -> dict:
    """Check all expert tensor identities, but sample shapes only in this header.

    The full model's byte totals assume the homogeneous architecture specified
    by config. One shard header does not prove every other shard's tensor dtype.
    Alignment alternatives are candidate memory layouts, not checkpoint facts.
    """
    if config.get("model_type") != "qwen3_moe":
        raise ValueError("expected a Qwen3 MoE config")
    dimensions = {}
    for name in ("num_hidden_layers", "num_experts", "num_experts_per_tok",
                 "hidden_size", "moe_intermediate_size", "num_key_value_heads", "head_dim"):
        value = config[name]
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        dimensions[name] = value
    layers, experts, top_k = (dimensions[k] for k in (
        "num_hidden_layers", "num_experts", "num_experts_per_tok"))
    if top_k > experts:
        raise ValueError("num_experts_per_tok exceeds num_experts")
    if config.get("decoder_sparse_step") != 1 or config.get("mlp_only_layers") != []:
        raise ValueError("adapter requires every layer to be MoE; dense/sparse layouts need an explicit adapter")
    quantization = config["quantization_config"]
    if (quantization.get("quant_method"), quantization.get("fmt")) != ("fp8", "e4m3"):
        raise ValueError("expected fp8 e4m3 quantization")
    block = quantization["weight_block_size"]
    if not isinstance(block, list) or len(block) != 2 or any(type(n) is not int or n <= 0 for n in block):
        raise ValueError("invalid quantization block shape")
    h, intermediate = dimensions["hidden_size"], dimensions["moe_intermediate_size"]
    shapes = {"gate_proj": [intermediate, h], "up_proj": [intermediate, h],
              "down_proj": [h, intermediate]}
    weight_map = index["weight_map"]
    expected = {
        f"model.layers.{layer}.mlp.experts.{expert}.{projection}.{suffix}"
        for layer in range(layers) for expert in range(experts)
        for projection in PROJECTIONS for suffix in ("weight", "weight_scale_inv")
    }
    actual = {name for name in weight_map if ".mlp.experts." in name}
    if actual != expected:
        raise ValueError(f"expert index coverage mismatch: missing={len(expected-actual)}, extra={len(actual-expected)}")
    if any("shared_expert" in name for name in weight_map):
        raise ValueError("shared experts found; this adapter requires explicit additional accounting")
    excluded = set(quantization.get("modules_to_not_convert", []))
    if any(".".join(name.split(".")[:length]) in excluded
           for name in expected for length in range(1, len(name.split(".")) + 1)):
        raise ValueError("expert tensors excluded from FP8 conversion")
    tensor_rows = []
    for projection in PROJECTIONS:
        shape = shapes[projection]
        scale_shape = [(n + b - 1) // b for n, b in zip(shape, block)]
        tensor_rows.extend([
            {"projection": projection, "suffix": "weight", "dtype": "F8_E4M3",
             "shape": shape, "bytes": math.prod(shape)},
            {"projection": projection, "suffix": "weight_scale_inv", "dtype": "F32",
             "shape": scale_shape, "bytes": math.prod(scale_shape) * 4},
        ])
    expectations = {(row["projection"], row["suffix"]): row for row in tensor_rows}
    checked_experts = set()
    checked_tensors = 0
    for name, info in header.items():
        match = EXPERT_TENSOR.fullmatch(name)
        if match is None:
            if ".mlp.experts." in name:
                raise ValueError(f"unrecognized expert tensor in header: {name}")
            continue
        if name not in expected:
            raise ValueError(f"header tensor not in expected model: {name}")
        layer, expert, projection, suffix = match.groups()
        row = expectations[projection, suffix]
        offsets = info["data_offsets"]
        if (info["dtype"] != row["dtype"] or info["shape"] != row["shape"]
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int or n < 0 for n in offsets)
                or offsets[1] - offsets[0] != row["bytes"]):
            raise ValueError(f"tensor dtype/shape/storage size differs: {name}")
        checked_tensors += 1
        checked_experts.add((int(layer), int(expert)))
    sample = {f"model.layers.0.mlp.experts.0.{row['projection']}.{row['suffix']}"
              for row in tensor_rows}
    if not sample.issubset(header):
        raise ValueError("header must cover all six tensors of layer 0/expert 0")
    weight_bytes = sum(row["bytes"] for row in tensor_rows if row["suffix"] == "weight")
    scale_bytes = sum(row["bytes"] for row in tensor_rows if row["suffix"] == "weight_scale_inv")
    payload = weight_bytes + scale_bytes
    packed = (payload + 4095) // 4096 * 4096
    per_tensor = sum((row["bytes"] + 4095) // 4096 * 4096 for row in tensor_rows)
    return {
        "schema": "hbfsim.qwen_expert_bytes.v1", "dimensions": dimensions,
        "expert_tensors": tensor_rows,
        "expert_weight_bytes": weight_bytes, "expert_scale_bytes": scale_bytes,
        "expert_payload_bytes": payload,
        "candidate_layouts": {
            "packed_expert_4KiB": {"bytes": packed, "requests": packed // 4096,
                                    "padding_bytes": packed - payload},
            "separate_tensors_4KiB": {"bytes": per_tensor, "requests": per_tensor // 4096,
                                       "padding_bytes": per_tensor - payload},
        },
        "full_routed_population_payload_bytes": layers * experts * payload,
        "decode_routed_payload_bytes_per_token": layers * top_k * payload,
        "kv_bytes_per_token_per_layer_bf16": 2 * dimensions["num_key_value_heads"] * dimensions["head_dim"] * 2,
        "evidence": {
            "indexed_expert_tensors": len(actual), "indexed_experts": layers * experts,
            "header_checked_tensors": checked_tensors,
            "header_checked_experts": len(checked_experts),
            "all_shard_shapes_verified": False,
            "scale_dtype": "F32 observed in sampled checkpoint header",
            "population_totals": "derived from homogeneous config plus sampled tensor storage",
            "kv_precision": "BF16 assumption; not specified by routing JSON",
            "alignment": "candidate logical layouts; neither is a measured GPU access pattern",
        },
    }


def load_model_audit(directory: Path) -> dict:
    """Read and digest-check local snapshots, without network or weight loading."""
    source = json.loads((directory / "source.json").read_text())
    header_source = json.loads((directory / "header_source.json").read_text())
    if source["repository"] != "Qwen/Qwen3-235B-A22B-FP8":
        raise ValueError("unexpected model metadata repository")
    snapshots = {}
    artifacts = []
    for item in [*source["files"], header_source]:
        if item["file"] not in ("config.json", "model.safetensors.index.json", "first_shard.header.json"):
            raise ValueError("unexpected metadata snapshot name")
        if item["file"] in snapshots:
            raise ValueError("duplicate metadata snapshot")
        data = (directory / item["file"]).read_bytes()
        if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"metadata digest/size mismatch: {item['file']}")
        if f"/resolve/{source['revision']}/" not in item["url"]:
            raise ValueError("metadata sources must use the same pinned revision")
        snapshots[item["file"]] = json.loads(data)
        artifacts.append(item)
    result = audit_model(snapshots["config.json"], snapshots["model.safetensors.index.json"],
                         snapshots["first_shard.header.json"])
    for name in snapshots["first_shard.header.json"]:
        if EXPERT_TENSOR.fullmatch(name) and snapshots["model.safetensors.index.json"]["weight_map"][name] != header_source["shard"]:
            raise ValueError("sampled tensor's shard differs from the checkpoint index")
    result["sources"] = {"repository": source["repository"], "revision": source["revision"],
                         "artifacts": artifacts}
    return result
