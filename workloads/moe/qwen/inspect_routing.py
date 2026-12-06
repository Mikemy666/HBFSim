#!/usr/bin/env python3
"""Validate one real Qwen routing request and export CSV plus model-byte audit.

    python3 workloads/moe/qwen/inspect_routing.py \
      --out data/moe/processed/qwen3_abstract_algebra_0

Inputs are read-only. This exports routing identities, not memory requests or
timings. Expert list order is preserved without claiming GPU execution order.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from workloads.moe.qwen.model_bytes import load_model_audit  # noqa: E402
from workloads.moe.qwen.routing import parse_routing  # noqa: E402


ROUTING_SOURCE = (
    "https://huggingface.co/datasets/core12345/MoE_expert_selection_trace/"
    "resolve/main/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/0.json"
)


def inspect_request(trace: Path, metadata_dir: Path, out: Path, *, request_id: str,
                    source_url: str) -> dict:
    audit = load_model_audit(metadata_dir)
    dims = audit["dimensions"]
    sample = parse_routing(
        trace, request_id=request_id, num_layers=dims["num_hidden_layers"],
        num_experts=dims["num_experts"], top_k=dims["num_experts_per_tok"],
    )
    if out.exists():
        raise FileExistsError(f"refusing existing output directory: {out}")
    out.mkdir(parents=True)
    with (out / "routing.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = list(asdict(sample.records[0]))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for record in sample.records:
            row = asdict(record)
            row["expert_ids"] = json.dumps(record.expert_ids, separators=(",", ":"))
            writer.writerow(row)
    activations = Counter((r.phase, r.layer_id, e) for r in sample.records for e in r.expert_ids)
    with (out / "expert_counts.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("phase", "layer_id", "expert_id", "activation_count"))
        for phase in ("prefill", "decode"):
            for layer in range(sample.num_layers):
                for expert in range(sample.num_experts):
                    writer.writerow((phase, layer, expert, activations[phase, layer, expert]))
    report = {
        "schema": "hbfsim.qwen_routing_inspection.v1",
        "summary": sample.summary(),
        "source": {
            "local_file": str(trace), "url": source_url,
            "url_provenance": "user-supplied; upstream file revision not independently verified",
            "sha256": sample.source_sha256, "bytes": sample.source_bytes,
            "request_id": request_id, "request_id_origin": "caller-assigned; absent from raw JSON",
        },
        "format": {
            "top_level": "array", "layer_keys": [str(i) for i in range(sample.num_layers)],
            "prefill_shape_per_layer": [sample.prefill_tokens, sample.top_k],
            "decode_shape_per_layer": [1, sample.top_k],
            "phase_interpretation": "dataset-card convention: entry 0 prefill, later entries decode",
            "phase_definition_source": "https://huggingface.co/datasets/core12345/MoE_expert_selection_trace",
            "execution_order": "source entry, numeric layer, token row; original expert list order",
            "layer_execution_id": "source_entry * num_layers + layer_id (not a dependency barrier)",
            "model_token_index": "prefill row index; decode index + prefill token count",
            "absent_fields": ["token_text", "token_vocabulary_id", "timestamps", "router_scores", "weight_bytes"],
            "expert_order": "selection list order only; not assumed to be load/compute order",
            "dense_shared_layer_handling": "rejected by this all-MoE Qwen adapter; no silent skipping",
        },
        "code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ("inspect_routing.py", "routing.py", "model_bytes.py")},
    }
    for name, value in (("routing_metadata.json", report), ("model_bytes.json", audit)):
        with (out / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/0.json"))
    parser.add_argument("--model-metadata", type=Path,
                        default=Path("data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/metadata"))
    parser.add_argument("--request-id", default="0", help="caller-assigned request identity")
    parser.add_argument("--source-url", default=ROUTING_SOURCE)
    parser.add_argument("--out", type=Path, required=True, help="new output directory; never overwritten")
    args = parser.parse_args()
    report = inspect_request(args.input, args.model_metadata, args.out,
                             request_id=args.request_id, source_url=args.source_url)
    print(json.dumps(report["summary"], indent=2))
    print(f"routing table: {args.out / 'routing.csv'}")
    print(f"byte audit: {args.out / 'model_bytes.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
