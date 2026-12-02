"""Parse the Patterns behind Chaos Qwen request format without altering inputs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


def unique_object(pairs: list[tuple[str, object]]) -> dict:
    """Reject duplicate JSON keys rather than silently losing a layer."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class RoutingRecord:
    request_id: str
    phase: str
    source_entry: int
    phase_token_index: int
    model_token_index: int
    layer_id: int
    layer_execution_id: int
    expert_ids: tuple[int, ...]
    source_location: str


@dataclass(frozen=True)
class RoutingSample:
    records: tuple[RoutingRecord, ...]
    source_sha256: str
    source_bytes: int
    num_layers: int
    num_experts: int
    top_k: int
    prefill_tokens: int
    decode_tokens: int

    def summary(self) -> dict:
        activations = Counter()
        for record in self.records:
            activations[record.phase] += len(record.expert_ids)
        return {
            "requests": 1,
            "source_entries": self.decode_tokens + 1,
            "prefill_tokens": self.prefill_tokens,
            "decode_tokens": self.decode_tokens,
            "moe_layers": self.num_layers,
            "experts_per_layer": self.num_experts,
            "top_k": self.top_k,
            "routing_records": len(self.records),
            "prefill_expert_activations": activations["prefill"],
            "decode_expert_activations": activations["decode"],
            "total_expert_activations": sum(activations.values()),
            "unique_layer_expert_pairs": len({
                (record.layer_id, expert)
                for record in self.records for expert in record.expert_ids
            }),
        }


def parse_routing(path: Path, *, request_id: str, num_layers: int,
                  num_experts: int, top_k: int) -> RoutingSample:
    """Parse one request: entry 0 is prefill, subsequent entries are decode.

    Phase interpretation comes from the dataset card, not an explicit field.
    This Qwen adapter requires all model layers to be routed; null/missing
    layers are errors, never renumbered or fabricated. Dictionary keys are
    layer identities, so execution is normalized in numeric layer order.
    """
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("request_id must be an explicit nonempty identifier")
    if any(type(n) is not int or n <= 0 for n in (num_layers, num_experts, top_k)):
        raise ValueError("routing dimensions must be positive integers")
    if top_k > num_experts:
        raise ValueError("top_k exceeds num_experts")
    payload = path.read_bytes()
    raw = json.loads(payload, object_pairs_hook=unique_object)
    if not isinstance(raw, list) or not raw:
        raise ValueError("expected a nonempty array of prefill/decode records")
    expected_layers = {str(i) for i in range(num_layers)}
    records = []
    prefill_tokens = None
    for entry_index, layers in enumerate(raw):
        if not isinstance(layers, dict) or set(layers) != expected_layers:
            raise ValueError(f"entry {entry_index}: expected exactly layers 0..{num_layers - 1}")
        phase = "prefill" if entry_index == 0 else "decode"
        for layer in range(num_layers):
            location = f'$[{entry_index}]["{layer}"]'
            rows = layers[str(layer)]
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"{location}: missing/empty/null expert selections")
            if entry_index == 0:
                if prefill_tokens is None:
                    prefill_tokens = len(rows)
                if len(rows) != prefill_tokens:
                    raise ValueError(f"{location}: inconsistent prefill token count")
            elif len(rows) != 1:
                raise ValueError(f"{location}: decode must contain exactly one token row")
            for token_row, experts in enumerate(rows):
                row_location = f"{location}[{token_row}]"
                if not isinstance(experts, list) or len(experts) != top_k:
                    raise ValueError(f"{row_location}: expected {top_k} experts")
                if any(type(e) is not int or not 0 <= e < num_experts for e in experts):
                    raise ValueError(f"{row_location}: expert ID outside 0..{num_experts - 1}")
                if len(set(experts)) != top_k:
                    raise ValueError(f"{row_location}: duplicate expert selection")
                token_index = token_row if entry_index == 0 else entry_index - 1
                model_token = token_row if entry_index == 0 else prefill_tokens + token_index
                records.append(RoutingRecord(
                    request_id=request_id, phase=phase, source_entry=entry_index,
                    phase_token_index=token_index, model_token_index=model_token,
                    layer_id=layer, layer_execution_id=entry_index * num_layers + layer,
                    expert_ids=tuple(experts), source_location=row_location,
                ))
    return RoutingSample(
        records=tuple(records), source_sha256=hashlib.sha256(payload).hexdigest(),
        source_bytes=len(payload), num_layers=num_layers, num_experts=num_experts,
        top_k=top_k, prefill_tokens=prefill_tokens, decode_tokens=len(raw) - 1,
    )
