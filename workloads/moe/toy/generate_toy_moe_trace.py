#!/usr/bin/env python3
"""Generate and validate Experiment 3B's deterministic expert-weight trace.

    python3 workloads/moe/toy/generate_toy_moe_trace.py --output out/moe_toy.trace
    python3 workloads/moe/toy/generate_toy_moe_trace.py --validate-only

The manifest keeps the routes and address contract beside the trace. Neither
file is overwritten. This models reads of selected experts, not GPU compute.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Sequence


ROUTES = (
    ((0, 2), (1, 3)),
    ((1, 2), (0, 3)),
    ((0, 3), (1, 2)),
)


@dataclass(frozen=True)
class ToyMoeConfig:
    layers: int = 2
    num_experts: int = 4
    top_k: int = 2
    tokens: int = 3
    expert_bytes: int = 1 << 20
    request_bytes: int = 4096
    base: int = 0x10000000
    routes: Sequence[Sequence[Sequence[int]]] = ROUTES

    @property
    def read_count(self) -> int:
        return self.tokens * self.layers * self.top_k * (self.expert_bytes // self.request_bytes)

    def validate(self) -> None:
        if any(type(value) is not int or value <= 0 for value in (
            self.layers, self.num_experts, self.top_k, self.tokens, self.expert_bytes,
        )):
            raise ValueError("model dimensions and expert_bytes must be positive integers")
        if self.request_bytes != 4096 or self.expert_bytes % self.request_bytes:
            raise ValueError("this toy uses complete 4096-byte requests and whole-page experts")
        if type(self.base) is not int or self.base < 0 or self.base % self.request_bytes:
            raise ValueError("base must be a nonnegative 4096-byte-aligned address")
        if self.base + self.layers * self.num_experts * self.expert_bytes > 1 << 64:
            raise ValueError("expert address arena exceeds uint64")
        if self.top_k > self.num_experts or len(self.routes) != self.tokens:
            raise ValueError("routes must cover every token and top_k must fit num_experts")
        for token_routes in self.routes:
            if len(token_routes) != self.layers:
                raise ValueError("routes must cover every layer of every token")
            for selected in token_routes:
                if len(selected) != self.top_k or len(set(selected)) != self.top_k:
                    raise ValueError("each token/layer must select top_k distinct experts")
                if any(type(expert) is not int or not 0 <= expert < self.num_experts
                       for expert in selected):
                    raise ValueError("route contains an invalid expert ID")


def expert_base(config: ToyMoeConfig, layer: int, expert: int) -> int:
    """One fixed, disjoint region per (network layer, expert), across tokens."""
    return config.base + (layer * config.num_experts + expert) * config.expert_bytes


def generate_trace(config: ToyMoeConfig = ToyMoeConfig()) -> str:
    config.validate()
    lines = ["# synthetic toy MoE expert-weight reads; no compute, KV, or phase barriers"]
    for token, token_routes in enumerate(config.routes):
        for layer, selected in enumerate(token_routes):
            execution = token * config.layers + layer
            for expert in selected:
                start = expert_base(config, layer, expert)
                for offset in range(0, config.expert_bytes, config.request_bytes):
                    lines.append(
                        f"{start + offset:#x} R {config.request_bytes} "
                        f"model_weights layer={execution}"
                    )
    return "\n".join(lines) + "\n"


def validate_trace(text: str, config: ToyMoeConfig = ToyMoeConfig()) -> dict[str, int]:
    """Decode addresses back to experts; audit the file independently of emission.

    Compare every page within every routed expert block. This catches missing
    pages, unintended experts, per-token remapping, and execution reordering.
    ValueError checks remain active when Python is run with optimization.
    """
    config.validate()
    records = [line.split() for line in text.splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
    if len(records) != config.read_count:
        raise ValueError(f"expected {config.read_count} reads, got {len(records)}")
    pages_per_expert = config.expert_bytes // config.request_bytes
    unique_pages: set[int] = set()
    total_bytes = 0
    for index, fields in enumerate(records):
        if len(fields) != 5:
            raise ValueError(f"request {index}: expected address R bytes kind layer=N")
        address, operation, size, kind, layer_field = fields
        address_value, size_value = int(address, 0), int(size)
        execution, position = divmod(index, config.top_k * pages_per_expert)
        token, layer = divmod(execution, config.layers)
        expert_position, page = divmod(position, pages_per_expert)
        relative = address_value - config.base
        if relative < 0 or address_value % config.request_bytes:
            raise ValueError(f"request {index}: address is outside/aligned incorrectly")
        region, offset = divmod(relative, config.expert_bytes)
        actual_layer, actual_expert = divmod(region, config.num_experts)
        selected_expert = config.routes[token][layer][expert_position]
        if (actual_layer, actual_expert, offset) != (
            layer, selected_expert, page * config.request_bytes,
        ):
            raise ValueError(f"request {index}: expert address or page order violates routes")
        if (operation, size_value, kind, layer_field) != (
            "R", config.request_bytes, "model_weights", f"layer={execution}",
        ):
            raise ValueError(f"request {index}: invalid operation, size, kind, or execution")
        unique_pages.add(address_value)
        total_bytes += size_value
    return {
        "read_count": len(records),
        "read_bytes": total_bytes,
        "unique_pages": len(unique_pages),
        "unique_bytes": len(unique_pages) * config.request_bytes,
        "layer_executions": config.tokens * config.layers,
    }


def manifest_path(trace: Path) -> Path:
    return trace.with_suffix(".manifest.json")


def write_trace(path: Path, config: ToyMoeConfig = ToyMoeConfig()) -> dict:
    text = generate_trace(config)
    validation = validate_trace(text, config)
    parameters = asdict(config)
    parameters["routes"] = [[list(selected) for selected in token] for token in config.routes]
    manifest = {
        "schema": "hbfsim.toy_moe_trace.v1",
        "synthetic": True,
        "config": parameters,
        "validation": validation,
        "trace_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "expert_regions": [
            {"layer": layer, "expert": expert,
             "begin": expert_base(config, layer, expert),
             "end_exclusive": expert_base(config, layer, expert) + config.expert_bytes}
            for layer in range(config.layers) for expert in range(config.num_experts)
        ],
    }
    sidecar = manifest_path(path)
    if path.exists() or sidecar.exists():
        raise FileExistsError(f"refusing to overwrite {path} or {sidecar}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)
    with sidecar.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    return manifest


def validate_file(path: Path) -> dict:
    manifest = json.loads(manifest_path(path).read_text(encoding="utf-8"))
    if manifest["schema"] != "hbfsim.toy_moe_trace.v1":
        raise ValueError("unsupported toy MoE manifest schema")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["trace_sha256"]:
        raise ValueError("trace digest differs from its routing manifest")
    config = ToyMoeConfig(**manifest["config"])
    if validate_trace(payload.decode("utf-8"), config) != manifest["validation"]:
        raise ValueError("trace census differs from its manifest")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("out/moe_toy.trace"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    manifest = validate_file(args.output) if args.validate_only else write_trace(args.output)
    print(json.dumps(manifest["validation"], indent=2))
    print(f"trace: {args.output}; sha256: {manifest['trace_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
