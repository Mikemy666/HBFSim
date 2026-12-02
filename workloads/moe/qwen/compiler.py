"""Coarse Qwen dependency corrections around the existing ServeLoop compiler."""

from copy import deepcopy
from dataclasses import replace
from graphlib import TopologicalSorter
from types import SimpleNamespace

from serveloop.compiler import ServeLoopCompiler
from serveloop.contracts import CanonicalServingBatch, ScheduledBatch, SemanticOperation
from serveloop.coarse_catalog import build_profile
from serveloop.coarse_coverage import CoarseCoverageCompiler, CoarseCoverageProfile


class QwenCompiler(ServeLoopCompiler):
    """Publish new KV after its attention/router compute producer.

    The upstream coarse compiler can write KV before local QKV computation.
    Here the existing attention/router barrier is a conservative producer:
    the current token's K/V stays local during attention, and only the old
    prefix is fetched from memory. This does not model individual GPU kernels.
    """

    def compile(self, batch: ScheduledBatch) -> CanonicalServingBatch:
        canonical = super().compile(batch)
        roles = {operation.role: operation.id for operation in canonical.operations
                 if operation.is_barrier}
        writes = {operation.id for operation in canonical.operations
                  if operation.role == "attention/kv_write"}
        operations = {}
        audit = {key: dict(value) for key, value in canonical.audit.items()}
        for operation in canonical.operations:
            if operation.role == "attention/kv_read":
                operation = replace(operation, dependencies=tuple(
                    dependency for dependency in operation.dependencies if dependency not in writes))
            elif operation.role == "attention/kv_write":
                layer = audit[operation.id]["layer"]
                operation = replace(operation, dependencies=(roles[f"layer/{layer}/routing_ready"],))
                audit[operation.id]["producer_semantics"] = "after_coarse_attention_router_compute"
            operations[operation.id] = operation
        order = TopologicalSorter({key: value.dependencies for key, value in operations.items()}).static_order()
        return replace(canonical, operations=tuple(operations[key] for key in order), audit=audit)


class QwenCoverageCompiler(QwenCompiler, CoarseCoverageCompiler):
    """Use ServeLoop's model-derived tensor footprints as a sensitivity model.

    Its public descriptor cannot be attached to the audited FP8 Qwen model:
    the catalog assumes a different LM-head and scale layout. Only the
    architecture dimensions feed the existing workspace footprint generator;
    persistent weights and KV remain those of the audited ModelSpec.
    """

    supports_roofline = True

    def __init__(self, *, config: dict, **kwargs):
        model = next(iter(kwargs["models"].values()))
        if (model.vocab_size != config["vocab_size"] or model.num_layers > config["num_hidden_layers"]
                or any(layer.top_k != config["num_experts_per_tok"]
                       or len(layer.expert_weight_bytes) != config["num_experts"]
                       or layer.kv_bytes_per_token != 4 * config["num_key_value_heads"] * config["head_dim"]
                       for layer in model.layers)):
            raise ValueError("Qwen temporary coverage geometry differs from audited model")
        architecture = {
            "hidden_size": config["hidden_size"],
            "num_attention_heads": config["num_attention_heads"],
            "attention": {"kind": "gqa", "num_key_value_heads": config["num_key_value_heads"],
                          "head_dim": config["head_dim"], "qk_head_norms": True},
            "ffn": {"moe": {"routed_experts_per_layer": config["num_experts"],
                            "activated_routed_experts_per_token": config["num_experts_per_tok"],
                            "expert_intermediate_size": config["moe_intermediate_size"],
                            "shared_experts_per_layer": 0}},
        }
        self._coverage_model = SimpleNamespace(
            coverage_descriptor={"architecture": architecture,
                                 "precision": {"non_matrix_weight_bytes": 2, "kv_bytes": 2,
                                               "matrix_weight_dtype": "float8_e4m3", "scale_dtype": "float32"}},
            structure=None, layers=model.layers, num_layers=model.num_layers,
            vocab_size=model.vocab_size, digest=model.digest,
        )
        profile = self._profile(kwargs["request_trace"].digest, "prefill", 1, 0)
        super().__init__(coverage_profile=profile, cache_bound="off", **kwargs)

    def _profile(self, request_digest: str, phase: str, tokens: int, context: int) -> CoarseCoverageProfile:
        source = build_profile(self._coverage_model, request_digest, phase, tokens, context)
        # Qwen's coarse baseline reads old KV once and keeps the current K/V
        # local until its post-router write. The generic catalog otherwise
        # adds a current-token KV read before that write is produced.
        document = dict(source.document)
        phases = dict(document["phases"])
        selected = deepcopy(phases[phase])
        selected["current_token_kv_read"] = False
        for layer_id in range(self._coverage_model.num_layers):
            calls = (*selected["routing_layers"][layer_id], *selected["layers"][layer_id])
            for ordinal, call in enumerate(calls):
                call["id"] = f"layer/{layer_id}/{ordinal}/{call['id']}"
        phases[phase] = selected
        document["phases"] = phases
        document["evidence"] = {**document["evidence"],
                                "current_kv_rule": "old prefix read once; current K/V local until append"}
        return CoarseCoverageProfile(document)

    def coverage_for_batch(self, batch: ScheduledBatch) -> CoarseCoverageProfile:
        if len(batch.slices) != 1:
            raise ValueError("Qwen activation coverage requires one request per batch")
        item = batch.slices[0]
        return self._profile(self.request_trace.digest, item.phase,
                             item.token_count, item.context_tokens_before)

    def compile(self, batch: ScheduledBatch) -> CanonicalServingBatch:
        """Place each modeled compute interval between its input and output traffic."""
        canonical = super().compile(batch)
        slice_ = batch.slices[0]
        tokens, context = slice_.token_count, slice_.context_tokens_before
        h = self._coverage_model.coverage_descriptor["architecture"]["hidden_size"]
        heads = self._coverage_model.coverage_descriptor["architecture"]["num_attention_heads"]
        attn = self._coverage_model.coverage_descriptor["architecture"]["attention"]
        d, kv_heads = attn["head_dim"], attn["num_key_value_heads"]
        experts = len(self.models[batch.model_id].layers[0].expert_weight_bytes)
        causal = tokens * context + tokens * (tokens + 1) // 2
        pre_flops = {
            "qkv_projection": 2 * tokens * h * (heads + 2 * kv_heads) * d,
            "fused_attention": 4 * heads * d * causal,
            "output_projection": 2 * tokens * h * heads * d,
            "router_logits": 2 * tokens * h * experts,
        }
        pre_total = sum(pre_flops.values())
        by_role = {op.role: op for op in canonical.operations if op.is_barrier}
        audit = {identifier: dict(value) for identifier, value in canonical.audit.items()}
        groups: dict[str, list[SemanticOperation]] = {}
        for operation in canonical.operations:
            if operation.role.startswith("activation_coverage/"):
                call = audit[operation.id]["call"]
                groups.setdefault(call, []).append(operation)

        durations: dict[tuple[int, str], float] = {}
        for layer_id, layer in enumerate(self.models[batch.model_id].layers):
            expected = (tokens * layer.pre_routing_flops_per_token
                        + causal * layer.attention_flops_per_context_token)
            if pre_total != expected:
                raise ValueError("operator FLOPs differ from the audited Qwen layer ledger")
            ready = by_role[f"layer/{layer_id}/routing_ready"]
            for operator, flops in pre_flops.items():
                durations[layer_id, operator] = ready.duration_ns * flops / pre_total
            compute = by_role[f"layer/{layer_id}/compute"]
            durations[layer_id, "expert_gate_up"] = compute.duration_ns * 2 / 3
            durations[layer_id, "expert_down"] = compute.duration_ns / 3

        barriers: dict[str, SemanticOperation] = {}
        used = set()
        for call, group in groups.items():
            parts = call.split("/", 3)
            if len(parts) != 4 or parts[0] != "layer":
                continue
            key = (int(parts[1]), audit[group[0].id]["operator"])
            if key not in durations:
                continue
            if key in used:
                raise ValueError(f"repeated modeled compute operator: {key}")
            used.add(key)
            duration = durations[key]
            reads = [op.id for op in group if op.op == "R"]
            writes = [op for op in group if op.op == "W"]
            if not reads or not writes:
                raise ValueError(f"modeled operator has no input or output: {call}")
            identifier = f"serve/b{batch.batch_id}/{call}/compute"
            role = f"{call}/compute"
            barriers[call] = SemanticOperation(
                id=identifier, op=None, object_id=None, offset=0, bytes=0,
                duration_ns=duration, dependencies=tuple(reads), role=role)
            audit[identifier] = {"role": role, "source": "modeled FLOP share of existing layer roofline",
                                 "duration_ns": duration}
        if used != set(durations):
            raise ValueError("modeled FLOP operators do not cover the Qwen layer")

        changed = []
        for operation in canonical.operations:
            call = audit[operation.id].get("call")
            if operation.role == "activation_coverage/W" and call is not None:
                reads = [op.id for op in groups[call] if op.op == "R"]
                after_compute = (barriers[call].id,) if call in barriers else ()
                operation = replace(operation, dependencies=tuple(dict.fromkeys(
                    (*operation.dependencies, *reads, *after_compute))))
            elif operation.role.startswith("layer/") and operation.role.endswith(("/routing_ready", "/compute")):
                operation = replace(operation, duration_ns=0.0)
                audit[operation.id]["duration_ns"] = 0.0
            changed.append(operation)
        changed.extend(barriers.values())
        by_id = {op.id: op for op in changed}
        order = TopologicalSorter({op.id: op.dependencies for op in changed}).static_order()
        return replace(canonical, operations=tuple(by_id[identifier] for identifier in order), audit=audit)
