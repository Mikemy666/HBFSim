"""Translate audited checkpoint geometry into ServeLoop memory objects."""

from __future__ import annotations

import math

from serveloop.contracts import (
    LayerSpec, ModelSpec, RequestSpec, RequestTrace, RouterDecision, RouterTrace,
    TraceProvenance, canonical_sha256,
)

from workloads.moe.qwen.routing import RoutingSample


def build_model(config: dict, index: dict, audit: dict, *, layers: int) -> ModelSpec:
    """Use packed experts; non-expert storage is derived, not header-verified.

    Quantization exclusions matter: the router and output head are BF16.
    FLOPs count linear algebra and causal attention, excluding elementwise
    kernels, launch overhead and communication. KV precision is assumed BF16.
    """
    if not 1 <= layers <= config["num_hidden_layers"]:
        raise ValueError("layers must lie within the original model")
    if (config["tie_word_embeddings"] or config["attention_bias"]
            or config["torch_dtype"] != "bfloat16"
            or config["quantization_config"]["weight_block_size"] != [128, 128]):
        raise ValueError("unsupported Qwen storage geometry")
    h, d = config["hidden_size"], config["head_dim"]
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    experts, top_k = config["num_experts"], config["num_experts_per_tok"]
    intermediate, vocab = config["moe_intermediate_size"], config["vocab_size"]
    excluded = set(config["quantization_config"]["modules_to_not_convert"])
    expected = set()

    def tensor(module: str, shape: tuple[int, ...], *, fp8: bool) -> int:
        if ((fp8 and module in excluded)
                or ((module == "lm_head" or module.endswith(".mlp.gate")) and module not in excluded)):
            raise ValueError(f"unexpected quantization exclusion: {module}")
        expected.add(module + ".weight")
        payload = math.prod(shape) * (1 if fp8 else 2)
        if fp8:
            expected.add(module + ".weight_scale_inv")
            payload += math.prod((n + 127) // 128 for n in shape) * 4
        return payload

    embedding = tensor("model.embed_tokens", (vocab, h), fp8=False)
    head = tensor("lm_head", (vocab, h), fp8=False)
    norm = tensor("model.norm", (h,), fp8=False)
    # Embedding/norm are intrinsically BF16; checkpoints need not list these
    # unquantized module types among modules_to_not_convert.
    layer_rows = []
    attention_parameters = 2 * h * heads * d + 2 * h * kv_heads * d
    router_parameters = h * experts
    pre_routing_flops = 2 * (attention_parameters + router_parameters)
    for layer_id in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer_id}"
        attention_bytes = sum(tensor(f"{prefix}.self_attn.{name}_proj", shape, fp8=True)
                              for name, shape in (
                                  ("q", (heads * d, h)), ("k", (kv_heads * d, h)),
                                  ("v", (kv_heads * d, h)), ("o", (h, heads * d))))
        for name, size in (("input_layernorm", h), ("post_attention_layernorm", h),
                           ("self_attn.q_norm", d), ("self_attn.k_norm", d)):
            attention_bytes += tensor(f"{prefix}.{name}", (size,), fp8=False)
        router_bytes = tensor(f"{prefix}.mlp.gate", (experts, h), fp8=False)
        layer_rows.append(LayerSpec(
            attention_weight_bytes=(attention_bytes + 4095) // 4096 * 4096,
            ffn_weight_bytes=0, router_weight_bytes=(router_bytes + 4095) // 4096 * 4096,
            shared_expert_weight_bytes=0,
            expert_weight_bytes=(audit["candidate_layouts"]["packed_expert_4KiB"]["bytes"],) * experts,
            top_k=top_k, kv_bytes_per_token=audit["kv_bytes_per_token_per_layer_bf16"],
            flops_per_token=pre_routing_flops + 2 * 3 * h * intermediate * top_k,
            attention_flops_per_context_token=4 * heads * d,
            pre_routing_flops_per_token=pre_routing_flops,
        ))
    actual = {name for name in index["weight_map"] if ".mlp.experts." not in name}
    if expected != actual:
        raise ValueError(f"non-expert tensor coverage mismatch: missing={len(expected-actual)}, extra={len(actual-expected)}")
    return ModelSpec(
        model_id=f"qwen3_235b_fp8_layers_{layers}",
        provenance={"kind": "published_descriptor", "source": "audited Qwen config/index; packed experts",
                    "sha256": canonical_sha256({"config": config, "audit": audit, "layers": layers})},
        vocab_size=vocab, embedding_bytes=embedding, final_norm_bytes=norm,
        lm_head_bytes=head, tie_word_embeddings=False, layers=tuple(layer_rows[:layers]),
        lm_head_flops_per_token=2 * vocab * h,
    )


def build_traces(sample: RoutingSample, model: ModelSpec, *, decode_steps: int) -> tuple[RequestTrace, RouterTrace]:
    """Keep all prefill tokens and a decode prefix; never invent route rows.

    ServeLoop emits its first output at prefill completion, so N decode
    iterations require output_tokens=N+1. The raw sample has no token IDs or
    request arrival timestamps: token IDs remain explicitly unavailable.
    """
    if not 1 <= decode_steps <= sample.decode_tokens:
        raise ValueError("decode_steps must lie within the available decode prefix")
    if model.num_layers > sample.num_layers:
        raise ValueError("model has more layers than the routing sample")
    request_id = sample.records[0].request_id
    provenance = TraceProvenance(kind="model_generated_trace", source="Qwen routing JSON; entry 0 prefill",
                                 sha256=sample.source_sha256)
    requests = RequestTrace(provenance=TraceProvenance(
        kind="synthetic_sensitivity", source="one request at time zero; lengths derived from Qwen routing"),
        requests=(RequestSpec(request_id=request_id, arrival_ns=0.0, model_id=model.model_id,
                              prompt_tokens=sample.prefill_tokens, output_tokens=decode_steps + 1),))
    decisions = (
        RouterDecision(request_id=record.request_id, token_index=record.model_token_index,
                       layer=record.layer_id, experts=record.expert_ids)
        for record in sample.records
        if record.layer_id < model.num_layers and record.source_entry <= decode_steps)
    router = RouterTrace(provenance=provenance, decisions=tuple(sorted(decisions, key=lambda row: row.key)))
    router.validate_complete(requests=requests.requests, models={model.model_id: model})
    return requests, router
