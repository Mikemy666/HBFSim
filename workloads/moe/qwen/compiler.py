"""Coarse Qwen dependency corrections around the existing ServeLoop compiler."""

from dataclasses import replace
from graphlib import TopologicalSorter

from serveloop.compiler import ServeLoopCompiler
from serveloop.contracts import CanonicalServingBatch, ScheduledBatch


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
