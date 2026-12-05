"""Diagnostic issue-order interventions after cache placement is resolved."""
from dataclasses import replace
from serveloop.placement import ServeLoopPlacement


def serial_edges(experts, origins, terminals, audit):
    edges={};previous={}
    for op in experts:
        layer=audit[op.id]['layer']
        if layer in previous:
            for origin in origins:
                if origin['operation_id']==op.id:
                    edges[origin['transaction_id']]=previous[layer]
        previous[layer]=terminals[op.id]
    return edges


class DiagnosticPlacement(ServeLoopPlacement):
    def __init__(self, *, issue_mode='concurrent', issue_batch=None, **kwargs):
        super().__init__(**kwargs)
        self.issue_mode=issue_mode
        self.issue_batch=issue_batch

    def map_batch(self, batch, **kwargs):
        terminals={}
        def capture(terminal, projection):
            terminals.update(terminal)
        mapped=super().map_batch(batch, projection_observer=capture, **kwargs)
        origins=mapped.receipt['hbf_read_origins']
        experts=[op for op in batch.operations if op.role=='moe/routed_expert_weights']
        observe=tuple(terminals[op.id] for op in experts)
        dependencies={}
        active=str(mapped.batch_id)==self.issue_batch
        if active and self.issue_mode=='serial':
            dependencies=serial_edges(experts,origins,terminals,batch.audit)
        transactions=tuple(replace(tx,dependencies=tuple(dict.fromkeys((*tx.dependencies,dependencies[tx.id]))))
                           if tx.id in dependencies else tx for tx in mapped.transactions)
        receipt=dict(mapped.receipt)
        receipt['expert_issue_diagnostic']=dict(mode=self.issue_mode,selected_batch=self.issue_batch,
            active=active,added_edges=len(dependencies),
            semantics='next expert HBF fills wait for previous expert HBM consumption completion, within layer',
            expert_ready=[dict(operation_id=op.id,object_id=op.object_id,transaction_id=terminals[op.id]) for op in experts])
        return replace(mapped,transactions=transactions,observe=observe if active else (),receipt=receipt)
