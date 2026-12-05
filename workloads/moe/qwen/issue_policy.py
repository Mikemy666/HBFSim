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


def miss_only_edges(experts, origins, transactions, audit, window=1):
    """Use fixed issue-order lanes, each bounded by prior HBM installations."""
    if window < 1:raise ValueError("miss issue window must be positive")
    expert_ids={op.id for op in experts}
    reads={r['transaction_id']:r['operation_id'] for r in origins if r['operation_id'] in expert_ids}
    links={tx.id:reads[tx.dependencies[0]] for tx in transactions
           if tx.target=='D2D_HBF_TO_HBM' and len(tx.dependencies)==1 and tx.dependencies[0] in reads}
    installs={op.id:[] for op in experts}
    for tx in transactions:
        if tx.target=='HBM' and tx.op=='W':
            owners={links[dep] for dep in tx.dependencies if dep in links}
            if len(owners)>1:raise ValueError('install shared by expert operations')
            if owners:installs[owners.pop()].append(tx.id)
    previous={};edges={}
    for op in experts:
        own_reads=[tx for tx,owner in reads.items() if owner==op.id]
        if not own_reads:continue
        if not installs[op.id]:raise ValueError('miss expert has no HBM install')
        layer=audit[op.id]['layer']
        history=previous.setdefault(layer,[])
        if len(history)>=window:
            for tx in own_reads:edges[tx]=tuple(history[-window])
        history.append(installs[op.id])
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
            dependencies={tx:(dep,) for tx,dep in serial_edges(experts,origins,terminals,batch.audit).items()}
        if active and self.issue_mode in ('miss-only','window-2','window-4'):
            window={'miss-only':1,'window-2':2,'window-4':4}[self.issue_mode]
            dependencies=miss_only_edges(experts,origins,mapped.transactions,batch.audit,window)
        transactions=tuple(replace(tx,dependencies=tuple(dict.fromkeys((*tx.dependencies,*dependencies[tx.id]))))
                           if tx.id in dependencies else tx for tx in mapped.transactions)
        receipt=dict(mapped.receipt)
        receipt['expert_issue_diagnostic']=dict(mode=self.issue_mode,selected_batch=self.issue_batch,
            active=active,added_edges=len(dependencies),
            miss_window={"miss-only":1,"window-2":2,"window-4":4}.get(self.issue_mode),
            semantics=('fixed lanes: miss expert i waits for all HBM installs of miss expert i-window, within layer'
                       if self.issue_mode in ('miss-only','window-2','window-4') else 'next expert HBF fills wait for previous expert HBM consumption completion, within layer'),
            expert_ready=[dict(operation_id=op.id,object_id=op.object_id,transaction_id=terminals[op.id]) for op in experts])
        return replace(mapped,transactions=transactions,observe=observe if active else (),receipt=receipt)
