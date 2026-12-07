"""Address-only expert permutation controls; no route or cache policy changes."""
from dataclasses import replace
from workloads.moe.qwen.issue_policy import DiagnosticPlacement


def affinity_order(experts,slots,affinity):
    """Greedy static control: minimize prefill-weighted same-plane page pairs.

    Uses a separate locked request's prefill, never evaluation decode routes.
    This proxy does not model concurrency or promise lower native latency.
    """
    import numpy as np
    from workloads.moe.qwen.physical_layout import plane_pages
    result=[]
    for layer in sorted({o.layer for o in experts}):
        group=sorted((o for o in experts if o.layer==layer),key=lambda o:o.expert)
        layer_slots=sorted((p for o,p in zip(experts,slots) if o.layer==layer),key=lambda p:p.addr)
        vectors=np.asarray([plane_pages(p.addr,p.bytes) for p in layer_slots],dtype=np.int64)
        weights=affinity[layer]
        ordering=sorted(group,key=lambda o:(-int(weights[o.expert].sum()),o.expert))
        available=list(range(len(layer_slots)));assigned={}
        for obj in ordering:
            pressure=sum((weights[obj.expert,e]*vectors[s] for e,s in assigned.items()),start=np.zeros(vectors.shape[1],dtype=np.int64))
            scores=vectors[available]@pressure
            slot=available[int(np.argmin(scores))]
            result.append((obj,layer_slots[slot]));assigned[obj.expert]=slot;available.remove(slot)
    return result


def prefill_affinity(path,*,layers,experts,total_layers,top_k=8):
    from itertools import combinations
    import numpy as np
    from workloads.moe.qwen.routing import parse_routing
    sample=parse_routing(path,request_id='layout_training',num_layers=total_layers,num_experts=experts,top_k=top_k)
    matrices={layer:np.zeros((experts,experts),dtype=np.int64) for layer in range(layers)}
    for record in sample.records:
        if record.phase!='prefill' or record.layer_id>=layers:continue
        for a,b in combinations(record.expert_ids,2):
            matrices[record.layer_id][a,b]+=1;matrices[record.layer_id][b,a]+=1
    return matrices


def permute_expert_extents(objects, placed, mode,affinity=None):
    experts=[obj for obj in objects.values() if obj.kind=='expert_weight']
    if mode not in ('default','expert-interleaved','prefill-affinity'):
        raise ValueError('unknown expert layout control')
    before={obj.id:placed[obj.id] for obj in experts}
    if any(p.target!='HBF_LOGICAL' for p in before.values()):
        raise ValueError('expert layout requires HBF backing')
    if len({p.bytes for p in before.values()})!=1:
        raise ValueError('extent permutation requires equal-size experts')
    slots=sorted(before.values(),key=lambda p:p.addr)
    ordering=sorted(experts,key=lambda obj:(obj.expert,obj.layer,obj.id))
    result=dict(placed)
    if mode=='prefill-affinity':
        if affinity is None:raise ValueError('prefill-affinity requires locked training profile')
        experts=sorted(experts,key=lambda o:before[o.id].addr)
        assignments=affinity_order(experts,[before[o.id] for o in experts],affinity)
        for obj,slot in assignments:result[obj.id]=replace(before[obj.id],addr=slot.addr)
    elif mode!='default':
        for obj,slot in zip(ordering,slots):
            result[obj.id]=replace(before[obj.id],addr=slot.addr)
    if sorted((p.addr,p.bytes) for p in before.values())!=sorted((result[o.id].addr,result[o.id].bytes) for o in experts):
        raise ValueError('expert extents not conserved')
    return result,[dict(object_id=o.id,layer=o.layer,expert=o.expert,bytes=o.bytes,
                        old_addr=before[o.id].addr,new_addr=result[o.id].addr) for o in experts]


class LayoutControlPlacement(DiagnosticPlacement):
    def __init__(self,*,expert_layout='default',observe_hbf_batch=None,layout_affinity=None,**kwargs):
        super().__init__(**kwargs)
        self._static,self.layout_records=permute_expert_extents(self.objects,self._static,expert_layout,layout_affinity)
        self.expert_layout=expert_layout
        self.observe_hbf_batch=observe_hbf_batch

    def map_batch(self,batch,**kwargs):
        mapped=super().map_batch(batch,**kwargs)
        if self.observe_hbf_batch not in ('*',str(mapped.batch_id)):return mapped
        parents=tuple(row['transaction_id'] for row in mapped.receipt['hbf_read_origins'])
        return replace(mapped,observe=tuple(dict.fromkeys((*mapped.observe,*parents))))
