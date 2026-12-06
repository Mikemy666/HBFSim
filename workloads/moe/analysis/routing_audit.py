"""Strict structural audit; null layers are reported, never renumbered."""
from collections import Counter
import hashlib
import json
from workloads.moe.qwen.routing import unique_object


def architecture(config):
    """Read declared text routing geometry; never infer capacity from traces."""
    text = config['text_config'] if 'text_config' in config else config
    layers = text['num_hidden_layers']
    if text.get('model_type') == 'llama4_text':
        experts = text['num_local_experts']
        step = text['interleave_moe_layer_step']
        nulls = [layer for layer in range(layers) if (layer+1) % step != 0]
    else:
        experts = text['num_experts'] if 'num_experts' in text else text['n_routed_experts']
        nulls = list(range(text.get('first_k_dense_replace', 0)))
    return dict(physical_layers=layers, experts=experts,
                top_k=text['num_experts_per_tok'], null_layer_ids=nulls)


def audit(path):
    payload=path.read_bytes();data=json.loads(payload,object_pairs_hook=unique_object)
    if not isinstance(data,list) or len(data)<2:raise ValueError('prefill and decode required')
    keys=set(data[0]);expected={str(i) for i in range(len(keys))}
    if keys!=expected:raise ValueError('physical layer identities must be contiguous')
    nulls={k for k,v in data[0].items() if v is None}
    lengths=Counter();prefill=None;maximum=-1
    for index,entry in enumerate(data):
        if set(entry)!=keys:raise ValueError('layer identity set changed')
        if {k for k,v in entry.items() if v is None}!=nulls:raise ValueError('null layer pattern changed')
        for layer,rows in entry.items():
            if rows is None:continue
            if not isinstance(rows,list) or not rows:raise ValueError('empty routed layer')
            if index==0:
                if prefill is None:prefill=len(rows)
                if len(rows)!=prefill:raise ValueError('prefill length differs across layers')
            elif len(rows)!=1:raise ValueError('decode must have one token row')
            for row in rows:
                if not isinstance(row,list) or not row:raise ValueError('empty expert selection')
                if any(type(e) is not int or e<0 for e in row) or len(set(row))!=len(row):raise ValueError('invalid or duplicate expert')
                lengths[len(row)]+=1;maximum=max(maximum,max(row))
    if len(lengths)!=1:raise ValueError('variable top-k requires explicit contract')
    return dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest(),physical_layers=len(keys),
        null_layer_ids=sorted(map(int,nulls)),routed_layer_ids=sorted(int(k) for k in keys-nulls),
        routed_layers=len(keys-nulls),observed_top_k=next(iter(lengths)),
        maximum_observed_expert_id=maximum,minimum_expert_capacity=maximum+1,
        prefill_tokens=prefill,decode_tokens=len(data)-1,
        phase_semantics='entry0 prefill, later decode: dataset convention, not explicit fields',
        null_semantics='stable null pattern observed; dense-layer interpretation requires model metadata')
