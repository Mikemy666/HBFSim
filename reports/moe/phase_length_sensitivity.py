#!/usr/bin/env python3
"""Equal-length phase matrices vs within-decode temporal controls, per request."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from workloads.moe.analysis.conditionals import activation_probabilities,joint_counts,spearman_arrays
from workloads.moe.analysis.routing_audit import architecture
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact,write_json


def correlate(left_a,right_a,left_b,right_b,n):
    import numpy as np
    ja,sa=joint_counts(left_a,right_a,n);jb,sb=joint_counts(left_b,right_b,n)
    common=(sa>0)&(sb>0)
    pa,pb=activation_probabilities(ja,sa),activation_probabilities(jb,sb)
    return dict(joint_spearman=spearman_arrays(ja,jb),
        conditional_common_spearman=spearman_arrays(pa[common],pb[common]),common_source_rows=int(common.sum()),
        nonzero_joint_cells_a=int(np.count_nonzero(ja)),nonzero_joint_cells_b=int(np.count_nonzero(jb)))


def profile(source):
    path=Path(source['source']['path'])
    if artifact(path)!=source['source']:raise ValueError('locked source changed')
    config=json.loads((ROOT/'data/moe/raw'/source['model']/'metadata/config.json').read_text());n=architecture(config)['experts']
    raw=json.loads(path.read_text());layers=source['structure']['routed_layer_ids'];out=[]
    pre={l:raw[0][str(l)] for l in layers};dec={l:[r[str(l)][0] for r in raw[1:]] for l in layers}
    p,d=len(pre[layers[0]]),len(dec[layers[0]])
    # Common window is determined solely by recorded lengths, not correlations.
    length=min(p,d//2)
    if length<2:raise ValueError('too few tokens for declared within-request sensitivity')
    for relation in ('token','layer'):
        pairs=[(l,l) for l in layers] if relation=='token' else list(zip(layers,layers[1:]))
        for left_layer,right_layer in pairs:
            sequences=[('prefill_prefix',pre[left_layer][:length],pre[right_layer][:length]),
                ('decode_early',dec[left_layer][:length],dec[right_layer][:length]),
                ('decode_late',dec[left_layer][-length:],dec[right_layer][-length:])]
            if relation=='token':sequences=[(name,left[:-1],right[1:]) for name,left,right in sequences]
            windows={name:(left,right) for name,left,right in sequences}
            for a,b,label in [('prefill_prefix','decode_early','prefill_to_early_decode'),
                              ('prefill_prefix','decode_late','prefill_to_late_decode'),
                              ('decode_early','decode_late','early_to_late_decode')]:
                out.append(dict(model=source['model'],task=source['task'],request=source['request'],
                    relation=relation,source_layer=left_layer,target_layer=right_layer,
                    prefill_tokens=p,decode_tokens=d,window_tokens=length,comparison=label,
                    **correlate(*windows[a],*windows[b],n)))
    return out


def write_csv(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--selection',type=Path,default=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json')
    args=parser.parse_args();manifest=json.loads(args.selection.read_text());args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/'plan.json',dict(source=artifact(args.selection),script=artifact(Path(__file__)),
        statistic_source=artifact(ROOT/'workloads/moe/analysis/conditionals.py'),
        window='n=min(actual prefill length,floor(actual decode length/2)); prefill first n, decode first n and last n; decode windows disjoint',
        target='test equal observed lengths and same-phase temporal drift as explanations for cross-phase matrix discrepancy; no claim of same semantic content',
        definition='same conditional/joint Spearman as prior report; common observed source rows, all target zeros; null zero-variance values counted',
        limitation='prefill prefix is sensitivity-only, primary full-length results retained; short windows intrinsically sparse; early/late decode not exchangeable iid repeated measurements'))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,r in enumerate(pool.map(profile,manifest['sources']),1):
            rows.extend(r)
            if i%25==0:print('equal-length phase profiles',i,'/',len(manifest['sources']),flush=True)
    requests=[]
    identities=sorted({(r['model'],r['task'],r['request'],r['relation'],r['comparison']) for r in rows})
    from collections import defaultdict
    groups=defaultdict(list)
    for r in rows:groups[r['model'],r['task'],r['request'],r['relation'],r['comparison']].append(r)
    for identity in identities:
        group=groups[identity];record=dict(zip(('model','task','request','relation','comparison'),identity))
        record['window_tokens']=group[0]['window_tokens'];record['layers']=len(group)
        for metric in ('joint_spearman','conditional_common_spearman'):
            values=[r[metric] for r in group if r[metric] is not None]
            record[metric]=None if not values else sum(values)/len(values);record[metric+'_defined_layers']=len(values)
        requests.append(record)
    summary=[]
    for model,task,relation,comparison in sorted({(r['model'],r['task'],r['relation'],r['comparison']) for r in requests}):
        group=[r for r in requests if (r['model'],r['task'],r['relation'],r['comparison'])==(model,task,relation,comparison)]
        for metric in ('joint_spearman','conditional_common_spearman'):
            values=[r[metric] for r in group if r[metric] is not None]
            summary.append(dict(model=model,task=task,relation=relation,comparison=comparison,metric=metric,
                requests=len(group),defined_requests=len(values),**bootstrap_mean(values)))
    effects=[]
    for model,task,request,relation in sorted({(r['model'],r['task'],r['request'],r['relation']) for r in requests}):
        group=[r for r in requests if (r['model'],r['task'],r['request'],r['relation'])==(model,task,request,relation)]
        within=next(r for r in group if r['comparison']=='early_to_late_decode')
        cross=next(r for r in group if r['comparison']=='prefill_to_early_decode')
        a,b=within['conditional_common_spearman'],cross['conditional_common_spearman']
        effects.append(dict(model=model,task=task,request=request,relation=relation,window_tokens=cross['window_tokens'],
            decode_within_minus_phase_cross=None if a is None or b is None else a-b))
    write_csv(args.out/'by_layer.csv',rows);write_csv(args.out/'by_request.csv',requests)
    write_csv(args.out/'request_summary.csv',summary);write_csv(args.out/'paired_drift_effects.csv',effects)
    write_json(args.out/'completed.json',dict(requests=len(manifest['sources']),layer_rows=len(rows),
        uncertainty='equal-layer means within request; paired request bootstrap seed20261206 2000 draws; fixed-subset empirical intervals, not model-wide inference'))


if __name__ == "__main__":
    main()
