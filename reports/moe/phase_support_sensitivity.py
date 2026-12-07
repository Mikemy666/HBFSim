#!/usr/bin/env python3
"""Separate phase matrix support overlap from ranks of jointly observed positive cells."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.analysis.conditionals import joint_counts,activation_probabilities,spearman_arrays
from workloads.moe.analysis.routing_audit import architecture
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact,write_json


def support_metrics(a,b):
    import numpy as np
    x,y=np.asarray(a).ravel(),np.asarray(b).ravel()
    if x.shape!=y.shape:raise ValueError('support matrices must have same shape')
    valid=np.isfinite(x)&np.isfinite(y);x,y=x[valid],y[valid]
    first,second=x>0,y>0;union=first|second;both=first&second
    return dict(cells=len(x),nonzero_a=int(first.sum()),nonzero_b=int(second.sum()),
        both_positive=int(both.sum()),union_positive=int(union.sum()),
        support_jaccard=None if not union.any() else float(both.sum()/union.sum()),
        binary_support_correlation=spearman_arrays(first.astype(float),second.astype(float)),
        rho_all_cells=spearman_arrays(x,y),rho_union_positive=spearman_arrays(x[union],y[union]),
        rho_both_positive=spearman_arrays(x[both],y[both]))


def profile(sample):
    path=Path(sample['source']['path'])
    if artifact(path)!=sample['source']:raise ValueError('locked stage source changed')
    config=ROOT/'data/moe/raw'/sample['model']/'metadata/config.json';experts=architecture(json.loads(config.read_text()))['experts']
    raw=json.loads(path.read_text());layers=sample['structure']['routed_layer_ids']
    pre={l:raw[0][str(l)] for l in layers};dec={l:[r[str(l)][0] for r in raw[1:]] for l in layers};rows=[]
    for relation in ('token','layer'):
        pairs=[(l,l) for l in layers] if relation=='token' else list(zip(layers,layers[1:]))
        for a,b in pairs:
            matrices=[]
            for data in (pre,dec):
                left,right=data[a],data[b]
                if relation=='token':left,right=left[:-1],right[1:]
                matrices.append(joint_counts(left,right,experts))
            (ja,sa),(jb,sb)=matrices;common=(sa>0)&(sb>0)
            for kind,x,y in [('joint',ja,jb),('conditional_common_source',activation_probabilities(ja,sa)[common],activation_probabilities(jb,sb)[common])]:
                rows.append(dict(model=sample['model'],task=sample['task'],request=sample['request'],relation=relation,
                    source_layer=a,target_layer=b,kind=kind,prefill_tokens=len(pre[a]),decode_tokens=len(dec[a]),
                    common_source_rows=int(common.sum()),**support_metrics(x,y)))
    return rows


def write_csv(path,rows):
    with path.open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,default=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json')
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();selection=json.loads(args.selection.read_text());args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/'plan.json',dict(selection=artifact(args.selection),script=artifact(Path(__file__)),
        statistic=artifact(ROOT/'workloads/moe/analysis/conditionals.py'),
        definition='full actual prefill/decode per request, all routed layers; source rows common to phases for conditional matrices; target cell masks all/union-positive/both-positive reported separately',
        masks='support intersection and union selected AFTER seeing both phases; diagnostic only, not alternate unbiased stage-correlation estimator',
        interpretation='expose support turnover and sparse-cell ranking; high co-positive rho cannot cancel missing pairs, low all-cell rho is not automatically biological/semantic change',
        undefined='zero-variance or no retained cells => null, defined counts retained; no manufactured zero',
        uncertainty='equal defined layers per request then equal requests; pointwise empirical request intervals in fixed-ID subset, no content matching or measurement-noise attribution'))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,group in enumerate(pool.map(profile,selection['sources']),1):
            rows.extend(group)
            if i%30==0:print('phase support profiles',i,flush=True)
    groups=defaultdict(list)
    for r in rows:groups[r['model'],r['task'],r['request'],r['relation'],r['kind']].append(r)
    requests=[];metrics=['support_jaccard','binary_support_correlation','rho_all_cells','rho_union_positive','rho_both_positive']
    for key,group in sorted(groups.items()):
        r=dict(zip(('model','task','request','relation','kind'),key));r['layers']=len(group)
        for metric in metrics:
            values=[q[metric] for q in group if q[metric] is not None]
            r[metric]=sum(values)/len(values) if values else None;r[metric+'_defined_layers']=len(values)
        requests.append(r)
    summary=[]
    for key in sorted({(r['model'],r['task'],r['relation'],r['kind']) for r in requests}):
        group=[r for r in requests if (r['model'],r['task'],r['relation'],r['kind'])==key]
        for metric in metrics:
            values=[r[metric] for r in group if r[metric] is not None]
            summary.append(dict(zip(('model','task','relation','kind'),key),metric=metric,requests=len(group),defined_requests=len(values),
                **(bootstrap_mean(values) if values else dict(mean=None,ci025=None,ci975=None))))
    write_csv(args.out/'by_layer.csv',rows);write_csv(args.out/'by_request.csv',requests);write_csv(args.out/'request_summary.csv',summary)
    write_json(args.out/'completed.json',dict(requests=len(selection['sources']),layer_kind_rows=len(rows),request_kind_rows=len(requests)))


if __name__ == "__main__":
    main()
