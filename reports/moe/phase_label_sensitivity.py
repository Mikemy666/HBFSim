#!/usr/bin/env python3
"""Random phase labels on actual within-request pairs at observed phase lengths; diagnostic, not a p-value."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from reports.moe.phase_length_sensitivity import correlate
from workloads.moe.analysis.routing_audit import architecture
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact,write_json


def relabel_pairs(left_a,right_a,left_b,right_b,rng):
    import numpy as np
    if len(left_a)!=len(right_a) or len(left_b)!=len(right_b):raise ValueError('unpaired original transitions')
    n=len(left_a);left=np.asarray([*left_a,*left_b]);right=np.asarray([*right_a,*right_b])
    indices=rng.permutation(len(left));a,b=indices[:n],indices[n:]
    return left[a],right[a],left[b],right[b]


def profile(job):
    import numpy as np
    sample,draws=job;path=Path(sample['source']['path'])
    if artifact(path)!=sample['source']:raise ValueError('locked phase label source changed')
    config=ROOT/'data/moe/raw'/sample['model']/'metadata/config.json';experts=architecture(json.loads(config.read_text()))['experts']
    raw=json.loads(path.read_text());layers=sample['structure']['routed_layer_ids'];rows=[]
    pre={l:raw[0][str(l)] for l in layers};dec={l:[r[str(l)][0] for r in raw[1:]] for l in layers}
    for relation in ('token','layer'):
        pairs=[(l,l) for l in layers] if relation=='token' else list(zip(layers,layers[1:]))
        for a,b in [pairs[0],pairs[len(pairs)//2],pairs[-1]]:
            first,left_b=pre[a],dec[a];second,right_b=pre[b],dec[b]
            if relation=='token':first,second,left_b,right_b=first[:-1],second[1:],left_b[:-1],right_b[1:]
            observed=correlate(first,second,left_b,right_b,experts)
            identity=f'{sample["model"]}/{sample["task"]}/{sample["request"]}/{relation}/{a}/{b}/20261207'
            seed=int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8],'big');rng=np.random.default_rng(seed)
            results=[correlate(*relabel_pairs(first,second,left_b,right_b,rng),experts) for _ in range(draws)]
            for metric in ('joint_spearman','conditional_common_spearman'):
                values=[r[metric] for r in results if r[metric] is not None];actual=observed[metric]
                rows.append(dict(model=sample['model'],task=sample['task'],request=sample['request'],relation=relation,
                    source_layer=a,target_layer=b,prefill_pairs=len(first),decode_pairs=len(left_b),metric=metric,
                    observed=actual,observed_common_rows=observed['common_source_rows'],defined_label_draws=len(values),label_draws=draws,
                    label_mean=float(np.mean(values)) if values else None,label_q025=float(np.quantile(values,.025)) if values else None,
                    label_q975=float(np.quantile(values,.975)) if values else None,
                    observed_minus_label_mean=None if actual is None or not values else actual-float(np.mean(values)),
                    fraction_label_at_least_observed=None if actual is None or not values else sum(v>=actual for v in values)/len(values),
                    label_mean_common_rows=sum(r['common_source_rows'] for r in results)/len(results)))
    print('phase label diagnostic',sample['model'],sample['task'],sample['request'],flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,default=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json')
    parser.add_argument('--draws',type=int,default=20);parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    selection=json.loads(args.selection.read_text());args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/'plan.json',dict(selection=artifact(args.selection),script=artifact(Path(__file__)),draws=args.draws,
        statistic=artifact(ROOT/'reports/moe/phase_length_sensitivity.py'),
        design='all356 fixed requests, architecture-defined first/middle/last routed layer/pair; retain actual Prefill and Decode pair counts; uniformly randomly reassign original transition/pair records to two phase labels',
        conservation='never create new neighboring token pairs, cross request boundaries or alter expert tuples; whole source/target pair moves together; phase count sizes exact; shared transition endpoints retained',
        hypothesis='diagnose whether observed-length mixed-phase sampling yields different rho from actual phase partition; sensitivity only, labels are NOT known exchangeable under real autoregressive/semantic dependence',
        limits='post-hoc mixed-content reference, not a stationary truth model, causal phase effect, calibrated null, p-value or measurement-noise ceiling; finite20-draw endpoints; selected3 layers not all layers',
        uncertainty='average layer diagnostics within request, bootstrap paired defined-request differences; no label draws/layers as independent requests; null means conditional on observed pairs'))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for records in pool.map(profile,[(s,args.draws) for s in selection['sources']]):rows.extend(records)
    groups=defaultdict(list)
    for r in rows:groups[r['model'],r['task'],r['request'],r['relation'],r['metric']].append(r)
    requests=[]
    for key,group in sorted(groups.items()):
        row=dict(zip(('model','task','request','relation','metric'),key))
        for field in ('observed','label_mean','observed_minus_label_mean'):
            values=[r[field] for r in group if r[field] is not None]
            row[field]=sum(values)/len(values) if values else None;row[field+'_defined_layers']=len(values)
        requests.append(row)
    summary=[]
    for key in sorted({(r['model'],r['task'],r['relation'],r['metric']) for r in requests}):
        group=[r for r in requests if (r['model'],r['task'],r['relation'],r['metric'])==key]
        for field in ('observed','label_mean','observed_minus_label_mean'):
            values=[r[field] for r in group if r[field] is not None]
            summary.append(dict(zip(('model','task','relation','metric'),key),comparison=field,requests=len(group),defined_requests=len(values),
                negative_requests=sum(v<0 for v in values),**(bootstrap_mean(values) if values else dict(mean=None,ci025=None,ci975=None))))
    for name,table in [('by_layer',rows),('by_request',requests),('request_summary',summary)]:
        with (args.out/(name+'.csv')).open('x',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    write_json(args.out/'completed.json',dict(requests=len(selection['sources']),layer_metric_rows=len(rows),draws=args.draws))


if __name__ == "__main__":
    main()
