#!/usr/bin/env python3
"""Same-size chronological vs randomly split actual decode transitions: finite-window diagnostic."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from reports.moe.phase_length_sensitivity import correlate
from workloads.moe.analysis.routing_audit import architecture
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact,write_json


def split_actual_pairs(left,right,count,seed):
    if len(left)!=len(right) or 2*count>len(left):raise ValueError('invalid disjoint pair split')
    indices=random.Random(seed).sample(range(len(left)),2*count)
    first,second=indices[:count],indices[count:]
    return ([left[i] for i in first],[right[i] for i in first],
            [left[i] for i in second],[right[i] for i in second])


def profile(source):
    path=Path(source['source']['path'])
    if artifact(path)!=source['source']:raise ValueError('locked phase source changed')
    config=json.loads((ROOT/'data/moe/raw'/source['model']/'metadata/config.json').read_text())
    experts=architecture(config)['experts'];layers=source['structure']['routed_layer_ids']
    raw=json.loads(path.read_text());p=len(raw[0][str(layers[0])]);d=len(raw)-1;n=min(p,d//2)
    sequences={l:[row[str(l)][0] for row in raw[1:]] for l in layers};rows=[]
    for relation in ('token','layer'):
        candidates=[(l,l) for l in layers] if relation=='token' else list(zip(layers,layers[1:]))
        pairs=[candidates[0],candidates[len(candidates)//2],candidates[-1]]
        for a,b in pairs:
            left,right=sequences[a],sequences[b]
            if relation=='token':left,right=left[:-1],right[1:]
            count=n-1 if relation=='token' else n
            chronological=correlate(left[:count],right[:count],left[-count:],right[-count:],experts)
            for seed in (1,2,3,4,5):
                identity=f'{source["model"]}/{source["task"]}/{source["request"]}/{relation}/{a}/{b}/{seed}'
                state=int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8],'big')
                randomized=correlate(*split_actual_pairs(left,right,count,state),experts)
                for metric in ('joint_spearman','conditional_common_spearman'):
                    x,y=chronological[metric],randomized[metric]
                    rows.append(dict(model=source['model'],task=source['task'],request=source['request'],
                        relation=relation,source_layer=a,target_layer=b,window_tokens=n,pairs_per_window=count,seed=seed,
                        metric=metric,chronological=x,random_split=y,random_minus_chronological=None if x is None or y is None else y-x,
                        chronological_common_rows=chronological['common_source_rows'],random_common_rows=randomized['common_source_rows']))
    return rows


def write_csv(path,rows):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,default=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json')
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();selection=json.loads(args.selection.read_text());args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/'plan.json',dict(selection=artifact(args.selection),script=artifact(Path(__file__)),
        statistic=artifact(ROOT/'reports/moe/phase_length_sensitivity.py'),
        design='all356 requests; predeclared first/middle/last layer or adjacent-layer pair; n=min(P,D//2); n-1 actual adjacent-token transitions or n actual adjacent-layer token pairs per split',
        randomization='seeds1..5, disjoint pair indices sampled across actual decode; never connect artificial neighboring tokens or cross requests; average seeds within request, never treat them as extra samples',
        limits='post-hoc diagnostic of ordering vs finite-count sparsity; random splitting mixes temporal contents and shares adjacent endpoints, not independent repeated measurements; not same semantic content or proof of stationary phase; no HBF timing claim'))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index,records in enumerate(pool.map(profile,selection['sources']),1):
            rows.extend(records)
            if index%30==0:print('phase window diagnostics',index,flush=True)
    groups=defaultdict(list)
    for row in rows:groups[row['model'],row['task'],row['request'],row['relation'],row['metric']].append(row)
    requests=[]
    for key,group in sorted(groups.items()):
        row=dict(zip(('model','task','request','relation','metric'),key));row['window_tokens']=group[0]['window_tokens']
        for field in ('chronological','random_split','random_minus_chronological'):
            values=[r[field] for r in group if r[field] is not None]
            row[field]=sum(values)/len(values) if values else None;row[field+'_defined_layer_seed_pairs']=len(values)
        requests.append(row)
    summary=[]
    for key in sorted({(r['model'],r['task'],r['relation'],r['metric']) for r in requests}):
        group=[r for r in requests if (r['model'],r['task'],r['relation'],r['metric'])==key]
        for field in ('chronological','random_split','random_minus_chronological'):
            values=[r[field] for r in group if r[field] is not None]
            summary.append(dict(zip(('model','task','relation','metric'),key),comparison=field,requests=len(group),defined_requests=len(values),
                                negative_requests=sum(v<0 for v in values),**bootstrap_mean(values)))
    write_csv(args.out/'by_layer_seed.csv',rows);write_csv(args.out/'by_request.csv',requests);write_csv(args.out/'request_summary.csv',summary)
    write_json(args.out/'completed.json',dict(requests=len(selection['sources']),rows=len(rows),
        uncertainty='pointwise empirical request bootstrap conditional on five fixed disjoint-pair splits; undefined rows/counts explicit; three layer representatives only'))


if __name__ == "__main__":
    main()
