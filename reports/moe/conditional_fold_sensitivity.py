#!/usr/bin/env python3
"""Training-split sensitivity of conditional versus marginal mass; no seed selection or predictor deployment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from reports.moe.conditional_crossfit import candidates,evaluate
from workloads.moe.analysis.conditionals import joint_counts
from workloads.moe.analysis.routing_audit import architecture
from workloads.moe.qwen.closed_loop import artifact,write_json


def fold_assignments(count,seed):
    import numpy as np
    order=list(range(count)) if seed==0 else np.random.default_rng(seed).permutation(count).tolist()
    first=set(order[:count//2])
    return [int(i not in first) for i in range(count)]


def group_job(job):
    import numpy as np
    model,task,samples,seeds=job;layers=samples[0]['structure']['routed_layer_ids']
    experts=architecture(json.loads((ROOT/'data/moe/raw'/model/'metadata/config.json').read_text()))['experts']
    pairs={relation:([(l,l) for l in layers] if relation=='token' else list(zip(layers,layers[1:]))) for relation in ('token','layer')}
    pairs={r:[ps[0],ps[len(ps)//2],ps[-1]] for r,ps in pairs.items()}
    matrices={r:np.zeros((len(samples),3,experts,experts),dtype=np.int32) for r in pairs}
    for index,s in enumerate(samples):
        path=Path(s['source']['path'])
        if artifact(path)!=s['source']:raise ValueError('locked fold source changed')
        raw=json.loads(path.read_text());data={l:[row[str(l)][0] for row in raw[1:]] for l in layers}
        for relation,ps in pairs.items():
            for p,(a,b) in enumerate(ps):
                left,right=data[a],data[b]
                if relation=='token':left,right=left[:-1],right[1:]
                matrices[relation][index,p]=joint_counts(left,right,experts)[0]
    rows=[];audit=[]
    for seed in seeds:
        folds=fold_assignments(len(samples),seed)
        for f in (0,1):
            train=[i for i,x in enumerate(folds) if x!=f];test=[i for i,x in enumerate(folds) if x==f]
            if set(train)&set(test) or len(train)+len(test)!=len(samples):raise ValueError('fold conservation failed')
            audit.append(dict(model=model,task=task,seed=seed,test_fold=f,train_ids=[samples[i]['request'] for i in train],test_ids=[samples[i]['request'] for i in test]))
            for relation,counts in matrices.items():
                fits=[candidates(total,total.sum(axis=1)) for total in counts[train].sum(axis=0,dtype=np.int64)]
                for index in test:
                    values=[evaluate(counts[index,p],fit) for p,fit in enumerate(fits)]
                    row=dict(model=model,task=task,request=samples[index]['request'],seed=seed,test_fold=f,relation=relation,
                        defined_layers=sum(v['source_pair_mass']>0 for v in values))
                    for metric in ('conditional_mass','marginal_mass','conditional_minus_marginal'):
                        defined=[v[metric] for v in values if v[metric] is not None]
                        row[metric]=sum(defined)/len(defined) if defined else None
                    rows.append(row)
        print('conditional split',model,task,seed,flush=True)
    return rows,audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,default=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json')
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();selection=json.loads(args.selection.read_text());args.out.mkdir(parents=True,exist_ok=False)
    seeds=[0,*range(20261201,20261211)]
    write_json(args.out/'plan.json',dict(selection=artifact(args.selection),script=artifact(Path(__file__)),
        statistic=artifact(ROOT/'reports/moe/conditional_crossfit.py'),seeds=seeds,
        representatives='first/middle/last actual routed layer or adjacent-layer pair by architecture, fixed without target outcomes',
        design='seed0 fixed ascending-ID halves; ten fixed random balanced halves; both folds tested for every seed; fit sourceTop1 and equal-count conditional/marginal ranks only on other requests',
        aggregation='equal defined representative layers per request; same support within each comparison; equal requests per group/seed; seed range is descriptive training-partition sensitivity, NOT a CI or110 extra samples',
        limitation='representative-layer diagnostic, not all-layer retraining bootstrap or deployment performance; no favorable seed chosen; preserve undefined requests and every seed'))
    jobs=[(m,t,sorted([s for s in selection['sources'] if (s['model'],s['task'])==(m,t)],key=lambda s:int(s['request'])),seeds)
          for m,t in sorted({(s['model'],s['task']) for s in selection['sources']})]
    rows=[];audits=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for a,b in pool.map(group_job,jobs):rows.extend(a);audits.extend(b)
    groups=defaultdict(list)
    for r in rows:groups[r['model'],r['task'],r['relation'],r['seed']].append(r)
    summary=[]
    for key,group in sorted(groups.items()):
        values=[r['conditional_minus_marginal'] for r in group if r['conditional_minus_marginal'] is not None]
        summary.append(dict(zip(('model','task','relation','seed'),key),requests=len(group),defined_requests=len(values),
            mean=sum(values)/len(values) if values else None,negative_requests=sum(v<0 for v in values)))
    for name,table in [('by_request_seed',rows),('by_seed',summary)]:
        with (args.out/(name+'.csv')).open('x',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    write_json(args.out/'fold_audit.json',dict(checks=audits))
    write_json(args.out/'completed.json',dict(requests=len(selection['sources']),seeds=len(seeds),request_seed_rows=len(rows),group_seed_rows=len(summary)))


if __name__ == "__main__":
    main()
