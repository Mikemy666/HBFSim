#!/usr/bin/env python3
"""Additional fixed shuffle seeds on all90 logical Qwen stack-distance traces."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from reports.moe.qwen_reuse_distance import compile_request,compiler_provenance
from workloads.moe.analysis.reuse_distance import chunk_events,stack_distances
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact,write_json


def profile(job):
    import numpy as np
    source,seed=job;path=Path(source['source']['path'])
    if artifact(path)!=source['source']:raise ValueError('locked source changed')
    model,sample,batches=compile_request(path,'shuffled',seed)
    events=chunk_events(batches,{o.id:o.bytes for o in model.memory_objects},2**20)
    distance=np.asarray(stack_distances(events['identities']));batch=np.asarray(events['batch_ids'])
    fill=np.asarray(events['fills'],dtype=np.int64);requested=np.asarray(events['requested'],dtype=np.int64)
    role=np.asarray(events['roles']);expert=events['role_names'].index('moe/routed_expert_weights');rows=[];counters=[]
    for cap in (4*2**30,8*2**30,16*2**30):
        hit=(distance>=0)&(distance<cap//2**20)
        for scope in ('all_weights','experts'):
            mask=(batch>0)&((role==expert) if scope=='experts' else True)
            rows.append(dict(task=source['task'],request=source['request'],seed=seed,cache_bytes=cap,scope=scope,
                requested_bytes=int(requested[mask].sum()),fill_bytes=int(fill[mask&~hit].sum()),hit_bytes=int(requested[mask&hit].sum())))
        h=np.bincount(batch,weights=requested*hit);m=np.bincount(batch,weights=requested*~hit);f=np.bincount(batch,weights=fill*~hit)
        for i in range(sample.decode_tokens+1):counters.append(dict(task=source['task'],request=source['request'],seed=seed,
            cache_bytes=cap,batch=i,hit_bytes=int(h[i]),miss_requested_bytes=int(m[i]),fill_bytes=int(f[i])))
    print('additional order seed',source['task'],source['request'],seed,flush=True)
    return rows,counters


def write_csv(path,rows):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distances',type=Path,default=ROOT/'out/moe-qwen-reuse-distance-90request-20261206')
    parser.add_argument('--prior-results',type=Path,default=ROOT/'out/moe-qwen-reuse-results-90request-20261206')
    parser.add_argument('--native',type=Path,default=ROOT/'out/moe-order-validation-20261206')
    parser.add_argument('--workers',type=int,default=3);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();plan=json.loads((args.distances/'plan.json').read_text());args.out.mkdir(parents=True,exist_ok=False)
    sources=plan['sources'];write_json(args.out/'plan.json',dict(selection=artifact(args.distances/'plan.json'),
        script=artifact(Path(__file__)),compiler_provenance=compiler_provenance(),
        design='all90 fixed Qwen requests; additional shuffle seeds2/3, capacities4/8/16GiB,16layers,1MiB,fullPrefill+128decode; seed1/real from existing exact logical analysis',
        inference='per-request mean of three shuffled fill values before real/mean ratio; request bootstrap, not treating three seeds as extra requests; seed ranges descriptive',
        limitation='exact logical chunk traffic only; no native timing for expanded seeds; three fixed RNG seeds not exhaustive permutation expectation'))
    rows=[];counters=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for a,b in pool.map(profile,[(s,seed) for s in sources for seed in (2,3)]):rows.extend(a);counters.extend(b)
    with (args.prior_results/'by_request.csv').open() as stream:prior=list(csv.DictReader(stream))
    real={}
    for row in prior:
        if int(row['cache_bytes']) not in (4*2**30,8*2**30,16*2**30):continue
        key=row['task'],row['request'],int(row['cache_bytes']),row['scope']
        if row['route']=='real':real[key]=int(row['fill_bytes'])
        else:rows.append(dict(task=row['task'],request=row['request'],seed=1,cache_bytes=int(row['cache_bytes']),scope=row['scope'],
            requested_bytes=int(row['requested_bytes']),fill_bytes=int(row['fill_bytes']),hit_bytes=int(row['hit_bytes'])))
    groups=defaultdict(list)
    for row in rows:groups[row['task'],row['request'],row['cache_bytes'],row['scope']].append(row)
    effects=[]
    for key,group in sorted(groups.items()):
        if {r['seed'] for r in group}!={1,2,3} or len(group)!=3:raise ValueError('three-seed condition incomplete')
        baseline=real[key];means=sum(r['fill_bytes'] for r in group)/3
        values=[1-baseline/r['fill_bytes'] for r in group]
        effects.append(dict(zip(('task','request','cache_bytes','scope'),key),real_fill_bytes=baseline,
            mean_shuffle_fill_bytes=means,relative_reduction=1-baseline/means,minimum_seed_effect=min(values),maximum_seed_effect=max(values)))
    summary=[]
    for key in sorted({(r['task'],r['cache_bytes'],r['scope']) for r in effects}):
        group=[r for r in effects if (r['task'],r['cache_bytes'],r['scope'])==key]
        values=[r['relative_reduction'] for r in group]
        summary.append(dict(zip(('task','cache_bytes','scope'),key),requests=len(group),negative_requests=sum(v<0 for v in values),
            any_seed_negative_requests=sum(r['minimum_seed_effect']<0 for r in group),**bootstrap_mean(values)))
    lookup={(r['task'],r['request'],r['seed'],r['cache_bytes'],r['batch']):r for r in counters};checks=[]
    native=json.loads((args.native/'matrix.json').read_text())
    for name in native['commands']:
        run=args.native/name;workflow=json.loads((run/'workflow.json').read_text())
        if workflow['route_mode']!='shuffled' or workflow['seed'] not in (2,3):continue
        raw=Path(workflow['raw_source']['path']);task='/'.join(raw.parts[-3:-1]);request=raw.stem
        for batch in range(129):
            receipt=json.loads((run/'weights-hbf-staged/batches'/f'{batch:04d}'/'remap.json').read_text())['state_after']['weight_cache']['batch_counters']
            expected=lookup[task,request,workflow['seed'],8*2**30,batch]
            for metric in ('hit_bytes','miss_requested_bytes','fill_bytes'):
                if receipt.get(metric,0)!=expected[metric]:raise ValueError('additional seed native counter mismatch')
        checks.append(dict(run=str(run.resolve()),verified_batches=129,workflow=artifact(run/'workflow.json')))
    if len(checks)!=6:raise ValueError('expected six archived seed2/3 native runs')
    write_csv(args.out/'by_seed.csv',rows);write_csv(args.out/'batch_counters.csv',counters)
    write_csv(args.out/'paired_effects.csv',effects);write_csv(args.out/'request_summary.csv',summary)
    write_json(args.out/'completed.json',dict(requests=len(sources),extra_conditions=2*len(sources),native_checks=checks,
        total_verified_batches=129*len(checks),prior_results=artifact(args.prior_results/'by_request.csv')))


if __name__ == "__main__":
    main()
