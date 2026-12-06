#!/usr/bin/env python3
"""Fixed-role partition traffic on all locked requests; native counters audited separately."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from reports.moe.qwen_reuse_distance import compile_request,compiler_provenance
from workloads.moe.analysis.reuse_distance import chunk_events,stack_distances
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact,write_json


def reconcile_native_projection(results,roots):
    with (results/'batch_counters.csv').open() as stream:rows=list(csv.DictReader(stream))
    counters={(r['task'],r['request'],int(r['cache_bytes']),int(r['batch'])):r for r in rows}
    plan=json.loads((results/'plan.json').read_text());checks=[]
    for root in roots:
        for run in sorted(p for p in root.iterdir() if p.is_dir() and (p/'workflow.json').exists()):
            if not (run/'comparison.csv').exists():continue
            workflow=json.loads((run/'workflow.json').read_text())
            if workflow['nonexpert_cache_bytes']!=plan['nonexpert_cache_bytes']:
                raise ValueError('native reservation differs from projected reservation')
            raw=Path(workflow['raw_source']['path']);task='/'.join(raw.parts[-3:-1]);request=raw.stem
            placement=json.loads((run/'weights-hbf-staged/placement.json').read_text());cap=placement['hbm_model_cache_bytes']
            for batch in range(workflow['decode_steps']+1):
                native=json.loads((run/'weights-hbf-staged/batches'/f'{batch:04d}'/'remap.json').read_text())
                receipt=native['state_after']['weight_cache']
                if receipt['policy']!='role_partitioned_lru':raise ValueError('not the projected policy')
                predicted=counters[task,request,cap,batch]
                for metric in ('hit_bytes','miss_requested_bytes','fill_bytes'):
                    if int(predicted[metric])!=receipt['batch_counters'].get(metric,0):
                        raise ValueError('partition stack/native counters disagree: '+metric)
            checks.append(dict(run=str(run.resolve()),verified_batches=workflow['decode_steps']+1,
                workflow=artifact(run/'workflow.json')))
    if not checks:raise ValueError('no complete native partition run reconciled')
    return checks


def project(arguments):
    import numpy as np
    source,capacities,fixed,output=arguments;path=Path(source['source']['path'])
    if artifact(path)!=source['source']:raise ValueError('locked input changed')
    model,sample,batches=compile_request(path,'real',1)
    events=chunk_events(batches,{o.id:o.bytes for o in model.memory_objects},2**20)
    identities=np.asarray(events['identities']);role=np.asarray(events['roles']);batch=np.asarray(events['batch_ids'])
    requested=np.asarray(events['requested'],dtype=np.int64);fill=np.asarray(events['fills'],dtype=np.int64)
    expert_id=events['role_names'].index('moe/routed_expert_weights');expert=role==expert_id
    distances=np.empty(len(identities),dtype=np.int32)
    for mask in (expert,~expert):distances[mask]=stack_distances(identities[mask])
    rows=[];batch_rows=[]
    for cap in capacities:
        hit=(distances>=0)&(distances<np.where(expert,(cap-fixed)//2**20,fixed//2**20))
        for role_id,name in enumerate(events['role_names']):
            mask=(batch>0)&(role==role_id);r=requested[mask];f=fill[mask];h=hit[mask]
            rows.append(dict(task=source['task'],request=source['request'],cache_bytes=cap,
                nonexpert_cache_bytes=fixed,role=name,requested_bytes=int(r.sum()),
                hit_bytes=int(r[h].sum()),fill_bytes=int(f[~h].sum())))
        h=np.bincount(batch,weights=requested*hit,minlength=sample.decode_tokens+1)
        m=np.bincount(batch,weights=requested*(~hit),minlength=sample.decode_tokens+1)
        f=np.bincount(batch,weights=fill*(~hit),minlength=sample.decode_tokens+1)
        for i in range(sample.decode_tokens+1):batch_rows.append(dict(task=source['task'],request=source['request'],
            cache_bytes=cap,batch=i,hit_bytes=int(h[i]),miss_requested_bytes=int(m[i]),fill_bytes=int(f[i])))
    print('projected fixed partition',source['task'],source['request'],flush=True)
    return rows,batch_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/experiments/qwen_cache_partition.json',
                        help='locked reservation config; use descriptor holdout config to test its derived size, never fit to target outcomes')
    parser.add_argument('--selection',type=Path,default=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json')
    parser.add_argument('--unified',type=Path,default=ROOT/'out/moe-qwen-reuse-results-90request-20261206')
    args=parser.parse_args();locked=json.loads(args.selection.read_text());args.out.mkdir(parents=True,exist_ok=False)
    sources=[s for s in locked['sources'] if s['model']=='Qwen/Qwen3-235B-A22B-FP8'];caps=[g*2**30 for g in (4,8,16)]
    config=json.loads(args.config.read_text());fixed=config['nonexpert_cache_bytes']
    if fixed<=0 or fixed>=min(caps) or fixed%2**20:raise ValueError('reservation must fit every capacity in whole1MiB slots')
    write_json(args.out/'plan.json',dict(source=artifact(args.selection),config=artifact(args.config),
        compiler_provenance=compiler_provenance(),
        script=artifact(Path(__file__)),capacities=caps,nonexpert_cache_bytes=fixed,
        scope='same locked reservation from config on ALL90 Qwen requests, full prefill+decode,16layers; no tuning by target outcomes',
        classification='exact logical per-pool LRU; does not predict transfer overlap, native slot pinning or performance'))
    rows=[];batches=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for a,b in pool.map(project,[(s,caps,fixed,args.out.resolve()) for s in sources]):rows.extend(a);batches.extend(b)
    def write(name,table):
        with (args.out/name).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    write('by_role.csv',rows);write('batch_counters.csv',batches)
    with (args.unified/'by_request.csv').open() as f:unified=list(csv.DictReader(f))
    effects=[]
    for source in sources:
        for cap in caps:
            for scope in ('all_weights','experts'):
                group=[r for r in rows if (r['task'],r['request'],r['cache_bytes'])==(source['task'],source['request'],cap)
                       and (scope=='all_weights' or r['role']=='moe/routed_expert_weights')]
                baseline=next(r for r in unified if (r['task'],r['request'],r['route'],r['scope'],int(r['cache_bytes']))==
                    (source['task'],source['request'],'real',scope,cap))
                demand=sum(r['requested_bytes'] for r in group);fill=sum(r['fill_bytes'] for r in group);hit=sum(r['hit_bytes'] for r in group)
                if demand!=int(baseline['requested_bytes']):raise ValueError('partition logical demand changed')
                effects.append(dict(task=source['task'],request=source['request'],cache_bytes=cap,scope=scope,
                    requested_bytes=demand,unified_fill_bytes=int(baseline['fill_bytes']),partitioned_fill_bytes=fill,
                    relative_fill_reduction=1-fill/int(baseline['fill_bytes']),
                    hit_rate_difference=hit/demand-float(baseline['byte_hit_rate'])))
    write('paired_effects.csv',effects);summary=[]
    for task,cap,scope in sorted({(r['task'],r['cache_bytes'],r['scope']) for r in effects}):
        group=[r for r in effects if (r['task'],r['cache_bytes'],r['scope'])==(task,cap,scope)]
        values=[r['relative_fill_reduction'] for r in group]
        summary.append(dict(task=task,cache_bytes=cap,scope=scope,requests=len(group),**bootstrap_mean(values),
            negative_requests=sum(v<0 for v in values),minimum=min(values),maximum=max(values)))
    write('request_summary.csv',summary)
    write_json(args.out/'completed.json',dict(requests=len(sources),capacity_role_rows=len(rows),
        uncertainty='paired fixed-subset request effects, seed20261206 2000-draw pointwise empirical bootstrap; all negative outcomes retained'))


if __name__ == "__main__":
    main()
