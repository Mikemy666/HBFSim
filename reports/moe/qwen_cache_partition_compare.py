#!/usr/bin/env python3
"""Audit identical-demand unified vs partitioned native cache experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from reports.moe.qwen_cache_audit import inspect
from reports.moe.qwen_scale_audit import audit_run
from reports.moe.qwen_final_metrics import reduce_reads
from workloads.moe.qwen.closed_loop import artifact,write_json


def read(path):return json.loads(path.read_text())


def compare_pair(arguments):
    baseline,partitioned,task,request,capacity=arguments
    a,b=read(baseline/'workflow.json'),read(partitioned/'workflow.json')
    for key in ('original_layers','simulated_layers','prefill_tokens','decode_steps','activation_coverage',
                'raw_source','simulator','system_configs','route_mode','seed','expert_issue','issue_batch',
                'physical_heatmap_bins','resource_events','resource_batch'):
        if a[key]!=b[key]:raise ValueError('uncontrolled cache policy difference: '+key)
    for name in ('model','requests','router','run_config','model_audit'):
        if read(baseline/f'inputs/{name}.json')!=read(partitioned/f'inputs/{name}.json'):
            raise ValueError('canonical input changed: '+name)
    if read(baseline/'weights-hbf-staged/placement.json')!=read(partitioned/'weights-hbf-staged/placement.json'):
        raise ValueError('capacity or static backing layout changed')
    for batch in range(a['decode_steps']+1):
        left=read(baseline/'weights-hbf-staged/batches'/f'{batch:04d}'/'canonical.json')
        right=read(partitioned/'weights-hbf-staged/batches'/f'{batch:04d}'/'canonical.json')
        for key in ('operations','audit','model_sha256','request_trace_sha256','router_trace_sha256'):
            if left[key]!=right[key]:raise ValueError('logical operations or dependency DAG changed: '+key)
    rows=[];audits=[];roles=[]
    for policy,run in [('unified',baseline),('partitioned',partitioned)]:
        audit=audit_run(run,Path(a['raw_source']['path']));cache,role=inspect(run)
        audits.append(dict(policy=policy,run=str(run.resolve()),scale=audit,workflow=artifact(run/'workflow.json')))
        reads=[];durations=[];scheduler=0.;occupied=[];expert_occupied=[]
        for batch in range(1,a['decode_steps']+1):
            directory=run/'weights-hbf-staged/batches'/f'{batch:04d}'
            c=read(directory/'completion.json');r=read(directory/'remap.json')
            reads.append(c['transaction_latency_by_target']['HBF_LOGICAL']['read'])
            durations.append(c['blocking_finish_ns']-c['batch_origin_ns'])
            scheduler+=c['device_delta']['hbf']['stage_work']['scheduler_queue_wait_work_ns']
            receipt=r['state_after']['weight_cache']
            occupied.append(receipt['occupied_bytes'])
            if policy=='partitioned':
                expert_occupied.append(receipt['partitions']['expert']['occupied_bytes'])
        decoded=[r for r in cache if r['phase']=='decode']
        expert=[r for r in role if r['phase']=='decode' and r['role']=='moe/routed_expert_weights']
        requested=sum(r['requested_bytes'] for r in decoded);hit=sum(r['hit_bytes'] for r in decoded)
        rows.append(dict(task=task,request=request,policy=policy,cache_bytes=capacity,
            requested_bytes=requested,hit_bytes=hit,byte_hit_rate=hit/requested,
            expert_hit_rate=sum(r['hit_bytes'] for r in expert)/sum(r['requested_bytes'] for r in expert),
            expert_fill_bytes=sum(r['fill_bytes'] for r in expert),
            mean_decode_batch_ms=sum(durations)/len(durations)/1e6,
            mean_occupied_bytes=sum(occupied)/len(occupied),
            mean_expert_pool_occupied_bytes=None if not expert_occupied else sum(expert_occupied)/len(expert_occupied),
            hbf_scheduler_wait_work_ns=scheduler,**reduce_reads(reads,durations)))
        for role_name in sorted({r['role'] for r in role}):
            selected=[r for r in role if r['phase']=='decode' and r['role']==role_name]
            roles.append(dict(task=task,request=request,cache_bytes=capacity,policy=policy,role=role_name,
                **{key:sum(r[key] for r in selected) for key in ('requested_bytes','hit_bytes','fill_bytes')}))
    if rows[0]['requested_bytes']!=rows[1]['requested_bytes']:raise ValueError('demand not conserved')
    print('audited same-budget partition',task,request,capacity//2**30,'GiB',flush=True)
    return rows,roles,audits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix',type=Path);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--baseline-root',type=Path,help='explicit matching unified runs for request expansion, each named REQUEST-real')
    parser.add_argument('--projection',type=Path,help='independently reconcile exact per-pool logical counters for the SAME reservation')
    args=parser.parse_args();matrix=read(args.matrix/'matrix.json');completed=read(args.matrix/'completed.json')
    if set(completed['runs'])!=set(matrix['commands']):raise ValueError('partition matrix incomplete')
    args.out.mkdir(parents=True,exist_ok=False);jobs=[]
    roots={4:ROOT/'out/moe-order-capacity-4g-20261206',8:ROOT/'out/moe-order-validation-20261206',
           16:ROOT/'out/moe-order-capacity-16g-20261206'}
    for request in matrix['config']['requests']:
        for capacity in matrix['config']['cache_capacities_gib']:
            baseline_root=args.baseline_root if args.baseline_root is not None else roots[capacity]
            jobs.append((baseline_root/(request['name']+'-real'),
                args.matrix/(request['name']+f'-partition-{capacity}g'),request['task'],request['id'],capacity*2**30))
    rows=[];roles=[];audits=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for r,o,a in pool.map(compare_pair,jobs):rows.extend(r);roles.extend(o);audits.extend(a)
    effects=[]
    for task,request,cap in sorted({(r['task'],r['request'],r['cache_bytes']) for r in rows}):
        pair=[r for r in rows if (r['task'],r['request'],r['cache_bytes'])==(task,request,cap)]
        a=next(r for r in pair if r['policy']=='unified');b=next(r for r in pair if r['policy']=='partitioned')
        for metric in ('hbf_logical_read_bytes','expert_fill_bytes','mean_decode_batch_ms','hbf_scheduler_wait_work_ns'):
            effects.append(dict(task=task,request=request,cache_bytes=cap,metric=metric,unified=a[metric],
                partitioned=b[metric],relative_reduction=1-b[metric]/a[metric]))
    for name,table in [('comparison',rows),('role_totals',roles),('paired_effects',effects)]:
        with (args.out/(name+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    projection_checks=[]
    if args.projection is not None:
        from reports.moe.qwen_partition_projection import reconcile_native_projection
        projection_checks=reconcile_native_projection(args.projection,[args.matrix])
    write_json(args.out/'manifest.json',dict(matrix=artifact(args.matrix/'matrix.json'),
        script=artifact(Path(__file__)),audits=audits,
        exact_stack_projection_checks=projection_checks,
        checks='same original source, system, native executable, canonical inputs, EVERY logical operation/dependency, and total HBM data budget; independent per-pool LRU counters and native transfer conservation',
        intervention='fixed allocation/eviction scope, disjoint HBM slot pools; HBM slot addresses/fill set may change as a consequence, backing layout stays identical',
        cost='stranded partition slots, expert capacity sacrificed, second LRU head; host control CPU time/metadata implementation not hardware calibrated; no extra data or preload',
        scope=dict(requests=len(matrix['config']['requests']),capacities_gib=matrix['config']['cache_capacities_gib'],interpretation='source-matrix paired experiment; no population CI or new policy generality claim')))


if __name__ == "__main__":
    main()
