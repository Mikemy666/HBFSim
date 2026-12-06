#!/usr/bin/env python3
"""Reduce exact logical capacity curves and reconcile them with native receipts."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact,write_json


def read_csv(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def write_csv(path,rows):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def reconcile_native(results,roots):
    counters={(r['task'],r['request'],r['route'],int(r['cache_bytes']),int(r['batch'])):r
              for r in read_csv(results/'batch_counters.csv')}
    checks=[]
    for root in roots:
        for run in sorted(p for p in root.iterdir() if p.is_dir() and (p/'workflow.json').is_file()):
            if not (run/'comparison.csv').is_file():continue
            workflow=json.loads((run/'workflow.json').read_text())
            if workflow.get('nonexpert_cache_bytes',0):continue
            if workflow['route_mode'] not in ('real','shuffled') or workflow['seed']!=1:continue
            raw=Path(workflow['raw_source']['path']);task='/'.join(raw.parts[-3:-1]);request=raw.stem
            # This independent analysis is deliberately the fixed 16-layer,
            # full-128-step workload, not other archived diagnostic workloads.
            if workflow['simulated_layers']!=16 or workflow['decode_steps']!=128:continue
            placement=json.loads((run/'weights-hbf-staged/placement.json').read_text())
            cap=placement['hbm_model_cache_bytes'];chunk=placement['model_load_chunk_bytes']
            if chunk!=2**20:raise ValueError('native chunk differs from analysis')
            checked=0
            for batch in range(129):
                native=json.loads((run/'weights-hbf-staged/batches'/f'{batch:04d}'/'remap.json').read_text())
                count=native['state_after']['weight_cache']['batch_counters']
                row=counters[task,request,workflow['route_mode'],cap,batch]
                for metric in ('hit_bytes','miss_requested_bytes','fill_bytes'):
                    if int(row[metric])!=count.get(metric,0):
                        raise ValueError(f'exact stack/native discrepancy {run} batch{batch} {metric}')
                checked+=1
            checks.append(dict(run=str(run.resolve()),task=task,request=request,route=workflow['route_mode'],
                cache_bytes=cap,verified_batches=checked,workflow=artifact(run/'workflow.json')))
    if not checks:raise ValueError('no complete native runs reconciled')
    return checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('--native-roots',nargs='+',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    rows=read_csv(args.results/'capacity_by_role.csv');groups=defaultdict(list)
    for row in rows:groups[row['task'],row['request'],row['route'],int(row['cache_bytes'])].append(row)
    requests=[]
    for (task,request,route,capacity),group in sorted(groups.items()):
        for scope in ('all_weights','experts'):
            selected=group if scope=='all_weights' else [r for r in group if r['role']=='moe/routed_expert_weights']
            totals={key:sum(int(r[key]) for r in selected) for key in ('requested_bytes','hit_bytes','fill_bytes','cold_fill_bytes')}
            requests.append(dict(task=task,request=request,route=route,cache_bytes=capacity,scope=scope,
                **totals,byte_hit_rate=totals['hit_bytes']/totals['requested_bytes']))
    effects=[]
    for task,request,capacity,scope in sorted({(r['task'],r['request'],r['cache_bytes'],r['scope']) for r in requests}):
        selected=[r for r in requests if (r['task'],r['request'],r['cache_bytes'],r['scope'])==(task,request,capacity,scope)]
        real=next(r for r in selected if r['route']=='real');shuffled=next(r for r in selected if r['route']=='shuffled')
        effects.append(dict(task=task,request=request,cache_bytes=capacity,scope=scope,
            logical_demand_bytes=real['requested_bytes'],real_fill_bytes=real['fill_bytes'],
            shuffled_fill_bytes=shuffled['fill_bytes'],
            relative_fill_reduction=1-real['fill_bytes']/shuffled['fill_bytes'],
            real_hit_rate=real['byte_hit_rate'],shuffled_hit_rate=shuffled['byte_hit_rate'],
            hit_rate_difference=real['byte_hit_rate']-shuffled['byte_hit_rate']))
        if real['requested_bytes']!=shuffled['requested_bytes']:raise ValueError('demand changed under order transform')
    summary=[]
    for task,capacity,scope in sorted({(r['task'],r['cache_bytes'],r['scope']) for r in effects}):
        group=[r for r in effects if (r['task'],r['cache_bytes'],r['scope'])==(task,capacity,scope)]
        for metric in ('relative_fill_reduction','real_hit_rate','shuffled_hit_rate','hit_rate_difference'):
            values=[r[metric] for r in group]
            summary.append(dict(task=task,cache_bytes=capacity,scope=scope,metric=metric,
                requests=len(group),**bootstrap_mean(values),positive_requests=sum(v>0 for v in values),
                negative_requests=sum(v<0 for v in values),zero_requests=sum(v==0 for v in values),
                minimum=min(values),maximum=max(values)))
    checks=reconcile_native(args.results,args.native_roots)
    write_csv(args.out/'by_request.csv',requests);write_csv(args.out/'paired_effects.csv',effects)
    write_csv(args.out/'request_summary.csv',summary)
    write_json(args.out/'manifest.json',dict(input=artifact(args.results/'completed.json'),
        script=artifact(Path(__file__)),native_reconciliation=checks,
        classification='Exact logical-order LRU capacity analysis; native equivalence checked per completed batch where available; no timing predicted',
        inference='paired request effects before 2000-draw seed20261206 bootstrap; fixed ascending-ID subset empirical intervals, not random task-population inference; one shuffle seed',
        sampling='all selected requests retained, including counterexamples; equal request weights; capacity curves use same sequence and prefill state'))


if __name__ == "__main__":
    main()
