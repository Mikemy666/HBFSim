#!/usr/bin/env python3
"""Request-level native order effects over a fixed first-ten-per-task subset."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact,write_json
from reports.moe.qwen_final_metrics import reduce_reads
from reports.moe.qwen_reuse_results import reconcile_native


def read(path):return json.loads(path.read_text())


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('expansion',type=Path)
    parser.add_argument('--prior',type=Path,default=ROOT/'out/moe-order-current-version-anchor-20261206')
    parser.add_argument('--distances',type=Path,default=ROOT/'out/moe-qwen-reuse-distance-90request-20261206')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();matrix=read(args.expansion/'matrix.json');completed=read(args.expansion/'completed.json')
    if set(completed['runs'])!=set(matrix['commands']):raise ValueError('expansion matrix incomplete')
    args.out.mkdir(parents=True,exist_ok=False)
    requests=list(matrix['config']['requests'])
    old=read(args.prior/'matrix.json')
    requests.extend(old['config']['requests'])
    if len(requests)!=30 or len({(r['task'],r['id']) for r in requests})!=30:raise ValueError('fixed30 sample identities differ')
    for task,start in [('mmlu/abstract_algebra',0),('mmlu/computer_security',1471),('livecodebench/execution',0)]:
        if {int(r['id']) for r in requests if r['task']==task}!=set(range(start,start+10)):
            raise ValueError('first10 IDs per task not conserved')
    rows=[];sources=[]
    for request in sorted(requests,key=lambda r:(r['task'],int(r['id']))):
        root=args.prior if request in old['config']['requests'] else args.expansion
        analysis=root/(request['name']+'-analysis')
        manifest=read(analysis/'manifest.json')
        if manifest['audits']!='all route, dependency, capacity and independent chunk-LRU audits passed':
            raise ValueError('native order audit contract not passed')
        controls=read_csv(analysis/'comparison.csv')
        for route in ('real','shuffled'):
            row=next(r for r in controls if r['route']==route and int(r['seed'])==1)
            run=root/row['run'];workflow=read(run/'workflow.json')
            if workflow.get('nonexpert_cache_bytes',0)!=0:raise ValueError('population contains partitioned policy')
            for source in [workflow['raw_source'],workflow['simulator'],*workflow['system_configs']]:
                if artifact(Path(source['path']))!=source:raise ValueError('native input/system/executable changed')
            reads=[];durations=[];scheduler=0.
            for batch in range(1,129):
                c=read(run/'weights-hbf-staged/batches'/f'{batch:04d}'/'completion.json')
                if c['result']!='pass':raise ValueError('failed native batch')
                reads.append(c['transaction_latency_by_target']['HBF_LOGICAL']['read'])
                durations.append(c['blocking_finish_ns']-c['batch_origin_ns'])
                scheduler+=c['device_delta']['hbf']['stage_work']['scheduler_queue_wait_work_ns']
            metric=reduce_reads(reads,durations)
            if metric['hbf_logical_read_bytes']!=int(row['hbf_weight_fill_bytes']):raise ValueError('native summary byte mismatch')
            rows.append(dict(task=request['task'],request=request['id'],route=route,
                source_run=str(run.resolve()),source_session='current-version-offset2-anchor' if root==args.prior else 'current-expansion',
                hbf_fill_bytes=int(row['hbf_weight_fill_bytes']),expert_fill_bytes=int(row['expert_fill_bytes']),
                expert_hit_rate=float(row['expert_byte_hit_rate']),mean_decode_batch_ms=float(row['mean_decode_batch_ms']),
                hbf_scheduler_wait_work_ns=scheduler,**metric))
            sources.append(dict(workflow=artifact(run/'workflow.json'),audit=artifact(analysis/'manifest.json')))
        print('population metrics',request['name'],flush=True)
    effects=[]
    for task,request in sorted({(r['task'],r['request']) for r in rows}):
        real=next(r for r in rows if (r['task'],r['request'],r['route'])==(task,request,'real'))
        shuffled=next(r for r in rows if (r['task'],r['request'],r['route'])==(task,request,'shuffled'))
        for metric in ('hbf_fill_bytes','expert_fill_bytes','mean_decode_batch_ms','parent_mean_latency_ns','hbf_scheduler_wait_work_ns'):
            a,b=real[metric],shuffled[metric]
            effects.append(dict(task=task,request=request,metric=metric,real=a,shuffled=b,
                relative_reduction=1-a/b,absolute_saved=b-a))
    summary=[]
    for task,metric in sorted({(r['task'],r['metric']) for r in effects}):
        group=[r for r in effects if (r['task'],r['metric'])==(task,metric)];values=[r['relative_reduction'] for r in group]
        summary.append(dict(task=task,metric=metric,requests=len(values),**bootstrap_mean(values),
            negative_requests=sum(v<0 for v in values),minimum=min(values),maximum=max(values)))
    native_equivalence=reconcile_native(args.distances,[args.expansion,args.prior])
    write_csv(args.out/'native_runs.csv',rows);write_csv(args.out/'paired_effects.csv',effects)
    write_csv(args.out/'request_summary.csv',summary)
    write_json(args.out/'manifest.json',dict(matrix=artifact(args.expansion/'matrix.json'),sources=sources,
        script=artifact(Path(__file__)),native_distance_equivalence=native_equivalence,
        classification='Measured in simulator; 30 fixed source requests ×real/shuffle(seed1), 16layers,8GiB,1MiB,complete prefill+128decode',
        historical='offset2 current-version reruns; four early expansion runs use pinned old unified entrypoint, with explicit source differences and six-anchor/774-batch equivalence audit; not claiming all source bytes identical',
        uncertainty='request-paired ratio before2000-draw seed20261206 bootstrap; fixed first10 IDs not random population, intervals empirical; one seed no RNG-seed uncertainty estimate',
        limits='Qwen depth ablation and modeled compute only, not other model native performance/full-model TPOT; negative outcomes retained, wait work not critical path'))


if __name__ == "__main__":
    main()
