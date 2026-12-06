#!/usr/bin/env python3
"""Split audited policy effects into startup and later decode, never assert steady state."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json
from reports.moe.qwen_cache_audit import inspect


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('comparison',type=Path)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--startup-steps',type=int,default=16)
    args=parser.parse_args();manifest=json.loads((args.comparison/'manifest.json').read_text());args.out.mkdir(parents=True,exist_ok=False)
    rows=[];roles=[];batches=[];batch_roles=[]
    for audit in manifest['audits']:
        run=Path(audit['run']);workflow=json.loads((run/'workflow.json').read_text())
        raw=Path(workflow['raw_source']['path']);task='/'.join(raw.parts[-3:-1]);request=raw.stem
        placement=json.loads((run/'weights-hbf-staged/placement.json').read_text());capacity=placement['hbm_model_cache_bytes']
        counters,by_role=inspect(run)
        durations={}
        for batch in range(1,workflow['decode_steps']+1):
            completion=json.loads((run/'weights-hbf-staged/batches'/f'{batch:04d}'/'completion.json').read_text())
            durations[batch]=completion['blocking_finish_ns']-completion['batch_origin_ns']
        for row in counters:
            if row['batch'] not in durations:continue
            batches.append(dict(task=task,request=request,cache_bytes=capacity,policy=audit['policy'],
                batch=row['batch'],hbf_fill_bytes=row['fill_bytes'],expert_fill_bytes=row['expert_fill_bytes'],
                batch_ms=durations[row['batch']]/1e6))
        for row in by_role:
            if row['batch'] not in durations:continue
            batch_roles.append(dict(task=task,request=request,cache_bytes=capacity,policy=audit['policy'],**row))
        for stage in ('startup','later'):
            ids=[i for i in durations if (i<=args.startup_steps)==(stage=='startup')]
            selected=[r for r in counters if r['batch'] in ids]
            rows.append(dict(task=task,request=request,cache_bytes=capacity,policy=audit['policy'],stage=stage,
                decode_batches=len(ids),hbf_fill_bytes=sum(r['fill_bytes'] for r in selected),
                mean_batch_ms=None if not ids else sum(durations[i] for i in ids)/len(ids)/1e6))
            for role in sorted({r['role'] for r in by_role}):
                chosen=[r for r in by_role if r['batch'] in ids and r['role']==role]
                roles.append(dict(task=task,request=request,cache_bytes=capacity,policy=audit['policy'],stage=stage,
                    role=role,requested_bytes=sum(r['requested_bytes'] for r in chosen),hit_bytes=sum(r['hit_bytes'] for r in chosen),
                    fill_bytes=sum(r['fill_bytes'] for r in chosen)))
    effects=[]
    for task,request,cap,stage in sorted({(r['task'],r['request'],r['cache_bytes'],r['stage']) for r in rows}):
        group=[r for r in rows if (r['task'],r['request'],r['cache_bytes'],r['stage'])==(task,request,cap,stage)]
        a=next(r for r in group if r['policy']=='unified');b=next(r for r in group if r['policy']=='partitioned')
        for metric in ('hbf_fill_bytes','mean_batch_ms'):
            real,candidate=a[metric],b[metric]
            effects.append(dict(task=task,request=request,cache_bytes=cap,stage=stage,metric=metric,
                unified=real,partitioned=candidate,relative_reduction=None if not real else 1-candidate/real))
    per_batch=[]
    for task,request,cap,batch in sorted({(r['task'],r['request'],r['cache_bytes'],r['batch']) for r in batches}):
        pair=[r for r in batches if (r['task'],r['request'],r['cache_bytes'],r['batch'])==(task,request,cap,batch)]
        a=next(r for r in pair if r['policy']=='unified');b=next(r for r in pair if r['policy']=='partitioned')
        per_batch.append(dict(task=task,request=request,cache_bytes=cap,batch=batch,
            saved_fill_bytes=a['hbf_fill_bytes']-b['hbf_fill_bytes'],
            saved_expert_fill_bytes=a['expert_fill_bytes']-b['expert_fill_bytes'],saved_batch_ms=a['batch_ms']-b['batch_ms']))
    lifetime=[]
    for task,request,cap in sorted({(r['task'],r['request'],r['cache_bytes']) for r in per_batch}):
        pair=[r for r in per_batch if (r['task'],r['request'],r['cache_bytes'])==(task,request,cap)]
        changed=[r['batch'] for r in pair if r['saved_fill_bytes']!=0]
        lifetime.append(dict(task=task,request=request,cache_bytes=cap,
            first_changed_fill_batch=min(changed) if changed else None,last_changed_fill_batch=max(changed) if changed else None,
            changed_fill_batches=len(changed),positive_fill_batches=sum(r['saved_fill_bytes']>0 for r in pair),
            negative_fill_batches=sum(r['saved_fill_bytes']<0 for r in pair),
            changed_expert_fill_batches=sum(r['saved_expert_fill_bytes']!=0 for r in pair),
            saved_fill_bytes=sum(r['saved_fill_bytes'] for r in pair)))
    for name,table in [('segments',rows),('role_segments',roles),('paired_effects',effects),
                       ('batches',batches),('batch_roles',batch_roles),('batch_effects',per_batch),('lifetime',lifetime)]:
        with (args.out/(name+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    write_json(args.out/'manifest.json',dict(input=artifact(args.comparison/'manifest.json'),script=artifact(Path(__file__)),
        startup_steps=args.startup_steps,classification='Derived from audited native completions and independently replayed role counts',
        limitation='later means remaining decode after firstN; not proof of steady state; no resetting prefill/cache between stages; no extrapolation to longer outputs'))


if __name__ == "__main__":
    main()
