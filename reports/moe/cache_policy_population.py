#!/usr/bin/env python3
"""Combine audited same-budget cache interventions with paired request intervals."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact,write_json


def read_csv(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def write_csv(path,rows):
    with path.open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparisons',nargs='+',type=Path);parser.add_argument('--labels',nargs='+',required=True)
    parser.add_argument('--capacity-gib',type=int,default=8);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if len(args.comparisons)!=len(args.labels):raise ValueError('one policy label per audited comparison directory required')
    args.out.mkdir(parents=True,exist_ok=False);rows={};sources=[]
    for root,label in zip(args.comparisons,args.labels):
        manifest=json.loads((root/'manifest.json').read_text())
        if not manifest['audits']:raise ValueError('no native policy audits')
        for row in read_csv(root/'comparison.csv'):
            if int(row['cache_bytes'])!=args.capacity_gib*2**30:continue
            policy='unified' if row['policy']=='unified' else label
            record={**row,'policy':policy};key=row['task'],row['request'],policy
            if key in rows:
                if rows[key]!=record:raise ValueError('inconsistent duplicate reference or candidate')
            else:rows[key]=record
        sources.extend([artifact(root/'manifest.json'),artifact(root/'comparison.csv')])
    rows=list(rows.values());effects=[]
    for task,request in sorted({(r['task'],r['request']) for r in rows}):
        group=[r for r in rows if (r['task'],r['request'])==(task,request)]
        baseline=next(r for r in group if r['policy']=='unified')
        for candidate in group:
            if candidate['policy']=='unified':continue
            if candidate['requested_bytes']!=baseline['requested_bytes']:raise ValueError('data demand differs')
            for metric in ('hbf_logical_read_bytes','expert_fill_bytes','mean_decode_batch_ms','hbf_scheduler_wait_work_ns'):
                a,b=float(baseline[metric]),float(candidate[metric])
                effects.append(dict(task=task,request=request,policy=candidate['policy'],metric=metric,
                    unified=a,candidate=b,relative_reduction=1-b/a,absolute_saved=a-b))
    summary=[]
    for task,policy,metric in sorted({(r['task'],r['policy'],r['metric']) for r in effects}):
        group=[r for r in effects if (r['task'],r['policy'],r['metric'])==(task,policy,metric)]
        values=[r['relative_reduction'] for r in group]
        summary.append(dict(task=task,policy=policy,metric=metric,requests=len(values),**bootstrap_mean(values),
            negative_requests=sum(v<0 for v in values),minimum=min(values),maximum=max(values)))
    write_csv(args.out/'native_runs.csv',rows);write_csv(args.out/'paired_effects.csv',effects)
    write_csv(args.out/'request_summary.csv',summary)
    write_json(args.out/'manifest.json',dict(sources=sources,script=artifact(Path(__file__)),
        capacity_bytes=args.capacity_gib*2**30,labels=args.labels,requests=len({(r['task'],r['request']) for r in rows}),
        classification='Measured in simulator; each input comparison passed same-demand canonical/native and independent cache audits',
        uncertainty='paired request ratios before2000-draw fixedseed20261206 bootstrap; fixedID empirical, not random-population confidence; deterministic native repeats not independent samples',
        scopes='primary first10/task may combine3 current primary requests and27 expansion; holdout offset10/11/12 is separate second-stage diagnostic, never merged to select a favorable split'))


if __name__ == "__main__":
    main()
