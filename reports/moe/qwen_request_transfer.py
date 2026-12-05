#!/usr/bin/env python3
"""Evaluate fixed expert hotsets on independent requests, in both directions."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from reports.moe.qwen_multirequest import load_samples
from workloads.moe.qwen.closed_loop import artifact,write_json


def evaluate(source,target,num_experts,ks=(8,16,32)):
    a=Counter(e for r in source for e in r.expert_ids)
    b=Counter(e for r in target for e in r.expert_ids)
    if not source or not target:raise ValueError('both independent populations required')
    ranking=sorted(range(num_experts),key=lambda e:(-a[e],e))
    total=sum(b.values())
    return [dict(k=k,target_activations=total,covered_activations=sum(b[e] for e in ranking[:k]),
                 recall=sum(b[e] for e in ranking[:k])/total,uniform_expected=k/num_experts,
                 target_oracle_recall=sum(sorted(b.values(),reverse=True)[:k])/total) for k in ks]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',type=Path)
    p.add_argument('--out',required=True,type=Path);args=p.parse_args()
    manifest,samples=load_samples(args.dataset);tasks=defaultdict(list)
    for source,sample in samples:tasks[source['task']].append((source,sample))
    rows=[]
    for source,a in samples:
        for target,b in samples:
            if source['key']==target['key']:continue
            for layer in range(a.num_layers):
                train=[r for r in a.records if r.phase=='decode' and r.layer_id==layer]
                test=[r for r in b.records if r.phase=='decode' and r.layer_id==layer]
                for row in evaluate(train,test,a.num_experts):
                    rows.append(dict(source_task=source['task'],target_task=target['task'],
                        relation='same_task' if source['task']==target['task'] else 'cross_task',
                        source_request=source['key'],target_request=target['key'],layer=layer,**row))
    args.out.mkdir(parents=True,exist_ok=False)
    summary=[]
    for source_task in sorted(tasks):
        for target_task in sorted(tasks):
            for k in (8,16,32):
                selected=[r for r in rows if r['source_task']==source_task and r['target_task']==target_task and r['k']==k]
                summary.append(dict(source_task=source_task,target_task=target_task,k=k,
                    directions=len({(r['source_request'],r['target_request']) for r in selected}),
                    layer_pairs=len(selected),mean_recall=sum(r['recall'] for r in selected)/len(selected),
                    minimum_layer_recall=min(r['recall'] for r in selected),maximum_layer_recall=max(r['recall'] for r in selected),
                    mean_target_oracle_recall=sum(r['target_oracle_recall'] for r in selected)/len(selected)))
    for name,table in [('transfer_by_layer',rows),('task_summary',summary)]:
        with (args.out/(name+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    write_json(args.out/'manifest.json',dict(dataset=artifact(args.dataset/'manifest.json'),script=artifact(Path(__file__)),
        classification='Derived from trace',training='source request complete decode hotset',evaluation='different request complete decode',
        tie_break='source count descending, expert ID ascending; never target-ranked',
        limitations=['two requests per task, descriptive only','source complete decode must precede deployment on target',
                     'fixed hotset transfer, not conditional-model generalization','no HBF residency or prefetch speedup claim']))


if __name__=='__main__':main()
