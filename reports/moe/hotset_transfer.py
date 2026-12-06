#!/usr/bin/env python3
"""Two-fold request-held-out task hotsets; no target-decode information in ranks."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.analysis.hotsets import coverage,ranked_experts,request_mean_frequency
from workloads.moe.analysis.routing_audit import architecture
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact,write_json


def write_csv(path,rows):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    import numpy as np
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,default=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();manifest=json.loads(args.selection.read_text());args.out.mkdir(parents=True,exist_ok=False)
    samples=defaultdict(list);split=[];layer_rows=[];request_rows=[]
    for source in manifest['sources']:
        path=Path(source['source']['path'])
        if artifact(path)!=source['source']:raise ValueError('locked routing source changed')
        config=json.loads((ROOT/'data/moe/raw'/source['model']/'metadata/config.json').read_text());shape=architecture(config)
        n=shape['experts'];layers=source['structure']['routed_layer_ids'];raw=json.loads(path.read_text())
        pre=np.asarray([np.bincount(np.asarray(raw[0][str(l)]).ravel(),minlength=n) for l in layers])
        dec=np.asarray([np.bincount(np.asarray([r[str(l)][0] for r in raw[1:]]).ravel(),minlength=n) for l in layers])
        samples[source['model'],source['task']].append(dict(request=source['request'],prefill=pre,decode=dec,layers=layers))
    models=sorted({model for model,task in samples});tasks=sorted({task for model,task in samples})
    for key in samples:samples[key].sort(key=lambda r:int(r['request']))
    for model in models:
        for target_task in tasks:
            targets=samples[model,target_task];middle=len(targets)//2
            for test_fold in (0,1):
                test=targets[:middle] if test_fold==0 else targets[middle:]
                train_by_task={}
                for task in tasks:
                    group=samples[model,task];half=len(group)//2
                    train=group[half:] if test_fold==0 else group[:half]
                    train_by_task[task]=train
                    split.append(dict(model=model,target_task=target_task,test_fold=test_fold,source_task=task,
                        train_ids=[r['request'] for r in train],test_ids=[r['request'] for r in test]))
                train_by_task['all_tasks']=[r for task in tasks for r in train_by_task[task]]
                ranks={source:[ranked_experts(row) for row in request_mean_frequency([r['decode'] for r in train])]
                       for source,train in train_by_task.items()}
                # Training targets come solely from the OTHER fold, even for
                # pooled-task ranks. Cross-task IDs are unrelated identities.
                if set(r['request'] for r in train_by_task[target_task])&set(r['request'] for r in test):
                    raise ValueError('request-held-out split leaked target')
                for target in test:
                    pre_ranks=[ranked_experts(row) for row in target['prefill']]
                    oracle=[ranked_experts(row) for row in target['decode']]
                    for size in (5,10,16,20):
                        baseline=[]
                        for i,layer in enumerate(target['layers']):
                            counts=target['decode'][i];n=len(counts)
                            row=dict(model=model,task=target_task,request=target['request'],test_fold=test_fold,
                                physical_layer=layer,k=size,prefill_coverage=coverage(counts,pre_ranks[i][:size]),
                                decode_oracle_coverage=coverage(counts,oracle[i][:size]),uniform_expected_coverage=size/n)
                            for source in train_by_task:
                                label='global' if source=='all_tasks' else ('same_task' if source==target_task else 'cross_'+source.replace('/','__'))
                                row[label+'_coverage']=coverage(counts,ranks[source][i][:size])
                            baseline.append(row);layer_rows.append(row)
                        metrics=['prefill_coverage','decode_oracle_coverage','uniform_expected_coverage','same_task_coverage','global_coverage']
                        cross_keys=[key for key in baseline[0] if key.startswith('cross_')]
                        record=dict(model=model,task=target_task,request=target['request'],test_fold=test_fold,k=size,
                            same_task_training_requests=len(train_by_task[target_task]),
                            global_training_requests=len(train_by_task['all_tasks']),
                            **{metric:sum(r[metric] for r in baseline)/len(baseline) for metric in metrics})
                        record['cross_task_mean_coverage']=sum(r[key] for r in baseline for key in cross_keys)/(len(baseline)*len(cross_keys))
                        record['same_minus_cross']=record['same_task_coverage']-record['cross_task_mean_coverage']
                        record['same_minus_global']=record['same_task_coverage']-record['global_coverage']
                        record['same_minus_prefill']=record['same_task_coverage']-record['prefill_coverage']
                        request_rows.append(record)
        print('held-out hotsets completed',model,flush=True)
    # Cross-task column names differ by target task; keep that long-form.
    long=[]
    for row in layer_rows:
        identity={k:v for k,v in row.items() if not k.endswith('_coverage')}
        for key,value in row.items():
            if key.endswith('_coverage'):long.append(dict(**identity,predictor=key,coverage=value))
    write_csv(args.out/'by_layer.csv',long);write_csv(args.out/'by_request.csv',request_rows)
    summary=[]
    metrics=['prefill_coverage','same_task_coverage','global_coverage','cross_task_mean_coverage','decode_oracle_coverage',
             'same_minus_cross','same_minus_global','same_minus_prefill']
    for model,task,size in sorted({(r['model'],r['task'],r['k']) for r in request_rows}):
        group=[r for r in request_rows if (r['model'],r['task'],r['k'])==(model,task,size)]
        for metric in metrics:
            values=[r[metric] for r in group]
            summary.append(dict(model=model,task=task,k=size,requests=len(group),metric=metric,
                **bootstrap_mean(values),negative_requests=sum(v<0 for v in values),minimum=min(values),maximum=max(values)))
    write_csv(args.out/'request_summary.csv',summary)
    write_json(args.out/'manifest.json',dict(source=artifact(args.selection),split=split,
        scripts=[artifact(Path(__file__)),artifact(ROOT/'workloads/moe/analysis/hotsets.py')],
        selection='all356 complete locked requests; ascending ID split at floor(n/2), two crossfit directions; all target requests held out of every training pool',
        ranking='mean of each training request normalized expert frequencies per physical layer; equal request weights, ties expertID; k is absolute5/10/16/20 experts',
        prefill='target prompt only; no target decode counts used for ranking; full target decode only for evaluation and explicitly offline oracle',
        uncertainty='2000 fixed-seed request bootstrap of crossfitted scores; overlapping training sets NOT retrained during bootstrap, intervals conditional on locked training folds; no claim of unconditional learning algorithm uncertainty',
        limits='offline task-labelled training; task metadata assumed available; no static resident cache or native prefetch implementation; unequal source fold sizes reported, no matched-language claim; global pool has more training requests'))


if __name__ == "__main__":
    main()
