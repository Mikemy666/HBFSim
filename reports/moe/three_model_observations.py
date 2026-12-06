#!/usr/bin/env python3
"""Configuration-checked routing observations; optional Llama text architecture."""
import argparse
from collections import Counter
import csv
import json
import random
from math import ceil,comb
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.analysis.routing_audit import architecture, audit
from workloads.moe.qwen.phase_similarity import spearman
from workloads.moe.qwen.closed_loop import artifact,write_json

MODELS=['Qwen/Qwen3-235B-A22B-FP8','cognitivecomputations/DeepSeek-R1-AWQ','moonshotai/Kimi-K2-Thinking']
TASKS={'mmlu/abstract_algebra':['0','1'],'mmlu/computer_security':['1471','1472'],'livecodebench/execution':['0','1']}
EXPANDED_TASKS={task:[str(i) for i in range(start,start+30)] for task,start in
    [('mmlu/abstract_algebra',0),('mmlu/computer_security',1471),('livecodebench/execution',0)]}
EXCLUDED={('mmlu/abstract_algebra','19'),('mmlu/computer_security','1479'),
          ('mmlu/computer_security','1499'),('livecodebench/execution','19')}


def request_summary(requests, metrics, seed=20261206, draws=2000, models=MODELS):
    # Equal-weight requests after equal-weight routed layers; never resample layers.
    rng=random.Random(seed)
    result=[]
    for model in models:
        for task in TASKS:
            group=[r for r in requests if (r['model'],r['task'])==(model,task)]
            for size in (2,5,10,20,len(group)):
                selected=group[:size]
                for metric in metrics:
                    values=[r[metric] for r in selected if r[metric] is not None]
                    if not values:
                        result.append(dict(model=model,task=task,requests=len(selected),metric=metric,
                            mean=None,ci025=None,ci975=None,defined_requests=0))
                        continue
                    estimates=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(draws))
                    result.append(dict(model=model,task=task,requests=len(selected),metric=metric,
                        mean=sum(values)/len(values),ci025=estimates[int(draws*.025)],
                        ci975=estimates[int(draws*.975)],defined_requests=len(values)))
    return result



def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--expanded',action='store_true');p.add_argument('--include-llama',action='store_true');args=p.parse_args()
    models=MODELS+(['meta-llama/Llama-4-Maverick-17B-128E-Instruct'] if args.include_llama else [])
    tasks=EXPANDED_TASKS if args.expanded else TASKS
    exclusions=[]
    rows=[];sources=[]
    for model in models:
        root=ROOT/'data/moe/raw'/model;config_path=root/'metadata/config.json';config=json.loads(config_path.read_text())
        shape=architecture(config);n=shape['experts'];k=shape['top_k'];layers=shape['physical_layers']
        sources.append(artifact(config_path))
        for task,ids in tasks.items():
            for request in ids:
                path=root/task/(request+'.json')
                if args.expanded and model==MODELS[1] and (task,request) in EXCLUDED:
                    partial=path.with_suffix('.json.part')
                    if path.exists():raise ValueError('excluded file now complete; review selection explicitly')
                    try:audit(partial)
                    except ValueError as error:
                        exclusions.append(dict(model=model,task=task,request=request,source=artifact(partial),reason=str(error)))
                    else:raise ValueError('declared incomplete file passes audit')
                    continue
                checked=audit(path)
                if checked['physical_layers']!=layers or checked['observed_top_k']!=k or checked['maximum_observed_expert_id']>=n:
                    raise ValueError('configuration mismatch: '+str(path))
                if checked['null_layer_ids']!=shape['null_layer_ids']:raise ValueError('null layers differ from config')
                raw=json.loads(path.read_text());sources.append(artifact(path))
                for layer in checked['routed_layer_ids']:
                    pre=Counter(e for token in raw[0][str(layer)] for e in token)
                    decoded=[set(entry[str(layer)][0]) for entry in raw[1:]]
                    count=Counter(e for token in decoded for e in token)
                    pair=Counter((i,j) for token in decoded for i in sorted(token) for j in sorted(token) if i<j)
                    total_pairs=len(decoded)*comb(k,2)
                    if sum(count.values())!=len(decoded)*k or sum(pair.values())!=total_pairs:
                        raise ValueError('activation/pair count conservation failed')
                    # Include the full pair population, including zeros, in the top fraction denominator.
                    top_pairs=sorted(pair.values(),reverse=True)[:ceil(comb(n,2)*.1)]
                    ranked=sorted(range(n),key=lambda e:(-pre[e],e))
                    target=sorted(range(n),key=lambda e:(-count[e],e))
                    row=dict(model=model,task=task,request=request,physical_layer=layer,num_experts=n,top_k=k,
                        prefill_tokens=checked['prefill_tokens'],decode_tokens=len(decoded),
                        max_mean_activation=max(count.values())/(len(decoded)*k/n),
                        top10_activation_share=sum(sorted(count.values(),reverse=True)[:ceil(n*.1)])/(len(decoded)*k),
                        adjacent_overlap_recall=sum(len(a&b)/k for a,b in zip(decoded,decoded[1:]))/(len(decoded)-1),
                        phase_frequency_spearman=spearman([pre[e] for e in range(n)],[count[e] for e in range(n)]),
                        top10_pair_share=None if k==1 else sum(top_pairs)/total_pairs,
                        pair_top10_slots=None if k==1 else ceil(comb(n,2)*.1),pair_occurrences=total_pairs,pair_zero_fraction=None if k==1 else 1-len(pair)/comb(n,2),
                        pair_top10_forced_full_coverage=None if k==1 else ceil(comb(n,2)*.1)>=total_pairs,
                        max_pair_uniform_lift=None if k==1 else (max(pair.values())/total_pairs)/(1/comb(n,2)))
                    for size in (5,10,20):row[f'phase_hotset_overlap{size}']=len(set(ranked[:size])&set(target[:size]))/size
                    rows.append(row)
    args.out.mkdir(parents=True,exist_ok=False)
    for name,table in [('by_layer',rows)]:
        with (args.out/(name+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    requests=[]
    metrics=[key for key in rows[0] if key not in ('model','task','request','physical_layer','num_experts','top_k','prefill_tokens','decode_tokens')]
    for model in models:
        for task,ids in tasks.items():
            for request in ids:
                selected=[r for r in rows if (r['model'],r['task'],r['request'])==(model,task,request)]
                if not selected:continue
                requests.append(dict(model=model,task=task,request=request,layers=len(selected),**{key:(None if all(r[key] is None for r in selected) else sum(r[key] for r in selected if r[key] is not None)/sum(r[key] is not None for r in selected)) for key in metrics}))
    with (args.out/'by_request.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(requests[0]));w.writeheader();w.writerows(requests)
    if args.expanded:
        summary=request_summary(requests,metrics,models=models)
        with (args.out/'request_learning_curve.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    write_json(args.out/'selection_audit.json',dict(exclusions=exclusions,complete_requests=len(requests),
        selected_ids=tasks,rule='fixed ID ranges; only four predeclared structurally incomplete DeepSeek records excluded'))
    write_json(args.out/'manifest.json',dict(sources=sources,script=artifact(Path(__file__)),classification='Derived from trace',
        scope=dict(models=models,expanded=args.expanded,top1_pairs='undefined, explicitly skipped'),
        parser=artifact(ROOT/'workloads/moe/analysis/routing_audit.py'),
        dataset_revision='27febb7b2d24169560a9f6f83d38eb53f94916cf; source revision asserted by download manifest, local hashes verified',
        aggregation='equal routed-layer means per request; equal request means per model/task; no cross-task pooling',
        uncertainty='percentile request bootstrap, seed 20261206, 2000 draws; ascending fixed-ID prefixes 2/5/10/20/all; pointwise not simultaneous intervals; learning curve is request metrics, NOT pooled pair CDF',
        pair_normalization='pair count / total pair occurrences divided by 1/C(n,2); equivalent to per-token joint probability divided by C(k,2)/C(n,2)',
        phase='entry0 prefill from dataset convention; config verifies shape not exporter phase semantics',
        limitation='model variants not identical to paper; no language controls; no conditional CDF or phase conditional-matrix correlation yet'))


if __name__=='__main__':main()
