#!/usr/bin/env python3
"""Separate descriptive conditional concentration from request-held-out conditional evidence."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from math import ceil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.analysis.conditionals import joint_counts
from workloads.moe.analysis.routing_audit import architecture
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact, write_json


def candidates(joint, source, fraction=.2):
    """Fit source and target ranks exclusively on training counts, ties by ID."""
    import numpy as np
    n = len(source)
    top = int(np.argmax(source))
    size = ceil(n*fraction)
    conditional = np.argsort(-joint[top], kind='stable')[:size]
    marginal = np.argsort(-joint.sum(axis=0), kind='stable')[:size]
    return top, conditional, marginal


def evaluate(joint, fitted):
    import numpy as np
    source, conditional, marginal = fitted
    row = joint[source]
    mass = int(row.sum())
    if not mass:
        return dict(source_pair_mass=0, conditional_mass=None, marginal_mass=None,
                    conditional_minus_marginal=None, in_sample_best_mass=None)
    a = int(row[conditional].sum())/mass
    b = int(row[marginal].sum())/mass
    best = int(np.sort(row)[-len(conditional):].sum())/mass
    return dict(source_pair_mass=mass, conditional_mass=a, marginal_mass=b,
                conditional_minus_marginal=a-b, in_sample_best_mass=best)


def group_job(job):
    import numpy as np
    model, task, samples = job
    config = ROOT/'data/moe/raw'/model/'metadata/config.json'
    experts = architecture(json.loads(config.read_text()))['experts']
    layers = samples[0]['structure']['routed_layer_ids']
    split = len(samples)//2
    fold = {s['request']: int(i >= split) for i,s in enumerate(samples)}
    pairs = {relation: ([(l,l) for l in layers] if relation == 'token' else list(zip(layers,layers[1:])))
             for relation in ('token','layer')}
    training = {relation: np.zeros((2,len(ps),experts,experts), dtype=np.int64) for relation,ps in pairs.items()}
    def matrices(sample):
        path = Path(sample['source']['path'])
        if artifact(path) != sample['source']:
            raise ValueError('locked conditional source changed')
        raw = json.loads(path.read_text())
        decode = {l:[row[str(l)][0] for row in raw[1:]] for l in layers}
        for relation, ps in pairs.items():
            for index,(a,b) in enumerate(ps):
                left,right = decode[a],decode[b]
                if relation == 'token': left,right = left[:-1],right[1:]
                yield relation,index,joint_counts(left,right,experts)
    for sample in samples:
        f = fold[sample['request']]
        for relation,index,(joint,source) in matrices(sample):
            training[relation][f,index] += joint
    fits = {}
    for relation, counts in training.items():
        for f in (0,1):
            for index in range(len(pairs[relation])):
                j = counts[1-f,index]
                # Every source creates targetTop-k pairs. This constant scaling
                # leaves source ranks unchanged; exact source activations below.
                fits[relation,f,index] = candidates(j,j.sum(axis=1))
    rows = []
    for sample in samples:
        f = fold[sample['request']]
        for relation,index,(joint,source) in matrices(sample):
            fitted = fits[relation,f,index]
            a,b = pairs[relation][index]
            result = evaluate(joint,fitted)
            rows.append(dict(model=model,task=task,request=sample['request'],test_fold=f,relation=relation,
                source_layer=a,target_layer=b,training_requests=sum(x!=f for x in fold.values()),
                source_expert=fitted[0],source_observations=int(source[fitted[0]]),
                candidate_count=len(fitted[1]),candidate_overlap=len(set(fitted[1])&set(fitted[2])),**result))
    audit = [dict(model=model,task=task,test_fold=f,
                  test_ids=[s['request'] for s in samples if fold[s['request']]==f],
                  train_ids=[s['request'] for s in samples if fold[s['request']]!=f]) for f in (0,1)]
    for a in audit:
        if set(a['test_ids']) & set(a['train_ids']):raise ValueError('request leakage')
    print('conditional crossfit',model,task,flush=True)
    return rows,audit


def write_csv(path, rows):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,default=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();selection=json.loads(args.selection.read_text());args.out.mkdir(parents=True,exist_ok=False)
    jobs=[(m,t,sorted([s for s in selection['sources'] if (s['model'],s['task'])==(m,t)],key=lambda s:int(s['request'])))
          for m,t in sorted({(s['model'],s['task']) for s in selection['sources']})]
    write_json(args.out/'plan.json',dict(selection=artifact(args.selection),script=artifact(Path(__file__)),
        definition='two fixed ascending-ID halves, crossfit; sourceTop1 and Top20% target conditional/marginal ranks fitted on OTHER half only; all actual decode lengths; all routed layers',
        aggregation='training pools observed within-request joint counts, so token-pair weighted; equal layers within each test request, then equal test requests; do not concatenate tokens across requests',
        baseline='same target candidate count, trained target marginal popularity, same trained source expert, same held-out source-conditioned test pair mass',
        undefined='unseen trained source in held-out request has no conditional estimate; null and support counts explicit, no zero fill',
        interpretation='held-out conditional concentration above marginal popularity, not timely recall or a deployed predictor; paper CDF is descriptive, this is an additional diagnostic, not exact reproduction',
        uncertainty='request bootstrap conditional on fixed fitted halves; no refitting in bootstrap, no unconditional training uncertainty or IID task-population inference'))
    rows=[];audits=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group,audit in pool.map(group_job,jobs):rows.extend(group);audits.extend(audit)
    groups=defaultdict(list)
    for r in rows:groups[r['model'],r['task'],r['request'],r['relation']].append(r)
    requests=[]
    for key,group in sorted(groups.items()):
        row=dict(zip(('model','task','request','relation'),key));row['layers']=len(group)
        row['defined_layers']=sum(r['source_pair_mass']>0 for r in group)
        row['source_observations']=sum(r['source_observations'] for r in group)
        for metric in ('conditional_mass','marginal_mass','conditional_minus_marginal','in_sample_best_mass'):
            values=[r[metric] for r in group if r[metric] is not None]
            row[metric]=sum(values)/len(values) if values else None
        requests.append(row)
    summary=[]
    for m,t,relation in sorted({(r['model'],r['task'],r['relation']) for r in requests}):
        group=[r for r in requests if (r['model'],r['task'],r['relation'])==(m,t,relation)]
        for metric in ('conditional_mass','marginal_mass','conditional_minus_marginal','in_sample_best_mass'):
            values=[r[metric] for r in group if r[metric] is not None]
            summary.append(dict(model=m,task=t,relation=relation,metric=metric,requests=len(group),defined_requests=len(values),
                negative_requests=sum(v<0 for v in values),**(bootstrap_mean(values) if values else dict(mean=None,ci025=None,ci975=None))))
    write_csv(args.out/'by_layer.csv',rows);write_csv(args.out/'by_request.csv',requests);write_csv(args.out/'request_summary.csv',summary)
    write_json(args.out/'fold_audit.json',dict(checks=audits))
    write_json(args.out/'completed.json',dict(requests=len(selection['sources']),request_relations=len(requests),layer_rows=len(rows)))


if __name__ == "__main__":
    main()
