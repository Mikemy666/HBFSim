#!/usr/bin/env python3
"""Leave-one-request-out influence and held-out pair-rank concentration on fixed layers."""
import argparse
import csv
import json
from math import ceil
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from reports.moe.pair_request_bootstrap import top10_share
from workloads.moe.qwen.closed_loop import artifact,write_json


def ranked_share(training, target, fraction=.1):
    import numpy as np
    order=np.argsort(-training,kind='stable')[:ceil(len(training)*fraction)]
    return float(target[order].sum()/target.sum()),order


def rank_tie_scores(training, target, fraction=.1):
    import numpy as np
    size=ceil(len(training)*fraction)
    cutoff=np.partition(training,len(training)-size)[len(training)-size]
    fixed=training>cutoff;ties=training==cutoff;needed=size-int(fixed.sum())
    values=np.sort(target[ties]);base=int(target[fixed].sum());total=int(target.sum())
    # Extrema use held-out outcomes only to bound arbitrary TRAINING tie rules.
    # They are not deployable choices and are never used to fit/evaluate ranks.
    return dict(tie_slots=int(ties.sum()),tie_selected=needed,cutoff_count=int(cutoff),
        expected=(base+needed*float(values.mean()))/total,
        lower=(base+int(values[:needed].sum()))/total,
        upper=(base+int(values[len(values)-needed:].sum()))/total)


def write_csv(path,rows):
    with path.open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    import numpy as np
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts',type=Path,default=ROOT/'out/moe-pair-request-bootstrap-bias-audited-20261206')
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    inputs=[artifact(p) for p in sorted(args.counts.glob('*.npz'))]
    if len(inputs)!=9:raise ValueError('expected3 Top8 models ×3 tasks')
    write_json(args.out/'plan.json',dict(inputs=inputs,script=artifact(Path(__file__)),
        representatives='existing predeclared first/middle/last physical layers; request arrays and null counts reused exactly, no new pair null generated',
        influence='exact leave-one-request-out full pooledTop10% statistic, no bootstrap or approximation; not a calibrated CI',
        crossfit='fixed first/second ascending-ID halves, train Top10% pair ranks on OTHER half, evaluate target request pair counts; pool heldout numerator/denominator after2fold',
        null='separate real/null ranks trained on corresponding other-half counts; paired same target requests; fixed20T seed1 counts, not uniform mixed null',
        interpretation='rank selection and finite-sample diagnostic, not expert placement or HBF performance; half-training changes estimand relative to descriptive full-sample concentration',
        ties='original low-ID training rank preserved; exact uniform-boundary expectation and attainable heldout mass bounds added; extrema use heldout counts post-hoc and are not deployable or confidence intervals'))
    rows=[];folds=[];influence=[]
    for source in inputs:
        path=Path(source['path']);data=np.load(path)
        stem=path.stem;model,task=stem.split('__',1);task=task.replace('__','/')
        ids=data['request_ids'].tolist();n=len(ids);split=n//2
        for layer in data['physical_layers'].tolist():
            a=data[f'real_layer{layer}'];b=data[f'null_layer{layer}'];sums=[a.sum(axis=0),b.sum(axis=0)]
            observed=[float(top10_share(v)) for v in sums];loo=[]
            for i,request in enumerate(ids):
                x,y=[float(top10_share(total-matrix[i])) for total,matrix in zip(sums,[a,b])]
                loo.append(x-y)
                influence.append(dict(model=model,task=task,physical_layer=layer,omitted_request=request,
                    real_top10_share=x,null_top10_share=y,excess=x-y,excess_change=x-y-(observed[0]-observed[1])))
            cross=[];ranks={}
            for fold,indices in enumerate([list(range(split)),list(range(split,n))]):
                other=[i for i in range(n) if i not in indices]
                if set(indices)&set(other):raise ValueError('fold leakage')
                shares=[]
                for condition,matrix in [('real',a),('null',b)]:
                    train=matrix[other].sum(axis=0);test=matrix[indices].sum(axis=0)
                    mass,order=ranked_share(train,test);ranks[condition,fold]=order
                    tie=rank_tie_scores(train,test)
                    shares.append((mass,int(test.sum()),tie))
                    folds.append(dict(model=model,task=task,physical_layer=layer,test_fold=fold,condition=condition,
                        train_ids=';'.join(ids[i] for i in other),test_ids=';'.join(ids[i] for i in indices),
                        train_requests=len(other),test_requests=len(indices),test_pair_mass=int(test.sum()),heldout_top10_mass=mass,
                        expected_tie_mass=tie['expected'],minimum_tie_mass=tie['lower'],maximum_tie_mass=tie['upper'],
                        training_cutoff_count=tie['cutoff_count'],training_boundary_slots=tie['tie_slots'],training_boundary_selected=tie['tie_selected']))
                cross.append(shares)
            cross_real=sum(v[0][0]*v[0][1] for v in cross)/sum(v[0][1] for v in cross)
            cross_null=sum(v[1][0]*v[1][1] for v in cross)/sum(v[1][1] for v in cross)
            tie_scores={}
            for condition_index,name in enumerate(('real','null')):
                for field in ('expected','lower','upper'):
                    tie_scores[name,field]=sum(v[condition_index][2][field]*v[condition_index][1] for v in cross)/sum(v[condition_index][1] for v in cross)
            overlaps={}
            for condition in ('real','null'):
                left,right=[set(ranks[condition,f].tolist()) for f in (0,1)]
                overlaps[condition]=len(left&right)/len(left|right)
            rows.append(dict(model=model,task=task,physical_layer=layer,requests=n,
                descriptive_real=observed[0],descriptive_null=observed[1],descriptive_excess=observed[0]-observed[1],
                loo_minimum_excess=min(loo),loo_maximum_excess=max(loo),
                maximum_abs_loo_excess_change=max(abs(v-(observed[0]-observed[1])) for v in loo),
                heldout_real=cross_real,heldout_null=cross_null,heldout_excess=cross_real-cross_null,
                heldout_excess_expected_training_ties=tie_scores['real','expected']-tie_scores['null','expected'],
                heldout_excess_minimum_training_ties=tie_scores['real','lower']-tie_scores['null','upper'],
                heldout_excess_maximum_training_ties=tie_scores['real','upper']-tie_scores['null','lower'],
                real_rank_jaccard_between_halves=overlaps['real'],null_rank_jaccard_between_halves=overlaps['null']))
        print('pair rank stability',path.name,flush=True)
    write_csv(args.out/'by_layer.csv',rows);write_csv(args.out/'leave_one_out.csv',influence);write_csv(args.out/'folds.csv',folds)
    write_json(args.out/'completed.json',dict(physical_layer_groups=len(rows),leave_one_out_rows=len(influence),fold_rows=len(folds),
        heldout_negative_layers=sum(r['heldout_excess']<0 for r in rows),
        influence_explanation='exact sensitivity to removing one of selected requests; no inference to unobserved task requests'))


if __name__ == "__main__":
    main()
