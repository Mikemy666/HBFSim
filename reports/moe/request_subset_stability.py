#!/usr/bin/env python3
"""Fixed-dataset subset sensitivity, explicitly not a guarantee of task sample sufficiency."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def main():
    import numpy as np
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expanded',type=Path,default=ROOT/'out/moe-four-model-expanded-20261206')
    parser.add_argument('--temporal',type=Path,default=ROOT/'out/moe-four-model-temporal-order-20261206')
    parser.add_argument('--conditional',type=Path,default=ROOT/'out/moe-four-model-conditionals-20261206')
    parser.add_argument('--draws',type=int,default=2000);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    sources=[];records=[]
    def read(root,filename):
        path=root/filename;sources.append(artifact(path))
        with path.open() as stream:return list(csv.DictReader(stream))
    for r in read(args.expanded,'by_request.csv'):
        for metric in ('top10_activation_share','phase_frequency_spearman','phase_hotset_overlap10'):
            records.append(dict(model=r['model'],task=r['task'],request=r['request'],metric=metric,value=float(r[metric])))
    for r in read(args.temporal,'by_request.csv'):
        if r['scope']=='all_routed_layers' and r['distance']=='1':
            records.append(dict(model=r['model'],task=r['task'],request=r['request'],metric='lag1_excess_over_permutation',value=float(r['excess_over_permutation'])))
    for r in read(args.conditional,'by_request.csv'):
        for metric in ('phase_joint_spearman','phase_conditional_common_rows_spearman'):
            records.append(dict(model=r['model'],task=r['task'],request=r['request'],metric=r['relation']+'_'+metric,
                                value=float(r[metric]) if r[metric] else None))
    write_json(args.out/'plan.json',dict(inputs=sources,script=artifact(Path(__file__)),seed=20261207,draws=args.draws,
        design='predeclared existing request-level metrics; actual ascending-ID prefixes2/5/10/20/all compared with2000 random subsets without replacement of SAME recorded request pool; exact leave-one-out influence',
        interpretation='finite selected356-request dataset diagnostic; full selected mean is only reference, not ground truth or convergence target for task population',
        uncertainty='random subset ranges are finite-pool sensitivity, NOT confidence intervals; no token/layer resampling; no declaration that30 is sufficient; undefined supports retained'))
    groups=defaultdict(list)
    for r in records:groups[r['model'],r['task'],r['metric']].append(r)
    rows=[];influences=[]
    for key,group in sorted(groups.items()):
        group.sort(key=lambda r:int(r['request']));n=len(group)
        values=np.asarray([np.nan if r['value'] is None else r['value'] for r in group]);defined=np.isfinite(values)
        if not defined.any():raise ValueError('entire group undefined')
        full=float(values[defined].mean());rng=np.random.default_rng(20261207)
        permutations=np.asarray([rng.permutation(n) for _ in range(args.draws)])
        for size in (2,5,10,20,n):
            subset=values[permutations[:,:size]];counts=np.isfinite(subset).sum(axis=1)
            estimates=np.divide(np.nansum(subset,axis=1),counts,out=np.full(args.draws,np.nan),where=counts>0)
            estimates=estimates[np.isfinite(estimates)];prefix=values[:size];valid=np.isfinite(prefix)
            estimate=float(prefix[valid].mean()) if valid.any() else None
            rows.append(dict(zip(('model','task','metric'),key),total_requests=n,total_defined=int(defined.sum()),subset_requests=size,
                full_selected_mean=full,prefix_mean=estimate,prefix_defined=int(valid.sum()),prefix_shift=None if estimate is None else estimate-full,
                random_defined_draws=len(estimates),random_mean=float(estimates.mean()),
                random_q025=float(np.quantile(estimates,.025)),random_q975=float(np.quantile(estimates,.975)),
                random_q95_absolute_shift=float(np.quantile(abs(estimates-full),.95)),
                prefix_percentile_among_random=None if estimate is None else float(np.mean(estimates<=estimate))))
        for index,r in enumerate(group):
            remaining=np.delete(values,index);valid=np.isfinite(remaining)
            loo=float(remaining[valid].mean()) if valid.any() else None
            influences.append(dict(zip(('model','task','metric'),key),omitted_request=r['request'],
                omitted_defined=r['value'] is not None,leave_one_out_mean=loo,shift=None if loo is None else loo-full))
    for name,table in [('subsets',rows),('leave_one_out',influences)]:
        with (args.out/(name+'.csv')).open('x',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    write_json(args.out/'completed.json',dict(metric_groups=len(groups),subset_rows=len(rows),leave_one_out_rows=len(influences),
        caution='stable means within selected pool do not establish semantic diversity, source representativeness or sufficient sample size for paper-level claims'))


if __name__ == "__main__":
    main()
