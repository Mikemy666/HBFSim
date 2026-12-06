#!/usr/bin/env python3
"""Exact logical marginal traffic value of added unified-LRU data capacity."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.qwen.closed_loop import artifact, write_json
from workloads.moe.analysis.temporal_order import bootstrap_mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('distances', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with (args.distances/'capacity_by_role.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    profiles = defaultdict(dict)
    for row in rows:
        if row['route'] != 'real':
            continue
        profiles[row['task'], row['request'], row['role']][int(row['cache_bytes'])] = int(row['fill_bytes'])
    capacities = sorted({int(row['cache_bytes']) for row in rows})
    values = []
    for (task, request, role), profile in profiles.items():
        if set(profile) != set(capacities):
            raise ValueError('capacity profile incomplete')
        for lower, upper in zip(capacities, capacities[1:]):
            saved = profile[lower]-profile[upper]
            if saved < 0:
                raise ValueError('fully associative LRU stack inclusion violated')
            values.append(dict(task=task, request=request, role=role, lower_cache_bytes=lower, upper_cache_bytes=upper,
                               added_cache_bytes=upper-lower, saved_backing_fill_bytes=saved,
                               saved_bytes_per_added_byte=saved/(upper-lower)))
    summary = []
    for role, lower, upper in sorted({(r['role'],r['lower_cache_bytes'],r['upper_cache_bytes']) for r in values}):
        sample = [r['saved_bytes_per_added_byte'] for r in values if
                  (r['role'],r['lower_cache_bytes'],r['upper_cache_bytes']) == (role,lower,upper)]
        summary.append(dict(role=role, lower_cache_bytes=lower, upper_cache_bytes=upper,
                            requests=len(sample), **bootstrap_mean(sample)))
    args.out.mkdir(parents=True,exist_ok=False)
    for name, table in [('request_effects',values),('summary',summary)]:
        with (args.out/(name+'.csv')).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    write_json(args.out/'manifest.json',dict(input=artifact(args.distances/'capacity_by_role.csv'),script=artifact(Path(__file__)),
        study='Qwen90 fixed requests, original real order, full prefill retained; decode fill only; exact unified-LRU logical stack model',
        interpretation='cumulative saved backing bytes over each128-step output divided by added cache bytes; not instantaneous bandwidth, residency score, speedup or same-budget policy gain',
        uncertainty='fixed-request empirical bootstrap; all3 tasks equal30; capacity changes resource budget; no extra capacity proposed free of charge'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    roles=['attention/weights','moe/router_weights','moe/routed_expert_weights','lm_head/read']
    intervals=list(zip(capacities,capacities[1:]));fig,axis=plt.subplots(figsize=(10,4.5),constrained_layout=True)
    bottoms=[0.]*len(intervals)
    for role in roles:
        means=[next(r['mean'] for r in summary if (r['role'],r['lower_cache_bytes'],r['upper_cache_bytes'])==(role,a,b)) for a,b in intervals]
        axis.bar(range(len(intervals)),means,bottom=bottoms,label=role)
        bottoms=[a+b for a,b in zip(bottoms,means)]
    axis.set_xticks(range(len(intervals)),[f'{a//2**30}→{b//2**30}' for a,b in intervals])
    axis.set_xlabel('Unified-LRU data capacity interval (GiB)')
    axis.set_ylabel('GiB saved backing fill / added GiB\nover the observed128-step decode')
    axis.set_title('Logical marginal value changes sharply at the reuse-distance threshold\nQwen90 fixed requests; larger budget diagnostic, no native timing claim',fontsize=11)
    axis.legend(fontsize=8);axis.grid(axis='y',alpha=.2)
    fig.savefig(args.out/'fig_logical_capacity_marginal_value.png',dpi=180);plt.close(fig)


if __name__ == "__main__":
    main()
