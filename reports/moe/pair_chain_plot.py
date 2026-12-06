#!/usr/bin/env python3
"""Grouped finite-chain sensitivity, with actual seed ranges and all physical layers."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.qwen.closed_loop import artifact, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    with (args.results/'by_layer.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    models = list(dict.fromkeys(r['model'] for r in rows))
    tasks = ['mmlu/abstract_algebra', 'mmlu/computer_security', 'livecodebench/execution']
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharey=True, constrained_layout=True)
    for i, model in enumerate(models):
        for j, task in enumerate(tasks):
            axis = axes[i, j]
            layers = sorted({int(r['physical_layer']) for r in rows if (r['model'],r['task']) == (model,task)})
            for step_index, step in enumerate((5, 20, 100)):
                groups = [[float(r['excess_top10_share']) for r in rows if
                           (r['model'],r['task'],int(r['physical_layer']),int(r['trades_per_token'])) == (model,task,layer,step)] for layer in layers]
                xpos = [index+(step_index-1)*.23 for index in range(3)]
                means = [sum(values)/len(values) for values in groups]
                axis.bar(xpos, means, width=.22, label=f'{step}T trades')
                axis.vlines(xpos, [min(v) for v in groups], [max(v) for v in groups], color='black', linewidth=1)
            axis.set_xticks(range(3), [f'L{layer}' for layer in layers])
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.grid(axis='y',alpha=.2)
            axis.set_title(model.split('/')[-1]+' / '+['Algebra','Security','Code'][j],fontsize=9)
            axis.axhline(0,color='black',linewidth=.7)
    axes[0,2].legend(fontsize=8)
    for axis in axes[:,0]:axis.set_ylabel('Real − margin-preserving null\nTop10% pooled pair share')
    fig.suptitle('Finite-chain diagnostic: bars=mean over3 seeds, lines=actual seed range\nFixed first/middle/last routed layers; correlated snapshots; stability does not establish uniform mixing',fontsize=12)
    fig.savefig(args.results/'fig_pair_chain_seed_length_bars.png',dpi=180)
    plt.close(fig)
    write_json(args.results/'plot_manifest.json',dict(script=artifact(Path(__file__)),input=artifact(args.results/'by_layer.csv'),
        limitations='seed ranges describe three chains, not request uncertainty or confidence intervals; layers predeclared by architecture'))


if __name__ == "__main__":
    main()
