#!/usr/bin/env python3
"""Request-bootstrap intervals for nonlinear pooled pair concentration."""
import argparse
import csv
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('results',type=Path);args=parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    with (args.results/'by_layer.csv').open() as f:rows=list(csv.DictReader(f))
    draws={int(r['bootstrap_draws']) for r in rows}
    if len(draws)!=1:raise ValueError('mixed bootstrap draw counts')
    draw_count=draws.pop()
    models=list(dict.fromkeys(r['model'] for r in rows));tasks=['mmlu/abstract_algebra','mmlu/computer_security','livecodebench/execution'];labels=['Algebra','Security','Code']
    fig,axes=plt.subplots(1,len(models),figsize=(4.5*len(models),4),sharey=True,constrained_layout=True)
    for ax,model in zip(axes,models):
        for shift,(task,label,color) in zip((-.25,0,.25),zip(tasks,labels,('#2764a5','#bb7335','#32805d'))):
            selected=sorted([r for r in rows if r['model']==model and r['task']==task and r['metric']=='real_minus_fixed_margin_null'],key=lambda r:int(r['physical_layer']))
            means=[float(r['estimate']) for r in selected];x=[i+shift for i in range(3)]
            ax.bar(x,means,width=.23,color=color,label=label)
            # A biased percentile bootstrap need not contain the observed
            # estimate. Draw the TRUE endpoints independently, never clip them
            # into a symmetric error-bar interface around the bar height.
            ax.vlines(x,[float(r['ci025']) for r in selected],[float(r['ci975']) for r in selected],color='black',linewidth=1)
            ax.scatter(x,[float(r['ci025']) for r in selected],marker='_',color='black',s=22)
            ax.scatter(x,[float(r['ci975']) for r in selected],marker='_',color='black',s=22)
        layers=sorted({int(r['physical_layer']) for r in rows if r['model']==model})
        ax.set_xticks(range(3),[f'Layer {l}' for l in layers]);ax.set_title(model.split('/')[-1],fontsize=10)
        ax.axhline(0,color='black',linewidth=.7);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Top10% pair share: real − fixed-margin control');axes[-1].legend(fontsize=8)
    fig.suptitle('Nonlinear pair concentration: request-resampling sensitivity, not calibrated CIs\nBars = observed excess; black endpoints = bootstrap percentiles, may exclude estimate; finite-chain control fixed',fontsize=11)
    fig.savefig(args.results/'fig_pair_request_bootstrap_bars.png',dpi=180);plt.close(fig)
    write_json(args.results/'plot_manifest.json',dict(script=artifact(Path(__file__)),input=artifact(args.results/'completed.json'),
        intervals=f'{draw_count}-draw request bootstrap, pointwise; fixed randomized control per request; not RNG-chain uncertainty or all-layer simultaneous bounds',
        representatives='first/middle/last routed layer; no result-based selection'))


if __name__ == "__main__":
    main()
