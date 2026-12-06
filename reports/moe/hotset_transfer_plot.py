#!/usr/bin/env python3
"""Grouped held-out hotset coverage, including unfavorable transfer directions."""
import argparse
import csv
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('results',type=Path)
    args=parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    with (args.results/'request_summary.csv').open() as f:rows=list(csv.DictReader(f))
    models=list(dict.fromkeys(r['model'] for r in rows));tasks=['mmlu/abstract_algebra','mmlu/computer_security','livecodebench/execution']
    labels=['Algebra','Security','Code'];metrics=[('prefill_coverage','Target prefill','#999999'),
        ('same_task_coverage','Other-fold same task','#2764a5'),('cross_task_mean_coverage','Other-task average','#bb7335'),
        ('global_coverage','Pooled training tasks','#32805d')]
    fig,axes=plt.subplots(1,len(models),figsize=(4.3*len(models),4),sharey=True,constrained_layout=True)
    for ax,model in zip(axes,models):
        for shift,(metric,label,color) in zip([-.3,-.1,.1,.3],metrics):
            selected=[next(r for r in rows if (r['model'],r['task'],r['metric'],r['k'])==(model,task,metric,'16')) for task in tasks]
            means=[float(r['mean']) for r in selected];errors=[[float(r['mean'])-float(r['ci025']) for r in selected],[float(r['ci975'])-float(r['mean']) for r in selected]]
            ax.bar([i+shift for i in range(3)],means,width=.19,yerr=errors,capsize=2,color=color,label=label)
        ax.set_xticks(range(3),labels);ax.set_title(model.split('/')[-1],fontsize=9);ax.set_ylim(0,1)
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Held-out decode activation coverage @16 experts')
    axes[-1].legend(fontsize=7)
    fig.suptitle('Task hotsets evaluated on held-out requests, not their own decode rankings\n2 fixed ID folds; request bootstrap conditional on fitted ranks; different training pool sizes explicitly reported',fontsize=11)
    fig.savefig(args.results/'fig_hotset_heldout_grouped_bars.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,len(models),figsize=(4.3*len(models),4),sharey=True,constrained_layout=True)
    for ax,model in zip(axes,models):
        for shift,metric,label,color in [(-.18,'same_minus_cross','Same task − other tasks','#2764a5'),(.18,'same_minus_global','Same task − global','#bb7335')]:
            selected=[next(r for r in rows if (r['model'],r['task'],r['metric'],r['k'])==(model,task,metric,'16')) for task in tasks]
            means=[float(r['mean']) for r in selected];errors=[[float(r['mean'])-float(r['ci025']) for r in selected],[float(r['ci975'])-float(r['mean']) for r in selected]]
            ax.bar([i+shift for i in range(3)],means,width=.34,yerr=errors,capsize=3,color=color,label=label)
        ax.set_xticks(range(3),labels);ax.set_title(model.split('/')[-1],fontsize=9)
        ax.axhline(0,color='black',linewidth=.8);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Paired held-out coverage difference @16');axes[-1].legend(fontsize=7)
    fig.suptitle('Task specialization can help, but pooled training can also win\nNegative request effects are retained in CSV; this is candidate coverage, not cache hits or timely prefetch',fontsize=11)
    fig.savefig(args.results/'fig_hotset_task_transfer_effects.png',dpi=180);plt.close(fig)
    write_json(args.results/'plot_manifest.json',dict(script=artifact(Path(__file__)),input=artifact(args.results/'manifest.json'),
        scope='fixed k16 in figures; absolute5/10/16/20 in CSV; task/preload metadata and extra weights not modeled as native performance',
        intervals='empirical request bootstrap conditional on fixed two-fold models, training overlap not retrained'))


if __name__ == "__main__":
    main()
