#!/usr/bin/env python3
"""Equal-length cross-phase and within-decode correlations, never timing claims."""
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
    with (args.results/'request_summary.csv').open() as f:rows=list(csv.DictReader(f))
    models=list(dict.fromkeys(r['model'] for r in rows));tasks=['mmlu/abstract_algebra','mmlu/computer_security','livecodebench/execution']
    labels=['Algebra','Security','Code'];conditions=[('prefill_to_early_decode','Prefill→early decode','#2764a5'),
        ('prefill_to_late_decode','Prefill→late decode','#bb7335'),('early_to_late_decode','Early→late decode','#32805d')]
    fig,axes=plt.subplots(2,len(models),figsize=(4.3*len(models),7),sharey=True,constrained_layout=True)
    for axrow,relation in zip(axes,('layer','token')):
        for ax,model in zip(axrow,models):
            for shift,(condition,label,color) in zip((-.25,0,.25),conditions):
                selected=[next(r for r in rows if (r['model'],r['task'],r['relation'],r['comparison'],r['metric'])==
                    (model,task,relation,condition,'conditional_common_spearman')) for task in tasks]
                means=[float(r['mean']) for r in selected];err=[[float(r['mean'])-float(r['ci025']) for r in selected],
                    [float(r['ci975'])-float(r['mean']) for r in selected]]
                ax.bar([i+shift for i in range(3)],means,width=.23,color=color,label=label,yerr=err,capsize=3)
            ax.axhline(.7,color='black',linestyle='--',linewidth=.7);ax.set_xticks(range(3),labels)
            ax.set_title(model.split('/')[-1]+' / '+relation,fontsize=9);ax.set_ylim(0,1);ax.grid(axis='y',alpha=.2)
    axes[0,0].set_ylabel('Conditional matrix Spearman');axes[1,0].set_ylabel('Conditional matrix Spearman')
    axes[-1,-1].legend(fontsize=7)
    fig.suptitle('Matched token counts within each request: phase shift versus decode-time drift\nn=min(prefill,floor(decode/2)); disjoint early/late decode windows; empirical request intervals, not matched contents',fontsize=11)
    fig.savefig(args.results/'fig_equal_length_phase_bars.png',dpi=180);plt.close(fig)
    write_json(args.results/'plot_manifest.json',dict(script=artifact(Path(__file__)),input=artifact(args.results/'completed.json'),
        scope='same observed token count in every within-request comparison; conditional source rows observed in both windows',
        limits='short windows remain sparse; temporal content differs; equal lengths alone do not remove sampling noise or establish a causal phase effect'))


if __name__ == "__main__":
    main()
