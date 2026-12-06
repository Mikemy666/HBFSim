#!/usr/bin/env python3
"""Request intervals, counterexamples and exact-LRU capacity sensitivity."""
import argparse
import csv
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def read_csv(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary',type=Path);parser.add_argument('--distances',type=Path,required=True)
    args=parser.parse_args()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    rows=read_csv(args.summary/'request_summary.csv');effects=read_csv(args.summary/'paired_effects.csv')
    tasks=['mmlu/abstract_algebra','mmlu/computer_security','livecodebench/execution'];labels=['Algebra','Security','Code']
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True,constrained_layout=True)
    for ax,task,label in zip(axes,tasks,labels):
        for metric,color,name in [('real_hit_rate','#2764a5','Real'),('shuffled_hit_rate','#bb7335','Shuffled(seed1)')]:
            selected=sorted([r for r in rows if r['task']==task and r['scope']=='experts' and r['metric']==metric],key=lambda r:int(r['cache_bytes']))
            x=[int(r['cache_bytes'])/2**30 for r in selected];y=[float(r['mean']) for r in selected]
            ax.plot(x,y,'o-',color=color,label=name)
            ax.fill_between(x,[float(r['ci025']) for r in selected],[float(r['ci975']) for r in selected],color=color,alpha=.15)
        ax.set_title(label+' / 30 requests');ax.set_xlabel('Total shared cache (GiB)');ax.grid(alpha=.2)
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(0,1)
    axes[0].set_ylabel('Expert requested-byte LRU hit rate');axes[-1].legend(fontsize=9)
    fig.suptitle('Exact logical stack-distance curves; 16 layers, full prefill +128 decode\nNative counts reconciled separately; shaded bands = pointwise request bootstrap, no timing prediction',fontsize=11)
    fig.savefig(args.summary/'fig_exact_lru_capacity_curves.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True,constrained_layout=True)
    for ax,task,label in zip(axes,tasks,labels):
        for i,gib in enumerate((4,8,16)):
            selected=next(r for r in rows if r['task']==task and r['scope']=='all_weights' and r['metric']=='relative_fill_reduction' and int(r['cache_bytes'])==gib*2**30)
            mean=float(selected['mean']);ax.bar(i,mean,color=['#999999','#2764a5','#32805d'][i],width=.65,
                yerr=[[mean-float(selected['ci025'])],[float(selected['ci975'])-mean]],capsize=4)
            values=[float(r['relative_fill_reduction']) for r in effects if r['task']==task and r['scope']=='all_weights' and int(r['cache_bytes'])==gib*2**30]
            ax.scatter([i+(j%7-3)*.035 for j in range(len(values))],values,s=11,color='black',alpha=.55)
        ax.set_xticks(range(3),['4 GiB','8 GiB','16 GiB']);ax.set_title(label);ax.axhline(0,color='black',linewidth=.8)
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('1 − real fill / shuffled fill (per request)')
    fig.suptitle('All 90 requests: same capacity, only decode set order differs\nRequest points include negative outcomes; pointwise empirical request intervals; one shuffle seed',fontsize=11)
    fig.savefig(args.summary/'fig_order_fill_reduction_distribution.png',dpi=180);plt.close(fig)

    hist=read_csv(args.distances/'distance_histogram.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True,constrained_layout=True)
    for ax,expert in zip(axes,[True,False]):
        for task,label,color in zip(tasks,labels,['#2764a5','#bb7335','#32805d']):
            selected=[r for r in hist if r['task']==task and r['route']=='real' and (r['role']=='moe/routed_expert_weights')==expert and int(r['stack_distance_slots'])>=0]
            grouped={}
            for r in selected:
                distance=int(r['stack_distance_slots'])+1
                grouped[distance]=grouped.get(distance,0)+int(r['requested_bytes'])
            distances=np.asarray(sorted(grouped));weights=np.asarray([grouped[d] for d in distances],dtype=float)
            cumulative=weights.cumsum()/weights.sum()
            ax.plot(distances/1024,cumulative,color=color,label=label)
        for gib in (4,8,16):ax.axvline(gib,color='black',linewidth=.6,alpha=.4)
        ax.set_xlim(0,24);ax.set_xlabel('Minimum capacity for LRU hit: (distance+1) ×1MiB (GiB)')
        ax.set_title('Expert chunks' if expert else 'Non-expert weight chunks')
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.2)
    axes[0].set_ylabel('Repeated requested-byte CDF (cold accesses excluded)');axes[-1].legend()
    fig.suptitle('Intervening distinct weight chunks, not token distance, set the residency threshold\nPooled decode requested bytes; full prefill retained in stack state; cold references excluded only from this CDF',fontsize=11)
    fig.savefig(args.summary/'fig_weight_reuse_distance_cdf.png',dpi=180);plt.close(fig)
    write_json(args.summary/'plot_manifest.json',dict(script=artifact(Path(__file__)),
        source=artifact(args.summary/'manifest.json'),distance_source=artifact(args.distances/'completed.json'),
        definition='exact logical LRU, full shared immutable-weight access order; no native timing prediction',
        uncertainty='paired fixed-subset request bootstrap; pointwise, not random population samples'))


if __name__ == "__main__":
    main()
