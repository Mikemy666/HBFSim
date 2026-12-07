#!/usr/bin/env python3
"""Phase support and hotset tie diagnostics; attainable ranges are not confidence intervals."""
import argparse
import csv
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def read(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ties',type=Path,required=True);parser.add_argument('--support',type=Path,required=True)
    parser.add_argument('--labels',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    rows=read(args.ties/'request_summary.csv');models=list(dict.fromkeys(r['model'] for r in rows))
    tasks=['mmlu/abstract_algebra','mmlu/computer_security','livecodebench/execution'];labels=['Algebra','Security','Code']
    fig,axes=plt.subplots(1,4,figsize=(14,4.6),sharey=True,constrained_layout=True)
    for ax,model in zip(axes,models):
        for i,task in enumerate(tasks):
            values={r['metric']:float(r['mean']) for r in rows if (r['model'],r['task'],r['size'])==(model,task,'20')}
            ax.vlines(i,values['overlap_low'],values['overlap_high'],color='#aaaaaa',linewidth=9,label='Attainable tie range' if i==0 else None)
            ax.scatter(i-.06,values['overlap_id_ties'],color='#4477aa',label='Lowest-ID tie rule' if i==0 else None,zorder=3)
            ax.scatter(i+.06,values['overlap_independent_random_ties'],color='#cc6677',marker='x',label='Independent random ties' if i==0 else None,zorder=3)
        ax.set_xticks(range(3),labels,fontsize=8);ax.set_title(model.split('/')[-1],fontsize=8);ax.grid(axis='y',alpha=.2)
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(0,1)
    axes[0].set_ylabel('Prefill/decode Top20-set overlap');axes[-1].legend(fontsize=7)
    fig.suptitle('Hotset overlap depends on count ties and unobserved rank slots\nBars=exact attainable tie-choice bounds averaged over requests/layers, NOT confidence intervals; counts and original tie rule retained',fontsize=11)
    fig.savefig(args.out/'fig_phase_hotset_tie_ranges.png',dpi=180);plt.close(fig)
    support=read(args.support/'request_summary.csv')
    fig,axes=plt.subplots(2,4,figsize=(15,7),sharey=True,constrained_layout=True)
    for j,model in enumerate(models):
        for i,relation in enumerate(('layer','token')):
            ax=axes[i,j]
            for index,metric in enumerate(['rho_all_cells','rho_union_positive','rho_both_positive']):
                values=[next(r for r in support if (r['model'],r['task'],r['relation'],r['kind'],r['metric'])==(model,task,relation,'conditional_common_source',metric)) for task in tasks]
                ax.bar([x+(index-1)*.23 for x in range(3)],[float(r['mean']) for r in values],width=.22,label=metric)
            ax.set_xticks(range(3),labels,fontsize=8);ax.axhline(0,color='black',linewidth=.7);ax.axhline(.7,color='black',linestyle=':',linewidth=.8)
            ax.set_title(model.split('/')[-1]+' / '+relation,fontsize=8);ax.grid(axis='y',alpha=.2)
    axes[0,0].set_ylabel('Conditional stage matrix Spearman');axes[1,0].set_ylabel('Conditional stage matrix Spearman')
    axes[-1,-1].legend(fontsize=6)
    fig.suptitle('Stage correlation is sensitive to which target cells are retained\nCommon observed source rows throughout; both-positive mask uses BOTH phases and is a post-hoc diagnostic, not replacement primary estimate',fontsize=11)
    fig.savefig(args.out/'fig_phase_target_support_ranks.png',dpi=180);plt.close(fig)
    label_rows=read(args.labels/'request_summary.csv')
    fig,axes=plt.subplots(2,4,figsize=(15,7),sharey=True,constrained_layout=True)
    for j,model in enumerate(models):
        for i,relation in enumerate(('layer','token')):
            ax=axes[i,j]
            for index,comparison in enumerate(('observed','label_mean')):
                values=[next(r for r in label_rows if (r['model'],r['task'],r['relation'],r['metric'],r['comparison'])==(model,task,relation,'conditional_common_spearman',comparison)) for task in tasks]
                ax.bar([x+(index-.5)*.34 for x in range(3)],[float(r['mean']) for r in values],width=.33,label=comparison)
            ax.set_xticks(range(3),labels,fontsize=8);ax.set_title(model.split('/')[-1]+' / '+relation,fontsize=8);ax.grid(axis='y',alpha=.2)
    axes[0,0].set_ylabel('Conditional phase matrix Spearman');axes[1,0].set_ylabel('Conditional phase matrix Spearman');axes[-1,-1].legend(fontsize=8)
    fig.suptitle('Observed phase labels vs mixed original pairs at the SAME phase lengths\nFixed first/middle/last layers;20 relabelings; descriptive mixed-content reference, not exchangeability test, p-value or noise ceiling',fontsize=11)
    fig.savefig(args.out/'fig_phase_label_reference.png',dpi=180);plt.close(fig)
    write_json(args.out/'manifest.json',dict(script=artifact(Path(__file__)),inputs=[artifact(args.ties/'plan.json'),artifact(args.support/'plan.json'),artifact(args.labels/'plan.json')],
        scope='descriptive tie/support sensitivity only; no calibrated confidence claims for extrema or masks selected using both phases'))


if __name__ == "__main__":
    main()
