#!/usr/bin/env python3
"""Render validation diagnostics with descriptive, held-out and finite-pool estimands separated."""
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
    parser.add_argument('--conditional',type=Path,required=True);parser.add_argument('--pairs',type=Path,required=True)
    parser.add_argument('--subsets',type=Path,required=True);parser.add_argument('--folds',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    c=read(args.conditional/'request_summary.csv');requests=read(args.conditional/'by_request.csv')
    models=list(dict.fromkeys(r['model'] for r in c));tasks=['mmlu/abstract_algebra','mmlu/computer_security','livecodebench/execution'];labels=['Algebra','Security','Code']
    fig,axes=plt.subplots(2,4,figsize=(15,7),sharey=True,constrained_layout=True)
    for j,model in enumerate(models):
        for i,relation in enumerate(('layer','token')):
            ax=axes[i,j]
            rows=[next(r for r in c if (r['model'],r['task'],r['relation'],r['metric'])==(model,t,relation,'conditional_minus_marginal')) for t in tasks]
            means=[float(r['mean']) for r in rows];ax.bar(range(3),means,color='#4477aa')
            ax.vlines(range(3),[float(r['ci025']) for r in rows],[float(r['ci975']) for r in rows],color='black')
            for x,(task,r) in enumerate(zip(tasks,rows)):
                values=[float(q['conditional_minus_marginal']) for q in requests if (q['model'],q['task'],q['relation'])==(model,task,relation) and q['conditional_minus_marginal']]
                ax.scatter([x+(k%5-2)*.035 for k in range(len(values))],values,color='black',s=6,alpha=.35,zorder=3)
                ax.hlines([float(r['ci025']),float(r['ci975'])],x-.07,x+.07,color='black')
            ax.axhline(0,color='black',linewidth=.8);ax.set_xticks(range(3),labels,fontsize=8);ax.grid(axis='y',alpha=.2)
            ax.set_title(model.split('/')[-1]+' / '+relation,fontsize=8);ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes[:,0]:ax.set_ylabel('Held-out conditional − marginal Top20% pair mass')
    fig.suptitle('Conditional concentration is not automatically extra held-out information\nSame trained source and candidate count; fixed two-fold fits; dots=test requests; empirical intervals conditional on trained folds',fontsize=12)
    fig.savefig(args.out/'fig_conditional_heldout_extra_mass.png',dpi=180);plt.close(fig)
    pairs=read(args.pairs/'by_layer.csv');pmodels=list(dict.fromkeys(r['model'] for r in pairs))
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),sharey=True,constrained_layout=True)
    for ax,model in zip(axes,pmodels):
        rows=[r for r in pairs if r['model']==model]
        positions=range(len(rows));ax.bar([x-.18 for x in positions],[float(r['descriptive_excess']) for r in rows],width=.34,label='Full-sample descriptive')
        ax.bar([x+.18 for x in positions],[float(r['heldout_excess']) for r in rows],width=.34,label='Held-out pair-rank mass')
        ax.vlines([x+.18 for x in positions],[float(r['heldout_excess_minimum_training_ties']) for r in rows],[float(r['heldout_excess_maximum_training_ties']) for r in rows],color='black',linewidth=.8,label='Post-hoc tie-choice bounds')
        ax.axhline(0,color='black',linewidth=.6)
        ax.set_xticks(list(positions),[r['task'].split('/')[-1][:3]+'\nL'+r['physical_layer'] for r in rows],fontsize=7)
        ax.set_title(model,fontsize=9);ax.grid(axis='y',alpha=.2);ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel('Real − fixed-margin control pair mass');axes[-1].legend(fontsize=8)
    fig.suptitle('Pair concentration: descriptive pooling vs ranks fitted on other requests\nDifferent estimands; tie bounds are not CI; predeclared first/middle/last layers, fixed20T seed1 null',fontsize=11)
    fig.savefig(args.out/'fig_pair_descriptive_heldout.png',dpi=180);plt.close(fig)
    subset=read(args.subsets/'subsets.csv');metrics=['lag1_excess_over_permutation','phase_frequency_spearman','layer_phase_conditional_common_rows_spearman','token_phase_conditional_common_rows_spearman']
    fig,axes=plt.subplots(1,4,figsize=(15,4.7),constrained_layout=True)
    for ax,metric in zip(axes,metrics):
        for j,size in enumerate((5,10,20)):
            values=[float(r['random_q95_absolute_shift']) for r in subset if r['metric']==metric and int(r['subset_requests'])==size]
            ax.boxplot([values],positions=[j],widths=.55,showfliers=True)
            ax.scatter([j+(i%5-2)*.025 for i in range(len(values))],values,s=9,color='black',alpha=.5)
        ax.set_xticks(range(3),['5','10','20']);ax.set_xlabel('Requests per selected subset');ax.grid(axis='y',alpha=.2)
        ax.set_title({'lag1_excess_over_permutation':'Lag1 order excess','phase_frequency_spearman':'Phase frequency rho',metrics[2]:'Layer phase rho',metrics[3]:'Token phase rho'}[metric],fontsize=9)
    axes[0].set_ylabel('95th percentile |subset mean − selected full mean|')
    fig.suptitle('Sensitivity within the recorded fixed-ID pool, not task-population sample sufficiency\nEach dot=model/task group;2000 random subsets without replacement; full selected mean is only a reference',fontsize=11)
    fig.savefig(args.out/'fig_fixed_pool_subset_sensitivity.png',dpi=180);plt.close(fig)
    folds=read(args.folds/'by_seed.csv')
    fig,axes=plt.subplots(2,4,figsize=(15,7),sharey=True,constrained_layout=True)
    for j,model in enumerate(models):
        for i,relation in enumerate(('layer','token')):
            ax=axes[i,j]
            for x,task in enumerate(tasks):
                rows=[r for r in folds if (r['model'],r['task'],r['relation'])==(model,task,relation)]
                fixed=float(next(r['mean'] for r in rows if r['seed']=='0'))
                values=[float(r['mean']) for r in rows if r['seed']!='0']
                ax.vlines(x,min(values),max(values),color='#bbbbbb',linewidth=8,label='10 random split means' if x==0 else None)
                ax.scatter([x+(k%5-2)*.025 for k in range(len(values))],values,s=12,color='#4477aa',zorder=3)
                ax.scatter(x+.1,fixed,marker='x',color='#cc6677',s=35,label='Fixed ID halves' if x==0 else None,zorder=4)
            ax.axhline(0,color='black',linewidth=.8);ax.set_xticks(range(3),labels,fontsize=8);ax.grid(axis='y',alpha=.2)
            ax.set_title(model.split('/')[-1]+' / '+relation,fontsize=8);ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes[:,0]:ax.set_ylabel('Conditional − marginal held-out mass')
    axes[-1,-1].legend(fontsize=7)
    fig.suptitle('Training partition sensitivity: fixed first/middle/last representative layers\nRanges describe10 chosen split seeds, NOT confidence intervals; same request pool; no favorable seed selection or population claim',fontsize=11)
    fig.savefig(args.out/'fig_conditional_fold_ranges.png',dpi=180);plt.close(fig)
    write_json(args.out/'manifest.json',dict(script=artifact(Path(__file__)),inputs=[artifact(args.conditional/'plan.json'),artifact(args.pairs/'plan.json'),artifact(args.subsets/'plan.json'),artifact(args.folds/'plan.json')],
        scope='statistical interpretation diagnostics only, no new HBF simulation or optimization',
        interval='conditional plot: empirical request bootstrap conditional on fixed training; pair/subset plots have no calibrated confidence bars'))


if __name__ == "__main__":
    main()
