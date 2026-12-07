#!/usr/bin/env python3
"""Bars and heatmap from audited HBF experiments; PNG and editable SVG."""
import argparse
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def table(path):return list(csv.DictReader(path.open()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('audit','planes','prefetch','windows','out'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    args.out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    metrics=table(args.audit/'native_metrics.csv');busy=table(args.audit/'selected_service_busy.csv')
    names=['algebra-10','security-1481','code-10'];labels=['Algebra','Security','Code']
    layouts=['default','expert-interleaved','prefill-affinity'];legend=['Default','Interleaved','Prefill affinity']
    colors=['#586F7C','#2A9D8F','#E9A23B'];x=np.arange(3);width=.24
    indexed={r['run']:r for r in metrics};sources=[args.audit/'native_metrics.csv',args.audit/'selected_service_busy.csv']
    def save(fig,name):
        fig.tight_layout();fig.savefig(args.out/(name+'.png'),dpi=220,bbox_inches='tight')
        fig.savefig(args.out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    for i,layout in enumerate(layouts):
        elapsed=[float(indexed[n+'-'+layout]['decode_elapsed_ns'])/1e6 for n in names]
        latency=[float(indexed[n+'-'+layout]['decode_parent_p95_latency_ns'])/1000 for n in names]
        axes[0].bar(x+(i-1)*width,elapsed,width,label=legend[i],color=colors[i])
        axes[1].bar(x+(i-1)*width,latency,width,label=legend[i],color=colors[i])
        if i:
            for j,n in enumerate(names):
                base=float(indexed[n+'-default']['decode_elapsed_ns'])/1e6
                axes[0].text(j+(i-1)*width,elapsed[j]+2,f'{100*(elapsed[j]/base-1):+.3f}%',rotation=90,ha='center',va='bottom',fontsize=8)
    for ax in axes:ax.set_xticks(x,labels);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('128-step Decode elapsed (ms)')
    axes[0].set_ylim(0,max(float(r['decode_elapsed_ns'])/1e6 for r in metrics)*1.24)
    axes[1].set_ylabel('Parent read P95, finish - arrival (us)');axes[1].legend(frameon=False,loc='lower right',fontsize=8)
    fig.suptitle('Qwen 16 layers, 8 GiB LRU; three fixed mechanism cases',y=1.03)
    save(fig,'fig_layout_time_and_read_latency')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for i,layout in enumerate(layouts):
        imbalance=[];channel=[];plane=[]
        for n in names:
            source=args.planes/(n+'-'+layout)/'resource_summary.csv';sources.append(source)
            rows=table(source)
            imbalance.append(float(next(r for r in rows if r['phase']=='decode' and r['level']=='plane')['max_mean_ratio']))
            for category,target in [('flash_channel',channel),('flash_array',plane)]:
                values=[float(r['utilization'])*100 for r in busy if r['run']==n+'-'+layout and r['category']==category]
                target.append(sum(values)/len(values))
        for ax,values in zip(axes,(imbalance,channel,plane)):
            ax.bar(x+(i-1)*width,values,width,color=colors[i],label=legend[i])
    for ax in axes:ax.set_xticks(x,labels);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('Decode physical read max / mean');axes[0].axhline(1,color='black',lw=.7,ls='--');axes[0].set_ylim(0,1.2)
    axes[1].set_ylabel('Mean channel busy union / batch16 (%)')
    axes[2].set_ylabel('Mean array busy union / batch16 (%)');axes[2].legend(frameon=False,fontsize=8,loc='lower right')
    save(fig,'fig_layout_physical_load_and_busy')
    source=args.prefetch/'summary.csv';sources.append(source);cost=table(source)
    tasks=['mmlu/abstract_algebra','mmlu/computer_security','livecodebench/execution'];ks=[5,10,20]
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for i,task in enumerate(tasks):
        group={int(r['k']):r for r in cost if r['task']==task and int(r['cache_gib'])==8}
        axes[0].bar(x+(i-1)*width,[100*float(group[k]['mean_recall']) for k in ks],width,color=colors[i],label=labels[i])
        axes[2].bar(x+(i-1)*width,[100*float(group[k]['net_extra_fraction']) for k in ks],width,color=colors[i],label=labels[i])
    footprint={int(r['k']):r for r in cost}
    axes[1].bar(x-width/2,[float(footprint[k]['candidate_gib']) for k in ks],width,label='Weight data',color=colors[0])
    axes[1].bar(x+width/2,[float(footprint[k]['candidate_slot_gib']) for k in ks],width,label='Padded cache slots',color=colors[1])
    axes[1].axhline(8,color='black',ls='--',lw=.8,label='8 GiB cache');axes[1].legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.set_xticks(x,[str(k) for k in ks]);ax.set_xlabel('Candidates per layer (absolute N)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('Mean Decode activation recall (%)');axes[0].legend(frameon=False,fontsize=8,loc='upper left')
    axes[1].set_ylabel('16-layer candidate footprint (GiB)');axes[2].set_ylabel('Net extra backing read bytes (%)')
    fig.suptitle('One Prefill-ranked boundary insertion; offline LRU, no deadline or timing claim',y=1.03)
    save(fig,'fig_prefill_candidate_coverage_and_cost')
    source=args.windows/'summary.csv';sources.append(source);rows=table(source)
    models=sorted({r['model'] for r in rows});values=np.zeros((len(models),3))
    for i,model in enumerate(models):
        for j,task in enumerate(tasks):
            group=[r for r in rows if r['model']==model and r['task']==task and float(r['top_fraction'])==.2]
            real=float(next(r for r in group if r['route']=='real')['overlap_independent_random_ties'])
            shuffled=[float(r['overlap_independent_random_ties']) for r in group if r['route']!='real']
            values[i,j]=100*(real-sum(shuffled)/len(shuffled))
    fig,ax=plt.subplots(figsize=(7,4));im=ax.imshow(values,cmap='Blues_r',vmin=min(-12,float(values.min())),vmax=0)
    for i in range(len(models)):
        for j in range(3):ax.text(j,i,f'{values[i,j]:+.2f}',ha='center',va='center',color='white' if values[i,j]<-7 else 'black')
    ax.set_xticks(range(3),labels);ax.set_yticks(range(4),['Qwen','R1-AWQ','Llama4','Kimi-K2'])
    ax.set_title('Adjacent 32-token window Top20% overlap\nReal minus heat-preserving shuffle (percentage points)')
    fig.colorbar(im,ax=ax,label='Independent random-tie expectation; 3 shuffle seeds')
    save(fig,'fig_window_hotspot_persistence')
    write_json(args.out/'manifest.json',dict(sources=[artifact(p) for p in dict.fromkeys(sources)],script=artifact(Path(__file__)),
        scope='Audited numeric tables, no illustrative values. Depth-ablation simulator time, not measured GPU TPOT.'))


if __name__ == "__main__":
    main()
