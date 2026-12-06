#!/usr/bin/env python3
"""Native cache-policy benefits, negative outcomes and stranded data capacity."""
import argparse
import csv
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('results',type=Path);args=parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    rows=read_csv(args.results/'comparison.csv');effects=read_csv(args.results/'paired_effects.csv')
    tasks=['mmlu/abstract_algebra','mmlu/computer_security','livecodebench/execution'];labels=['Algebra','Security','Code']
    caps=sorted({int(r['cache_bytes']) for r in rows})
    fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True,sharey='row')
    for column,(task,label) in enumerate(zip(tasks,labels)):
        for row,(metric,scale,ylabel) in enumerate([('hbf_logical_read_bytes',2**30,'Decode HBF weight fill (GiB)'),('mean_decode_batch_ms',1,'Mean modeled decode batch (ms)')]):
            ax=axes[row,column]
            for shift,policy,color,name in [(-.18,'unified','#2764a5','Unified LRU'),(.18,'partitioned','#bb7335','Fixed role pools')]:
                means=[]
                for i,cap in enumerate(caps):
                    values=[float(r[metric])/scale for r in rows if r['task']==task and r['policy']==policy and int(r['cache_bytes'])==cap]
                    means.append(sum(values)/len(values));ax.scatter([i+shift+(j-(len(values)-1)/2)*.025 for j in range(len(values))],values,s=12,color='black',alpha=.6,zorder=3)
                ax.bar([i+shift for i in range(len(caps))],means,width=.34,color=color,label=name)
            ax.set_xticks(range(len(caps)),[f'{cap//2**30} GiB' for cap in caps]);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
            if row==0:ax.set_title(label)
            if column==0:ax.set_ylabel(ylabel)
    axes[0,-1].legend(fontsize=8)
    fig.suptitle('Same total data budget, different eviction scope; no bypass or preinstall\nBars = task mean, dots = individual fixed requests; modeled depth-ablation timing, not calibrated full-model TPOT',fontsize=11)
    fig.savefig(args.results/'fig_native_partition_tradeoff.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,metric,title in zip(axes,['hbf_logical_read_bytes','mean_decode_batch_ms'],['Backing-fill reduction','Modeled batch-time reduction']):
        for shift,task,label,color in zip((-.25,0,.25),tasks,labels,['#2764a5','#bb7335','#32805d']):
            means=[]
            for i,cap in enumerate(caps):
                values=[float(r['relative_reduction']) for r in effects if r['task']==task and r['metric']==metric and int(r['cache_bytes'])==cap]
                means.append(sum(values)/len(values));ax.scatter([i+shift+(j-(len(values)-1)/2)*.025 for j in range(len(values))],values,s=12,color='black',alpha=.6,zorder=3)
            ax.bar([i+shift for i in range(len(caps))],means,width=.23,label=label,color=color)
        ax.axhline(0,color='black',linewidth=.8);ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks(range(len(caps)),[f'{cap//2**30} GiB' for cap in caps]);ax.set_title(title);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('1 − partitioned / unified (paired request)');axes[1].legend(fontsize=8)
    fig.suptitle('Negative policy effects retained; benefit depends on the capacity regime',fontsize=12)
    fig.savefig(args.results/'fig_native_partition_relative_effects.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True,sharey=True)
    for ax,task,label in zip(axes,tasks,labels):
        for shift,policy,color,name in [(-.18,'unified','#2764a5','Unified'),(.18,'partitioned','#bb7335','Partitioned')]:
            means=[sum((int(r['cache_bytes'])-float(r['mean_occupied_bytes']))/2**30 for r in rows
                       if r['task']==task and r['policy']==policy and int(r['cache_bytes'])==cap)/
                   sum(r['task']==task and r['policy']==policy and int(r['cache_bytes'])==cap for r in rows) for cap in caps]
            ax.bar([i+shift for i in range(len(caps))],means,width=.34,color=color,label=name)
        ax.set_xticks(range(len(caps)),[f'{cap//2**30} GiB' for cap in caps]);ax.set_title(label);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Mean unused data slots after decode batch (GiB)');axes[-1].legend(fontsize=8)
    fig.suptitle('Stranded slots are a real capacity cost; occupancy is not value or utilization\nNo extra data budget; no allocation for extra history; CPU control/metadata cost not hardware calibrated',fontsize=11)
    fig.savefig(args.results/'fig_partition_unused_slots.png',dpi=180);plt.close(fig)
    write_json(args.results/'plot_manifest.json',dict(script=artifact(Path(__file__)),source=artifact(args.results/'manifest.json'),
        aggregation='equal request means within task/capacity; dots individual requests; no fake repeated-simulation CI',
        limitations='static HBM pool allocation changes slot addresses as a policy consequence; source backing layout and logical demand fixed; occupied/unused slots not GPU utilization'))


if __name__ == "__main__":
    main()
