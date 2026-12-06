#!/usr/bin/env python3
"""Depth/capacity mechanism bars with logical and native populations kept separate."""
import argparse
import csv
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('results',type=Path);args=parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    def read(name):
        with (args.results/name).open() as stream:return list(csv.DictReader(stream))
    logical=read('logical_effects.csv');native=read('native.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    tasks=['mmlu/abstract_algebra','mmlu/computer_security','livecodebench/execution']
    for index,(layers,cap) in enumerate([(16,8),(32,8),(16,16),(32,16)]):
        groups=[[float(r['relative_reduction']) for r in logical if
                 (r['task'],int(r['layers']),int(r['cache_bytes']))==(task,layers,cap*2**30)] for task in tasks]
        xpos=[i+(index-1.5)*.19 for i in range(3)]
        axes[0].bar(xpos,[sum(v)/len(v) for v in groups],width=.18,label=f'{layers} layers / {cap}GiB')
        for x,values in zip(xpos,groups):axes[0].scatter([x+(j-1)*.025 for j in range(len(values))],values,s=13,color='black',zorder=3)
    axes[0].set_xticks(range(3),['Algebra n=3','Security n=3','Code n=3'])
    axes[0].yaxis.set_major_formatter(PercentFormatter(1));axes[0].axhline(0,color='black',linewidth=.8)
    axes[0].set_ylabel('Logical backing-fill reduction: 1 − real / shuffled')
    axes[0].set_title('Exact logical profiles: fixed9 requests; dots=requests',fontsize=10)
    axes[0].legend(fontsize=8)
    for index,route in enumerate(['real','shuffled']):
        rows=[next(r for r in native if (r['route'],int(r['cache_bytes']))==(route,cap*2**30)) for cap in (8,16)]
        axes[1].bar([i+(index-.5)*.3 for i in range(2)],[float(r['mean_decode_batch_ms']) for r in rows],width=.29,label=route)
    axes[1].set_xticks(range(2),['8GiB','16GiB']);axes[1].set_ylabel('Modeled mean decode batch time (ms)')
    axes[1].set_title('Native32-layer simulation: algebra10 only (n=1)',fontsize=10)
    axes[1].legend(fontsize=8)
    for axis in axes:axis.grid(axis='y',alpha=.2)
    fig.suptitle('The capacity threshold moves with the full retained weight interval\nDepth ablations, seed1, full prefill +128decode; single-request native timing is not population or full-model TPOT',fontsize=11)
    fig.savefig(args.results/'fig_depth_capacity_mechanism_bars.png',dpi=180);plt.close(fig)
    write_json(args.results/'plot_manifest.json',dict(script=artifact(Path(__file__)),input=artifact(args.results/'manifest.json'),
        scope='logical9 requests and native1 request displayed separately; no intervals claiming population generality'))


if __name__ == "__main__":
    main()
