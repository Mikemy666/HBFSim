#!/usr/bin/env python3
"""Paired-request native policy benefits and costs with all counterexamples."""
import argparse
import csv
import json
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
    with (args.results/'request_summary.csv').open() as f:summary=list(csv.DictReader(f))
    with (args.results/'paired_effects.csv').open() as f:effects=list(csv.DictReader(f))
    manifest=json.loads((args.results/'manifest.json').read_text())
    policies=list(dict.fromkeys(r['policy'] for r in summary));tasks=['mmlu/abstract_algebra','mmlu/computer_security','livecodebench/execution'];labels=['Algebra','Security','Code']
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True,constrained_layout=True)
    width=.7/len(policies)
    for ax,metric,title in zip(axes,['hbf_logical_read_bytes','mean_decode_batch_ms'],['Backing-fill reduction','Modeled batch-time reduction']):
        for index,policy in enumerate(policies):
            shift=(index-(len(policies)-1)/2)*width
            rows=[next(r for r in summary if (r['task'],r['policy'],r['metric'])==(task,policy,metric)) for task in tasks]
            means=[float(r['mean']) for r in rows];error=[[float(r['mean'])-float(r['ci025']) for r in rows],[float(r['ci975'])-float(r['mean']) for r in rows]]
            ax.bar([i+shift for i in range(3)],means,width=width*.95,label=policy,yerr=error,capsize=3)
            for i,task in enumerate(tasks):
                values=[float(r['relative_reduction']) for r in effects if (r['task'],r['policy'],r['metric'])==(task,policy,metric)]
                ax.scatter([i+shift+(j%5-2)*.025 for j in range(len(values))],values,s=13,color='black',alpha=.6,zorder=3)
        ax.set_xticks(range(3),labels);ax.set_title(title);ax.axhline(0,color='black',linewidth=.8)
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('1 − candidate / unified LRU (same-budget paired request)');axes[-1].legend(fontsize=8)
    fig.suptitle(f"Native paired requests retained (n={manifest['requests']}, {manifest['capacity_bytes']/2**30:g} GiB weight-cache data), including negative outcomes\nDots=requests; pointwise empirical request bootstrap; fixed-ID subset, not task-population or calibrated hardware inference",fontsize=11)
    fig.savefig(args.results/'fig_native_policy_request_effects.png',dpi=180);plt.close(fig)
    write_json(args.results/'plot_manifest.json',dict(script=artifact(Path(__file__)),input=artifact(args.results/'manifest.json'),
        uncertainty='request-paired bootstrap; n and negative count retained inCSV; small3-request holdout per task is diagnostic only',
        labels=dict(policies=policies,capacity_bytes=manifest['capacity_bytes'],reference='same-budget unified baseline; no new-budget oracle')))


if __name__ == "__main__":
    main()
