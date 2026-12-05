#!/usr/bin/env python3
"""Render request-transfer coverage and preserve individual target variation."""
import argparse
import csv
from pathlib import Path


def target_comparisons(rows,k=16):
    selected=[r for r in rows if int(r['k'])==k]
    result=[]
    for target in sorted({r['target_request'] for r in selected}):
        groups={relation:[r for r in selected if r['target_request']==target and r['relation']==relation]
                for relation in ('same_task','cross_task')}
        if any(not group for group in groups.values()):raise ValueError('missing comparison group')
        means={relation:sum(float(r['recall']) for r in group)/len(group) for relation,group in groups.items()}
        result.append(dict(target_request=target,k=k,same_task_recall=means['same_task'],
                           cross_task_recall=means['cross_task'],difference=means['same_task']-means['cross_task']))
    return result


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args()
    with (args.root/'transfer_by_layer.csv').open() as f:rows=list(csv.DictReader(f))
    with (args.root/'task_summary.csv').open() as f:summary=list(csv.DictReader(f))
    targets=target_comparisons(rows)
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'target_comparison.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(targets[0]));w.writeheader();w.writerows(targets)
    tasks=sorted({r['source_task'] for r in summary})
    matrix=[[next(float(r['mean_recall']) for r in summary if r['source_task']==a and r['target_task']==b and r['k']=='16') for b in tasks] for a in tasks]
    fig,ax=plt.subplots(figsize=(7,5));im=ax.imshow(matrix,vmin=0,vmax=1)
    labels=[t.split('/')[-1] for t in tasks]
    ax.set_xticks(range(len(tasks)),labels,rotation=20);ax.set_yticks(range(len(tasks)),labels)
    ax.set_xlabel('Target task');ax.set_ylabel('Source task')
    for i,row in enumerate(matrix):
        for j,value in enumerate(row):ax.text(j,i,f'{value:.1%}',ha='center',va='center')
    fig.colorbar(im,ax=ax,label='Top-16 activation recall');ax.set_title('Six requests; source-only fixed hotsets')
    fig.tight_layout();fig.savefig(args.out/'fig_task_transfer.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));x=list(range(len(targets)))
    ax.bar([i-.2 for i in x],[r['same_task_recall'] for r in targets],width=.4,label='Same-task source')
    ax.bar([i+.2 for i in x],[r['cross_task_recall'] for r in targets],width=.4,label='Other-task sources mean')
    ax.axhline(.125,color='gray',linestyle='--',label='Uniform expected')
    ax.set_xticks(x,[r['target_request'].replace('mmlu__','').replace('livecodebench__','') for r in targets],rotation=25,ha='right')
    ax.set_ylabel('Top-16 activation recall');ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(args.out/'fig_target_transfer.png',dpi=160)


if __name__=='__main__':main()
