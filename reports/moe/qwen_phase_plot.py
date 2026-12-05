#!/usr/bin/env python3
"""Render phase correlation and coverage from archived P4 statistics."""
import argparse
import csv
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    args=parser.parse_args()
    with (args.root/'phase_similarity.csv').open() as f:rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for segment in ('early','later','all'):
        a=[r for r in rows if r['segment']==segment and r['k']=='8']
        axes[0].plot([int(r['layer']) for r in a],[float(r['spearman']) for r in a],label=segment,linewidth=1)
        ks=(8,16,32)
        recall=[sum(float(r['activation_recall']) for r in rows if r['segment']==segment and int(r['k'])==k)/len(a) for k in ks]
        axes[1].plot(ks,recall,'o-',label=segment)
    axes[0].set_xlabel('Layer');axes[0].set_ylabel('Spearman (average tied ranks)');axes[0].set_ylim(-1,1)
    axes[1].plot((8,16,32),[k/128 for k in (8,16,32)],'k--',label='Uniform expected')
    axes[1].set_xlabel('Prefill top-k candidates per layer');axes[1].set_ylabel('Decode activation recall')
    for ax in axes:ax.legend(fontsize=8)
    fig.suptitle('One Qwen request; offline coverage, no timely-prefetch claim')
    fig.tight_layout();path=args.root/'fig_p4_phase_similarity.png'
    if path.exists():raise FileExistsError(path)
    fig.savefig(path,dpi=160)


if __name__=='__main__':main()
