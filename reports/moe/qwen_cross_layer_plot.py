#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=argparse.ArgumentParser(description='Plot chronological held-out candidate coverage')
    p.add_argument('root',type=Path);args=p.parse_args()
    with (args.root/'heldout_coverage.csv').open() as f:rows=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(7,4));ks=(8,16,32)
    relation=json.loads((args.root/'manifest.json').read_text())['relation']
    for key,label in [('conditional_recall','Adjacent-layer conditional' if relation=='layer' else 'Previous-token conditional'),('marginal_hotset_recall','Training marginal hotset'),('uniform_expected_recall','Uniform expected')]:
        values=[sum(float(r[key]) for r in rows if int(r['k'])==k)/sum(int(r['k'])==k for r in rows) for k in ks]
        ax.plot(ks,values,'o-',label=label)
    ax.set_xlabel('Candidates per target layer');ax.set_ylabel('Held-out activation recall')
    ax.set_title('One request: train decode 0–63, test 64–127');ax.legend(fontsize=8)
    fig.tight_layout();path=args.root/'fig_p4_cross_layer_coverage.png'
    if path.exists():raise FileExistsError(path)
    fig.savefig(path,dpi=160)


if __name__=='__main__':main()
