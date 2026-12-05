#!/usr/bin/env python3
"""Plot physical byte loads, without labeling them utilization or queue delay."""
import argparse
import csv
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    with (args.root/'resource_bytes.csv').open() as stream: rows=list(csv.DictReader(stream))
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,phase in zip(axes,('prefill','decode')):
        selected=[r for r in rows if r['phase']==phase and r['level']=='plane']
        ax.plot(range(len(selected)),[int(r['read_bytes'])/1024**2 for r in selected],linewidth=.8)
        ax.set_xlabel('Physical plane index');ax.set_ylabel('Physical read MiB')
        ax.set_title(phase+' (all HBF reads incl. metadata)')
    path=args.root/'fig_h1_plane_bytes.png'
    if path.exists(): raise FileExistsError(path)
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


if __name__=='__main__': main()
