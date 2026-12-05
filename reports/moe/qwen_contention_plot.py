#!/usr/bin/env python3
"""Plot descriptive wait overlap; bars do not represent critical-path delay."""
import argparse
import csv
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    args=parser.parse_args()
    with (args.root/'layer_summary.csv').open() as stream:rows=list(csv.DictReader(stream))
    labels=[f"Step {r['batch']}\nLayer {r['layer']}\n{r['experts_with_hbf_fill']}/8 miss" for r in rows]
    fig,ax=plt.subplots(figsize=(10,4));bottom=[0.]*len(rows)
    for key,label in [('same_expert_work_ns','Same expert'),('other_expert_work_ns','Other expert'),
                      ('mapping_metadata_work_ns','Metadata'),('other_weight_role_work_ns','Other weight role'),
                      ('uncovered_work_ns','Uncovered')]:
        values=[float(r[key])/1e6 for r in rows]
        ax.bar(labels,values,bottom=bottom,label=label);bottom=[a+b for a,b in zip(bottom,values)]
    ax.set_ylabel('Summed subarray waiting work (ms)')
    ax.set_title('Two-layer probes: same-resource service overlap, not critical-path attribution')
    ax.legend(fontsize=8);fig.tight_layout()
    path=args.root/'fig_expert_wait_overlap.png'
    if path.exists():raise FileExistsError(path)
    fig.savefig(path,dpi=160)


if __name__=='__main__':main()
