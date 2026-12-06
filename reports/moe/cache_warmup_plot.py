#!/usr/bin/env python3
"""Display startup/later native cache-policy effects without extrapolating output length."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.qwen.closed_loop import artifact, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='+', type=Path)
    parser.add_argument('--labels', nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if len(args.results) != len(args.labels):
        raise ValueError('one policy label per input required')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    data = []
    for root, policy in zip(args.results, args.labels):
        with (root/'paired_effects.csv').open() as stream:
            data.extend(dict(row, policy=policy) for row in csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    tasks = ['mmlu/abstract_algebra', 'mmlu/computer_security', 'livecodebench/execution']
    positions = [(policy, stage) for policy in args.labels for stage in ('startup', 'later')]
    width = .75/len(positions)
    for axis, metric, title in zip(axes, ['hbf_fill_bytes', 'mean_batch_ms'],
                                  ['Backing-fill reduction', 'Modeled batch-time reduction']):
        for index, (policy, stage) in enumerate(positions):
            offset = (index-(len(positions)-1)/2)*width
            groups = [[float(row['relative_reduction']) for row in data
                       if (row['task'], row['policy'], row['stage'], row['metric']) == (task, policy, stage, metric)]
                      for task in tasks]
            means = [sum(values)/len(values) for values in groups]
            axis.bar([i+offset for i in range(3)], means, width=width*.95, label=f'{policy}: {stage}')
            for i, values in enumerate(groups):
                axis.scatter([i+offset+(j-(len(values)-1)/2)*.02 for j in range(len(values))], values,
                             color='black', s=15, zorder=3)
        axis.set_xticks(range(3), ['Algebra', 'Security', 'Code'])
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_title(title)
        axis.axhline(0, color='black', linewidth=.8)
        axis.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('1 − partitioned / unified (same 8 GiB total budget)')
    axes[1].legend(fontsize=8)
    fig.suptitle('Nine second-stage diagnostic requests; dots retain every request\nStartup = first16 decode; later = remaining112; observed trajectory, no steady-state extrapolation', fontsize=11)
    args.out.mkdir(parents=True, exist_ok=False)
    fig.savefig(args.out/'fig_policy_startup_later_bars.png', dpi=180)
    plt.close(fig)
    write_json(args.out/'manifest.json', dict(script=artifact(Path(__file__)),
        inputs=[artifact(root/'manifest.json') for root in args.results], labels=args.labels,
        limitation='Post-hoc mechanism diagnostic; three fixed requests per task; no calibrated interval or longer-output inference'))


if __name__ == "__main__":
    main()
