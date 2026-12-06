#!/usr/bin/env python3
"""Plot audited native temporal-order effects with paired fixed-request uncertainty."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.qwen.closed_loop import artifact, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    with (args.results/'request_summary.csv').open() as stream:
        summary = list(csv.DictReader(stream))
    with (args.results/'paired_effects.csv').open() as stream:
        effects = list(csv.DictReader(stream))
    tasks = ['mmlu/abstract_algebra', 'mmlu/computer_security', 'livecodebench/execution']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True)
    for axis, metric, title in zip(axes, ['hbf_fill_bytes', 'mean_decode_batch_ms'],
                                  ['Backing-fill reduction', 'Modeled batch-time reduction']):
        rows = [next(r for r in summary if (r['task'], r['metric']) == (task, metric)) for task in tasks]
        means = [float(row['mean']) for row in rows]
        axis.bar(range(3), means, width=.6, color=['#4477aa', '#228833', '#cc6677'])
        # Draw actual interval endpoints, without forcing them around the mean.
        axis.vlines(range(3), [float(r['ci025']) for r in rows], [float(r['ci975']) for r in rows], color='black')
        for index, (task, row) in enumerate(zip(tasks, rows)):
            axis.hlines([float(row['ci025']), float(row['ci975'])], index-.07, index+.07, color='black')
            values = [float(r['relative_reduction']) for r in effects if (r['task'], r['metric']) == (task, metric)]
            axis.scatter([index+(j%5-2)*.045 for j in range(len(values))], values, color='black', s=15, alpha=.65, zorder=3)
        axis.set_xticks(range(3), ['Algebra (n=10)', 'Security (n=10)', 'Code (n=10)'])
        axis.set_title(title)
        axis.axhline(0, color='black', linewidth=.8)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('1 − real / shuffled (paired request; seed1)')
    fig.suptitle('Native HBF simulation: fixed first10 requests/task, 16layers, 8GiB, 1MiB\nDots=requests; empirical request bootstrap; modeled time, not measured full-model TPOT', fontsize=11)
    fig.savefig(args.results/'fig_native_order_request_effects.png', dpi=180)
    plt.close(fig)
    write_json(args.results/'plot_manifest.json', dict(script=artifact(Path(__file__)), input=artifact(args.results/'manifest.json'),
        scope='fixed-ID empirical request interval; one shuffle seed; simulator time and logical HBF weight-fill traffic'))


if __name__ == "__main__":
    main()
