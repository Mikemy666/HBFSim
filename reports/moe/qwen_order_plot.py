#!/usr/bin/env python3
"""Grouped native HBF bars with explicit seed ranges and a route/storage bridge."""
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
    with (args.results/'native_runs.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    tasks = ['mmlu/abstract_algebra', 'mmlu/computer_security', 'livecodebench/execution']
    labels = ['Algebra #2', 'Security #1473', 'Code #2']
    capacities = [4, 8, 16]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True, sharex=True, sharey='row')
    for column, (task, label) in enumerate(zip(tasks, labels)):
        for row_index, (metric, ylabel, scale) in enumerate([
                ('hbf_weight_fill_bytes', 'Decode HBF weight fill (GiB)', 2**30),
                ('mean_decode_batch_ms', 'Mean modeled decode batch (ms)', 1)]):
            ax = axes[row_index, column]
            for route, shift, color, legend in [('real', -.18, '#2764a5', 'Real order'),
                                                  ('shuffled', .18, '#bb7335', 'Shuffled order')]:
                means, lows, highs = [], [], []
                for capacity in capacities:
                    selected = [r for r in rows if r['task'] == task and int(r['cache_bytes']) == capacity*2**30 and r['route'] == route]
                    values = [float(r[metric])/scale for r in selected]
                    mean = sum(values)/len(values)
                    means.append(mean);lows.append(mean-min(values));highs.append(max(values)-mean)
                positions = [i+shift for i in range(3)]
                ax.bar(positions, means, width=.34, color=color, label=legend,
                       yerr=[lows, highs], capsize=4)
                for pos, capacity in zip(positions, capacities):
                    selected = [r for r in rows if r['task'] == task and int(r['cache_bytes']) == capacity*2**30 and r['route'] == route]
                    values = [float(r[metric])/scale for r in selected]
                    ax.scatter([pos+(i-(len(values)-1)/2)*.035 for i in range(len(values))], values,
                               s=17, marker='.', color='black', zorder=3)
            ax.set_xticks(range(3), ['4 GiB', '8 GiB', '16 GiB'])
            ax.set_ylim(bottom=0)
            ax.grid(axis='y', alpha=.2)
            if row_index == 0:ax.set_title(label)
            if column == 0:ax.set_ylabel(ylabel)
    axes[0, 2].legend(fontsize=9)
    fig.suptitle('Same routing demand, different order: cache capacity determines realized benefit\n16 layers, full prefill + 128 decode steps, 1 MiB LRU; shuffled: 3 seeds at 8 GiB, seed 1 at endpoints', fontsize=12)
    fig.savefig(args.results/'fig_hbf_order_capacity_bars.png', dpi=180)
    plt.close(fig)

    with (args.results/'paired_effects.csv').open() as stream:
        effects = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, metric, title in zip(axes, ('hbf_weight_fill_bytes', 'mean_decode_batch_ms'),
                                 ('HBF weight-fill reduction', 'Modeled batch-time reduction')):
        for offset, task, label, color in zip((-.25, 0, .25), tasks, labels, ('#2764a5', '#b46826', '#32805d')):
            values = [float(next(r['real_reduction_vs_seed1'] for r in effects if r['task'] == task
                                and int(r['cache_bytes']) == capacity*2**30 and r['metric'] == metric))
                      for capacity in capacities]
            ax.bar([i+offset for i in range(3)], values, width=.23, color=color, label=label)
        ax.set_xticks(range(3), ['4 GiB', '8 GiB', '16 GiB'])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.axhline(0, color='black', linewidth=.8)
        ax.set_title(title)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('1 − Real / Shuffled(seed 1)')
    axes[1].legend(fontsize=8)
    fig.suptitle('Matched seed-1 sensitivity across capacities; negative results retained\nOne new request per task; no request-population confidence interval', fontsize=11)
    fig.savefig(args.results/'fig_hbf_matched_seed_effects.png', dpi=180)
    plt.close(fig)

    write_json(args.results/'plot_manifest.json', dict(script=artifact(Path(__file__)),
        inputs=[artifact(args.results/'native_runs.csv'), artifact(args.results/'paired_effects.csv')],
        uncertainty='native bar whiskers are RNG seed min/max; dots are individual seeds; no CI from three requests or deterministic simulation repeats',
        reduction_comparison='seed1 at ALL capacities to avoid changing the seed ensemble with capacity',
        limits='native HBF backing-path fills and depth-ablated modeled batch time; not NAND bytes, full-model TPOT or hardware measurement'))


if __name__ == '__main__':
    main()
