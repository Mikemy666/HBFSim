#!/usr/bin/env python3
"""Pair concentration bars, pooled CDFs and predeclared physical-layer heatmaps."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.qwen.closed_loop import artifact, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    rows = list(csv.DictReader((args.results/'layer_distribution.csv').open()))
    models = ['Qwen3-235B-A22B-FP8', 'DeepSeek-R1-AWQ', 'Kimi-K2-Thinking']
    tasks = ['mmlu/abstract_algebra', 'mmlu/computer_security', 'livecodebench/execution']
    labels = ['Algebra', 'Security', 'Code']
    conditions = [('real', '#2764a5', 'Real'), ('uniform', '#aaaaaa', 'Uniform Top-k'),
                  ('curveball-20T', '#bd7531', 'Fixed marginals (20T trades)')]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, constrained_layout=True)
    for model, ax in zip(models, axes):
        for offset, (prefix, color, label) in zip((-.25, 0, .25), conditions):
            values, low, high = [], [], []
            for task in tasks:
                group = [r for r in rows if r['model'].endswith('/'+model) and r['task'] == task and r['metric'] == 'top10_share']
                count = max(int(r['requests']) for r in group)
                selected = [float(r['mean']) for r in group if int(r['requests']) == count
                            and (r['condition'] == 'real' if prefix == 'real' else r['condition'].startswith(prefix+'-s'))]
                mean = sum(selected)/len(selected)
                values.append(mean);low.append(mean-min(selected));high.append(max(selected)-mean)
            ax.bar([i+offset for i in range(3)], values, width=.23, color=color,
                   label=label, yerr=[low, high], capsize=3)
        ax.set_xticks(range(3), labels)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(model, fontsize=11)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Top 10% of ALL pair slots: occurrence share')
    axes[-1].legend(fontsize=8)
    fig.suptitle('Pooled coactivation: popularity explains part, not all, of the concentration\n29/28/29 R1 requests; 30 per task for Qwen/Kimi; bars are layer means; whiskers = 3-seed range, not CI', fontsize=11)
    fig.savefig(args.results/'fig_pair_grouped_bars.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(12, 10), constrained_layout=True, sharex=True, sharey=True)
    for i, model in enumerate(models):
        for j, task in enumerate(tasks):
            archive = args.results/(model+'__'+task.replace('/', '__')+'.npz')
            with np.load(archive) as data:
                for prefix, color, label in conditions:
                    names = ['real'] if prefix == 'real' else [prefix+f'-s{s}' for s in (1, 2, 3)]
                    curves = []
                    for name in names:
                        counts = np.sort(data[name], axis=1)[:, ::-1]
                        curve = np.cumsum(counts, axis=1)/counts.sum(axis=1)[:, None]
                        curves.append(curve.mean(axis=0))
                    mean = np.mean(curves, axis=0)
                    # Keep zeros in population and retain exact endpoints.
                    positions = np.unique(np.linspace(0, len(mean)-1, 500).astype(int))
                    axes[i, j].plot((positions+1)/len(mean), mean[positions], color=color, label=label)
            axes[i, j].plot([0, 1], [0, 1], ':', color='black', linewidth=.6)
            axes[i, j].axvline(.1, color='black', linewidth=.5, alpha=.4)
            axes[i, j].set_title(model+' / '+labels[j], fontsize=9)
            axes[i, j].xaxis.set_major_formatter(PercentFormatter(1))
            axes[i, j].yaxis.set_major_formatter(PercentFormatter(1))
            axes[i, j].grid(alpha=.2)
    axes[0, 0].legend(fontsize=7)
    fig.supxlabel('Fraction of full unordered pair population, sorted by count')
    fig.supylabel('Cumulative pair-occurrence share; equal layer weights')
    fig.suptitle('Final pooled pair CDFs; matched lengths and explicit nulls', fontsize=12)
    fig.savefig(args.results/'fig_pair_pooled_cdf.png', dpi=180)
    plt.close(fig)

    # First routed physical layer, middle routed layer, and last routed layer
    # fixed by architecture; never selected by heatmap brightness.
    fig, axes = plt.subplots(3, 3, figsize=(11, 10), constrained_layout=True)
    chosen = []
    for i, model in enumerate(models):
        task = tasks[0]
        with np.load(args.results/(model+'__'+task.replace('/', '__')+'.npz')) as data:
            layers = data['physical_layers'];counts = data['real']
            experts = {'Qwen3-235B-A22B-FP8': 128, 'DeepSeek-R1-AWQ': 256, 'Kimi-K2-Thinking': 384}[model]
            for j, index in enumerate((0, len(layers)//2, len(layers)-1)):
                vector = counts[index].astype(float)
                lift = vector/vector.sum()*len(vector)
                matrix = np.zeros((experts, experts))
                matrix[np.triu_indices(experts, 1)] = lift
                matrix += matrix.T
                np.fill_diagonal(matrix, np.nan)
                im = axes[i, j].imshow(np.log10(1+matrix), vmin=0, vmax=2.5, cmap='magma')
                axes[i, j].set_title(f'{model}\nAlgebra / physical layer {layers[index]}', fontsize=9)
                chosen.append(dict(model=model, task=task, physical_layer=int(layers[index])))
    fig.colorbar(im, ax=axes, shrink=.7, extend='max', label='log10(1 + count/occurrences ÷ uniform pair probability)')
    fig.suptitle('Predeclared first/middle/last routed layers; diagonal masked', fontsize=12)
    fig.savefig(args.results/'fig_pair_representative_heatmaps.png', dpi=180)
    plt.close(fig)
    write_json(args.results/'plot_manifest.json', dict(script=artifact(Path(__file__)),
        inputs=artifact(args.results/'completed.json'), representative_layers=chosen,
        heatmap_scale='fixed log10(1+uniform lift), 0..2.5, all panels; diagonal masked; lift includes popularity',
        bar_uncertainty='3-seed range only; not request CI; finite-chain controls do not establish convergence'))


if __name__ == '__main__':
    main()
