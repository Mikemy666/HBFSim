#!/usr/bin/env python3
"""Conditional CDF and phase-correlation plots with aggregation kept explicit."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.qwen.closed_loop import artifact, write_json


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('requests', type=Path)
    parser.add_argument('pooled', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    args.out.mkdir(parents=True, exist_ok=False)
    summary = read_csv(args.requests/'request_summary.csv')
    pooled = read_csv(args.pooled/'layer_distribution.csv')
    models = list(dict.fromkeys(r['model'] for r in summary))
    tasks = ['mmlu/abstract_algebra', 'mmlu/computer_security', 'livecodebench/execution']
    labels = ['Algebra', 'Security', 'Code']
    # Diagnose finite phase lengths without treating layers as requests or
    # inventing matched prompt contents. These bins are descriptive covariates.
    layer_rows = read_csv(args.requests/'by_layer.csv')
    bins = [(0, 16, '1-16'), (16, 32, '17-32'), (32, 64, '33-64'),
            (64, 128, '65-128'), (128, float('inf'), '>128')]
    length_rows = []
    for model in models:
        for task in tasks:
            for relation in ('layer', 'token'):
                selected = [r for r in layer_rows if (r['model'], r['task'], r['relation']) == (model, task, relation)]
                request_ids = sorted({r['request'] for r in selected}, key=int)
                for low, high, label in bins:
                    request_means = []
                    for request_id in request_ids:
                        group = [r for r in selected if r['request'] == request_id]
                        if not low < int(group[0]['prefill_tokens']) <= high:
                            continue
                        values = [float(r['phase_conditional_common_rows_spearman']) for r in group
                                  if r['phase_conditional_common_rows_spearman']]
                        if values:
                            request_means.append(sum(values)/len(values))
                    length_rows.append(dict(model=model, task=task, relation=relation,
                        prefill_length_bin=label, defined_requests=len(request_means),
                        mean=None if not request_means else sum(request_means)/len(request_means),
                        minimum=None if not request_means else min(request_means),
                        maximum=None if not request_means else max(request_means)))
    with (args.out/'phase_length_diagnostic.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(length_rows[0]));writer.writeheader();writer.writerows(length_rows)
    metric = 'phase_conditional_common_rows_spearman'
    fig, axes = plt.subplots(2, len(models), figsize=(4.1*len(models), 7), constrained_layout=True,
                             sharey=True)
    for j, model in enumerate(models):
        for i, relation in enumerate(('layer', 'token')):
            ax = axes[i, j]
            selected = [next(r for r in summary if (r['model'], r['task'], r['relation'], r['metric']) ==
                             (model, task, relation, metric)) for task in tasks]
            mean = [float(r['mean']) for r in selected]
            errors = [[float(r['mean'])-float(r['ci025']) for r in selected],
                      [float(r['ci975'])-float(r['mean']) for r in selected]]
            ax.bar([x-.18 for x in range(3)], mean, width=.34, color='#2764a5',
                   yerr=errors, capsize=3, label='Request means (95% CI)')
            values = []
            for task in tasks:
                found = [r for r in pooled if (r['model'], r['task'], r['relation'], r['metric']) ==
                         (model, task, relation, metric)]
                values.append(float(max(found, key=lambda r: int(r['requests']))['mean']))
            ax.bar([x+.18 for x in range(3)], values, width=.34, color='#bb7335',
                   label='Task-pooled counts (layer mean)')
            ax.axhline(.7, linestyle='--', color='black', linewidth=.8, label='Paper strong-correlation threshold')
            ax.set_xticks(range(3), labels)
            ax.set_ylim(0, 1)
            ax.set_title(model.split('/')[-1]+' / '+relation, fontsize=9)
            ax.grid(axis='y', alpha=.2)
    axes[0, 0].set_ylabel('Prefill–decode conditional-matrix Spearman')
    axes[1, 0].set_ylabel('Prefill–decode conditional-matrix Spearman')
    axes[-1, -1].legend(fontsize=7, loc='upper left')
    fig.suptitle('Phase correlation is sensitive to aggregation and finite phase lengths\nPrimary convention: source rows observed in BOTH phases; include all target zeros; no unseen-row fallback', fontsize=12)
    fig.savefig(args.out/'fig_phase_matrix_aggregation_bars.png', dpi=180)
    plt.close(fig)

    curves = read_csv(args.pooled/'conditional_cdf.csv')
    fig, axes = plt.subplots(2, len(models), figsize=(4.1*len(models), 7), constrained_layout=True,
                             sharex=True, sharey=True)
    for j, model in enumerate(models):
        for i, relation in enumerate(('layer', 'token')):
            ax = axes[i, j]
            for task, label, color in zip(tasks, labels, ('#2764a5', '#bb7335', '#32805d')):
                found = [r for r in curves if (r['model'], r['task'], r['relation']) == (model, task, relation)]
                counts = sorted({int(r['candidate_count']) for r in found})
                x, y = [], []
                for count in counts:
                    points = [r for r in found if int(r['candidate_count']) == count]
                    x.append(float(points[0]['candidate_fraction']))
                    y.append(sum(float(r['cumulative_mass']) for r in points)/len(points))
                ax.plot(x, y, color=color, label=label)
            ax.plot([0, 1], [0, 1], ':', color='black', linewidth=.7)
            ax.axvline(.2, color='black', linewidth=.7, alpha=.5)
            ax.set_title(model.split('/')[-1]+' / '+relation, fontsize=9)
            ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.2)
    axes[-1, -1].legend(fontsize=8)
    fig.supxlabel('Fraction of all target experts, sorted within top-1 source row')
    fig.supylabel('Cumulative conditional row mass; equal routed-layer weights')
    fig.suptitle('Task-pooled in-sample conditional CDFs; top-1 source chosen by decode frequency\nNot held-out recall; zero target experts included; row normalized to mass 1', fontsize=12)
    fig.savefig(args.out/'fig_conditional_pooled_cdf.png', dpi=180)
    plt.close(fig)

    # Predeclared algebra first/middle/last routed layers, full pooled matrices.
    fig, axes = plt.subplots(len(models), 3, figsize=(11, 3.3*len(models)), constrained_layout=True)
    chosen = []
    for i, model in enumerate(models):
        archive = args.pooled/(model.split('/')[-1]+'__mmlu__abstract_algebra.npz')
        with np.load(archive) as data:
            layers = data['physical_layers']
            joint, source = data['token_decode_joint'], data['token_decode_source']
            for j, index in enumerate((0, len(layers)//2, len(layers)-1)):
                matrix = np.zeros(joint[index].shape, dtype=float)
                np.divide(joint[index], source[index, :, None], out=matrix, where=source[index, :, None] > 0)
                im = axes[i, j].imshow(matrix, cmap='magma', vmin=0, vmax=1)
                axes[i, j].set_title(f'{model.split("/")[-1]}\nAlgebra, physical layer {layers[index]}', fontsize=9)
                chosen.append(dict(model=model, task='mmlu/abstract_algebra', physical_layer=int(layers[index])))
    fig.colorbar(im, ax=axes, shrink=.7, label='P(next-token expert j selected | source i selected)')
    fig.suptitle('Token conditional heatmaps: fixed first/middle/last routed layers\nCommon 0–1 activation-probability scale; unseen source rows shown as zero for display only', fontsize=12)
    fig.savefig(args.out/'fig_token_conditional_heatmaps.png', dpi=180)
    plt.close(fig)
    write_json(args.out/'manifest.json', dict(script=artifact(Path(__file__)),
        request_source=artifact(args.requests/'completed.json'), pooled_source=artifact(args.pooled/'completed.json'),
        representatives=chosen, controls='fixed first/middle/last routed layer of algebra; never brightness-selected',
        aggregation='request intervals and task-pooled counts kept separate; pooled bars have no fabricated request CI',
        paper='https://arxiv.org/html/2510.05497v5; definitions/aggregation not fully specified, transparent sensitivity conventions retained'))


if __name__ == '__main__':
    main()
