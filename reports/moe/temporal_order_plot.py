#!/usr/bin/env python3
"""Plot order effects with request intervals, retaining all task/model strata."""
import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    with (args.results/'request_learning_curve.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    with (args.results/'by_request.csv').open() as stream:
        requests = list(csv.DictReader(stream))
    models = ['Qwen/Qwen3-235B-A22B-FP8', 'cognitivecomputations/DeepSeek-R1-AWQ',
              'moonshotai/Kimi-K2-Thinking']
    if any(r['model'].startswith('meta-llama/') for r in rows):
        models.append('meta-llama/Llama-4-Maverick-17B-128E-Instruct')
    tasks = ['mmlu/abstract_algebra', 'mmlu/computer_security', 'livecodebench/execution']
    labels = ['Algebra', 'Security', 'Code']
    colors = ['#2764a5', '#c66b23', '#32805d']
    common = dict(scope='all_routed_layers', metric='excess_over_permutation')

    def choose(model, task, distance, size=None):
        found = [r for r in rows if r['model'] == model and r['task'] == task
                 and int(r['distance']) == distance and all(r[k] == v for k, v in common.items())]
        return max(found, key=lambda r: int(r['requests'])) if size is None else next(
            r for r in found if int(r['requests']) == size)

    fig, axes = plt.subplots(1, len(models), figsize=(4.4*len(models), 4), sharey=True, constrained_layout=True)
    for model, ax in zip(models, axes):
        for task, label, color in zip(tasks, labels, colors):
            points = [choose(model, task, d) for d in (1, 2, 4, 8, 16)]
            x = [int(r['distance']) for r in points]
            ax.plot(x, [float(r['mean']) for r in points], 'o-', label=label, color=color)
            ax.fill_between(x, [float(r['ci025']) for r in points],
                            [float(r['ci975']) for r in points], color=color, alpha=.15)
        ax.axhline(0, color='black', linewidth=.8)
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 2, 4, 8, 16], ['1', '2', '4', '8', '16'])
        ax.set_xlabel('Decode token distance')
        ax.set_title(model.split('/')[-1], fontsize=11)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Recall minus exact permutation expectation')
    axes[-1].legend(fontsize=9)
    fig.suptitle(f"Order carries short-range reuse beyond popularity\n{len({(r['model'], r['task'], r['request']) for r in requests})} complete requests; full recorded lengths; request bootstrap 95% pointwise intervals", fontsize=12)
    fig.savefig(args.results/'fig_order_excess_by_distance.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(len(models), 3, figsize=(12, 3.3*len(models)), constrained_layout=True, sharey=True)
    for i, model in enumerate(models):
        for j, task in enumerate(tasks):
            ax = axes[i, j]
            count = max(int(r['requests']) for r in rows if r['model'] == model and r['task'] == task)
            for distance, color in [(1, '#2764a5'), (16, '#b45b43')]:
                points = [choose(model, task, distance, size) for size in (2, 5, 10, 20, count)]
                x = [int(r['requests']) for r in points]
                ax.plot(x, [float(r['mean']) for r in points], 'o-', color=color, label=f'lag {distance}')
                ax.fill_between(x, [float(r['ci025']) for r in points], [float(r['ci975']) for r in points], color=color, alpha=.15)
            ax.axhline(0, color='black', linewidth=.8)
            ax.set_title(model.split('/')[-1]+' / '+labels[j], fontsize=9)
            ax.set_xlabel('Fixed ascending-ID request prefix')
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Request-size sensitivity; no assumption that 30 requests is sufficient\nAt lag 16 the 14-step request is undefined; selected and defined counts retained in CSV', fontsize=12)
    fig.savefig(args.results/'fig_order_request_learning_curve.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(models), figsize=(4.4*len(models), 4), constrained_layout=True, sharey=True)
    for model, ax in zip(models, axes):
        values = [[float(r['excess_over_permutation']) for r in requests if r['model'] == model
                   and r['task'] == task and r['scope'] == 'all_routed_layers' and r['distance'] == '1']
                  for task in tasks]
        ax.boxplot(values, tick_labels=labels, showmeans=True)
        for pos, group in enumerate(values, 1):
            # Fixed small jitter exposes every request without choosing samples.
            ax.scatter([pos+(index % 7-3)*.025 for index in range(len(group))], group, s=12, alpha=.5)
        ax.axhline(0, color='black', linewidth=.8)
        ax.set_title(model.split('/')[-1], fontsize=11)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Lag-1 request excess recall')
    fig.suptitle('All requests shown: layer-mean effects, not independent layer samples', fontsize=12)
    fig.savefig(args.results/'fig_order_request_distribution.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(models), figsize=(4.4*len(models), 4), constrained_layout=True, sharey=True)
    for model, ax in zip(models, axes):
        for shift, metric, label, color in [(-.18, 'real_recall', 'Real order', '#2764a5'),
                                           (.18, 'permutation_expected_recall', 'Fixed-marginal permutation', '#989898')]:
            points = []
            for task in tasks:
                found = [r for r in rows if r['model'] == model and r['task'] == task
                         and r['scope'] == 'all_routed_layers' and r['distance'] == '1' and r['metric'] == metric]
                points.append(max(found, key=lambda r: int(r['requests'])))
            means = [float(r['mean']) for r in points]
            errors = [[float(r['mean'])-float(r['ci025']) for r in points],
                      [float(r['ci975'])-float(r['mean']) for r in points]]
            ax.bar([x+shift for x in range(3)], means, width=.34, yerr=errors,
                   capsize=3, label=label, color=color)
        ax.set_xticks(range(3), labels)
        maximum = max(float(r['ci975']) for r in rows if r['model'] == model
                      and r['scope'] == 'all_routed_layers' and r['distance'] == '1'
                      and r['metric'] == 'real_recall')
        ax.set_ylim(0, min(1, max(.5, maximum*1.1)))
        ax.set_title(model.split('/')[-1], fontsize=11)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Adjacent-token target-set recall')
    axes[-1].legend(fontsize=8)
    fig.suptitle('Adjacent reuse: observed order vs exact permutation expectation\nEqual request weights after layer means; 95% pointwise request-bootstrap intervals', fontsize=12)
    fig.savefig(args.results/'fig_order_grouped_bars.png', dpi=180)
    plt.close(fig)

    with (args.results/'depth_effects_summary.csv').open() as stream:
        depth = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, len(models), figsize=(4.4*len(models), 4),
                             constrained_layout=True, sharey=True)
    for model, ax in zip(models, axes):
        for shift, metric, label, color in [(-.18, 'raw_late_minus_early', 'Raw reuse change', '#2764a5'),
                                           (.18, 'late_minus_early', 'Excess-order change', '#bb7335')]:
            selected = [next(r for r in depth if (r['model'], r['task'], r['metric']) ==
                             (model, task, metric)) for task in tasks]
            mean = [float(r['mean']) for r in selected]
            error = [[float(r['mean'])-float(r['ci025']) for r in selected],
                     [float(r['ci975'])-float(r['mean']) for r in selected]]
            ax.bar([x+shift for x in range(3)], mean, width=.34, color=color,
                   label=label, yerr=error, capsize=3)
        ax.set_xticks(range(3), labels)
        ax.axhline(0, color='black', linewidth=.8)
        ax.set_title(model.split('/')[-1], fontsize=11)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Late quarter − early quarter, lag-1 recall')
    axes[-1].legend(fontsize=8)
    fig.suptitle('Brighter deep-layer diagonals need not imply more order-specific reuse\nExploratory first/last routed-layer quarters; request-paired 95% pointwise bootstrap intervals', fontsize=12)
    fig.savefig(args.results/'fig_depth_raw_vs_order_bars.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
