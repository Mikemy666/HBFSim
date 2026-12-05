#!/usr/bin/env python3
"""Render audited capacity, per-role, temporal and shuffle-seed comparisons."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    def read(name):
        with (args.root/(name+'.csv')).open() as stream:
            return list(csv.DictReader(stream))
    def save(fig, name):
        path = args.root/(name+'.png')
        if path.exists():
            raise FileExistsError(path)
        fig.tight_layout()
        fig.savefig(path,dpi=160)
        plt.close(fig)
    rows = read('comparison')
    real = [r for r in rows if r['route']=='real']
    controlled = [r for r in rows if r['route']!='real']
    cache_sizes = {int(r['cache_bytes']) for r in controlled}
    if len(cache_sizes)!=1:
        raise ValueError('controlled routes must share one cache capacity')
    control_cache = cache_sizes.pop()
    control = [r for r in rows if int(r['cache_bytes'])==control_cache]
    def summary_plot(groups, labels, name):
        fig,axes = plt.subplots(1,3,figsize=(11,3.5))
        for ax,key,scale,title in zip(axes,
                ('weight_byte_hit_rate','hbf_weight_fill_bytes','mean_decode_batch_ms'),
                (100,1/1024**3,1),('Weight byte hit (%)','HBF weight fill (GiB)','Mean decode batch (ms)')):
            values = [[float(r[key])*scale for r in group] for group in groups]
            means = [statistics.mean(v) for v in values]
            ax.bar(labels, means, yerr=([m-min(v) for m,v in zip(means,values)],
                                       [max(v)-m for m,v in zip(means,values)]), capsize=4)
            ax.set_title(title); ax.set_ylim(bottom=0)
        count = {int(r['decode_batches']) for r in rows}
        if len(count)!=1:
            raise ValueError('different decode lengths')
        fig.suptitle(f'16-layer ablation, {count.pop()} decode steps; modeled timings; error bars: seed min/max',fontsize=9)
        save(fig,name)
    summary_plot([[r] for r in real], [str(int(r['cache_bytes'])//1024**3)+' GiB' for r in real], 'fig_h2_cache_capacity')
    modes = ['real','fixed','shuffled']
    groups = [[r for r in control if r['route']==mode] for mode in modes]
    summary_plot(groups, [f'{mode} (n={len(group)})' for mode,group in zip(modes,groups)], 'fig_h3_controlled_routes')
    role_rows = read('role_summary')
    roles = ['attention/weights','moe/router_weights','moe/routed_expert_weights','lm_head/read']
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for role in roles:
        selected = [next(r for r in role_rows if r['run']==run['run'] and r['segment']=='all' and r['role']==role) for run in real]
        axes[0].plot([int(r['cache_bytes'])/1024**3 for r in real], [float(r['byte_hit_rate'])*100 for r in selected], 'o-', label=role)
        axes[1].plot([int(r['cache_bytes'])/1024**3 for r in real], [int(r['fill_bytes'])/1024**3 for r in selected], 'o-', label=role)
    axes[0].set_ylabel('Byte hit (%)'); axes[1].set_ylabel('Decode HBF fill (GiB)')
    axes[0].set_ylim(0, 105); axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlabel('Weight cache (GiB)'); ax.legend(fontsize=7)
    save(fig,'fig_h2_role_breakdown')
    batches = read('decode_batches')
    manifest = json.loads((args.root/'manifest.json').read_text())
    fig,axes = plt.subplots(2,1,figsize=(10,6),sharex=True)
    for run in real:
        selected = [r for r in batches if r['run']==run['run']]
        positions = list(range(1,len(selected)+1))
        label = str(int(run['cache_bytes'])//1024**3)+' GiB'
        axes[0].plot(positions,[float(r['hbf_weight_fill_bytes'])/1024**3 for r in selected], label=label)
        axes[1].plot(positions,[float(r['batch_latency_ns'])/1e6 for r in selected], label=label)
    axes[0].set_ylabel('HBF fill / batch (GiB)'); axes[1].set_ylabel('Modeled batch time (ms)')
    for ax in axes:
        ax.axvline(manifest['startup_decode_steps'] + .5, color='gray', linestyle='--', linewidth=1)
    axes[1].set_xlabel('Decode step (1-based)'); axes[0].legend()
    save(fig,'fig_h2_decode_progress')
    locality = read('route_locality')
    # Distances without any token pairs remain in CSV, but have no plotted value.
    distances = sorted({int(r['distance']) for r in locality if int(r['valid_pairs']) > 0})
    fig,ax = plt.subplots(figsize=(7,4))
    for mode in modes:
        group = [r for r in control if r['route']==mode]
        curves = []
        for run in group:
            selected = [r for r in locality if r['run']==run['run']]
            curves.append([sum(float(r['overlap_recall'])*int(r['valid_pairs']) for r in selected if int(r['distance'])==d)/
                           sum(int(r['valid_pairs']) for r in selected if int(r['distance'])==d) for d in distances])
        means = [statistics.mean(v) for v in zip(*curves)]
        line, = ax.plot(distances,means,'o-',label=mode)
        ax.fill_between(distances,[min(v) for v in zip(*curves)],[max(v) for v in zip(*curves)],color=line.get_color(),alpha=.2)
    ax.set_xlabel('Decode token distance'); ax.set_ylabel('Expert overlap recall'); ax.legend()
    ax.set_title('Routing locality; shaded range across shuffle seeds')
    save(fig,'fig_h3_route_locality')


if __name__=='__main__':
    main()
