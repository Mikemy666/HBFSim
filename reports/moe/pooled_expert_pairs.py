#!/usr/bin/env python3
"""Pool request prefixes by task/layer; diagnose pair sparsity against nulls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.analysis.expert_pairs import concentration, curveball_snapshots, pair_counts
from workloads.moe.analysis.routing_audit import architecture
from workloads.moe.qwen.closed_loop import artifact, write_json

SEEDS = (1, 2, 3)


def group_profile(arguments):
    import numpy as np
    model, task, samples, output = arguments
    config_path = ROOT/'data/moe/raw'/model/'metadata/config.json'
    config = json.loads(config_path.read_text())
    experts = architecture(config)['experts']
    layers = samples[0]['structure']['routed_layer_ids']
    conditions = ['real', *(f'uniform-s{s}' for s in SEEDS),
                  *(f'curveball-{m}T-s{s}' for m in (5, 20) for s in SEEDS)]
    sums = {name: np.zeros((len(layers), experts*(experts-1)//2), dtype=np.int64)
            for name in conditions}
    rows, diagnostics = [], []
    tokens = 0
    for index, sample in enumerate(samples, 1):
        path = Path(sample['source']['path'])
        if artifact(path) != sample['source']:
            raise ValueError('locked source changed: '+str(path))
        raw = json.loads(path.read_text())
        tokens += len(raw)-1
        for layer_index, layer in enumerate(layers):
            choices = [tuple(entry[str(layer)][0]) for entry in raw[1:]]
            sums['real'][layer_index] += pair_counts(choices, experts)
            for seed in SEEDS:
                identity = f'{model}/{task}/{sample["request"]}/{layer}/{seed}'
                integer_seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], 'big')
                rng = random.Random(integer_seed)
                uniform = [tuple(rng.sample(range(experts), len(row))) for row in choices]
                sums[f'uniform-s{seed}'][layer_index] += pair_counts(uniform, experts)
                snapshots = curveball_snapshots(choices, seed=integer_seed)
                for multiplier, randomized in snapshots.items():
                    sums[f'curveball-{multiplier}T-s{seed}'][layer_index] += pair_counts(randomized, experts)
                    diagnostics.append(dict(model=model, task=task, request=sample['request'],
                        physical_layer=layer, seed=seed, trades_per_token=multiplier,
                        changed_rows=sum(set(a) != set(b) for a, b in zip(choices, randomized)),
                        token_rows=len(choices)))
        if index in (2, 5, 10, 20, len(samples)):
            for name, counts in sums.items():
                for layer_index, layer in enumerate(layers):
                    rows.append(dict(model=model, task=task, requests=index, decode_tokens=tokens,
                        physical_layer=layer, condition=name, **concentration(counts[layer_index])))
            print(f'pooled {model} {task} {index}/{len(samples)} requests', flush=True)
    # Exact final counts support reanalysis; compression does not alter counts.
    name = model.split('/')[-1]+'__'+task.replace('/', '__')
    np.savez_compressed(output/(name+'.npz'), physical_layers=np.asarray(layers),
                        **{condition: counts for condition, counts in sums.items()})
    return rows, diagnostics


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--temporal-results', type=Path, default=ROOT/'out/moe-four-model-temporal-order-20261206')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    manifest = json.loads((args.temporal_results/'manifest.json').read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    groups, skipped = [], []
    for model, task in sorted({(s['model'], s['task']) for s in manifest['sources']}):
        samples = sorted([s for s in manifest['sources'] if (s['model'], s['task']) == (model, task)],
                         key=lambda s: int(s['request']))
        config = json.loads((ROOT/'data/moe/raw'/model/'metadata/config.json').read_text())
        if architecture(config)['top_k'] == 1:
            skipped.append(dict(model=model, task=task, requests=len(samples), reason='Top1 has no same-token unordered expert pairs'))
            continue
        groups.append((model, task, samples, args.out.resolve()))
    write_json(args.out/'plan.json', dict(source_manifest=artifact(args.temporal_results/'manifest.json'),
        script=artifact(Path(__file__)), statistic_source=artifact(ROOT/'workloads/moe/analysis/expert_pairs.py'),
        sampling='all locked complete requests; ascending ID prefixes 2/5/10/20/all; entire recorded decode length',
        seeds=SEEDS, curveball_trades_per_token=[5, 20], workers=args.workers, skipped=skipped,
        hypothesis='Single-request concentration can be forced by finite pair population; pooled concentration must exceed matched-length nulls before it supports extra affinity.',
        baseline='uniform independent Top-k sets preserve token count/Top-k; curveball preserves EACH request/layer expert marginals and per-token Top-k but changes coactivation',
        uncertainty='descriptive prefix curves and layer distributions; three RNG seeds are not independent requests; no bootstrap CI for pooled nonlinear statistics',
        mixing='5T/20T finite Curveball chain snapshots are sensitivity controls; matching their summaries does NOT prove uniform sampling or convergence'))
    rows, diagnostics = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for profile, checks in pool.map(group_profile, groups):
            rows.extend(profile)
            diagnostics.extend(checks)
    write_csv(args.out/'by_layer_prefix.csv', rows)
    write_csv(args.out/'randomization_diagnostics.csv', diagnostics)
    summary = []
    for model, task, size, condition in sorted({(r['model'], r['task'], r['requests'], r['condition']) for r in rows}):
        group = [r for r in rows if (r['model'], r['task'], r['requests'], r['condition']) == (model, task, size, condition)]
        for metric in ('zero_fraction', 'top1_share', 'top5_share', 'top10_share', 'top20_share', 'max_uniform_lift'):
            values = sorted(r[metric] for r in group)
            summary.append(dict(model=model, task=task, requests=size, condition=condition,
                layers=len(group), metric=metric, mean=sum(values)/len(values),
                minimum=values[0], median=(values[(len(values)-1)//2]+values[len(values)//2])/2, maximum=values[-1]))
    write_csv(args.out/'layer_distribution.csv', summary)
    write_json(args.out/'completed.json', dict(complete_requests=len(manifest['sources']), groups=len(groups),
        pair_eligible_requests=sum(len(g[2]) for g in groups), skipped=skipped,
        normalization='count / total unordered pair occurrences; uniform baseline 1/C(N,2); top percentages use full pair population INCLUDING zeros',
        count_archives=[artifact(p) for p in sorted(args.out.glob('*.npz'))],
        classification='Derived from trace and declared randomized controls; not an HBF layout or performance experiment'))


if __name__ == '__main__':
    main()
