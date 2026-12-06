#!/usr/bin/env python3
"""Task-level conditional matrices to expose request-level finite-sample effects."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.analysis.routing_audit import architecture
from workloads.moe.analysis.conditionals import (
    activation_probabilities, conditional_summary, joint_counts, spearman_arrays,
)
from workloads.moe.qwen.closed_loop import artifact, write_json


def profile_group(arguments):
    import numpy as np
    model, task, samples, output = arguments
    config_path = ROOT/'data/moe/raw'/model/'metadata/config.json'
    config = json.loads(config_path.read_text())
    experts = architecture(config)['experts']
    layers = samples[0]['structure']['routed_layer_ids']
    conditions = {relation: {phase: np.zeros((len(layers)-(relation == 'layer'), experts, experts), dtype=np.int64)
                            for phase in ('prefill', 'decode')} for relation in ('token', 'layer')}
    sources = {relation: {phase: np.zeros((len(layers)-(relation == 'layer'), experts), dtype=np.int64)
                         for phase in ('prefill', 'decode')} for relation in ('token', 'layer')}
    rows, cdfs = [], []
    for index, sample in enumerate(samples, 1):
        path = Path(sample['source']['path'])
        if artifact(path) != sample['source']:
            raise ValueError('locked source changed')
        raw = json.loads(path.read_text())
        phases = {'prefill': {l: raw[0][str(l)] for l in layers},
                  'decode': {l: [r[str(l)][0] for r in raw[1:]] for l in layers}}
        for relation in ('token', 'layer'):
            pairs = [(l, l) for l in layers] if relation == 'token' else list(zip(layers, layers[1:]))
            for phase, data in phases.items():
                for layer_index, (left_layer, right_layer) in enumerate(pairs):
                    left, right = data[left_layer], data[right_layer]
                    if relation == 'token':
                        left, right = left[:-1], right[1:]
                    joint, source = joint_counts(left, right, experts)
                    conditions[relation][phase][layer_index] += joint
                    sources[relation][phase][layer_index] += source
        if index not in (2, 5, 10, 20, len(samples)):
            continue
        for relation in ('token', 'layer'):
            pairs = [(l, l) for l in layers] if relation == 'token' else list(zip(layers, layers[1:]))
            for layer_index, (left_layer, right_layer) in enumerate(pairs):
                pre_joint = conditions[relation]['prefill'][layer_index]
                joint = conditions[relation]['decode'][layer_index]
                pre_source = sources[relation]['prefill'][layer_index]
                source = sources[relation]['decode'][layer_index]
                pre_probability = activation_probabilities(pre_joint, pre_source)
                probability = activation_probabilities(joint, source)
                common = (source > 0) & (pre_source > 0)
                record = dict(model=model, task=task, requests=index, relation=relation,
                    source_layer=left_layer, target_layer=right_layer, **conditional_summary(joint, source),
                    phase_joint_spearman=spearman_arrays(pre_joint, joint),
                    phase_conditional_common_rows_spearman=spearman_arrays(pre_probability[common], probability[common]),
                    common_source_rows=int(common.sum()))
                rows.append(record)
                if index == len(samples):
                    ordered = np.sort(joint[record['top1_source']])[::-1]
                    cumulative = np.cumsum(ordered)/ordered.sum()
                    for rank, value in enumerate(cumulative, 1):
                        cdfs.append(dict(model=model, task=task, relation=relation, source_layer=left_layer,
                            target_layer=right_layer, top1_source=record['top1_source'],
                            candidate_count=rank, candidate_fraction=rank/experts, cumulative_mass=float(value)))
        print(f'pooled conditionals {model} {task} {index}/{len(samples)}', flush=True)
    np.savez_compressed(output/(model.split('/')[-1]+'__'+task.replace('/', '__')+'.npz'),
        physical_layers=np.asarray(layers),
        **{relation+'_'+phase+'_joint': counts for relation, phases in conditions.items() for phase, counts in phases.items()},
        **{relation+'_'+phase+'_source': counts for relation, phases in sources.items() for phase, counts in phases.items()})
    return rows, cdfs


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--temporal-results', type=Path, default=ROOT/'out/moe-temporal-order-length-aware-20261206')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    manifest = json.loads((args.temporal_results/'manifest.json').read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    groups = [(model, task, sorted([s for s in manifest['sources'] if (s['model'], s['task']) == (model, task)],
                                  key=lambda s: int(s['request'])), args.out.resolve())
              for model, task in sorted({(s['model'], s['task']) for s in manifest['sources']})]
    write_json(args.out/'plan.json', dict(source=artifact(args.temporal_results/'manifest.json'),
        code=[artifact(Path(__file__)), artifact(ROOT/'workloads/moe/analysis/conditionals.py')],
        scope='complete request prefixes 2/5/10/20/all, summed joint counts and source activations within model/task/physical-layer/relation/phase',
        boundary='never pair final token of one request with first token of another; phase lengths retained',
        inference='pooled counts weight observed token pairs, unlike equal-request statistics; layer distribution is descriptive, not request CI; CDF in-sample, no prediction claim',
        source_selection='decode most frequent source per layer after pooling; ties smallest ID; row-mass normalization ends at one',
        phase='joint count Spearman and common-observed-source conditional Spearman both retained, all target zeros included'))
    rows, cdfs = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group, curves in pool.map(profile_group, groups):
            rows.extend(group);cdfs.extend(curves)
    write_csv(args.out/'by_layer_prefix.csv', rows)
    write_csv(args.out/'conditional_cdf.csv', cdfs)
    summary = []
    for model, task, size, relation in sorted({(r['model'], r['task'], r['requests'], r['relation']) for r in rows}):
        group = [r for r in rows if (r['model'], r['task'], r['requests'], r['relation']) == (model, task, size, relation)]
        for metric in ('conditional_top20_mass', 'conditional_top10_mass', 'diagonal_pair_mass',
                       'phase_joint_spearman', 'phase_conditional_common_rows_spearman', 'zero_source_fraction'):
            values = [r[metric] for r in group if r[metric] is not None]
            summary.append(dict(model=model, task=task, requests=size, relation=relation,
                layers=len(group), metric=metric, defined_layers=len(values),
                mean=None if not values else sum(values)/len(values),
                minimum=None if not values else min(values), maximum=None if not values else max(values)))
    write_csv(args.out/'layer_distribution.csv', summary)
    write_json(args.out/'completed.json', dict(complete_requests=len(manifest['sources']),
        groups=len(groups), count_archives=[artifact(p) for p in sorted(args.out.glob('*.npz'))]))


if __name__ == '__main__':
    main()
