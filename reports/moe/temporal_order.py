#!/usr/bin/env python3
"""Separate decode order effects from fixed expert popularity on locked samples."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.analysis.routing_audit import architecture, audit
from workloads.moe.analysis.temporal_order import (
    bootstrap_mean, permutation_expected_recall, recall_by_distance, shuffled_layers,
)
from workloads.moe.qwen.closed_loop import artifact, write_json

DISTANCES = (1, 2, 4, 8, 16)
SEEDS = (1, 2, 3)


def depth_effects(layer_rows):
    """Request-paired late-minus-early routed-layer quarter, lag1 only."""
    from math import ceil
    groups = defaultdict(list)
    for row in layer_rows:
        if int(row['distance']) == 1:
            groups[row['model'], row['task'], row['request']].append(row)
    requests = []
    for (model, task, request), rows in sorted(groups.items()):
        rows.sort(key=lambda r: int(r['physical_layer']))
        size = ceil(len(rows)/4)
        early = sum(float(r['excess_over_permutation']) for r in rows[:size])/size
        late = sum(float(r['excess_over_permutation']) for r in rows[-size:])/size
        early_raw = sum(float(r['real_recall']) for r in rows[:size])/size
        late_raw = sum(float(r['real_recall']) for r in rows[-size:])/size
        requests.append(dict(model=model, task=task, request=request,
            layers_per_quarter=size, early_quarter_excess=early, late_quarter_excess=late,
            late_minus_early=late-early, early_quarter_raw_recall=early_raw,
            late_quarter_raw_recall=late_raw, raw_late_minus_early=late_raw-early_raw))
    summary = []
    for model, task in sorted({(r['model'], r['task']) for r in requests}):
        group = [r for r in requests if (r['model'], r['task']) == (model, task)]
        for metric in ('late_minus_early', 'raw_late_minus_early'):
            values = [r[metric] for r in group]
            summary.append(dict(model=model, task=task, requests=len(group), metric=metric,
                **bootstrap_mean(values), positive_requests=sum(v > 0 for v in values),
                negative_requests=sum(v < 0 for v in values)))
    return requests, summary


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT/'out/moe-three-model-expanded-20261206')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    baseline_manifest = json.loads((args.baseline/'manifest.json').read_text())
    selected = json.loads((args.baseline/'selection_audit.json').read_text())
    source_by_path = {s['path']: s for s in baseline_manifest['sources']}
    with (args.baseline/'by_request.csv').open() as stream:
        selection = list(csv.DictReader(stream))
    if len(selection) != selected['complete_requests']:
        raise ValueError('locked request count differs')
    layer_rows, request_rows, verified = [], [], []
    for index, sample in enumerate(selection):
        model, task, request = (sample[key] for key in ('model', 'task', 'request'))
        root = ROOT/'data/moe/raw'/model
        path = root/task/(request+'.json')
        config_path = root/'metadata/config.json'
        for source in (config_path, path):
            current = artifact(source)
            if current != source_by_path[str(source.resolve())]:
                raise ValueError('locked source changed: '+str(source))
        checked = audit(path)
        config = json.loads(config_path.read_text())
        shape = architecture(config)
        n = shape['experts']
        if (checked['physical_layers'] != shape['physical_layers']
                or checked['observed_top_k'] != shape['top_k']
                or checked['maximum_observed_expert_id'] >= n
                or checked['null_layer_ids'] != shape['null_layer_ids']):
            raise ValueError('model config does not match route structure')
        raw = json.loads(path.read_text())
        layers = {layer: [tuple(entry[str(layer)][0]) for entry in raw[1:]]
                  for layer in checked['routed_layer_ids']}
        controls = {seed: shuffled_layers(layers, seed) for seed in SEEDS}
        current_rows = []
        for layer, choices in layers.items():
            actual = recall_by_distance(choices, DISTANCES)
            expected = permutation_expected_recall(choices)
            shuffled = {seed: recall_by_distance(controls[seed][layer], DISTANCES) for seed in SEEDS}
            for distance in DISTANCES:
                row = dict(model=model, task=task, request=request, physical_layer=layer,
                           distance=distance, decode_tokens=len(choices), top_k=len(choices[0]),
                           valid_pairs=max(0, len(choices)-distance), real_recall=actual[distance],
                           permutation_expected_recall=expected,
                           excess_over_permutation=(None if actual[distance] is None else actual[distance]-expected),
                           **{f'shuffled_s{seed}_recall': shuffled[seed][distance] for seed in SEEDS})
                row['shuffled_mean_recall'] = (None if actual[distance] is None else
                    sum(shuffled[s][distance] for s in SEEDS)/len(SEEDS))
                row['paired_shuffle_effect'] = (None if actual[distance] is None else
                    row['real_recall']-row['shuffled_mean_recall'])
                current_rows.append(row)
        layer_rows.extend(current_rows)
        scopes = {'all_routed_layers': set(layers)}
        if model == 'Qwen/Qwen3-235B-A22B-FP8':
            scopes['first16_layers'] = set(range(16))
        metrics = ('real_recall', 'permutation_expected_recall', 'excess_over_permutation',
                   'shuffled_mean_recall', 'paired_shuffle_effect',
                   *(f'shuffled_s{s}_recall' for s in SEEDS))
        for scope, layer_ids in scopes.items():
            for distance in DISTANCES:
                group = [r for r in current_rows if r['physical_layer'] in layer_ids and r['distance'] == distance]
                request_rows.append(dict(model=model, task=task, request=request, scope=scope,
                    distance=distance, routed_layers=len(group), prefill_tokens=checked['prefill_tokens'],
                    decode_tokens=checked['decode_tokens'],
                    valid_pairs_per_layer=max(0, checked['decode_tokens']-distance),
                    **{metric: (None if not group[0]['valid_pairs'] else
                                sum(r[metric] for r in group)/len(group)) for metric in metrics}))
        verified.append(dict(model=model, task=task, request=request, source=artifact(path),
                             structure=checked))
        print(f'profiled {index+1}/{len(selection)} {model} {task}/{request}', flush=True)
    summary = []
    groups = sorted({(r['model'], r['task'], r['scope'], r['distance']) for r in request_rows})
    for model, task, scope, distance in groups:
        rows = [r for r in request_rows if (r['model'], r['task'], r['scope'], r['distance']) ==
                (model, task, scope, distance)]
        # Prefixes follow locked ascending request IDs, with incomplete requests absent.
        for size in (2, 5, 10, 20, len(rows)):
            group = rows[:size]
            for metric in metrics:
                values = [r[metric] for r in group if r[metric] is not None]
                summary.append(dict(model=model, task=task, scope=scope, distance=distance,
                    requests=len(group), defined_requests=len(values), metric=metric, **bootstrap_mean(values),
                    positive_requests=sum(v > 0 for v in values),
                    negative_requests=sum(v < 0 for v in values), minimum=min(values), maximum=max(values)))
    write_csv(args.out/'by_layer.csv', layer_rows)
    write_csv(args.out/'by_request.csv', request_rows)
    write_csv(args.out/'request_learning_curve.csv', summary)
    depth_requests, depth_summary = depth_effects(layer_rows)
    write_csv(args.out/'depth_effects_by_request.csv', depth_requests)
    write_csv(args.out/'depth_effects_summary.csv', depth_summary)
    write_json(args.out/'manifest.json', dict(
        classification='Derived from trace; no storage timing or cache modeling',
        baseline_manifest=artifact(args.baseline/'manifest.json'),
        locked_selection=artifact(args.baseline/'selection_audit.json'),
        baseline_request_rows=artifact(args.baseline/'by_request.csv'),
        sources=verified, exclusions=selected['exclusions'],
        configuration_sources=[s for s in baseline_manifest['sources'] if s['path'].endswith('/metadata/config.json')],
        scripts=[artifact(Path(__file__)), artifact(ROOT/'workloads/moe/analysis/temporal_order.py'),
                 artifact(ROOT/'workloads/moe/analysis/routing_audit.py')],
        distances=DISTANCES, shuffle_seeds=SEEDS, stage='decode only, complete recorded length without truncation; prefill unchanged in HBF comparison',
        short_requests=[dict(model=r['model'], task=r['task'], request=r['request'],
                       decode_tokens=r['structure']['decode_tokens']) for r in verified
                       if r['structure']['decode_tokens'] != 128],
        short_request_rule='all structurally complete requests retained; lag with zero token pairs is undefined, not zero; intervals use defined paired request effects and report both selected and defined counts',
        permutation='whole rows shuffled within each request and physical layer; shared seeded RNG traverses routed layers in ascending order; same algorithm as Qwen route_transform',
        expectation='sum_e f_e*(f_e-1) / (T*(T-1)*k); distinct token rows without replacement; identical expectation for every valid positive lag',
        aggregation='layer mean per request and scope, then equal request weights within model/task; Qwen first16 is a predefined bridge to HBF depth ablation',
        uncertainty='2000 request bootstrap draws, seed 20261206; pointwise percentile intervals; paired excess/effects computed before resampling; no token/layer pseudo-replication',
        limitation='uniform row permutation preserves expert marginals and coactivation but destroys arbitrary ordering, including nonstationarity; positive excess is not a cache hit or proof of online predictability; no matched multilingual control'))


if __name__ == '__main__':
    main()
