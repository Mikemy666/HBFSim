#!/usr/bin/env python3
"""Request-level conditional CDFs and phase-matrix correlations on locked samples."""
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
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact, write_json


def profile_request(sample):
    import numpy as np
    path = Path(sample['source']['path'])
    if artifact(path) != sample['source']:
        raise ValueError('locked source changed: '+str(path))
    config_path = path.parents[2]/'metadata/config.json'
    # Task paths have exactly two components in the locked dataset.
    config = json.loads(config_path.read_text())
    experts = architecture(config)['experts']
    raw = json.loads(path.read_text())
    layers = sample['structure']['routed_layer_ids']
    prefill = {layer: [tuple(row) for row in raw[0][str(layer)]] for layer in layers}
    decode = {layer: [tuple(entry[str(layer)][0]) for entry in raw[1:]] for layer in layers}
    output = []
    for relation in ('token', 'layer'):
        pairs = [(layer, layer) for layer in layers] if relation == 'token' else list(zip(layers, layers[1:]))
        for source_layer, target_layer in pairs:
            matrices = {}
            for phase, choices in [('prefill', prefill), ('decode', decode)]:
                left, right = choices[source_layer], choices[target_layer]
                if relation == 'token':
                    left, right = left[:-1], right[1:]
                if not left:
                    raise ValueError('phase has no valid conditional token pairs')
                joint, source = joint_counts(left, right, experts)
                matrices[phase] = joint, source, activation_probabilities(joint, source)
            pre_joint, pre_source, pre_probability = matrices['prefill']
            joint, source, probability = matrices['decode']
            common = (pre_source > 0) & (source > 0)
            # Zero-filled matrices are a sensitivity convention, not an estimate
            # for an unseen source. Common rows avoid that fabricated probability.
            output.append(dict(model=sample['model'], task=sample['task'], request=sample['request'],
                relation=relation, source_layer=source_layer, target_layer=target_layer,
                prefill_tokens=len(prefill[source_layer]), decode_tokens=len(decode[source_layer]),
                **conditional_summary(joint, source),
                phase_joint_spearman=spearman_arrays(pre_joint, joint),
                phase_conditional_common_rows_spearman=spearman_arrays(pre_probability[common], probability[common]),
                phase_conditional_zero_filled_spearman=spearman_arrays(
                    np.nan_to_num(pre_probability), np.nan_to_num(probability)),
                common_source_rows=int(common.sum()),
                common_row_target_cells=int(common.sum()*experts)))
    return output


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--temporal-results', type=Path, default=ROOT/'out/moe-temporal-order-length-aware-20261206')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    manifest = json.loads((args.temporal_results/'manifest.json').read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/'plan.json', dict(input_manifest=artifact(args.temporal_results/'manifest.json'),
        scripts=[artifact(Path(__file__)), artifact(ROOT/'workloads/moe/analysis/conditionals.py')],
        classification='Derived from trace; descriptive in-sample conditional CDF, NOT held-out predictive recall',
        source_selection='most frequent source expert in decode per request/layer/relation; ties lowest ID; same data used to select and measure, explicitly in-sample',
        conditional='P(target j selected | source i selected); row sum target Top-k. CDF divides row by row sum so cumulative mass ends at 1; top fractions ceil(N*p), including zero target counts',
        phase_correlation='Spearman over flattened cells including zero target cells; report raw joint-count, common-observed-source conditional, and zero-filled-unseen-source sensitivity separately',
        phase_zero_rows='primary conditional correlation uses rows observed in BOTH phases; no marginal fallback; undefined zero-variance correlations remain null and defined counts reported',
        aggregation='each complete request independently; numeric adjacent routed layers, preserving physical IDs; no cross-request token transitions',
        limitations='paper does not fully specify top-1 selection/aggregation/zero rows; declared request-level reading is a sensitivity, not exact author implementation; short prefill/decode and variant identity can alter correlations'))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, group in enumerate(pool.map(profile_request, manifest['sources']), 1):
            rows.extend(group)
            print(f'conditional profiles {index}/{len(manifest["sources"])}', flush=True)
    metrics = ['conditional_top20_mass', 'conditional_top10_mass', 'conditional_top5_mass',
               'diagonal_pair_mass', 'phase_joint_spearman', 'phase_conditional_common_rows_spearman',
               'phase_conditional_zero_filled_spearman', 'zero_source_fraction']
    requests = []
    for model, task, request, relation in sorted({(r['model'], r['task'], r['request'], r['relation']) for r in rows}):
        group = [r for r in rows if (r['model'], r['task'], r['request'], r['relation']) == (model, task, request, relation)]
        record = dict(model=model, task=task, request=request, relation=relation, layers=len(group))
        for metric in metrics:
            values = [r[metric] for r in group if r[metric] is not None]
            record[metric] = None if not values else sum(values)/len(values)
            record[metric+'_defined_layers'] = len(values)
        requests.append(record)
    summary = []
    for model, task, relation in sorted({(r['model'], r['task'], r['relation']) for r in requests}):
        group = [r for r in requests if (r['model'], r['task'], r['relation']) == (model, task, relation)]
        for metric in metrics:
            values = [r[metric] for r in group if r[metric] is not None]
            estimate = bootstrap_mean(values) if values else dict(mean=None, ci025=None, ci975=None)
            summary.append(dict(model=model, task=task, relation=relation, metric=metric,
                                requests=len(group), defined_requests=len(values), **estimate))
    write_csv(args.out/'by_layer.csv', rows)
    write_csv(args.out/'by_request.csv', requests)
    write_csv(args.out/'request_summary.csv', summary)
    write_json(args.out/'completed.json', dict(complete_requests=len(manifest['sources']),
        layer_rows=len(rows), request_relation_rows=len(requests),
        uncertainty='2000 request bootstrap draws, fixed seed20261206, pointwise intervals, null values counted separately'))


if __name__ == '__main__':
    main()
