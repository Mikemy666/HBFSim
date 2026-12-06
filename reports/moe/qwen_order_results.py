#!/usr/bin/env python3
"""Join audited native order/capacity controls with predefined route statistics."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.qwen.closed_loop import artifact, write_json


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrices', nargs='+', type=Path)
    parser.add_argument('--temporal-results', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows, sources, references, role_rows = [], [], {}, []
    control_keys = ('original_layers', 'simulated_layers', 'prefill_tokens', 'decode_steps',
                    'activation_coverage', 'raw_source', 'simulator', 'system_configs',
                    'expert_issue', 'issue_batch', 'physical_heatmap_bins', 'resource_events', 'resource_batch')
    for matrix_root in args.matrices:
        matrix = read_json(matrix_root/'matrix.json')
        completed = read_json(matrix_root/'completed.json')
        if set(completed['runs']) != set(matrix['commands']):
            raise ValueError('declared matrix incomplete')
        metrics_root = args.out/(matrix_root.name+'-metrics')
        subprocess.run([sys.executable, str(ROOT/'reports/moe/qwen_final_metrics.py'),
                        str(matrix_root), '--out', str(metrics_root)], check=True, cwd=ROOT)
        native_metrics = {r['run']: r for r in read_csv(metrics_root/'metrics.csv')}
        for request in matrix['config']['requests']:
            analysis = matrix_root/(request['name']+'-analysis')
            audit = read_json(analysis/'manifest.json')
            if audit['audits'] != 'all route, dependency, capacity and independent chunk-LRU audits passed':
                raise ValueError('unrecognized audit contract')
            for row in read_csv(analysis/'comparison.csv'):
                run = matrix_root/row['run']
                workflow = read_json(run/'workflow.json')
                identity = (request['task'], request['id'])
                router_identity = (*identity, row['route'], row['seed'])
                reference = references.setdefault(identity, run)
                reference_workflow = read_json(reference/'workflow.json')
                for key in control_keys:
                    if workflow[key] != reference_workflow[key]:
                        raise ValueError('uncontrolled cross-capacity difference: '+key)
                for name in ('model', 'requests', 'run_config'):
                    if read_json(run/f'inputs/{name}.json') != read_json(reference/f'inputs/{name}.json'):
                        raise ValueError('cross-capacity input changed: '+name)
                placement = read_json(run/'weights-hbf-staged/placement.json')
                reference_placement = read_json(reference/'weights-hbf-staged/placement.json')
                if {k:v for k,v in placement.items() if k != 'hbm_model_cache_bytes'} != {
                        k:v for k,v in reference_placement.items() if k != 'hbm_model_cache_bytes'}:
                    raise ValueError('cross-capacity placement changed beyond capacity')
                # The same seed must mean the exact same route trace at every capacity.
                router_reference = references.setdefault(router_identity, run)
                if read_json(run/'inputs/router.json') != read_json(router_reference/'inputs/router.json'):
                    raise ValueError('route differs across capacities for same seed')
                metric = native_metrics[row['run']]
                if (int(metric['decode_batches']) != int(row['decode_batches'])
                        or int(metric['hbf_logical_read_bytes']) != int(row['hbf_weight_fill_bytes'])
                        or int(metric['hbf_parent_reads']) != int(row['hbf_parent_read_transactions'])):
                    raise ValueError('native metrics do not match cache/summary exports')
                rows.append(dict(task=request['task'], request=request['id'], request_name=request['name'],
                                 matrix=str(matrix_root.resolve()), **row,
                                 **{key: value for key, value in metric.items()
                                    if key not in ('run', 'weight_byte_hit_rate', 'decode_batches')}))
            for row in read_csv(analysis/'role_summary.csv'):
                if row['segment'] == 'all':
                    workflow = read_json(matrix_root/row['run']/'workflow.json')
                    role_rows.append(dict(task=request['task'], request=request['id'],
                        cache_bytes=matrix['config']['cache_bytes'], route=workflow['route_mode'],
                        seed=workflow['seed'], **row))
            sources.extend([artifact(analysis/'manifest.json'), artifact(analysis/'comparison.csv')])
        sources.extend([artifact(matrix_root/'matrix.json'), artifact(matrix_root/'completed.json'),
                        artifact(metrics_root/'manifest.json')])
    groups = sorted({(r['task'], r['request'], r['cache_bytes']) for r in rows})
    if len(rows) != len({(r['task'], r['request'], r['cache_bytes'], r['route'], r['seed']) for r in rows}):
        raise ValueError('duplicate native condition')
    effects = []
    for task, request, capacity in groups:
        selected = [r for r in rows if (r['task'], r['request'], r['cache_bytes']) == (task, request, capacity)]
        real = next(r for r in selected if r['route'] == 'real')
        shuffled = [r for r in selected if r['route'] == 'shuffled']
        for metric in ('hbf_weight_fill_bytes', 'expert_fill_bytes', 'mean_decode_batch_ms',
                       'expert_byte_hit_rate', 'hbf_parent_reads', 'parent_mean_latency_ns',
                       'hbf_scheduler_wait_work_ns'):
            a = float(real[metric])
            controls = [float(r[metric]) for r in shuffled]
            mean = statistics.mean(controls)
            seed1 = float(next(r[metric] for r in shuffled if int(r['seed']) == 1))
            effects.append(dict(task=task, request=request, cache_bytes=capacity, metric=metric,
                real=a, shuffled_seeds=len(controls), shuffled_mean=mean,
                shuffled_min=min(controls), shuffled_max=max(controls),
                real_minus_shuffle_mean=a-mean,
                real_reduction_vs_shuffle_mean=None if mean == 0 else 1-a/mean,
                shuffled_seed1=seed1, real_reduction_vs_seed1=None if seed1 == 0 else 1-a/seed1))
    bridge = []
    for row in read_csv(args.temporal_results/'by_request.csv'):
        if (row['model'] == 'Qwen/Qwen3-235B-A22B-FP8' and row['scope'] == 'first16_layers'
                and (row['task'], row['request']) in {(r['task'], r['request']) for r in rows}):
            bridge.append(row)
    write_csv(args.out/'native_runs.csv', rows)
    write_csv(args.out/'paired_effects.csv', effects)
    write_csv(args.out/'route_bridge.csv', bridge)
    role_effects = []
    for task, request, capacity, role in sorted({(r['task'], r['request'], r['cache_bytes'], r['role']) for r in role_rows}):
        group = [r for r in role_rows if (r['task'], r['request'], r['cache_bytes'], r['role']) == (task, request, capacity, role)]
        real = next(r for r in group if r['route'] == 'real')
        shuffled = [r for r in group if r['route'] == 'shuffled']
        for metric in ('requested_bytes', 'hit_bytes', 'fill_bytes'):
            a = float(real[metric])
            mean = statistics.mean(float(r[metric]) for r in shuffled)
            role_effects.append(dict(task=task, request=request, cache_bytes=capacity,
                role=role, metric=metric, real=a, shuffled_mean=mean,
                real_minus_shuffled=a-mean))
    write_csv(args.out/'role_mechanism.csv', role_effects)
    write_json(args.out/'manifest.json', dict(sources=sources,
        temporal_manifest=artifact(args.temporal_results/'manifest.json'),
        scripts=[artifact(Path(__file__)), artifact(ROOT/'reports/moe/qwen_final_metrics.py')],
        classification='Measured in simulator and derived from independently audited native receipts',
        cross_capacity_checks='same source, simulator, system, compute/requests/model, layout except capacity; same exact transformed routes for each seed; within-capacity route multiset and per-batch LRU audits already passed',
        effects='positive reduction = 1-real/shuffled; hit-rate effect is a difference, not a performance reduction; seed mean/min/max are descriptive, NOT request confidence intervals',
        mechanism='capacity changes residency under identical demand; within each capacity only decode order changes; fixed prefill and logical demand; compare backing bytes, expert hits and modeled critical path separately',
        limitation='three predeclared new Qwen requests, one per task; 16-layer depth ablation; 128 decode steps; 8GiB has 3 shuffle seeds, capacity endpoints have seed1 only; no claim of cross-model HBF speedup, native new policy optimization, full-model TPOT or HBFWeave reproduction'))


if __name__ == '__main__':
    main()
