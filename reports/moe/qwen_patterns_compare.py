#!/usr/bin/env python3
"""Compare audited runs without mixing logical demand and HBF fill traffic."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import statistics
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reports.moe.qwen_cache_audit import inspect
from reports.moe.qwen_scale_audit import audit_run
from reports.moe.qwen_pattern_metrics import role_summary, route_locality, decode_segments
from workloads.moe.qwen.closed_loop import artifact, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--startup-decode-steps', type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows, inputs, role_batches, role_totals, localities, batch_rows = [], [], [], [], [], []
    segments = []
    if args.startup_decode_steps < 1:
        parser.error('startup-decode-steps must be positive')
    reference = args.runs[0]
    def read(path):
        return json.loads(path.read_text())
    baseline = read(reference/'workflow.json')
    if baseline.get('route_mode', 'real') != 'real':
        raise ValueError('first run must be real-route reference')
    reference_routes = read(reference/'inputs/router.json')['decisions']
    for run in args.runs:
        workflow = json.loads((run/'workflow.json').read_text())
        if workflow['scenarios'] != ['weights-hbf-staged']:
            raise ValueError('comparison requires the staged scenario alone')
        for key in ('original_layers', 'simulated_layers', 'prefill_tokens', 'decode_steps',
                    'activation_coverage', 'raw_source', 'simulator', 'system_configs'):
            if workflow[key] != baseline[key]:
                raise ValueError(f'uncontrolled difference: {key}')
        for name in ('model', 'requests', 'run_config'):
            if read(run/f'inputs/{name}.json') != read(reference/f'inputs/{name}.json'):
                raise ValueError(f'uncontrolled difference: {name}')
        routes = read(run/'inputs/router.json')['decisions']
        if [(r['request_id'],r['layer'],r['token_index']) for r in routes] != [
                (r['request_id'],r['layer'],r['token_index']) for r in reference_routes]:
            raise ValueError('route positions changed')
        mode = workflow.get('route_mode', 'real')
        if mode == 'real' and routes != reference_routes:
            raise ValueError('real routes changed')
        if mode == 'shuffled':
            def multiset(items):
                return Counter((r['request_id'], r['layer'], tuple(sorted(r['experts']))) for r in items
                               if r['token_index'] >= workflow['prefill_tokens'])
            if multiset(routes) != multiset(reference_routes):
                raise ValueError('shuffled expert-set multiset changed')
        if [r for r in routes if r['token_index'] < workflow['prefill_tokens']] != [
                r for r in reference_routes if r['token_index'] < workflow['prefill_tokens']]:
            raise ValueError('prefill routes changed')
        audit = audit_run(run, Path(workflow['raw_source']['path']))
        cache, roles = inspect(run)
        role_batches.extend(dict(run=run.name, **r) for r in roles)
        role_totals.extend(dict(run=run.name, **r) for r in role_summary(roles, args.startup_decode_steps))
        localities.extend(dict(run=run.name, **r) for r in route_locality(routes, workflow['prefill_tokens']))
        write_json(args.out/(run.name+'-audit.json'), audit)
        with (run/'comparison.csv').open() as stream:
            batches = list(csv.DictReader(stream))
        decoded = [r for r in batches if r['phase']=='decode']
        segments.extend(dict(run=run.name, **r) for r in decode_segments(batches, cache, args.startup_decode_steps))
        batch_rows.extend(dict(run=run.name, **r) for r in decoded)
        decode_cache = [r for r in cache if r['phase']=='decode']
        if [int(r['batch']) for r in decoded] != [r['batch'] for r in decode_cache]:
            raise ValueError('summary and cache decode batch identities differ')
        for batch, counters in zip(decoded, decode_cache):
            if (int(batch['hbf_weight_fill_bytes']) != counters['fill_bytes'] or
                    int(batch['weight_cache_hit_bytes']) != counters['hit_bytes']):
                raise ValueError('summary differs from independently audited cache counters')
        placement = json.loads((run/'weights-hbf-staged/placement.json').read_text())
        expected_placement = read(reference/'weights-hbf-staged/placement.json')
        if {k:v for k,v in placement.items() if k != 'hbm_model_cache_bytes'} != {
                k:v for k,v in expected_placement.items() if k != 'hbm_model_cache_bytes'}:
            raise ValueError('placement differs beyond cache capacity')
        requested = sum(r['requested_bytes'] for r in decode_cache)
        hit = sum(r['hit_bytes'] for r in decode_cache)
        fill = sum(int(r['hbf_weight_fill_bytes']) for r in decoded)
        expert_roles = [r for r in roles if r['phase']=='decode' and r['role']=='moe/routed_expert_weights']
        expert_requested = sum(r['requested_bytes'] for r in expert_roles)
        expert_hit = sum(r['hit_bytes'] for r in expert_roles)
        decode_routes = [(r, reference) for r,reference in zip(routes, reference_routes)
                         if r['token_index'] >= workflow['prefill_tokens']]
        rows.append(dict(run=run.name, route=workflow.get('route_mode','real'), seed=workflow.get('seed',1),
                         cache_bytes=placement['hbm_model_cache_bytes'], chunk_bytes=placement['model_load_chunk_bytes'],
                         decode_batches=len(decoded), logical_expert_read_bytes=sum(int(r['expert_read_bytes']) for r in decoded),
                         weight_requested_bytes=requested, weight_hit_bytes=hit, weight_byte_hit_rate=hit/requested,
                         expert_requested_bytes=expert_requested, expert_hit_bytes=expert_hit,
                         expert_byte_hit_rate=expert_hit/expert_requested,
                         decode_expert_sets=len(decode_routes),
                         changed_decode_expert_sets=sum(set(r['experts'])!=set(reference['experts']) for r,reference in decode_routes),
                         hbf_weight_fill_bytes=fill, expert_fill_bytes=sum(r['expert_fill_bytes'] for r in decode_cache),
                         mean_decode_batch_ms=sum(float(r['batch_latency_ns']) for r in decoded)/len(decoded)/1e6,
                         hbf_parent_read_transactions=sum(int(r['hbf_parent_read_transactions']) for r in decoded)))
        inputs.append(artifact(run/'workflow.json'))
    seed_summary = []
    shuffled = [r for r in rows if r['route'] == 'shuffled']
    if shuffled:
        if len({r['cache_bytes'] for r in shuffled}) != 1:
            raise ValueError('shuffle seed summary requires identical cache capacities')
        if len({r['seed'] for r in shuffled}) != len(shuffled):
            raise ValueError('shuffle seeds must be unique')
        for key in ('weight_byte_hit_rate', 'expert_byte_hit_rate', 'hbf_weight_fill_bytes', 'expert_fill_bytes', 'mean_decode_batch_ms'):
            values = [r[key] for r in shuffled]
            seed_summary.append(dict(metric=key, seeds=len(values), mean=statistics.mean(values),
                                     minimum=min(values), maximum=max(values),
                                     sample_stddev=None if len(values)<2 else statistics.stdev(values)))
    for filename, table in (('comparison', rows), ('role_batches', role_batches),
                            ('role_summary', role_totals), ('route_locality', localities),
                            ('decode_batches', batch_rows), ('segment_summary', segments)):
        with (args.out/(filename+'.csv')).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    if seed_summary:
        with (args.out/'shuffle_seed_summary.csv').open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(seed_summary[0])); writer.writeheader(); writer.writerows(seed_summary)
    write_json(args.out/'manifest.json', dict(inputs=inputs, classification='Measured in simulator',
               startup_decode_steps=args.startup_decode_steps,
               segments='startup: first N decode steps; later: remainder, not asserted steady state; prefill retained',
               role_metrics='independent chunk-LRU reconstruction checked against total simulator counters',
               route_locality='Derived from trace; layer identities and request boundaries preserved',
               seed_statistics='variation across declared shuffle seeds; not confidence intervals across requests',
               analysis_sources=[artifact(Path(__file__)), artifact(ROOT/'reports/moe/qwen_pattern_metrics.py'),
                                 artifact(ROOT/'reports/moe/qwen_cache_audit.py'), artifact(ROOT/'reports/moe/qwen_scale_audit.py')],
               latency='decode batch critical path, not request P95 or calibrated TPOT',
               hbf_bytes='logical HBF weight fill path, not NAND amplified bytes',
               hit_rate='requested weight bytes served from cache / requested weight bytes; all weight roles',
               audits='all route, dependency, capacity and independent chunk-LRU audits passed'))


if __name__ == '__main__':
    main()
