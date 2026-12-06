#!/usr/bin/env python3
"""Finite-chain seed/length sensitivity for predeclared pooled expert-pair layers."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.analysis.expert_pairs import curveball_snapshots, pair_counts, concentration
from workloads.moe.analysis.routing_audit import architecture
from workloads.moe.qwen.closed_loop import artifact, write_json


def group_job(arguments):
    import numpy as np
    model, task, samples, prior = arguments
    config = json.loads((ROOT/'data/moe/raw'/model/'metadata/config.json').read_text())
    experts = architecture(config)['experts']
    routed = samples[0]['structure']['routed_layer_ids']
    layers = [routed[0], routed[len(routed)//2], routed[-1]]
    archive = np.load(prior/(model.split('/')[-1]+'__'+task.replace('/', '__')+'.npz'))
    if archive['request_ids'].tolist() != [s['request'] for s in samples]:
        raise ValueError('prior request order differs')
    pooled = {(layer, seed, step): np.zeros(experts*(experts-1)//2, dtype=np.int64)
              for layer in layers for seed in (1, 2, 3) for step in (5, 20, 100)}
    real = {layer: np.zeros(experts*(experts-1)//2, dtype=np.int64) for layer in layers}
    matches = 0
    for index, sample in enumerate(samples):
        path = Path(sample['source']['path'])
        if artifact(path) != sample['source']:
            raise ValueError('locked source changed')
        raw = json.loads(path.read_text())
        for layer in layers:
            choices = [tuple(token[str(layer)][0]) for token in raw[1:]]
            actual = pair_counts(choices, experts)
            if not np.array_equal(actual, archive[f'real_layer{layer}'][index]):
                raise ValueError('real count archive differs')
            real[layer] += actual
            for seed in (1, 2, 3):
                identity = f'{model}/{task}/{sample["request"]}/{layer}/{seed}'
                state = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], 'big')
                controls = curveball_snapshots(choices, seed=state, trades_per_token=(5, 20, 100))
                for step, control in controls.items():
                    counts = pair_counts(control, experts)
                    if seed == 1 and step == 20:
                        if not np.array_equal(counts, archive[f'null_layer{layer}'][index]):
                            raise ValueError('20T seed1 archive differs')
                        matches += 1
                    pooled[layer, seed, step] += counts
    records = []
    for (layer, seed, step), counts in pooled.items():
        observed, null = concentration(real[layer]), concentration(counts)
        records.append(dict(model=model, task=task, physical_layer=layer, seed=seed,
                            trades_per_token=step, requests=len(samples), real_top10_share=observed['top10_share'],
                            null_top10_share=null['top10_share'], excess_top10_share=observed['top10_share']-null['top10_share'],
                            real_zero_fraction=observed['zero_fraction'], null_zero_fraction=null['zero_fraction']))
    print('chain sensitivity completed', model, task, flush=True)
    return records, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, default=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json')
    parser.add_argument('--prior', type=Path, default=ROOT/'out/moe-pair-request-bootstrap-bias-audited-20261206')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    locked = json.loads(args.selection.read_text())
    eligible = [s for s in locked['sources'] if s['structure']['observed_top_k'] > 1]
    jobs = [(m, t, sorted([s for s in eligible if (s['model'], s['task']) == (m, t)], key=lambda s: int(s['request'])), args.prior)
            for m, t in sorted({(s['model'], s['task']) for s in eligible})]
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/'plan.json', dict(selection=artifact(args.selection), script=artifact(Path(__file__)),
        design='first/middle/last routed physical layers; seeds1/2/3; coupled trajectories at5T/20T/100T; all actual request tokens',
        provenance='seed1 20T and real counts must reproduce archived per-request counts exactly',
        interpretation='finite-chain sensitivity only; snapshots correlated, seeds not independent request samples; stability does not prove uniform mixing or calibrated inference'))
    records, matches = [], 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rows, checked in pool.map(group_job, jobs):
            records.extend(rows)
            matches += checked
    with (args.out/'by_layer.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_json(args.out/'completed.json', dict(groups=len(jobs), rows=len(records), independent_archive_matches=matches,
        sources=[artifact(args.prior/(m.split('/')[-1]+'__'+t.replace('/', '__')+'.npz')) for m,t,_,_ in jobs]))


if __name__ == "__main__":
    main()
