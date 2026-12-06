#!/usr/bin/env python3
"""Run a locked independent-request order matrix through the existing pipeline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from workloads.moe.qwen.closed_loop import artifact, write_json


def build_commands(config, output, include_fixed=False):
    commands = []
    for request in config['requests']:
        source = ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8'/request['task']/(request['id']+'.json')
        cases = [('real', 1), *(('shuffled', s) for s in config['shuffle_seeds'])]
        if include_fixed:
            cases.append(('fixed', 1))
        for mode, seed in cases:
            name = request['name']+'-'+(f'shuffled-s{seed}' if mode == 'shuffled' else mode)
            command = [sys.executable, str(ROOT/'workloads/moe/qwen/closed_loop.py'),
                       '--input', str(source), '--layers', str(config['layers']),
                       '--decode-steps', str(config['decode_steps']), '--scenarios', 'weights-hbf-staged',
                       '--cache-bytes', str(config['cache_bytes']), '--chunk-bytes', str(config['chunk_bytes']),
                       '--route-mode', mode, '--seed', str(seed), '--out', str((output/name).resolve())]
            commands.append((name, command))
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/experiments/qwen_order_validation.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache-bytes', type=int, help='explicit capacity sensitivity; otherwise use the locked config')
    parser.add_argument('--shuffle-seeds', nargs='+', type=int, help='explicit subset for a capacity sensitivity run')
    parser.add_argument('--workers', type=int, help='independent native processes; does not alter simulated concurrency')
    parser.add_argument('--include-fixed', action='store_true', help='add an artificial fixed-set diagnostic; not a popularity-preserving order control')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config['include_fixed'] = args.include_fixed
    if args.cache_bytes is not None:
        config['cache_bytes'] = args.cache_bytes
    if args.shuffle_seeds is not None:
        config['shuffle_seeds'] = args.shuffle_seeds
    if args.workers is not None:
        config['workers'] = args.workers
    if (config['cache_bytes'] <= 0 or config['cache_bytes'] % config['chunk_bytes']
            or config['workers'] < 1 or not config['shuffle_seeds']
            or len(set(config['shuffle_seeds'])) != len(config['shuffle_seeds'])):
        raise ValueError('invalid capacity, worker count or shuffle seeds')
    args.out.mkdir(parents=True, exist_ok=False)
    commands = build_commands(config, args.out, args.include_fixed)
    write_json(args.out/'matrix.json', dict(config=config, config_source=artifact(args.config),
               runner=artifact(Path(__file__)), commands=dict(commands), started_unix=time.time()))

    def execute(case):
        name, command = case
        started = time.time()
        with (args.out/(name+'.log')).open('x') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f'completed {name} in {time.time()-started:.1f}s', flush=True)

    with ThreadPoolExecutor(max_workers=config['workers']) as pool:
        list(pool.map(execute, commands))
    # Each request is audited independently; no pooling of distinct source traces.
    for request in config['requests']:
        names = [request['name']+'-real', *(request['name']+f'-shuffled-s{s}' for s in config['shuffle_seeds'])]
        if args.include_fixed:
            names.append(request['name']+'-fixed')
        command = [sys.executable, str(ROOT/'reports/moe/qwen_patterns_compare.py'),
                   *(str((args.out/name).resolve()) for name in names),
                   '--out', str((args.out/(request['name']+'-analysis')).resolve())]
        with (args.out/(request['name']+'-audit.log')).open('x') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print('audited '+request['name'], flush=True)
    write_json(args.out/'completed.json', dict(runs=[name for name, _ in commands],
               audited_requests=[r['name'] for r in config['requests']], finished_unix=time.time()))


if __name__ == '__main__':
    main()
