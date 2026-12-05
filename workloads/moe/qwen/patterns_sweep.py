#!/usr/bin/env python3
"""Execute the declared capacity and controlled-route matrix, archiving logs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from workloads.moe.qwen.closed_loop import artifact, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/experiments/qwen_patterns_128.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    cases = [(f'real-{g}g', 'real', g, 1) for g in config['real_cache_gib']]
    cases += [('fixed', 'fixed', config['controlled_cache_gib'], 1)]
    cases += [(f'shuffled-s{s}', 'shuffled', config['controlled_cache_gib'], s) for s in config['shuffle_seeds']]
    commands = []
    for name, mode, gib, seed in cases:
        command = [sys.executable, str(ROOT/'workloads/moe/qwen/closed_loop.py'),
                   '--layers', str(config['layers']), '--decode-steps', str(config['decode_steps']),
                   '--scenarios', 'weights-hbf-staged', '--cache-bytes', str(gib*1024**3),
                   '--chunk-bytes', str(config['chunk_bytes']), '--route-mode', mode,
                   '--seed', str(seed), '--out', str((args.out/name).resolve())]
        commands.append((name, command))
    write_json(args.out/'matrix.json', dict(config=config, config_artifact=artifact(args.config),
               commands=dict(commands), script=artifact(Path(__file__))))
    def execute(case):
        name, command = case
        with (args.out/(name+'.log')).open('x') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f'completed: {name}', flush=True)
    with ThreadPoolExecutor(max_workers=config['workers']) as pool:
        list(pool.map(execute, commands))
    write_json(args.out/'completed.json', dict(runs=[name for name, _ in commands]))


if __name__ == '__main__':
    main()
