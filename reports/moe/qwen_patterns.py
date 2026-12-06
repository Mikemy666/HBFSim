#!/usr/bin/env python3
"""Export P1/P2/P3 from the strict existing Qwen parser."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.moe.qwen.routing import parse_routing
from workloads.moe.qwen.patterns import profile
from workloads.moe.qwen.closed_loop import artifact, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/0.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sample = parse_routing(args.input, request_id='sample_0', num_layers=94, num_experts=128, top_k=8)
    tables = profile(sample)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (args.out / (name + '.csv')).open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(args.out / 'manifest.json', dict(
        classification='Derived from trace', source=artifact(args.input), sample=sample.summary(),
        code=[artifact(Path(__file__)), artifact(ROOT / 'workloads/moe/qwen/patterns.py'),
              artifact(ROOT / 'workloads/moe/qwen/routing.py')],
        filters='none; phases and layer identities kept separate; P2 decode only',
        distances=[1, 2, 4, 8, 16], hotspot_window=32,
        definitions={'activation_frequency': 'count / tokens within request, phase, layer',
                     'top_share': 'ceil(fraction * all experts), including zero-count experts',
                     'pair_probability': 'unordered distinct pair count / valid tokens'},
        limitations=['one request, one task', 'no measured arrival timestamps',
                     'phase interpreted by dataset convention', 'no system performance inference']))


if __name__ == '__main__':
    main()
