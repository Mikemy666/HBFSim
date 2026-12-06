#!/usr/bin/env python3
"""Copy explicit lightweight evidence and hash every exported artifact."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    roots=['out/moe-patterns-20261205','out/moe-patterns-128-20261205/analysis',
           'out/moe-h1-default-20261205/plane-analysis','out/moe-final-metrics-20261205',
           'out/moe-multirequest-20261205','out/moe-task-transfer-20261205',
           'out/moe-admission-summary-20261206','out/moe-task0-multiseed-20261206',
           'out/moe-task1-multiseed-20261206','out/moe-p4-phase-20261205',
           'out/moe-p4-cross-layer-20261205','out/moe-p4-cross-token-20261205',
           'out/moe-contention-probes-20261205','out/moe-issue-multistep-20261205',
           'out/moe-issue-miss-only-20261205','out/moe-window-comparison-20261205']
    files=[];omitted=[]
    for root in roots:
        directory=ROOT/root
        if not directory.is_dir():raise FileNotFoundError(directory)
        for path in sorted(directory.rglob('*')):
            if path.is_file() and path.suffix in ('.csv','.json','.png') and path.stat().st_size<=16*1024**2:
                files.append(path)
            elif path.is_file():
                omitted.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size))
    files.extend(ROOT/name for name in ['docs/experiments/experiment_moe_patterns_hbf.md',
                  'docs/experiments/meeting_summary.md','configs/experiments/qwen_multirequest.json',
                  'docs/experiments/moe/qwen_baseline_guide.md'])
    deck=ROOT/'out/moe-meeting-deck-20261206'
    files.extend([deck/'meeting.html',deck/'sources.json'])
    args.out.mkdir(parents=True,exist_ok=False);manifest=[]
    for source in files:
        relative=source.relative_to(ROOT);target=args.out/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        digest=hashlib.sha256(target.read_bytes()).hexdigest()
        if digest!=hashlib.sha256(source.read_bytes()).hexdigest():raise ValueError('copy digest differs')
        manifest.append(dict(path=str(relative),bytes=target.stat().st_size,sha256=digest))
    readme=args.out/'READ_ME.txt'
    readme.write_text("Start with docs/experiments/meeting_summary.md.\n"
        "This is a lightweight evidence snapshot, not a standalone reproduction package.\n"
        "Raw routes, executables and full transactions/events remain in the workspace.\n"
        "Historical manifests can reference absolute paths or excluded artifacts.\n")
    manifest.append(dict(path='READ_ME.txt',bytes=readme.stat().st_size,
                         sha256=hashlib.sha256(readme.read_bytes()).hexdigest()))
    with (args.out/'bundle_manifest.json').open('x') as f:
        json.dump(dict(artifacts=manifest,omitted=omitted,selection='explicit roots; CSV/JSON/PNG <=16 MiB plus named docs/config',
            scope='lightweight evidence snapshot, not standalone complete simulation reproduction',
            excluded='large conditionals, raw routes, native executables, transactions, full events; original archives retained'),f,indent=2)
    print(f'{len(manifest)} files copied and verified')


if __name__=='__main__':main()
