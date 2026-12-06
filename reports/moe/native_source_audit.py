#!/usr/bin/env python3
"""Verify archived causal runtime sources against current files for native matrices."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrices',nargs='+',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    required={'adapter.py','compiler.py','model_bytes.py','routing.py','route_transform.py','issue_policy.py','closed_loop.py'}
    excluded={'order_validation.py','partition_sweep.py','multirequest.py'}
    records=[]
    for matrix_root in args.matrices:
        matrix=json.loads((matrix_root/'matrix.json').read_text())
        completed=json.loads((matrix_root/'completed.json').read_text())
        if set(completed['runs'])!=set(matrix['commands']):raise ValueError('incomplete native matrix')
        for name in completed['runs']:
            run=matrix_root/name;workflow=json.loads((run/'workflow.json').read_text())
            sources=[];seen=set();noncausal=[]
            for source in workflow['source_modules']:
                path=Path(source['path']);parts=path.parts
                runtime=('serveloop' in parts or 'hbfsim_client' in parts or
                         ('workloads' in parts and 'qwen' in parts and path.name not in excluded))
                if runtime:
                    if artifact(path)!=source:raise ValueError('causal runtime source changed: '+str(path))
                    sources.append(source);seen.add(path.name)
                elif artifact(path)!=source:noncausal.append(str(path))
            if not required<=seen:raise ValueError('missing required runtime source archive')
            if workflow.get('nonexpert_cache_bytes',0)>0 and 'cache_partition.py' not in seen:
                raise ValueError('partition source not archived')
            for source in [workflow['raw_source'],workflow['simulator'],*workflow['system_configs']]:
                if artifact(Path(source['path']))!=source:raise ValueError('input/native/system changed')
            records.append(dict(run=str(run.resolve()),workflow=artifact(run/'workflow.json'),runtime_sources=sources,
                                changed_nonruntime_archive_entries=noncausal))
    write_json(args.out,dict(script=artifact(Path(__file__)),runs=records,checked_runs=len(records),
        checks='every archived ServeLoop/client and Qwen runtime source currently matches bytes+SHA256; raw/native/system too',
        limits='workflow source_modules is a selected snapshot, not transitive import closure or hermetic environment; report files and matrix runners do not execute in native child; changes there are disclosed, not treated as runtime drift'))


if __name__ == "__main__":
    main()
