#!/usr/bin/env python3
"""Verify archived causal runtime sources against current files for native matrices."""
import argparse
import json
import hashlib
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrices',nargs='+',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--version-equivalence',type=Path,help='explicit audited old/current unified native anchor equality; permits only pinned old closed_loop source')
    args=parser.parse_args()
    required={'adapter.py','compiler.py','model_bytes.py','routing.py','route_transform.py','issue_policy.py','closed_loop.py'}
    excluded={'order_validation.py','partition_sweep.py','multirequest.py'}
    equivalence=None
    if args.version_equivalence is not None:
        equivalence=json.loads(args.version_equivalence.read_text())
        if equivalence['total_batches']!=774 or len(equivalence['runs'])!=6:raise ValueError('version equivalence coverage differs')
        for run in equivalence['runs']:
            for key in ('prior','current'):
                source=run[key]
                if artifact(Path(source['path']))!=source:raise ValueError('equivalence workflow changed')
        old=subprocess.check_output(['git','show','3a63d4d:workloads/moe/qwen/closed_loop.py'],cwd=ROOT)
        old_digest=hashlib.sha256(old).hexdigest()
    records=[]
    for matrix_root in args.matrices:
        matrix=json.loads((matrix_root/'matrix.json').read_text())
        completed=json.loads((matrix_root/'completed.json').read_text())
        if set(completed['runs'])!=set(matrix['commands']):raise ValueError('incomplete native matrix')
        for name in completed['runs']:
            run=matrix_root/name;workflow=json.loads((run/'workflow.json').read_text())
            sources=[];seen=set();noncausal=[];equivalent=[]
            for source in workflow['source_modules']:
                path=Path(source['path']);parts=path.parts
                unloaded_partition=path.name=='cache_partition.py' and not workflow.get('nonexpert_cache_bytes',0)
                runtime=not unloaded_partition and ('serveloop' in parts or 'hbfsim_client' in parts or
                         ('workloads' in parts and 'qwen' in parts and path.name not in excluded))
                if runtime:
                    if artifact(path)!=source:
                        reason=None
                        if path==ROOT/'workloads/moe/qwen/cache_partition.py':
                            current=path.read_text()
                            before=current[:current.index('def descriptor_nonexpert_budget')].replace('from math import gcd\n','')
                            reconstructed=(before+current[current.index('class PartitionedWeightCache'):]).encode()
                            if hashlib.sha256(reconstructed).hexdigest()==source['sha256']:
                                reason='exact old source reconstructed by removing only descriptor budget helper and its gcd import; fixed-pool runtime classes unchanged; helper not called by closed_loop'
                        elif path==ROOT/'workloads/moe/qwen/closed_loop.py' and equivalence is not None:
                            if source['sha256']==old_digest and not workflow.get('nonexpert_cache_bytes',0):
                                reason='pinned3a63d4d unified entrypoint; default-off partition refactor with6 anchor traces/774 canonical,remap,completion equality checks; not source-byte identity'
                        if reason is None:raise ValueError('causal runtime source changed: '+str(path))
                        equivalent.append(dict(archived=source,current=artifact(path),reason=reason))
                    sources.append(source);seen.add(path.name)
                elif artifact(path)!=source:noncausal.append(str(path))
            if not required<=seen:raise ValueError('missing required runtime source archive')
            if workflow.get('nonexpert_cache_bytes',0)>0 and 'cache_partition.py' not in seen:
                raise ValueError('partition source not archived')
            for source in [workflow['raw_source'],workflow['simulator'],*workflow['system_configs']]:
                if artifact(Path(source['path']))!=source:raise ValueError('input/native/system changed')
            records.append(dict(run=str(run.resolve()),workflow=artifact(run/'workflow.json'),runtime_sources=sources,
                                changed_nonruntime_archive_entries=noncausal,explicit_version_equivalences=equivalent))
    write_json(args.out,dict(script=artifact(Path(__file__)),runs=records,checked_runs=len(records),
        checks='runtime sources match bytes+SHA256 except explicitly listed narrow code-equivalence cases; raw/native/system match; unloaded partition/report snapshots disclosed separately',
        version_equivalence=None if args.version_equivalence is None else artifact(args.version_equivalence),
        limits='workflow source_modules is a selected snapshot, not transitive import closure or hermetic environment; report files and matrix runners do not execute in native child; changes there are disclosed, not treated as runtime drift'))


if __name__ == "__main__":
    main()
