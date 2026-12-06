#!/usr/bin/env python3
"""Predeclared held-out9 depth32 logical capacity check using the same compiler."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from reports.moe.qwen_reuse_distance import compile_request,compiler_provenance
from workloads.moe.analysis.reuse_distance import chunk_events,stack_distances
from workloads.moe.qwen.closed_loop import artifact,write_json


def profile(job):
    import numpy as np
    source,route=job
    path=ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8'/source['task']/(source['id']+'.json')
    model,sample,batches=compile_request(path,route,1,layers=32)
    events=chunk_events(batches,{o.id:o.bytes for o in model.memory_objects},2**20)
    distance=np.asarray(stack_distances(events['identities']));batch=np.asarray(events['batch_ids'])
    role=np.asarray(events['roles']);requested=np.asarray(events['requested'],dtype=np.int64);fill=np.asarray(events['fills'],dtype=np.int64)
    rows=[];counters=[]
    for cap in [8*2**30,16*2**30,32*2**30]:
        hit=(distance>=0)&(distance<cap//2**20)
        for index,name in enumerate(events['role_names']):
            mask=(role==index)&(batch>0);repeat=mask&(distance>=0)
            rows.append(dict(task=source['task'],request=source['id'],route=route,layers=32,cache_bytes=cap,role=name,
                requested_bytes=int(requested[mask].sum()),hit_bytes=int(requested[mask&hit].sum()),fill_bytes=int(fill[mask&~hit].sum()),
                minimum_repeat_fit_slots=int(distance[repeat].min())+1 if np.any(repeat) else None))
        h=np.bincount(batch,weights=requested*hit);m=np.bincount(batch,weights=requested*~hit);f=np.bincount(batch,weights=fill*~hit)
        for i in range(sample.decode_tokens+1):counters.append(dict(task=source['task'],request=source['id'],route=route,
            layers=32,cache_bytes=cap,batch=i,hit_bytes=int(h[i]),miss_requested_bytes=int(m[i]),fill_bytes=int(f[i])))
    print('depth32 logical',source['name'],route,flush=True)
    return rows,counters


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();config=ROOT/'configs/experiments/qwen_coarse_partition_holdout.json'
    requests=json.loads(config.read_text())['requests'];args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/'plan.json',dict(config=artifact(config),script=artifact(Path(__file__)),compiler_provenance=compiler_provenance(),
        sources=[artifact(ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8'/r['task']/(r['id']+'.json')) for r in requests],
        hypothesis='repeat-fit capacity threshold should increase with full retained weight access interval; do not extrapolate16-layer capacity threshold to full94-layer model',
        design='same fixed offset10/11/12 per task;32layers real/shuffle seed1;8/16/32GiB unifiedLRU; fullPrefill+128decode,1MiB; no split or request search',
        scope='logical9-request diagnostic, not timing; single predeclared algebra10 native32-layer check separately at8/16GiB; descriptor/role partition not used'))
    rows=[];counters=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for a,b in pool.map(profile,[(r,route) for r in requests for route in ('real','shuffled')]):rows.extend(a);counters.extend(b)
    for name,table in [('by_role',rows),('batch_counters',counters)]:
        with (args.out/(name+'.csv')).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    write_json(args.out/'completed.json',dict(requests=len(requests),conditions=2*len(requests),capacity_role_rows=len(rows)))


if __name__ == "__main__":
    main()
