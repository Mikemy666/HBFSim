#!/usr/bin/env python3
"""Exact stack-distance capacity curves from the existing Qwen compiler."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT.parent/'ServeLoop'))
from workloads.moe.qwen.closed_loop import artifact, write_json
from workloads.moe.analysis.reuse_distance import chunk_events, stack_distances


def compile_request(path, mode, seed, layers=16):
    from serveloop.contracts import BatchSlice, RooflineTimingProvider, ScheduledBatch
    from workloads.moe.qwen.adapter import build_model, build_traces
    from workloads.moe.qwen.compiler import QwenCompiler
    from workloads.moe.qwen.model_bytes import load_model_audit
    from workloads.moe.qwen.route_transform import transform
    from workloads.moe.qwen.routing import parse_routing
    metadata=ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/metadata'
    config=json.loads((metadata/'config.json').read_text())
    index=json.loads((metadata/'model.safetensors.index.json').read_text())
    model=build_model(config,index,load_model_audit(metadata),layers=layers)
    sample=parse_routing(path,request_id='sample_0',num_layers=94,num_experts=128,top_k=8)
    sample=transform(sample,mode,seed)
    requests,router=build_traces(sample,model,decode_steps=sample.decode_tokens)
    compiler=QwenCompiler(models={model.model_id:model},request_trace=requests,router=router,
        timing=RooflineTimingProvider(peak_tflops=989,efficiency=.6),prefetch_depth=0)
    def batches():
        for batch_id in range(sample.decode_tokens+1):
            prefill=batch_id==0
            begin=0 if prefill else sample.prefill_tokens+batch_id-1
            scheduled=ScheduledBatch(batch_id=batch_id,model_id=model.model_id,not_before_ns=0,
                slices=(BatchSlice(request_id='sample_0',token_begin=begin,
                    token_count=sample.prefill_tokens if prefill else 1,context_tokens_before=begin,
                    emits_output=True,phase='prefill' if prefill else 'decode'),))
            yield compiler.compile(scheduled)
    return model,sample,batches()


def compiler_provenance():
    metadata=ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/metadata'
    names=['adapter.py','compiler.py','model_bytes.py','routing.py','route_transform.py']
    sources=[ROOT/'workloads/moe/qwen'/name for name in names]
    sources.extend(ROOT.parent/'ServeLoop/serveloop'/name for name in ['compiler.py','contracts.py'])
    return dict(model_metadata=[artifact(metadata/name) for name in
        ['source.json','header_source.json','config.json','model.safetensors.index.json','first_shard.header.json']],
        source_modules=[artifact(path) for path in sources])


def profile(arguments):
    import numpy as np
    source, mode, capacities, chunk, output = arguments
    started=time.monotonic();path=Path(source['source']['path'])
    if artifact(path)!=source['source']:raise ValueError('locked Qwen input changed')
    model,sample,batches=compile_request(path,mode,1)
    events=chunk_events(batches,{o.id:o.bytes for o in model.memory_objects},chunk)
    distances=np.asarray(stack_distances(events['identities']),dtype=np.int32)
    requested=np.asarray(events['requested'],dtype=np.int64)
    fills=np.asarray(events['fills'],dtype=np.int64)
    roles=np.asarray(events['roles']);batch_ids=np.asarray(events['batch_ids'])
    rows=[];histogram=[];batch_rows=[]
    for role_id,role in enumerate(events['role_names']):
        mask=(roles==role_id)&(batch_ids>0);d=distances[mask];r=requested[mask];f=fills[mask]
        values,inverse=np.unique(d,return_inverse=True)
        counts=np.bincount(inverse)
        requested_by_distance=np.bincount(inverse,weights=r)
        fill_by_distance=np.bincount(inverse,weights=f)
        for index,value in enumerate(values):
            histogram.append(dict(task=source['task'],request=source['request'],route=mode,role=role,
                stack_distance_slots=int(value),accesses=int(counts[index]),
                requested_bytes=int(requested_by_distance[index]),miss_fill_bytes_if_not_resident=int(fill_by_distance[index])))
        for capacity in capacities:
            hits=(d>=0)&(d<capacity//chunk)
            rows.append(dict(task=source['task'],request=source['request'],route=mode,role=role,
                cache_bytes=capacity,chunk_bytes=chunk,decode_tokens=sample.decode_tokens,
                requested_bytes=int(r.sum()),hit_bytes=int(r[hits].sum()),
                fill_bytes=int(f[~hits].sum()),cold_fill_bytes=int(f[d<0].sum()),
                byte_hit_rate=float(r[hits].sum()/r.sum())))
    for capacity in capacities:
        hits=(distances>=0)&(distances<capacity//chunk)
        hit=np.bincount(batch_ids,weights=requested*hits,minlength=sample.decode_tokens+1)
        miss=np.bincount(batch_ids,weights=requested*(~hits),minlength=sample.decode_tokens+1)
        fill=np.bincount(batch_ids,weights=fills*(~hits),minlength=sample.decode_tokens+1)
        for batch_id in range(sample.decode_tokens+1):
            batch_rows.append(dict(task=source['task'],request=source['request'],route=mode,
                cache_bytes=capacity,batch=batch_id,phase='prefill' if batch_id==0 else 'decode',
                hit_bytes=int(hit[batch_id]),miss_requested_bytes=int(miss[batch_id]),fill_bytes=int(fill[batch_id])))
    name=source['task'].replace('/','__')+'__'+source['request']+'__'+mode
    # Exact integer event arrays support native-counter reconciliation without recompilation.
    np.savez_compressed(output/(name+'.npz'),distance=distances,requested=requested,fill=fills,
                        role=roles,batch=batch_ids,role_names=np.asarray(events['role_names']))
    print(f'{name}: {len(distances)} chunks in {time.monotonic()-started:.1f}s',flush=True)
    return rows,histogram,batch_rows


def write_csv(path,rows):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,default=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--requests-per-task',type=int,default=30)
    args=parser.parse_args();locked=json.loads(args.selection.read_text())
    sources=[s for s in locked['sources'] if s['model']=='Qwen/Qwen3-235B-A22B-FP8']
    sources=[s for task in sorted({s['task'] for s in sources})
             for s in sorted([s for s in sources if s['task']==task],key=lambda s:int(s['request']))[:args.requests_per_task]]
    capacities=[g*2**30 for g in (4,5,6,7,8,10,12,16)]
    args.out.mkdir(parents=True,exist_ok=False)
    jobs=[(s,mode,capacities,2**20,args.out.resolve()) for s in sources for mode in ('real','shuffled')]
    write_json(args.out/'plan.json',dict(selection=artifact(args.selection),sources=sources,
        compiler_provenance=compiler_provenance(),
        capacities=capacities,layers=16,chunk_bytes=2**20,shuffle_seed=1,
        scripts=[artifact(Path(__file__)),artifact(ROOT/'workloads/moe/analysis/reuse_distance.py')],
        classification='Derived from compiler logical access order; NOT native simulation or timing',
        assumptions='same Qwen compiler, full prefill and complete decode, all immutable weight roles share LRU; partial chunk requested and backing fill bytes separate',
        stack='distinct chunk identities between successive touches; cold=-1, exact LRU hit iff 0<=distance<slots; cache state retained from full prefill',
        scope='fixed ascending30/task by default; 16-layer depth ablation; single shuffle seed per request; no queue, slot-pin, DMA or compute timing prediction'))
    rows=[];hist=[];batches=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r,h,b in pool.map(profile,jobs):rows.extend(r);hist.extend(h);batches.extend(b)
    write_csv(args.out/'capacity_by_role.csv',rows);write_csv(args.out/'distance_histogram.csv',hist)
    write_csv(args.out/'batch_counters.csv',batches)
    write_json(args.out/'completed.json',dict(requests=len(sources),conditions=len(jobs),
        capacity_rows=len(rows),chunk_archives=len(list(args.out.glob('*.npz')))))


if __name__ == "__main__":
    main()
