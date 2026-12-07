#!/usr/bin/env python3
"""Offline prefill-ranked candidate cost, with exact finite-capacity LRU replay.

This is a zero-deadline-cost thought experiment, not a native prefetch policy.
Candidates use only prefill, and are inserted once at the prefill/decode boundary.
"""
import argparse
import csv
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from reports.moe.qwen_reuse_distance import compile_request, compiler_provenance, write_csv
from workloads.moe.analysis.reuse_distance import chunk_events
from workloads.moe.qwen.closed_loop import artifact, write_json


def replay(identities, fills, boundary, slots, candidates=()):
    """LRU demand order; fills are actual object-tail bytes, slots are padded."""
    if slots<1:raise ValueError('positive capacity required')
    cache=OrderedDict();outstanding=set();used=set()
    result=dict(prefetch_fill_bytes=0,prefetch_read_chunks=0,prefetch_evicted_unused=0,
                decode_fill_bytes=0,decode_hit_events=0,
                candidate_useful_bytes=0,prefetch_peak_slots=0,decode_fill_first16_bytes=0)
    def touch(key):
        if key in cache:cache.move_to_end(key);return True
        if len(cache)==slots:
            evicted,_=cache.popitem(last=False)
            if evicted in outstanding:
                outstanding.remove(evicted);result['prefetch_evicted_unused']+=1
        cache[key]=None;return False
    for key in identities[:boundary]:touch(key)
    resident_before=set(cache)
    for key,size in candidates:
        if key in cache:
            touch(key)
            continue
        touch(key);outstanding.add(key)
        result['prefetch_fill_bytes']+=size;result['prefetch_read_chunks']+=1
        result['prefetch_peak_slots']=max(result['prefetch_peak_slots'],len(outstanding))
    result['boundary_candidate_slots']=sum(key in cache for key,_ in candidates)
    result['boundary_baseline_slots_evicted']=len(resident_before-set(cache))
    # Caller supplies actual batch IDs separately for the first16 reduction.
    miss=[]
    for key,size in zip(identities[boundary:],fills[boundary:]):
        hit=key in cache
        if hit:
            result['decode_hit_events']+=1
            if key in outstanding:
                outstanding.remove(key);used.add(key);result['candidate_useful_bytes']+=size
        else:result['decode_fill_bytes']+=size
        miss.append(not hit);touch(key)
    result['prefetch_unused_resident_slots']=len(outstanding)
    result['prefetch_used_unique_chunks']=len(used)
    return result,miss


def profile(job):
    source,capacities,ks=job;path=Path(source['source']['path'])
    if artifact(path)!=source['source']:raise ValueError('locked source changed')
    chunk=2**20
    model,sample,batches=compile_request(path,'real',1)
    objects={obj.id:obj for obj in model.memory_objects}
    events=chunk_events(batches,{key:obj.bytes for key,obj in objects.items()},chunk)
    bases={};cursor=0
    for obj in objects.values():
        bases[obj.id]=cursor;cursor+=(obj.bytes+chunk-1)//chunk
    counts={layer:Counter() for layer in range(16)}
    for r in sample.records:
        if r.phase=='prefill' and r.layer_id<16:counts[r.layer_id].update(r.expert_ids)
    rows=[];boundary=events['prefill_events']
    for capacity in capacities:
        baseline,base_miss=replay(events['identities'],events['fills'],boundary,capacity//chunk)
        for k in ks:
            selected={layer:set(sorted(range(128),key=lambda e:(-counts[layer][e],e))[:k]) for layer in range(16)}
            experts=sorted((o for o in objects.values() if o.kind=='expert_weight' and o.expert in selected[o.layer]),
                           key=lambda o:(-counts[o.layer][o.expert],o.layer,o.expert))
            candidates=[(bases[o.id]+i,min(chunk,o.bytes-i*chunk)) for o in experts for i in range((o.bytes+chunk-1)//chunk)]
            actual,miss=replay(events['identities'],events['fills'],boundary,capacity//chunk,candidates)
            selected_demand=total_demand=0
            for r in sample.records:
                if r.phase=='decode' and r.layer_id<16:
                    total_demand+=len(r.expert_ids)
                    selected_demand+=sum(e in selected[r.layer_id] for e in r.expert_ids)
            actual['decode_fill_first16_bytes']=sum(size for size,batch,m in zip(events['fills'][boundary:],events['batch_ids'][boundary:],miss) if batch<=16 and m)
            base16=sum(size for size,batch,m in zip(events['fills'][boundary:],events['batch_ids'][boundary:],base_miss) if batch<=16 and m)
            rows.append(dict(task=source['task'],request=source['request'],cache_bytes=capacity,layers=16,
                decode_tokens=sample.decode_tokens,k_per_layer=k,candidate_experts=len(experts),
                candidate_bytes=sum(o.bytes for o in experts),candidate_slots=len(candidates),
                candidate_slot_bytes=len(candidates)*chunk,candidate_fits_cache=len(candidates)<=capacity//chunk,
                full94_candidate_bytes_if_same_k=94*k*experts[0].bytes,
                full94_candidate_slot_bytes_if_same_k=94*k*((experts[0].bytes+chunk-1)//chunk)*chunk,
                decode_recall=selected_demand/total_demand,baseline_decode_fill_bytes=baseline['decode_fill_bytes'],
                baseline_decode_fill_first16_bytes=base16,**actual,
                net_extra_backing_bytes=actual['prefetch_fill_bytes']+actual['decode_fill_bytes']-baseline['decode_fill_bytes'],
                timely_recall=None))
    print('completed prefetch cost',source['task'],source['request'],flush=True)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    selection=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json'
    sources=[s for s in json.loads(selection.read_text())['sources'] if s['model']=='Qwen/Qwen3-235B-A22B-FP8']
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    capacities=[g*2**30 for g in (4,8,16)];ks=[5,10,20]
    write_json(args.out/'manifest.json',dict(sources=sources,selection=artifact(selection),script=artifact(Path(__file__)),
        compiler=compiler_provenance(),cache_bytes=capacities,ks=ks,chunk_bytes=2**20,layers=16,
        semantics='Prefill-only frequency rank, expert-id tie break; one boundary insertion, rank descending across layers, resident candidate hits also refresh LRU; unified LRU, actual tail bytes and padded slots. No timing/overlap/deadline claims. Infeasible sets streamed with eviction, not assumed resident.',
        limits='Offline upper-bound scheduling thought experiment; no cache pinning, concurrency or native timing. Finite fixed request pool. TimelyRecall undefined.'))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for result in pool.map(profile,[(s,capacities,ks) for s in sources]) for r in result]
    write_csv(args.out/'candidate_costs.csv',rows)
    # Independent baseline comes from the previously checked stack-distance
    # reducer, not this OrderedDict implementation.
    baseline_source=ROOT/'out/moe-qwen-reuse-distance-90request-20261206/batch_counters.csv'
    baseline=Counter();first16=Counter()
    for r in csv.DictReader(baseline_source.open()):
        if r['route']!='real' or int(r['batch'])==0:continue
        key=(r['task'],r['request'],int(r['cache_bytes']))
        baseline[key]+=int(r['fill_bytes'])
        if int(r['batch'])<=16:first16[key]+=int(r['fill_bytes'])
    for r in rows:
        key=(r['task'],r['request'],r['cache_bytes'])
        if (r['baseline_decode_fill_bytes'],r['baseline_decode_fill_first16_bytes'])!=(baseline[key],first16[key]):
            raise ValueError('independent stack-distance baseline differs')
        if r['candidate_fits_cache'] and r['boundary_candidate_slots']!=r['candidate_slots']:
            raise ValueError('feasible candidate set was not retained at boundary')
    summary=[]
    for task in sorted({r['task'] for r in rows}):
        for capacity in capacities:
            for k in ks:
                group=[r for r in rows if r['task']==task and r['cache_bytes']==capacity and r['k_per_layer']==k]
                summary.append(dict(task=task,cache_gib=capacity//2**30,k=k,requests=len(group),
                    mean_recall=sum(r['decode_recall'] for r in group)/len(group),
                    candidate_gib=group[0]['candidate_bytes']/2**30,candidate_slot_gib=group[0]['candidate_slot_bytes']/2**30,
                    fits=group[0]['candidate_fits_cache'],net_extra_bytes=sum(r['net_extra_backing_bytes'] for r in group),
                    net_extra_fraction=sum(r['net_extra_backing_bytes'] for r in group)/sum(r['baseline_decode_fill_bytes'] for r in group),
                    beneficial_requests=sum(r['net_extra_backing_bytes']<0 for r in group),
                    unused_fraction=sum(r['prefetch_evicted_unused']+r['prefetch_unused_resident_slots'] for r in group)/sum(r['prefetch_read_chunks'] for r in group)))
    write_csv(args.out/'summary.csv',summary)
    write_json(args.out/'independent_baseline_check.json',dict(rows_checked=len(rows),baseline=artifact(baseline_source),
        full_and_first16_fill_bytes_exact=True,feasible_candidates_all_resident_at_boundary=True))
    write_json(args.out/'completed.json',dict(requests=len(sources),rows=len(rows)))


if __name__ == "__main__":
    main()
