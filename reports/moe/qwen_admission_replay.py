#!/usr/bin/env python3
"""Offline admission ablation; never reports native timing or physical fills."""
import argparse
from collections import OrderedDict
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(1,str(ROOT.parent/'ServeLoop'))
from serveloop.io import load_models
from workloads.moe.qwen.closed_loop import artifact,write_json


def access_chunk(key,slots,policy,resident,history):
    if slots<1:raise ValueError('cache must have positive slot count')
    hit=key in resident
    admitted=False
    if hit:
        resident.move_to_end(key)
    elif policy=='lru' or key in history:
        if len(resident)==slots:resident.popitem(last=False)
        resident[key]=None
        admitted=True
    if key in history:history.move_to_end(key)
    else:
        if len(history)==slots:history.popitem(last=False)
        history[key]=None
    return hit,admitted


def replay(run,policy):
    if policy not in ("lru","second-reference"):raise ValueError("unknown admission policy")
    placement=json.loads((run/'weights-hbf-staged/placement.json').read_text())
    chunk=placement['model_load_chunk_bytes'];slots=placement['hbm_model_cache_bytes']//chunk
    model=next(iter(load_models([run/'inputs/model.json']).values()))
    sizes={o.id:o.bytes for o in model.memory_objects}
    resident=OrderedDict();history=OrderedDict();rows=[]
    for path in sorted((run/'weights-hbf-staged/batches').glob('*/canonical.json')):
        batch=json.loads(path.read_text());hit=miss=fill=0;by_role={}
        for op in batch['operations']:
            if op['op']!='R' or op['object_id'] not in sizes:continue
            role=by_role.setdefault(op['role'],[0,0,0])
            cursor=op['offset'];end=cursor+op['bytes']
            while cursor<end:
                index,within=divmod(cursor,chunk);size=min(end-cursor,chunk-within)
                key=(op['object_id'],index);role[0]+=size
                cached,_=access_chunk(key,slots,policy,resident,history)
                if cached:
                    hit+=size;role[1]+=size
                else:
                    miss+=size
                    amount=min(chunk,sizes[op['object_id']]-index*chunk)
                    fill+=amount;role[2]+=amount
                cursor+=size
        remap=json.loads((path.parent/'remap.json').read_text())
        if policy=='lru':
            expected=remap['state_after']['weight_cache']['batch_counters']
            for key,value in [('hit_bytes',hit),('miss_requested_bytes',miss),('fill_bytes',fill)]:
                if expected.get(key,0)!=value:raise ValueError('LRU replay differs from native receipt')
        for role,(requested,hits,bytes_read) in sorted(by_role.items()):
            rows.append(dict(batch=batch['schedule']['batch_id'],phase=batch['schedule']['slices'][0]['phase'],
                             policy=policy,role=role,requested_bytes=requested,hit_bytes=hits,estimated_backing_read_bytes=bytes_read))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--out',required=True,type=Path)
    args=p.parse_args();rows=replay(args.run,'lru')+replay(args.run,'second-reference')
    args.out.mkdir(parents=True,exist_ok=False)
    summary=[]
    for policy in ('lru','second-reference'):
        selected=[r for r in rows if r['policy']==policy and r['phase']=='decode']
        requested=sum(r['requested_bytes'] for r in selected);hits=sum(r['hit_bytes'] for r in selected)
        summary.append(dict(policy=policy,requested_bytes=requested,hit_bytes=hits,byte_hit_rate=hits/requested,
                            estimated_backing_read_bytes=sum(r['estimated_backing_read_bytes'] for r in selected)))
    for name,table in [('role_batches',rows),('summary',summary)]:
        with (args.out/(name+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    write_json(args.out/'manifest.json',dict(workflow=artifact(args.run/'workflow.json'),script=artifact(Path(__file__)),
        classification='Derived from archived operation order; not a native simulation',
        policy='second reference within LRU history of at most cache-slot-count identities admits; resident replacement LRU',
        budget='equal data capacity and chunk size; second-reference adds bounded history metadata, not charged to data capacity',
        bypass='full chunk fetched but not retained; offline conceptual bypass, not implemented in physical staging',
        checks='LRU every batch matches native hit/miss/fill counters',
        limitations=['no timing, DMA, slot pinning or resource-calendar simulation','no online controller implementation or HBFWeave reproduction',
                     'history metadata cost additional; admission can increase traffic']))


if __name__=='__main__':main()
