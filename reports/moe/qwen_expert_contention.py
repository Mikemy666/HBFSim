#!/usr/bin/env python3
"""Attribute observed service overlaps, without equating overlap to causality."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json

EXPERT='moe/routed_expert_weights'


def classify(wait_origin, service_origin, service_name):
    if service_name.startswith('mapping/'):
        return 'mapping_metadata'
    if wait_origin['role']==EXPERT and service_origin['role']==EXPERT:
        return 'same_expert' if wait_origin['object_id']==service_origin['object_id'] else 'other_expert'
    return 'other_weight_role'


def pair_relation(wait_origin, service_origin, audit):
    """Expert IDs are layer-local; audit identities remain frontend-only."""
    left=audit[wait_origin['operation_id']]
    right=audit[service_origin['operation_id']]
    if left['layer'] != right['layer']:
        return 'cross_layer'
    return 'same_expert' if left['expert']==right['expert'] else 'same_layer_other_expert'


def overlaps(waits, services):
    """Intervals on one subarray must not overlap; retain unattributed wait."""
    services=sorted(services,key=lambda r:r['start_ns'])
    for previous,current in zip(services,services[1:]):
        if current['start_ns'] < previous['end_ns']-1e-6:
            raise ValueError('overlapping array service intervals on one subarray')
    ends=[r['end_ns'] for r in services]
    for wait in waits:
        cursor=bisect_right(ends,wait['start_ns'])
        covered=0.
        while cursor<len(services) and services[cursor]['start_ns']<wait['end_ns']:
            service=services[cursor]
            amount=max(0.,min(wait['end_ns'],service['end_ns'])-max(wait['start_ns'],service['start_ns']))
            if amount:
                covered+=amount
                yield wait,service,amount
            cursor+=1
        remaining=wait['end_ns']-wait['start_ns']-covered
        if remaining < -1e-5: raise ValueError('service coverage exceeds wait')
        if remaining>1e-5: yield wait,None,remaining


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('--batch',required=True)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    root=args.run/'weights-hbf-staged'
    batch=root/'batches'/f'{int(args.batch):04d}'
    remap=json.loads((batch/'remap.json').read_text())
    origins={r['transaction_id']:r for r in remap['hbf_read_origins']}
    canonical=json.loads((batch/'canonical.json').read_text())
    slices=canonical['schedule']['slices']
    if len(slices)!=1 or slices[0]['phase']!='decode' or slices[0]['token_count']!=1:
        raise ValueError('one request, one decode token required')
    operations={r['id']:r for r in canonical['operations']}
    for origin in origins.values():
        operation=operations[origin['operation_id']]
        if (origin['object_id'],origin['role'])!=(operation['object_id'],operation['role']):
            raise ValueError('semantic origin differs from canonical operation')
    if sum(r['bytes'] for r in origins.values())!=remap['policy_overhead']['hbf_weight_fill_bytes']:
        raise ValueError('origin byte conservation failed')
    waits=defaultdict(list);services=defaultdict(list);event_count=0
    source=root/'resource_events.jsonl'
    with source.open() as stream:
        header=json.loads(next(stream))
        if header['schema']!='hbfsim.hbf_resource_events.v1': raise ValueError('unsupported schema')
        for line in stream:
            r=json.loads(line)
            if r['batch']!=args.batch: raise ValueError('trace contains unselected batch')
            if r['transaction'] not in origins: raise ValueError('unattributed native transaction')
            event_count+=1
            if r['name']=='wait_subarray': waits[r['entity']].append(r)
            if r['category']=='flash_array' and r['name'].endswith('/array_read'): services[r['entity']].append(r)
    amounts=defaultdict(float);pieces=defaultdict(int)
    pair_amounts=defaultdict(float)
    audit=canonical['audit']
    total_expert_wait=sum(r['end_ns']-r['start_ns'] for rows in waits.values() for r in rows
                          if origins[r['transaction']]['role']==EXPERT)
    for entity,rows in waits.items():
        for wait,service,amount in overlaps(rows,services[entity]):
            owner=origins[wait['transaction']]
            if owner['role']!=EXPERT: continue
            category='uncovered_by_recorded_service' if service is None else classify(owner,origins[service['transaction']],service['name'])
            key=(owner['object_id'],category)
            amounts[key]+=amount;pieces[key]+=1
            if service is not None and category in ('same_expert','other_expert'):
                other=origins[service['transaction']]
                relation=pair_relation(owner,other,audit)
                pair_amounts[owner['object_id'],other['object_id'],relation]+=amount
    if abs(sum(amounts.values())-total_expert_wait)>max(1e-4,total_expert_wait*1e-10):
        raise ValueError('expert wait overlap decomposition does not conserve waiting work')
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'expert_wait_overlap.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['expert_object','overlap_class','overlap_pieces','wait_work_ns']);writer.writeheader()
        for key,value in sorted(amounts.items()):
            writer.writerow(dict(expert_object=key[0],overlap_class=key[1],overlap_pieces=pieces[key],wait_work_ns=value))
    expert_operations=[op for op in canonical['operations'] if op['role']==EXPERT]
    with (args.out/'expert_pair_overlap.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['waiting_expert','serving_expert','relation','wait_work_ns']);writer.writeheader()
        for (owner,other,relation),amount in sorted(pair_amounts.items()):
            writer.writerow(dict(waiting_expert=owner,serving_expert=other,relation=relation,wait_work_ns=amount))
    with (args.out/'expert_traffic.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['layer','expert','object_id','logical_demand_bytes','hbf_fill_bytes','hbf_transactions','subarray_wait_work_ns']);writer.writeheader()
        for op in expert_operations:
            matching=[r for r in origins.values() if r['operation_id']==op['id']]
            writer.writerow(dict(layer=audit[op['id']]['layer'],expert=audit[op['id']]['expert'],object_id=op['object_id'],
                                 logical_demand_bytes=op['bytes'],hbf_fill_bytes=sum(r['bytes'] for r in matching),hbf_transactions=len(matching),
                                 subarray_wait_work_ns=sum(value for (owner,_),value in amounts.items() if owner==op['object_id'])))
    write_json(args.out/'manifest.json',dict(source=artifact(source),remap=artifact(batch/'remap.json'),script=artifact(Path(__file__)),
               batch=args.batch,events=event_count,expert_wait_work_ns=total_expert_wait,
               wait_conservation='sum of overlap classes equals recorded expert subarray waiting work',
               classification='Derived from simulator resource events',
               interpretation='time overlap between expert subarray waits and recorded service on the same subarray; not causal stall attribution',
               limitations=['metadata service classified by native span source label','uncaptured service remains uncovered',
                            'sums are parallel waiting work, not GPU stall','no layout optimization or counterfactual speedup measured']))


if __name__=='__main__': main()
