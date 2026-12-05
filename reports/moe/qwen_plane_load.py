#!/usr/bin/env python3
"""Conserve actual physical-read heatmap deltas into hierarchical byte loads."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def resource_loads(header, reads):
    stacks=header['stacks'];channels=header['channels_per_stack']
    dies=header['dies_per_channel'];planes=header['planes_per_die']
    count=stacks*channels*dies*planes
    if header['bins']!=count or len(reads)!=count:
        raise ValueError('requires exactly one physical-address bin per plane')
    loads=defaultdict(int)
    for plane,value in enumerate(reads):
        if type(value) is not int or value<0:
            raise ValueError('physical read delta must be nonnegative integer bytes')
        stack,local=divmod(plane,channels*dies*planes)
        channel,local=divmod(local,dies*planes)
        die,_=divmod(local,planes)
        for level,identity in [('stack',(stack,-1,-1,-1)),('channel',(stack,channel,-1,-1)),
                               ('die',(stack,channel,die,-1)),('plane',(stack,channel,die,plane%planes))]:
            loads[level,identity]+=value
    return loads


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    source=args.run/'weights-hbf-staged/physical_heatmap.jsonl'
    events=[json.loads(line) for line in source.read_text().splitlines()]
    header=events[0]
    if header['schema']!='hbfsim.hbf_physical_live.v3':
        raise ValueError('unsupported heatmap schema')
    totals=defaultdict(int);batch_rows=[]
    seen=[]
    for event in events[1:]:
        if event['kind']=='stop':
            if any(event['read']):
                raise ValueError('unexpected read traffic during terminal drain')
            continue
        if event['kind']!='batch':
            raise ValueError('unexpected heatmap event')
        batch=int(event['event']);seen.append(batch)
        directory=args.run/'weights-hbf-staged/batches'/f'{batch:04d}'
        completion=json.loads((directory/'completion.json').read_text())
        phase=json.loads((directory/'canonical.json').read_text())['schedule']['slices'][0]['phase']
        if sum(event['read'])!=completion['device_delta']['hbf']['physical_read_bytes']:
            raise ValueError('heatmap does not conserve physical read bytes')
        loads=resource_loads(header,event['read'])
        for (level,identity),value in loads.items():
            totals[phase,level,identity]+=value
        for level in ('stack','channel','die','plane'):
            values=[v for (l,_),v in loads.items() if l==level]
            mean=sum(values)/len(values)
            batch_rows.append(dict(batch=batch,phase=phase,level=level,read_bytes=sum(values),
                                   max_mean_ratio=None if not mean else max(values)/mean))
    workflow=json.loads((args.run/'workflow.json').read_text())
    if seen!=list(range(workflow['decode_steps']+1)):
        raise ValueError('batch events missing or duplicated')
    rows=[dict(phase=phase,level=level,stack=identity[0],channel=identity[1],die=identity[2],plane=identity[3],read_bytes=value)
          for (phase,level,identity),value in sorted(totals.items())]
    summaries=[]
    for phase in ('prefill','decode'):
        for level in ('stack','channel','die','plane'):
            values=[r['read_bytes'] for r in rows if r['phase']==phase and r['level']==level]
            mean=sum(values)/len(values)
            summaries.append(dict(phase=phase,level=level,resources=len(values),read_bytes=sum(values),
                                  minimum=min(values),maximum=max(values),max_mean_ratio=None if not mean else max(values)/mean))
    args.out.mkdir(parents=True,exist_ok=False)
    for name,table in [('resource_bytes',rows),('resource_summary',summaries),('batch_imbalance',batch_rows)]:
        with (args.out/(name+'.csv')).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    write_json(args.out/'manifest.json',dict(source=artifact(source),workflow=artifact(args.run/'workflow.json'),
               script=artifact(Path(__file__)),geometry=header,classification='Measured in simulator',
               includes='all physical HBF reads including mapping metadata; not expert-only',
               limitations=['bytes are not utilization','batch deltas are not per-request resource timestamps',
                            'no expert-to-plane conflict attribution','no per-plane queue waiting'],
               byte_conservation='every batch heatmap equals physical read byte counter'))


if __name__=='__main__':
    main()
