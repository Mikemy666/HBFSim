#!/usr/bin/env python3
"""Stream native resource diagnostics; distinguish wait work from busy unions."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path


def union_duration(intervals):
    total=0.;end=None
    for start,finish in sorted(intervals):
        if end is None or start>=end:
            total+=finish-start
        elif finish>end:
            total+=finish-end
        end=finish if end is None else max(end,finish)
    return total


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    root=args.run/'weights-hbf-staged'
    counts=defaultdict(int);work=defaultdict(float);intervals=defaultdict(list)
    with (root/'resource_events.jsonl').open() as stream:
        header=json.loads(next(stream))
        if header['schema']!='hbfsim.hbf_resource_events.v1': raise ValueError('unsupported schema')
        for line in stream:
            row=json.loads(line)
            if row['end_ns']<row['start_ns']: raise ValueError('negative span')
            key=(row['batch'],row['entity'],row['category'],row['name'])
            counts[key]+=1;work[key]+=row['end_ns']-row['start_ns']
            # Prefill is summarized without retaining millions of intervals.
            if row['batch']!='0' and row['category']=='flash_array':
                intervals[row['batch'],row['entity']].append((row['start_ns'],row['end_ns']))
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'span_work.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['batch','entity','category','name','spans','work_ns']);writer.writeheader()
        for key,count in sorted(counts.items()):
            writer.writerow(dict(zip(['batch','entity','category','name','spans','work_ns'],[*key,count,work[key]])))
    with (args.out/'decode_array_busy.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['batch','entity','service_intervals','busy_union_ns']);writer.writeheader()
        for (batch,entity),values in sorted(intervals.items()):
            writer.writerow(dict(batch=batch,entity=entity,service_intervals=len(values),busy_union_ns=union_duration(values)))


if __name__=='__main__': main()
