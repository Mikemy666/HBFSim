#!/usr/bin/env python3
"""Export archived decode metrics with explicit populations and time bases."""
import argparse
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def reduce_reads(reads, batch_durations):
    count=sum(r['transactions'] for r in reads)
    total=sum(r['logical_bytes'] for r in reads)
    latency=sum(r['latency_work_ns'] for r in reads)
    if any(r['active_span_ns'] is None and r['transactions'] for r in reads):
        raise ValueError('nonempty read population missing active span')
    active=sum(r['active_span_ns'] for r in reads if r['transactions'])
    duration=sum(batch_durations)
    return dict(hbf_parent_reads=count,hbf_logical_read_bytes=total,
                parent_mean_latency_ns=None if not count else latency/count,
                parent_p95_latency_ns=None,
                summed_read_active_span_ns=active,
                read_active_bandwidth_GBps=None if not active else total/active,
                summed_decode_batch_ns=duration,
                decode_window_bandwidth_GBps=None if not duration else total/duration)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix',type=Path);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    matrix=json.loads((args.matrix/'matrix.json').read_text())
    completed=json.loads((args.matrix/'completed.json').read_text())['runs']
    if set(completed)!=set(matrix['commands']):raise ValueError('incomplete declared matrix')
    rows=[];sources=[]
    for name in completed:
        run=args.matrix/name
        workflow=json.loads((run/'workflow.json').read_text())
        reads=[];durations=[];scheduler=0.;hit=requested=0
        origins=[]
        for index in range(1,workflow['decode_steps']+1):
            root=run/'weights-hbf-staged/batches'/f'{index:04d}'
            c=json.loads((root/'completion.json').read_text());r=json.loads((root/'remap.json').read_text())
            if c['result']!='pass':raise ValueError('failed native completion')
            read=c['transaction_latency_by_target']['HBF_LOGICAL']['read']
            counters=r['state_after']['weight_cache']['batch_counters']
            if read['logical_bytes']!=counters.get('fill_bytes',0):raise ValueError('HBF fill byte mismatch')
            reads.append(read);durations.append(c['blocking_finish_ns']-c['batch_origin_ns'])
            scheduler+=c['device_delta']['hbf']['stage_work']['scheduler_queue_wait_work_ns']
            hit+=counters.get('hit_bytes',0);requested+=counters.get('hit_bytes',0)+counters.get('miss_requested_bytes',0)
            origins.append(artifact(root/'completion.json'))
        rows.append(dict(run=name,decode_batches=len(reads),**reduce_reads(reads,durations),
                         weight_byte_hit_rate=hit/requested,hbf_scheduler_wait_work_ns=scheduler))
        sources.append(dict(workflow=artifact(run/'workflow.json'),receipts=origins))
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'metrics.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_json(args.out/'manifest.json',dict(sources=sources,script=artifact(Path(__file__)),
               classification='Derived from archived simulator receipts',
               mean='sum parent latency work / total parent read count, not unweighted batch means',
               p95='Unsupported from these aggregate archives: per-request distribution not retained',
               read_active_bandwidth='bytes / sum per-batch HBF parent active spans; gaps between batches excluded; B/ns equals GB/s',
               decode_window_bandwidth='bytes / sum decode batch durations; includes modeled compute and all other service',
               scheduler_wait='sum native HBF stage scheduler waiting work; not parent admission wait and not GPU stall',
               provenance='archived receipts re-reduced; current executable may differ from historical executable; no native rerun claimed'))


if __name__=='__main__':main()
