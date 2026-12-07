#!/usr/bin/env python3
"""Export archived decode metrics with explicit populations and time bases."""
import argparse
import csv
import json
import math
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
        parent_latencies=[];observed_all=True;parent_queue=physical_bytes=0
        origins=[]
        for index in range(1,workflow['decode_steps']+1):
            root=run/'weights-hbf-staged/batches'/f'{index:04d}'
            c=json.loads((root/'completion.json').read_text());r=json.loads((root/'remap.json').read_text())
            if c['result']!='pass':raise ValueError('failed native completion')
            read=c['transaction_latency_by_target']['HBF_LOGICAL']['read']
            counters=r['state_after']['weight_cache']['batch_counters']
            if read['logical_bytes']!=counters.get('fill_bytes',0):raise ValueError('HBF fill byte mismatch')
            reads.append(read);durations.append(c['blocking_finish_ns']-c['batch_origin_ns'])
            parent_queue+=read['queue_wait_work_ns']
            physical_bytes+=c['device_delta']['hbf']['physical_read_bytes']
            timings={t['id']:t for t in c['observed_timings']}
            parents=r['hbf_read_origins']
            if all(p['transaction_id'] in timings and 'arrival_ns' in timings[p['transaction_id']] for p in parents):
                values=[timings[p['transaction_id']]['finish_ns']-timings[p['transaction_id']]['arrival_ns'] for p in parents]
                if len(values)!=read['transactions'] or not math.isclose(sum(values),read['latency_work_ns'],rel_tol=1e-10,abs_tol=1e-3):
                    raise ValueError('observed parent latency does not conserve native sum')
                parent_latencies.extend(values)
            else:observed_all=False
            scheduler+=c['device_delta']['hbf']['stage_work']['scheduler_queue_wait_work_ns']
            hit+=counters.get('hit_bytes',0);requested+=counters.get('hit_bytes',0)+counters.get('miss_requested_bytes',0)
            origins.append(artifact(root/'completion.json'))
        reduced=reduce_reads(reads,durations)
        if observed_all and parent_latencies:
            reduced['parent_p95_latency_ns']=sorted(parent_latencies)[math.ceil(.95*len(parent_latencies))-1]
        rows.append(dict(run=name,decode_batches=len(reads),**reduced,
                         weight_byte_hit_rate=hit/requested,hbf_scheduler_wait_work_ns=scheduler,
                         parent_admission_queue_work_ns=parent_queue,
                         hbf_physical_read_bytes_including_metadata=physical_bytes))
        sources.append(dict(workflow=artifact(run/'workflow.json'),receipts=origins))
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'metrics.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_json(args.out/'manifest.json',dict(sources=sources,script=artifact(Path(__file__)),
               classification='Derived from archived simulator receipts',
               mean='sum parent latency work / total parent read count, not unweighted batch means',
               p95='Nearest rank ceil(.95*N) of finish-arrival only if every Decode HBF parent has arrival observation; otherwise null. Every observed batch reconciled with native latency sum.',
               read_active_bandwidth='bytes / sum per-batch HBF parent active spans; gaps between batches excluded; B/ns equals GB/s',
               decode_window_bandwidth='bytes / sum decode batch durations; includes modeled compute and all other service',
               scheduler_wait='sum native HBF stage scheduler waiting work; not parent admission wait and not GPU stall',
               provenance='archived receipts re-reduced; current executable may differ from historical executable; no native rerun claimed'))


if __name__=='__main__':main()
