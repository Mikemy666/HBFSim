#!/usr/bin/env python3
"""Audit physical observability from archived causal Qwen completions."""
import argparse
import csv
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact, write_json


def inspect(run):
    workflow=json.loads((run/'workflow.json').read_text())
    rows=[]
    for path in sorted((run/'weights-hbf-staged/batches').glob('*/completion.json')):
        receipt=json.loads(path.read_text())
        canonical=json.loads((path.parent/'canonical.json').read_text())
        remap=json.loads((path.parent/'remap.json').read_text())
        hbf=receipt['device_delta']['hbf']
        if receipt['result']!='pass' or hbf['logical_read_bytes']!=remap['policy_overhead']['hbf_weight_fill_bytes']:
            raise ValueError('execution or HBF logical byte conservation failed')
        work=hbf['stage_work']
        rows.append(dict(batch=receipt['batch_id'],phase=canonical['schedule']['slices'][0]['phase'],
                         logical_read_bytes=hbf['logical_read_bytes'],physical_read_bytes=hbf['physical_read_bytes'],
                         mapping_media_read_bytes=hbf['mapping_media_read_bytes'],
                         read_requests=hbf['read_requests'],
                         scheduler_queue_wait_work_ns=work['scheduler_queue_wait_work_ns'],
                         array_read_work_ns=work['array_read_work_ns'],
                         batch_elapsed_ns=receipt['blocking_finish_ns']-receipt['batch_origin_ns'],
                         transaction_completions_retained=receipt['transaction_completions'] is not None,
                         observed_timing_records=len(receipt['observed_timings'])))
    if len(rows)!=workflow['decode_steps']+1:
        raise ValueError('missing archived batch')
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    rows=inspect(args.run)
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'physical_batch_counters.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(args.out/'observability.json',dict(
        source=artifact(args.run/'workflow.json'),script=artifact(Path(__file__)),batches=len(rows),
        measured=['HBF logical and physical read bytes','mapping media bytes','aggregate scheduler waiting work','aggregate array read work'],
        unsupported_from_archive=['expert-to-physical-plane attribution','per-plane queue wait','per-plane busy time','coactivation conflict causality'],
        boundary='summed work can exceed elapsed time; neither queue work nor array work is a per-plane utilization',
        available_interface='SimulationSession(hbf_physical_heatmap=Path, hbf_physical_heatmap_bins=N)',
        integration_gap='ServeLoop HbfSimExecutor does not forward physical heatmap options',
        core_change_required=False,
        proposed_next_step='expose existing heatmap options through ServeLoop executor, rerun one small probe, inspect emitted spatial granularity before full replay'))


if __name__=='__main__':
    main()
