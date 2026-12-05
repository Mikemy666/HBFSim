#!/usr/bin/env python3
"""Summarize selected probes without treating unequal steps as paired speedups."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def summarize(traffic, overlaps, pairs):
    result=[]
    for layer in sorted({int(r['layer']) for r in traffic}):
        experts=[r for r in traffic if int(r['layer'])==layer]
        objects={r['object_id'] for r in experts}
        work=defaultdict(float)
        for r in overlaps:
            if r['expert_object'] in objects:work[r['overlap_class']]+=float(r['wait_work_ns'])
        total=sum(work.values())
        cross=sum(float(r['wait_work_ns']) for r in pairs if r['waiting_expert'] in objects and r['relation']=='cross_layer')
        result.append(dict(layer=layer,selected_experts=len(experts),
                           experts_with_hbf_fill=sum(int(r['hbf_fill_bytes'])>0 for r in experts),
                           expert_demand_bytes=sum(int(r['logical_demand_bytes']) for r in experts),
                           expert_hbf_fill_bytes=sum(int(r['hbf_fill_bytes']) for r in experts),
                           subarray_wait_work_ns=total,same_expert_work_ns=work['same_expert'],
                           other_expert_work_ns=work['other_expert'],cross_layer_expert_work_ns=cross,
                           mapping_metadata_work_ns=work['mapping_metadata'],other_weight_role_work_ns=work['other_weight_role'],
                           uncovered_work_ns=work['uncovered_by_recorded_service'],
                           other_expert_share=None if not total else work['other_expert']/total))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',nargs='+',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    rows=[];inputs=[]
    for run in args.runs:
        workflow=json.loads((run/'workflow.json').read_text())
        analysis=run/'analysis'
        def read(name):
            with (analysis/(name+'.csv')).open() as stream:return list(csv.DictReader(stream))
        table=summarize(read('expert_traffic'),read('expert_wait_overlap'),read('expert_pair_overlap'))
        rows.extend(dict(run=run.name,batch=workflow['resource_batch'],simulated_layers=workflow['simulated_layers'],**r) for r in table)
        inputs.extend([artifact(run/'workflow.json'),artifact(analysis/'manifest.json')])
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'layer_summary.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(args.out/'manifest.json',dict(inputs=inputs,script=artifact(Path(__file__)),
               classification='Derived from simulator resource events',
               scope='selected steps of one request, two-layer depth ablation; descriptive probes, not paired layout comparisons',
               denominator='sum of expert subarray waiting durations within the layer and selected batch; not critical-path duration',
               missing_service='uncovered wait is retained; no silent assignment to experts'))


if __name__=='__main__':main()
