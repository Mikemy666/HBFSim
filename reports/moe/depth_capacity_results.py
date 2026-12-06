#!/usr/bin/env python3
"""Join audited native depth32 controls and exact logical depth-capacity profiles."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json
from workloads.moe.analysis.temporal_order import bootstrap_mean


def read_csv(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logical',type=Path);parser.add_argument('native',nargs='+',type=Path)
    parser.add_argument('--depth16',type=Path,default=ROOT/'out/moe-qwen-reuse-distance-90request-20261206')
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    rows=read_csv(args.logical/'by_role.csv');ids={(r['task'],r['request']) for r in rows}
    for row in read_csv(args.depth16/'capacity_by_role.csv'):
        if (row['task'],row['request']) in ids and int(row['cache_bytes']) in (8*2**30,16*2**30):
            rows.append(dict(row,layers=16))
    groups=defaultdict(int)
    for row in rows:groups[row['task'],row['request'],int(row['layers']),int(row['cache_bytes']),row['route']]+=int(row['fill_bytes'])
    effects=[]
    for task,request,layers,cap in sorted({key[:4] for key in groups}):
        a,b=[groups[task,request,layers,cap,route] for route in ('real','shuffled')]
        effects.append(dict(task=task,request=request,layers=layers,cache_bytes=cap,real_fill_bytes=a,shuffled_fill_bytes=b,relative_reduction=1-a/b))
    summary=[]
    for task,layers,cap in sorted({(r['task'],r['layers'],r['cache_bytes']) for r in effects}):
        values=[r['relative_reduction'] for r in effects if (r['task'],r['layers'],r['cache_bytes'])==(task,layers,cap)]
        summary.append(dict(task=task,layers=layers,cache_bytes=cap,requests=len(values),**bootstrap_mean(values)))
    predicted={(r['task'],r['request'],r['route'],int(r['cache_bytes']),int(r['batch'])):r for r in read_csv(args.logical/'batch_counters.csv')}
    native=[];checks=[];sources=[]
    for matrix_root in args.native:
        matrix=json.loads((matrix_root/'matrix.json').read_text());done=json.loads((matrix_root/'completed.json').read_text())
        if set(done['runs'])!=set(matrix['commands']):raise ValueError('native depth matrix incomplete')
        for request in matrix['config']['requests']:
            analysis=matrix_root/(request['name']+'-analysis');audit=json.loads((analysis/'manifest.json').read_text())
            if audit['audits']!='all route, dependency, capacity and independent chunk-LRU audits passed':raise ValueError('depth native control unaudited')
            for row in read_csv(analysis/'comparison.csv'):
                run=matrix_root/row['run'];w=json.loads((run/'workflow.json').read_text());cap=matrix['config']['cache_bytes']
                if w['simulated_layers']!=32 or w['decode_steps']!=128 or w['seed']!=1:raise ValueError('native depth workload differs')
                for batch in range(129):
                    count=json.loads((run/'weights-hbf-staged/batches'/f'{batch:04d}'/'remap.json').read_text())['state_after']['weight_cache']['batch_counters']
                    p=predicted[request['task'],request['id'],w['route_mode'],cap,batch]
                    for metric in ('hit_bytes','miss_requested_bytes','fill_bytes'):
                        if count.get(metric,0)!=int(p[metric]):raise ValueError('depth logical/native mismatch')
                native.append(dict(row,task=request['task'],request=request['id'],layers=32,cache_bytes=cap))
                checks.append(dict(workflow=artifact(run/'workflow.json'),verified_batches=129))
            sources.append(artifact(analysis/'manifest.json'))
    args.out.mkdir(parents=True,exist_ok=False)
    for name,table in [('logical_effects',effects),('logical_summary',summary),('native',native)]:
        with (args.out/(name+'.csv')).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    write_json(args.out/'manifest.json',dict(script=artifact(Path(__file__)),logical=artifact(args.logical/'plan.json'),
        depth16=artifact(args.depth16/'capacity_by_role.csv'),native_checks=checks,audits=sources,
        classification='logical fixed9-request depth comparison plus single predeclared native request; no full94-layer or population timing inference',
        uncertainty='three fixed requests per task only in logical depth diagnostic; empirical intervals not calibrated population evidence; native one request has no request CI'))


if __name__ == "__main__":
    main()
