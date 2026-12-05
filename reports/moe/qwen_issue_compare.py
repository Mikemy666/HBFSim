#!/usr/bin/env python3
"""Fail-closed comparison of dependency-only expert issue interventions."""
import argparse
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def compare(left,right,batch):
    def read(root,name):return json.loads((root/name).read_text())
    a=read(left,'workflow.json');b=read(right,'workflow.json')
    if a['issue_batch']!=batch or b['issue_batch']!=batch:
        raise ValueError('requested batch differs from intervention batch')
    if a['scenarios']!=['weights-hbf-staged'] or b['scenarios']!=['weights-hbf-staged']:
        raise ValueError('requires staged scenario alone')
    if read(left,'weights-hbf-staged/placement.json')!=read(right,'weights-hbf-staged/placement.json'):
        raise ValueError('placement differs')
    for key in ('raw_source','simulator','system_configs','simulated_layers','decode_steps','issue_batch'):
        if a[key]!=b[key]:raise ValueError('uncontrolled workflow difference: '+key)
    if a['expert_issue']!='concurrent' or b['expert_issue'] not in ('serial','miss-only','window-2','window-4'):
        raise ValueError('expected concurrent then an issue intervention')
    for name in ('model','requests','router','run_config'):
        if read(left,f'inputs/{name}.json')!=read(right,f'inputs/{name}.json'):raise ValueError('input difference: '+name)
    rows=[]
    for index in range(int(batch)+1):
        prefix=f'weights-hbf-staged/batches/{index:04d}/'
        if read(left,prefix+'canonical.json')!=read(right,prefix+'canonical.json'):raise ValueError('canonical workload differs')
        ra=read(left,prefix+'remap.json');rb=read(right,prefix+'remap.json')
        for key in ('hbf_read_origins','state_after','policy_overhead'):
            if ra[key]!=rb[key]:raise ValueError('cache or physical demand differs: '+key)
        def txs(root):
            lines=(root/(prefix+'transactions.txt')).read_text().splitlines()
            return [dict(x.split('=',1) for x in line.split()[1:]) for line in lines if line.startswith('TX ')]
        ta,tb=txs(left),txs(right)
        if len(ta)!=len(tb):raise ValueError('transaction count differs')
        changed=0
        for x,y in zip(ta,tb):
            if {k:v for k,v in x.items() if k!='deps'}!={k:v for k,v in y.items() if k!='deps'}:raise ValueError('transaction payload differs')
            if x['deps']!=y['deps']:
                changed+=1
                if x['target']!='HBF_LOGICAL' or x['op']!='R':raise ValueError('unexpected dependency intervention')
                if not set(x['deps'].split(','))<=set(y['deps'].split(',')):raise ValueError('original dependency removed')
        if index!=int(batch) and changed:raise ValueError('intervention changed earlier batch')
        for mode,root in [('concurrent',left),(b['expert_issue'],right)]:
            c=read(root,prefix+'completion.json')
            if c['result']!='pass':raise ValueError('physical execution failed')
            if index!=int(batch):
                other=read(right if root==left else left,prefix+'completion.json')
                if c!=other:raise ValueError('earlier execution changed')
                continue
            timings={r['id']:r for r in c['observed_timings']}
            entries=read(root,prefix+'remap.json')['expert_issue_diagnostic']['expert_ready']
            canonical=read(root,prefix+'canonical.json')
            expert_ops={op['id'] for op in canonical['operations'] if op['role']=='moe/routed_expert_weights'}
            if {r['operation_id'] for r in entries}!=expert_ops:
                raise ValueError('expert ready observations incomplete')
            origins=read(root,prefix+'remap.json')['hbf_read_origins']
            expert_origins=[r for r in origins if r['operation_id'] in expert_ops]
            last=max(timings[r['transaction_id']]['finish_ns'] for r in entries)
            rows.append(dict(mode=mode,changed_dependency_transactions=changed if mode!="concurrent" else 0,batch=int(batch),
                             hbf_read_bytes=c['by_target']['HBF_LOGICAL']['bytes'],
                             selected_experts=len(entries),experts_with_hbf_fill=len({r['object_id'] for r in expert_origins}),
                             expert_hbf_fill_bytes=sum(r['bytes'] for r in expert_origins),
                             batch_elapsed_ns=c['blocking_finish_ns']-c['batch_origin_ns'],
                             last_expert_consumption_ready_ns=last-c['batch_origin_ns'],
                             scheduler_queue_wait_work_ns=c['device_delta']['hbf']['stage_work']['scheduler_queue_wait_work_ns']))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('concurrent',type=Path);parser.add_argument('serial',type=Path)
    parser.add_argument('--batch',required=True);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();rows=compare(args.concurrent,args.serial,args.batch)
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'comparison.csv').open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_json(args.out/'manifest.json',dict(inputs=[artifact(p/'workflow.json') for p in (args.concurrent,args.serial)],
               classification='Measured in simulator',checks='identical logical inputs, cache state, traffic and transaction payloads; only HBF read dependency additions',
               semantics=json.loads((args.serial/'workflow.json').read_text())['expert_issue'],
               boundary='waiting work is summed across requests; batch duration is modeled, not measured GPU TPOT'))


if __name__=='__main__':main()
