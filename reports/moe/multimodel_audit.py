#!/usr/bin/env python3
"""Audit selected uploaded model variants before statistical normalization."""
import argparse
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.analysis.routing_audit import audit
from workloads.moe.qwen.closed_loop import artifact,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();config=ROOT/'configs/experiments/moe_multimodel_import.json'
    selection=json.loads(config.read_text())['samples']
    q=ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/manifest.json'
    qm=json.loads(q.read_text())
    selection += [dict(model='Qwen/Qwen3-235B-A22B-FP8',task=r['task'],path='Qwen/Qwen3-235B-A22B-FP8/'+r['task']+'/'+r['id']+'.json') for r in qm['sources']]
    rows=[]
    for selected in selection:
        path=ROOT/'data/moe/raw'/selected['path']
        rows.append(dict(model=selected['model'],task=selected['task'],file=Path(selected['path']).name,**audit(path)))
    args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/'audit.json',dict(files=rows,selected_files=len(rows),selection=artifact(config),script=artifact(Path(__file__)),
        parser=artifact(ROOT/'workloads/moe/analysis/routing_audit.py'),provenance='user uploaded; local digests only; upstream revision not independently verified',
        boundary='observed expert maximum is not architectural expert capacity; null pattern is not verified dense metadata'))
    with (args.out/'summary.csv').open('x',newline='') as f:
        fields=['model','task','file','physical_layers','routed_layers','observed_top_k','minimum_expert_capacity','prefill_tokens','decode_tokens','sha256']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    print('strictly audited',len(rows),'files')


if __name__=='__main__':main()
