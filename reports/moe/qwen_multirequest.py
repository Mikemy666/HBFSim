#!/usr/bin/env python3
"""Validate the complete selected dataset before profiling individual requests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.routing import parse_routing
from workloads.moe.qwen.patterns import profile
from workloads.moe.qwen.phase_similarity import phase_profile
from workloads.moe.qwen.cross_layer import cross_layer_profile
from workloads.moe.qwen.closed_loop import artifact,write_json


def load_samples(root):
    manifest=json.loads((root/'manifest.json').read_text())
    if len(manifest['sources'])!=len(manifest['config']['samples']):raise ValueError('incomplete selected set')
    expected={(r['task'],r['id']) for r in manifest['config']['samples']}
    actual=[(r['task'],r['id']) for r in manifest['sources']]
    if set(actual)!=expected or len(set(actual))!=len(actual):raise ValueError('selected identities differ or repeat')
    samples=[]
    for source in manifest['sources']:
        path=Path(source['local_path']) if 'local_path' in source else root/(source['key']+'.json')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=source['artifact']['sha256']:raise ValueError('routing digest mismatch')
        sample=parse_routing(path,request_id=source['key'],num_layers=94,num_experts=128,top_k=8)
        if sample.decode_tokens<=64:raise ValueError('P4 chronological split requires more than 64 decode tokens')
        samples.append((source,sample))
    return manifest,samples


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();manifest,samples=load_samples(args.dataset)
    args.out.mkdir(parents=True,exist_ok=False);summaries=[]
    def write(path,rows):
        with path.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for source,sample in samples:
        out=args.out/source['key'];out.mkdir()
        tables=profile(sample)
        for name,rows in tables.items():write(out/(name+'.csv'),rows)
        phase,candidates=phase_profile(sample);write(out/'phase_similarity.csv',phase);write(out/'prefill_candidates.csv',candidates)
        means={}
        for relation in ('layer','token'):
            conditional,coverage=cross_layer_profile(sample,relation=relation)
            write(out/(relation+'_conditionals.csv'),conditional);write(out/(relation+'_coverage.csv'),coverage)
            means[relation+'_recall16']=sum(r['conditional_recall'] for r in coverage if r['k']==16)/sum(r['k']==16 for r in coverage)
        locality=[r for r in tables['p2_cross_token_locality'] if r['distance']==1]
        summaries.append(dict(request_id=source['key'],task=source['task'],prefill_tokens=sample.prefill_tokens,decode_tokens=sample.decode_tokens,
            top10_activation_share=sum(r['top10_share'] for r in tables['p1_layer_summary'] if r['phase']=='decode')/sample.num_layers,
            adjacent_overlap_recall=sum(r['overlap_recall'] for r in locality)/len(locality),
            prefill_recall16=sum(r['activation_recall'] for r in phase if r['k']==16 and r['segment']=='all')/sample.num_layers,**means))
    write(args.out/'request_summary.csv',summaries)
    task_rows=[]
    for task in sorted({r['task'] for r in summaries}):
        selected=[r for r in summaries if r['task']==task]
        for metric in ('top10_activation_share','adjacent_overlap_recall','prefill_recall16','layer_recall16','token_recall16'):
            values=[r[metric] for r in selected]
            task_rows.append(dict(task=task,requests=len(values),metric=metric,mean=sum(values)/len(values),minimum=min(values),maximum=max(values)))
    write(args.out/'task_summary.csv',task_rows)
    write_json(args.out/'manifest.json',dict(dataset=artifact(args.dataset/'manifest.json'),sources=manifest,
        code=[artifact(Path(__file__)),*[artifact(ROOT/'workloads/moe/qwen'/name) for name in ('routing.py','patterns.py','phase_similarity.py','cross_layer.py')]],
        exclusions='none; fail on missing, changed, invalid or too-short input; no truncation',classification='Derived from trace',
        scope='descriptive small selected sample; two requests per task not representative confidence intervals; no HBF replay'))


if __name__=='__main__':main()
