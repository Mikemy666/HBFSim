#!/usr/bin/env python3
"""Exact sensitivity of prefill/decode hotset overlap to count ties and unobserved experts."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.analysis.routing_audit import architecture
from workloads.moe.analysis.temporal_order import bootstrap_mean
from workloads.moe.qwen.closed_loop import artifact,write_json


def boundary(counts,size):
    order=sorted(range(len(counts)),key=lambda e:(-counts[e],e));cut=counts[order[size-1]]
    fixed={i for i,v in enumerate(counts) if v>cut};ties={i for i,v in enumerate(counts) if v==cut}
    return fixed,ties,size-len(fixed),set(order[:size]),cut


def overlap_bounds(a,b,size):
    fa,ta,ra,chosen_a,ca=boundary(a,size);fb,tb,rb,chosen_b,cb=boundary(b,size)
    # Fix how many A-boundary choices fall in B fixed / B boundary / B outside.
    # For each feasible split, B can choose its boundary optimally/minimally.
    xcap=len(ta&fb);ycap=len(ta&tb);zcap=len(ta-(fb|tb));fixed_overlap=len(fa&fb);a_fixed_in_b_tie=len(fa&tb)
    lower=size;upper=0
    for x in range(min(ra,xcap)+1):
        for y in range(min(ra-x,ycap)+1):
            z=ra-x-y
            if z>zcap:continue
            available_overlap=a_fixed_in_b_tie+y
            lower=min(lower,fixed_overlap+x+max(0,rb-(len(tb)-available_overlap)))
            upper=max(upper,fixed_overlap+x+min(rb,available_overlap))
    def inclusion(e,fixed,tied,r):return 1 if e in fixed else (r/len(tied) if e in tied else 0)
    expected=sum(inclusion(e,fa,ta,ra)*inclusion(e,fb,tb,rb) for e in range(len(a)))
    actual=len(chosen_a&chosen_b)
    if not lower<=actual<=upper:raise ValueError('deterministic tie overlap outside attainable bounds')
    return dict(overlap_low=lower/size,overlap_high=upper/size,overlap_id_ties=actual/size,
        overlap_independent_random_ties=expected/size,prefill_cutoff_count=ca,decode_cutoff_count=cb,
        prefill_boundary_ties=len(ta),decode_boundary_ties=len(tb),prefill_boundary_selected=ra,decode_boundary_selected=rb,
        prefill_zero_rank_slots=sum(a[e]==0 for e in chosen_a),decode_zero_rank_slots=sum(b[e]==0 for e in chosen_b))


def profile(sample):
    path=Path(sample['source']['path'])
    if artifact(path)!=sample['source']:raise ValueError('locked hotset source changed')
    raw=json.loads(path.read_text());config=ROOT/'data/moe/raw'/sample['model']/'metadata/config.json'
    experts=architecture(json.loads(config.read_text()))['experts'];rows=[]
    for layer in sample['structure']['routed_layer_ids']:
        a=Counter(e for token in raw[0][str(layer)] for e in token);b=Counter(row for token in raw[1:] for row in token[str(layer)][0])
        first=[a[e] for e in range(experts)];second=[b[e] for e in range(experts)]
        for size in (5,10,20):
            rows.append(dict(model=sample['model'],task=sample['task'],request=sample['request'],physical_layer=layer,size=size,
                **overlap_bounds(first,second,size)))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,default=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json')
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();selection=json.loads(args.selection.read_text());args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/'plan.json',dict(selection=artifact(args.selection),script=artifact(Path(__file__)),
        definition='prefill/decode raw activation frequency Top5/10/20; same sizes as previous phase hotset overlap; exact minimum/maximum intersection under boundary ties in BOTH phases',
        expectation='independent uniform random choice within each phase boundary tie; analytical sum of inclusion-probability products; no reranking observed counts or stochastic approximation',
        interpretation='attainable tie sensitivity bounds, NOT confidence intervals or alternate ground truth; preserve original lowest-ID tie rule and zero-count rank slots explicitly',
        uncertainty='equal-layer/request aggregation; intervals only for deterministic and expected overlap, conditional on observed counts; fixed-ID empirical not population'))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,group in enumerate(pool.map(profile,selection['sources']),1):
            rows.extend(group)
            if i%30==0:print('hotset tie profiles',i,flush=True)
    groups=defaultdict(list)
    for r in rows:groups[r['model'],r['task'],r['request'],r['size']].append(r)
    requests=[]
    for key,group in sorted(groups.items()):
        r=dict(zip(('model','task','request','size'),key));r['layers']=len(group)
        for metric in ('overlap_low','overlap_high','overlap_id_ties','overlap_independent_random_ties'):
            r[metric]=sum(q[metric] for q in group)/len(group)
        r['prefill_zero_rank_layers']=sum(q['prefill_zero_rank_slots']>0 for q in group)
        r['decode_zero_rank_layers']=sum(q['decode_zero_rank_slots']>0 for q in group)
        requests.append(r)
    summary=[]
    for key in sorted({(r['model'],r['task'],r['size']) for r in requests}):
        group=[r for r in requests if (r['model'],r['task'],r['size'])==key]
        for metric in ('overlap_low','overlap_high','overlap_id_ties','overlap_independent_random_ties'):
            values=[r[metric] for r in group]
            summary.append(dict(zip(('model','task','size'),key),metric=metric,requests=len(group),**bootstrap_mean(values)))
    for name,table in [('by_layer',rows),('by_request',requests),('request_summary',summary)]:
        with (args.out/(name+'.csv')).open('x',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    write_json(args.out/'completed.json',dict(requests=len(selection['sources']),layer_rows=len(rows),request_rows=len(requests)))


if __name__ == "__main__":
    main()
