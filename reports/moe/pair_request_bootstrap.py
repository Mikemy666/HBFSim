#!/usr/bin/env python3
"""Nonlinear pooled pair-concentration uncertainty on predeclared layers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from math import ceil
from pathlib import Path
import sys
import csv

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from workloads.moe.analysis.expert_pairs import curveball_snapshots,pair_counts
from workloads.moe.analysis.routing_audit import architecture
from workloads.moe.qwen.closed_loop import artifact,write_json


def top10_share(matrix):
    import numpy as np
    slots=ceil(matrix.shape[-1]*.1)
    cut=matrix.shape[-1]-slots
    return np.partition(matrix,cut,axis=-1)[...,cut:].sum(axis=-1)/matrix.sum(axis=-1)


def bootstrap_group(arguments):
    import numpy as np
    model,task,samples,draws,output=arguments
    config=json.loads((ROOT/'data/moe/raw'/model/'metadata/config.json').read_text());n=architecture(config)['experts']
    routed=samples[0]['structure']['routed_layer_ids'];layers=[routed[0],routed[len(routed)//2],routed[-1]]
    real={l:[] for l in layers};null={l:[] for l in layers}
    for s in samples:
        path=Path(s['source']['path'])
        if artifact(path)!=s['source']:raise ValueError('locked pair source changed')
        raw=json.loads(path.read_text())
        for layer in layers:
            choices=[tuple(r[str(layer)][0]) for r in raw[1:]]
            identity=f'{model}/{task}/{s["request"]}/{layer}/1'
            seed=int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8],'big')
            control=curveball_snapshots(choices,seed=seed,trades_per_token=(20,))[20]
            real[layer].append(pair_counts(choices,n));null[layer].append(pair_counts(control,n))
    rng=np.random.default_rng(20261206)
    weights=rng.multinomial(len(samples),[1/len(samples)]*len(samples),size=draws).astype(float)
    records=[];selected=[]
    # Use the SAME resampled request multiplicities for real/null. Each request
    # carries all its actual token rows. No layer/token resampling.
    for layer in layers:
        a=np.asarray(real[layer],dtype=float);b=np.asarray(null[layer],dtype=float)
        observed_a=float(top10_share(a.sum(axis=0)));observed_b=float(top10_share(b.sum(axis=0)))
        da=[];db=[]
        for start in range(0,draws,25):
            w=weights[start:start+25]
            da.extend(top10_share(w@a));db.extend(top10_share(w@b))
        da=np.asarray(da);db=np.asarray(db);effect=da-db
        for metric,observed,values in [('real_top10_share',observed_a,da),('fixed_margin_null_top10_share',observed_b,db),
                                       ('real_minus_fixed_margin_null',observed_a-observed_b,effect)]:
            low,high=np.quantile(values,[.025,.975],method='linear')
            records.append(dict(model=model,task=task,physical_layer=layer,requests=len(samples),
                bootstrap_draws=draws,metric=metric,estimate=observed,ci025=float(low),ci975=float(high),
                bootstrap_mean=float(values.mean()),bootstrap_bias=float(values.mean()-observed),
                basic_ci025=float(2*observed-high),basic_ci975=float(2*observed-low),
                observed_outside_percentile=not low<=observed<=high))
        selected.append(dict(physical_layer=layer,real_counts=a.astype(np.int64),null_counts=b.astype(np.int64)))
    np.savez_compressed(output/(model.split('/')[-1]+'__'+task.replace('/','__')+'.npz'),
        physical_layers=np.asarray(layers),request_ids=np.asarray([s['request'] for s in samples]),
        **{f'{condition}_layer{entry["physical_layer"]}':entry[condition+'_counts'] for entry in selected for condition in ('real','null')})
    print('request-bootstrap pairs completed',model,task,flush=True)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,default=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json')
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--draws',type=int,default=500)
    parser.add_argument('--workers',type=int,default=3);args=parser.parse_args()
    locked=json.loads(args.selection.read_text());args.out.mkdir(parents=True,exist_ok=False)
    eligible=[s for s in locked['sources'] if s['structure']['observed_top_k']>1]
    jobs=[(m,t,sorted([s for s in eligible if (s['model'],s['task'])==(m,t)],key=lambda s:int(s['request'])),
           args.draws,args.out.resolve()) for m,t in sorted({(s['model'],s['task']) for s in eligible})]
    write_json(args.out/'plan.json',dict(source=artifact(args.selection),script=artifact(Path(__file__)),draws=args.draws,
        seed=20261206,representatives='first/middle/last routed physical layer per model; fixed by architecture, not concentration',
        resampling='entire request multiplicities, same weights for real and null; all actual lengths retained; nonlinear top10 concentration recomputed AFTER count pooling',
        null='Curveball 20T trades, seed1 identity matches prior pair experiment; each request/layer margins and Top-k preserved; finite-chain control, not proven mixed',
        limits=f'intervals conditional on one fixed randomized control per request; no random-chain Monte Carlo uncertainty or simultaneous layer inference; {args.draws} draws have finite interval endpoint precision; fixed IDs not random task sample; empirical bootstrap can bias nonlinear rank concentration, so percentile AND basic intervals/bias are reported, neither asserted calibrated coverage'))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for records in pool.map(bootstrap_group,jobs):rows.extend(records)
    with (args.out/'by_layer.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(args.out/'completed.json',dict(groups=len(jobs),layers=len(rows)//3,interval_rows=len(rows),
        Top1_skipped=sum(s['structure']['observed_top_k']==1 for s in locked['sources'])))


if __name__ == "__main__":
    main()
