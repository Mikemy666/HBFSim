#!/usr/bin/env python3
"""Fixed-length Decode hotspot persistence, with full-token-set shuffle control."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json
from workloads.moe.analysis.routing_audit import architecture
from reports.moe.phase_hotset_ties import boundary
from reports.moe.qwen_reuse_distance import write_csv


def overlap(a,b,size):
    fa,ta,ra,chosen_a,ca=boundary(a,size);fb,tb,rb,chosen_b,cb=boundary(b,size)
    def prob(e,fixed,ties,r):return 1. if e in fixed else r/len(ties) if e in ties else 0.
    return dict(overlap_id_ties=len(chosen_a&chosen_b)/size,
        overlap_independent_random_ties=sum(prob(e,fa,ta,ra)*prob(e,fb,tb,rb) for e in range(len(a)))/size,
        next_window_coverage=sum(b[e] for e in chosen_a)/sum(b),
        first_zero_rank_slots=sum(a[e]==0 for e in chosen_a),second_zero_rank_slots=sum(b[e]==0 for e in chosen_b))


def token_orders(count):
    complete=count//32*32
    result={'real':list(range(count))}
    for seed in (1,2,3):
        indices=list(range(complete));random.Random(seed).shuffle(indices)
        result['shuffle'+str(seed)]=indices+list(range(complete,count))
    return result


def profile(source):
    path=Path(source['source']['path'])
    if artifact(path)!=source['source']:raise ValueError('locked window input changed')
    raw=json.loads(path.read_text());n=len(raw)-1;windows=n//32
    experts=architecture(json.loads((ROOT/'data/moe/raw'/source['model']/'metadata/config.json').read_text()))['experts']
    permutations=token_orders(n)
    rows=[]
    for layer in source['structure']['routed_layer_ids']:
        tokens=[entry[str(layer)][0] for entry in raw[1:]]
        for route,indices in permutations.items():
            counts=[Counter(e for token in indices[w*32:(w+1)*32] for e in tokens[token]) for w in range(windows)]
            for w,(a,b) in enumerate(zip(counts,counts[1:])):
                for fraction in (.1,.2):
                    size=math.ceil(experts*fraction)
                    rows.append(dict(model=source['model'],task=source['task'],request=source['request'],
                        layer=layer,route=route,first_window=w,window_tokens=32,experts=experts,top_fraction=fraction,k=size,
                        **overlap([a[e] for e in range(experts)],[b[e] for e in range(experts)],size)))
    coverage=dict(model=source['model'],task=source['task'],request=source['request'],decode_tokens=n,
        full_windows=windows,unused_tail_tokens=n%32,eligible_adjacent_window_pairs=max(0,windows-1))
    return rows,coverage


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    selection=ROOT/'out/moe-four-model-temporal-order-20261206/manifest.json'
    sources=json.loads(selection.read_text())['sources'];args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    write_json(args.out/'manifest.json',dict(selection=artifact(selection),sources=sources,script=artifact(args.out/'analysis_source.py'),
        window_tokens=32,top_fractions=[.1,.2],shuffle_seeds=[1,2,3],
        semantics='Nonoverlapping complete Decode windows. Same token permutation of the complete-window prefix across all layers preserves complete expert sets and cross-layer same-token relations. Remaining tail stays outside both compared streams and is reported, never padded. Layer then window pairs averaged within request; requests equally weighted. ID ties and independent-random tie expectation both reported.',
        limits='Fixed finite request pool, one window size, three shuffle seeds are sensitivity controls, not independent requests or calibrated hypothesis tests.'))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(profile,sources))
    rows=[r for group,_ in results for r in group];coverage=[r for _,r in results]
    write_csv(args.out/'layer_windows.csv',rows);write_csv(args.out/'request_coverage.csv',coverage)
    groups=defaultdict(list)
    for r in rows:groups[r['model'],r['task'],r['request'],r['route'],r['top_fraction']].append(r)
    metrics=['overlap_id_ties','overlap_independent_random_ties','next_window_coverage','first_zero_rank_slots','second_zero_rank_slots']
    request_rows=[dict(model=key[0],task=key[1],request=key[2],route=key[3],top_fraction=key[4],
        **{m:sum(r[m] for r in group)/len(group) for m in metrics}) for key,group in sorted(groups.items())]
    write_csv(args.out/'request_windows.csv',request_rows)
    groups=defaultdict(list)
    for r in request_rows:groups[r['model'],r['task'],r['route'],r['top_fraction']].append(r)
    summary=[dict(model=key[0],task=key[1],route=key[2],top_fraction=key[3],requests=len(group),
        **{m:sum(r[m] for r in group)/len(group) for m in metrics}) for key,group in sorted(groups.items())]
    write_csv(args.out/'summary.csv',summary)
    write_json(args.out/'completed.json',dict(requests=len(sources),eligible_requests=sum(r['eligible_adjacent_window_pairs']>0 for r in coverage),layer_window_rows=len(rows)))


if __name__ == "__main__":
    main()
