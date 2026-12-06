#!/usr/bin/env python3
"""Export P4 adjacent-layer conditionals without simulator timing claims."""
import argparse
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.routing import parse_routing
from workloads.moe.qwen.cross_layer import cross_layer_profile
from workloads.moe.qwen.closed_loop import artifact,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/0.json')
    parser.add_argument('--relation',choices=('layer','token'),default='layer')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    sample=parse_routing(args.input,request_id='sample_0',num_layers=94,num_experts=128,top_k=8)
    conditionals,coverage=cross_layer_profile(sample,relation=args.relation)
    args.out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('conditionals',conditionals),('heldout_coverage',coverage)]:
        with (args.out/(name+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_json(args.out/'manifest.json',dict(source=artifact(args.input),sample=sample.summary(),
        code=[artifact(Path(__file__)),artifact(ROOT/'workloads/moe/qwen/cross_layer.py')],
        classification='Derived from trace',relation=args.relation,
        train='target decode indices <64; token transition 63->64 excluded from training',
        test='target decode indices >=64; preceding token or same-token prior-layer route used as source',
        conditional='P(target expert j active | source expert i active), selected relation: same-token adjacent-layer or next-token same-layer; row sums equal target top-k, not 1',
        score='sum training conditional activation probabilities over currently selected source experts; candidate ties by target expert ID',
        cold_sources='unseen training source contributes zero, counted explicitly; no marginal fallback',
        baseline='target-layer training marginal hotset evaluated on identical held-out tokens',
        limitations=['single request, chronological partition not independent requests','source current-layer route assumed available',
                     'coverage only; no computation deadline, timely recall or simulated prefetch benefit']))


if __name__=='__main__':main()
