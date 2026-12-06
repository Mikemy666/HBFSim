#!/usr/bin/env python3
"""Export offline P4 phase correlation, candidate coverage and byte budgets."""
import argparse
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.routing import parse_routing
from workloads.moe.qwen.phase_similarity import phase_profile
from workloads.moe.qwen.model_bytes import load_model_audit
from workloads.moe.qwen.closed_loop import artifact,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/0.json')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    sample=parse_routing(args.input,request_id='sample_0',num_layers=94,num_experts=128,top_k=8)
    rows,candidates=phase_profile(sample)
    metadata=ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8/metadata'
    audit=load_model_audit(metadata)
    expert_bytes=audit['candidate_layouts']['packed_expert_4KiB']['bytes']
    for row in rows:
        row['candidate_weight_bytes_per_layer']=row['k']*expert_bytes
    args.out.mkdir(parents=True,exist_ok=False)
    for name,table in [('phase_similarity',rows),('prefill_candidates',candidates)]:
        with (args.out/(name+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    write_json(args.out/'manifest.json',dict(source=artifact(args.input),sample=sample.summary(),
        code=[artifact(Path(__file__)),artifact(ROOT/'workloads/moe/qwen/phase_similarity.py')],
        metadata=[artifact(p) for p in sorted(metadata.glob('*.json'))],expert_packed_bytes=expert_bytes,
        classification='Derived from trace',candidates='prefill counts descending; expert ID ascending for ties; never decode-ranked',
        ranks='Spearman Pearson correlation of average tied ranks across all 128 layer-local experts; undefined returns null',
        segments='early: decode indices 0-15; later: 16-127; all: full decode',
        recall='fraction of decode expert activations covered by fixed prefill top-k',
        baselines='uniform expected k/128; offline decode hotset is future-informed ceiling for fixed k-hotset only',
        bytes='one-time packed candidate set per layer; neither cache occupancy measurement nor incremental prefetch traffic',
        limitations=['one request; no task generalization','no consumption deadline or timely recall',
                     'no predictor, prefetch, cache admission or simulator speedup experiment','cross-layer conditional prediction not implemented']))


if __name__=='__main__':main()
