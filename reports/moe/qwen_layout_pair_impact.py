#!/usr/bin/env python3
"""Join same-token coactivation with verified physical mapping and wait overlap."""
import argparse
from collections import Counter,defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json
from workloads.moe.qwen.physical_layout import plane_pages
from workloads.moe.qwen.layout_control import prefill_affinity
from workloads.moe.analysis.conditionals import spearman_arrays
from reports.moe.qwen_reuse_distance import write_csv


def load(path):return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('matrix',type=Path)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--contention',type=Path,required=True)
    p.add_argument('--batch',type=int,default=16);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    matrix=load(args.matrix/'matrix.json');verified=load(args.audit/'audit.json')
    if verified['matrix']!=artifact(args.matrix/'matrix.json'):raise ValueError('mapping audit belongs to different matrix')
    args.out.mkdir(parents=True,exist_ok=False);(args.out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    pairs=[];summary=[];costs=[]
    for request in matrix['config']['requests']:
        training=ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8'/request['task']/(request['profile_id']+'.json')
        affinity=prefill_affinity(training,layers=16,experts=128,total_layers=94)
        for layout in matrix['config']['layouts']:
            run=args.matrix/(request['name']+'-'+layout);root=run/'weights-hbf-staged'
            workflow=load(run/'workflow.json');raw=load(Path(workflow['raw_source']['path']))
            if artifact(Path(workflow['raw_source']['path']))!=workflow['raw_source']:raise ValueError('evaluation source changed')
            if layout=='prefill-affinity' and artifact(training)!=workflow['layout_profile']:raise ValueError('training profile changed')
            counts=Counter()
            for token in raw[1:workflow['decode_steps']+1]:
                for layer in range(16):
                    for a,b in combinations(sorted(token[str(layer)][0]),2):counts[layer,a,b]+=1
            records=load(root/'expert_layout.json')['records'];by_object={r['object_id']:r for r in records}
            by_identity={(r['layer'],r['expert']):r for r in records}
            vectors={key:plane_pages(r['new_addr'],r['bytes']) for key,r in by_identity.items()}
            for layer in range(16):
                score=sum(int(affinity[layer][a,b])*int(vectors[layer,a]@vectors[layer,b])
                          for a,b in combinations(range(128),2) if affinity[layer][a,b])
                costs.append(dict(run=run.name,layer=layer,training_prefill_plane_page_pair_score=score))
            batch=root/'batches'/f'{args.batch:04d}';canonical=load(batch/'canonical.json');remap=load(batch/'remap.json')
            fill=Counter();physical=defaultdict(set)
            for r in remap['hbf_read_origins']:
                if r['role']!='moe/routed_expert_weights':continue
                obj=r['object_id'];fill[obj]+=r['bytes'];v=plane_pages(r['address'],r['bytes'])
                physical[obj].update(int(i) for i in v.nonzero()[0])
            overlap=Counter()
            source=args.contention/run.name
            for r in csv.DictReader((source/'expert_pair_overlap.csv').open()):
                if r['relation']!='same_layer_other_expert':continue
                key=tuple(sorted((r['waiting_expert'],r['serving_expert'])))
                overlap[key]+=float(r['wait_work_ns'])
            active=defaultdict(list)
            for op in canonical['operations']:
                if op['role']=='moe/routed_expert_weights':active[by_object[op['object_id']]['layer']].append(op['object_id'])
            rows=[]
            for layer,objects in sorted(active.items()):
                for a,b in combinations(sorted(objects),2):
                    ea,eb=sorted((by_object[a]['expert'],by_object[b]['expert']))
                    rows.append(dict(run=run.name,layer=layer,expert_a=ea,expert_b=eb,selected_batch=args.batch,
                        decode_coactivation_count=counts[layer,ea,eb],decode_coactivation_probability=counts[layer,ea,eb]/workflow['decode_steps'],
                        static_shared_planes=int(((vectors[layer,ea]>0)&(vectors[layer,eb]>0)).sum()),
                        selected_shared_read_planes=len(physical[a]&physical[b]),both_have_hbf_fill=bool(fill[a] and fill[b]),
                        pair_fill_bytes=fill[a]+fill[b],same_subarray_wait_service_overlap_ns=overlap[tuple(sorted((a,b)))]))
            pairs.extend(rows)
            for scope in ('all_active_pairs','both_hbf_miss_pairs'):
                group=[r for r in rows if scope=='all_active_pairs' or r['both_have_hbf_fill']]
                per_layer=[spearman_arrays([r['decode_coactivation_count'] for r in group if r['layer']==layer],
                    [r['same_subarray_wait_service_overlap_ns'] for r in group if r['layer']==layer]) for layer in range(16)]
                valid=[v for v in per_layer if v is not None]
                summary.append(dict(run=run.name,scope=scope,pairs=len(group),defined_layer_correlations=len(valid),
                    mean_within_layer_spearman=None if not valid else sum(valid)/len(valid),
                    pooled_spearman=spearman_arrays([r['decode_coactivation_count'] for r in group],[r['same_subarray_wait_service_overlap_ns'] for r in group]),
                    pairs_with_wait_overlap=sum(r['same_subarray_wait_service_overlap_ns']>0 for r in group),
                    minimum_static_shared_planes=min(r['static_shared_planes'] for r in group) if group else None,
                    minimum_selected_shared_read_planes=min(r['selected_shared_read_planes'] for r in group) if group else None))
            print('joined coactivation',run.name,flush=True)
    write_csv(args.out/'coactivation_physical_pairs.csv',pairs);write_csv(args.out/'pair_competition_summary.csv',summary)
    write_csv(args.out/'training_layout_proxy.csv',costs)
    write_json(args.out/'manifest.json',dict(matrix=artifact(args.matrix/'matrix.json'),mapping_audit=artifact(args.audit/'audit.json'),
        script=artifact(args.out/'analysis_source.py'),pair_rows=len(pairs),
        semantics='Unordered same-layer active pair; two directed wait/service overlaps summed. Coactivation frequency uses full evaluation Decode only descriptively; placement training uses separate request Prefill only.',
        limits='Selected single token conditioned on activation, cache misses and issue order; correlations descriptive, no causal/p-value/population claim. Wait work is not GPU stall. Layout proxy not critical-path objective.'))


if __name__ == "__main__":
    main()
