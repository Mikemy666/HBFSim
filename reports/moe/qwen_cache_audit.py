#!/usr/bin/env python3
"""用归档访问顺序复演 HBF 权重缓存，并核对每批命中与装入。"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT.parent / "ServeLoop"))
from serveloop.io import load_models


def inspect(run: Path, scenario: str = "weights-hbf-staged") -> tuple[list[dict], list[dict]]:
    root = run / scenario
    result = json.loads((root / "result.json").read_text())
    placement = json.loads((root / "placement.json").read_text())
    capacity = placement["hbm_model_cache_bytes"]
    chunk = placement["model_load_chunk_bytes"]
    model = next(iter(load_models([run / "inputs/model.json"]).values()))
    object_sizes = {item.id: item.bytes for item in model.memory_objects}
    object_pools={item.id:('expert' if item.kind=='expert_weight' else 'nonexpert') for item in model.memory_objects}
    first_batch=result['serveloop']['batches'][0]['schedule']['batch_id']
    first_remap=json.loads((root/'batches'/f'{first_batch:04d}'/'remap.json').read_text())
    first_receipt=first_remap['state_after']['weight_cache']
    partitioned=first_receipt['policy']=='role_partitioned_lru'
    if first_receipt['policy'] not in ('address_only_lru','role_partitioned_lru'):
        raise ValueError('unsupported cache audit policy')
    if partitioned:
        pool_capacities={name:r['capacity_bytes'] for name,r in first_receipt['partitions'].items()}
        if set(pool_capacities)!= {'expert','nonexpert'} or sum(pool_capacities.values())!=capacity:
            raise ValueError('partition capacities do not conserve total budget')
    else:pool_capacities={'unified':capacity}
    if not capacity or capacity % chunk:
        raise ValueError("无效的权重缓冲配置")
    pools={name:OrderedDict() for name in pool_capacities}
    rows = []
    role_rows = []
    previous_experts = set()
    for batch in result["serveloop"]["batches"]:
        batch_id = batch["schedule"]["batch_id"]
        directory = root / "batches" / f"{batch_id:04d}"
        canonical = json.loads((directory / "canonical.json").read_text())
        remap = json.loads((directory / "remap.json").read_text())
        receipt = remap["state_after"]["weight_cache"]
        if receipt["policy"] != first_receipt['policy'] or receipt["chunk_bytes"] != chunk:
            raise ValueError("归档缓存策略或块大小不匹配")
        experts = {op["object_id"] for op in canonical["operations"]
                   if op["role"] == "moe/routed_expert_weights"}
        hit = miss = fill = evictions = 0
        by_role = {}
        pool_counts={name:dict(hit_bytes=0,miss_requested_bytes=0,fill_bytes=0,evictions=0) for name in pools}
        for op in canonical["operations"]:
            object_id = op["object_id"]
            if op["op"] != "R" or object_id not in object_sizes:
                continue
            role = op["role"]
            pool_name=object_pools[object_id] if partitioned else 'unified'
            resident=pools[pool_name];slots=pool_capacities[pool_name]//chunk
            entry = by_role.setdefault(role, {"requested": 0, "hit": 0, "fill": 0})
            end = op["offset"] + op["bytes"]
            cursor = op["offset"]
            while cursor < end:
                index, within = divmod(cursor, chunk)
                size = min(end - cursor, chunk - within)
                key = (object_id, index)
                entry["requested"] += size
                if key in resident:
                    resident.move_to_end(key)
                    hit += size
                    entry["hit"] += size
                    pool_counts[pool_name]['hit_bytes']+=size
                else:
                    if len(resident) == slots:
                        resident.popitem(last=False)
                        evictions += 1
                        pool_counts[pool_name]['evictions']+=1
                    resident[key] = None
                    miss += size
                    amount = min(chunk, object_sizes[object_id] - index * chunk)
                    fill += amount
                    entry["fill"] += amount
                    pool_counts[pool_name]['miss_requested_bytes']+=size
                    pool_counts[pool_name]['fill_bytes']+=amount
                cursor += size
        counts = receipt["batch_counters"]
        expected = {"hit_bytes": hit, "miss_requested_bytes": miss,
                    "fill_bytes": fill, "evictions": evictions}
        for name, value in expected.items():
            if counts.get(name, 0) != value:
                raise ValueError(f"批次 {batch_id} 的 {name} 不符：归档 {counts.get(name, 0)}，复演 {value}")
        resident_count=sum(len(pool) for pool in pools.values())
        if receipt["resident_chunks"] != resident_count:
            raise ValueError(f"批次 {batch_id} 的驻留块数不符")
        if partitioned:
            for name,values in pool_counts.items():
                native=receipt['partitions'][name]
                if native['capacity_bytes']!=pool_capacities[name] or native['resident_chunks']!=len(pools[name]):
                    raise ValueError('partition capacity or residency differs')
                for key,value in values.items():
                    if native['batch_counters'].get(key,0)!=value:
                        raise ValueError('partition independent LRU counter differs: '+key)
        phase = canonical["schedule"]["slices"][0]["phase"]
        for role, values in sorted(by_role.items()):
            role_rows.append(dict(batch=batch_id, phase=phase, role=role,
                                  requested_bytes=values["requested"], hit_bytes=values["hit"],
                                  miss_requested_bytes=values["requested"] - values["hit"],
                                  fill_bytes=values["fill"]))
        rows.append({"batch": batch_id, "phase": canonical["schedule"]["slices"][0]["phase"],
                     "expert_overlap_prev": len(experts & previous_experts),
                     "selected_experts": len(experts), "requested_bytes": hit + miss,
                     "hit_bytes": hit, "fill_bytes": fill, "evictions": evictions,
                     "resident_chunks": resident_count,
                     "attention_fill_bytes": by_role.get("attention/weights", {}).get("fill", 0),
                     "expert_fill_bytes": by_role.get("moe/routed_expert_weights", {}).get("fill", 0),
                     "head_fill_bytes": by_role.get("lm_head/read", {}).get("fill", 0)})
        previous_experts = experts
    return rows, role_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--roles-out", type=Path, required=True)
    args = parser.parse_args()
    rows, roles = inspect(args.run)
    if args.out.exists() or args.roles_out.exists():
        raise FileExistsError("cache audit output already exists")
    for path, table in ((args.out, rows), (args.roles_out, roles)):
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print(args.out.resolve())


if __name__ == "__main__":
    main()
