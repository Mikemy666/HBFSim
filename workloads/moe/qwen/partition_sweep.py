#!/usr/bin/env python3
"""Execute a fixed-budget role-partition matrix with archived exact commands."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/experiments/qwen_cache_partition.json')
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    config=json.loads(args.config.read_text());args.out.mkdir(parents=True,exist_ok=False)
    commands={}
    for request in config['requests']:
        for gib in config['cache_capacities_gib']:
            name=request['name']+f'-partition-{gib}g'
            commands[name]=[sys.executable,str(ROOT/'workloads/moe/qwen/closed_loop.py'),
                '--input',str(ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8'/request['task']/(request['id']+'.json')),
                '--layers',str(config['layers']),'--decode-steps',str(config['decode_steps']),
                '--scenarios','weights-hbf-staged','--cache-bytes',str(gib*2**30),
                '--chunk-bytes',str(config['chunk_bytes']),'--nonexpert-cache-bytes',str(config['nonexpert_cache_bytes']),
                '--out',str((args.out/name).resolve())]
    write_json(args.out/'matrix.json',dict(config=config,config_source=artifact(args.config),
        script=artifact(Path(__file__)),commands=commands))
    def execute(item):
        name,command=item
        with (args.out/(name+'.log')).open('x') as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('completed '+name,flush=True)
    with ThreadPoolExecutor(max_workers=config['workers']) as pool:list(pool.map(execute,commands.items()))
    write_json(args.out/'completed.json',dict(runs=list(commands)))


if __name__ == "__main__":
    main()
