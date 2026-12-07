#!/usr/bin/env python3
"""Locked address-only native layout matrix, with exact original commands archived."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/experiments/qwen_layout_controls.json')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--decode-steps',type=int)
    parser.add_argument('--observed-batch')
    parser.add_argument('--resource-batch')
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    for key in ('decode_steps','observed_batch','resource_batch'):
        if getattr(args,key) is not None:config[key]=getattr(args,key)
    resource_batch=config.get('resource_batch',config['observed_batch'])
    args.out.mkdir(parents=True,exist_ok=False);commands={}
    for request in config['requests']:
        for layout in config['layouts']:
            name=request['name']+'-'+layout
            commands[name]=[sys.executable,str(ROOT/'workloads/moe/qwen/closed_loop.py'),
                '--input',str(ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8'/request['task']/(request['id']+'.json')),
                '--layers',str(config['layers']),'--decode-steps',str(config['decode_steps']),
                '--scenarios','weights-hbf-staged','--cache-bytes',str(config['cache_bytes']),'--chunk-bytes',str(config['chunk_bytes']),
                '--expert-layout',layout,'--observe-hbf-batch',config['observed_batch'],
                '--physical-heatmap-bins','1024','--resource-events','--resource-batch',resource_batch,
                '--issue-batch',resource_batch,'--out',str((args.out/name).resolve())]
            if layout=='prefill-affinity':
                commands[name].extend(['--layout-profile',str(ROOT/'data/moe/raw/Qwen/Qwen3-235B-A22B-FP8'/request['task']/(request['profile_id']+'.json'))])
    # Freeze runnable Python and the exact binary before any child starts.
    with zipfile.ZipFile(args.out/'runtime_source.zip','x',compression=zipfile.ZIP_DEFLATED) as archive:
        for directory in (ROOT/'workloads/moe',ROOT/'reports/moe',ROOT/'hbfsim_client',ROOT/'hbfsim',ROOT.parent/'ServeLoop/serveloop'):
            for path in sorted(directory.rglob('*.py')):
                archive.write(path,path.relative_to(ROOT.parent))
        archive.write(ROOT/'build/hbfsim','HBFSim/build/hbfsim')
        archive.write(ROOT/'configs/systems/server-hbm128-hbf512.cfg','HBFSim/configs/systems/server-hbm128-hbf512.cfg')
    write_json(args.out/'matrix.json',dict(config=config,source=artifact(args.config),script=artifact(Path(__file__)),runtime_source=artifact(args.out/'runtime_source.zip'),commands=commands))
    def execute(item):
        name,command=item
        with (args.out/(name+'.log')).open('x') as stream:subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
        print('completed layout',name,flush=True)
    with ThreadPoolExecutor(max_workers=config['workers']) as pool:list(pool.map(execute,commands.items()))
    write_json(args.out/'completed.json',dict(runs=list(commands)))


if __name__ == "__main__":
    main()
