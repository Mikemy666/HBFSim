#!/usr/bin/env python3
"""Fetch only explicitly selected routing JSON at an immutable dataset revision."""
import argparse
import json
import os
from pathlib import Path
import sys
import urllib.request
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/experiments/qwen_multirequest.json')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();config=json.loads(args.config.read_text())
    token=os.environ.get('HF_TOKEN')
    if not token:
        token_path=Path(os.environ.get('HF_HOME',str(Path.home()/'.cache/huggingface')))/'token'
        if token_path.is_file():token=token_path.read_text().strip()
    args.out.mkdir(parents=True,exist_ok=False);sources=[]
    for sample in config['samples']:
        key=sample['task'].replace('/','__')+'__'+sample['id']
        remote=f"{config['model_prefix']}/{sample['task']}/{sample['id']}.json"
        url=f"https://huggingface.co/datasets/{config['repository']}/resolve/{config['revision']}/{remote}"
        request=urllib.request.Request(url,headers={'Authorization':'Bearer '+token} if token else {})
        with urllib.request.urlopen(request,timeout=60) as response:payload=response.read()
        json.loads(payload)
        path=args.out/(key+'.json');path.write_bytes(payload)
        sources.append(dict(**sample,key=key,url=url,artifact=artifact(path)))
        print(key,len(payload),flush=True)
    write_json(args.out/'manifest.json',dict(config=config,sources=sources,selection='no exclusions',script=artifact(Path(__file__))))


if __name__=='__main__':main()
