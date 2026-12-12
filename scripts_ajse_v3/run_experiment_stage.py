#!/usr/bin/env python3
"""Explicit sequential orchestration; default is dry run. Never silently overwrite."""
import argparse,subprocess,sys,shlex
from pathlib import Path
import pandas as pd
from benchmark_protocol import *
from validate_protocol import validate_dataset,load_run,verify_smoke_parity
from provenance import verify_selection,hashes,EVAL_FILES


def verify_checkpoints(seeds,pilot,verified):
    for s in seeds:
        for m in MODELS: verify_selection(m,s,pilot,verified)


def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['pilot-train','pilot-eval','train','evaluate']); p.add_argument('--execute',action='store_true'); p.add_argument('--smoke-run',type=Path,help='Required validated pilot result before full training'); p.add_argument('--seed',type=int,choices=TRAIN_SEEDS,help='Optionally run just one full seed'); a=p.parse_args(); pilot=a.stage.startswith('pilot'); seeds=(PILOT_SEED,) if pilot else ((a.seed,) if a.seed else TRAIN_SEEDS); scripts=Path(__file__).resolve().parent
    cmds=[]
    if a.stage.endswith('train'):
        for s in seeds:
            for m in MODELS:
                cmd=[sys.executable,str(scripts/('train_faster_rcnn.py' if m=='faster_rcnn' else 'train_ultralytics.py')),'--seed',str(s),'--epochs','1' if pilot else '100']
                if m!='faster_rcnn': cmd+=['--model',m]
                if pilot: cmd+=['--pilot']
                elif a.smoke_run: cmd+=['--smoke-run',str(a.smoke_run.resolve())]
                cmds.append(cmd)
    else:
        for s in seeds:
            cmds.append([sys.executable,str(scripts/'run_agrobench.py'),'--training-seed',str(s)]+(['--smoke'] if pilot else (['--smoke-run',str(a.smoke_run.resolve())] if a.smoke_run else [])))
    for c in cmds: print(shlex.join(c),flush=True)
    if not a.execute: print('DRY RUN: use --execute to launch'); return
    verified=validate_dataset()
    if not pilot:
        if not a.smoke_run: p.error('--smoke-run required before full training/evaluation')
        meta,df=load_run(a.smoke_run,True)
        if meta['source_hashes']!=hashes(EVAL_FILES) or meta['verified_partition_hashes']!=verified: raise ValueError('Smoke run not from current code/dataset')
        verify_smoke_parity(a.smoke_run,df)
        for m in MODELS:
            r=verify_selection(m,meta['training_seed'],True,verified)
            if r!=meta['training_selections'][m] or r['selected_checkpoint_sha256']!=meta['checkpoints'][m]['sha256']: raise ValueError('Smoke checkpoint changed')
    if not a.stage.endswith('train'): verify_checkpoints(seeds,pilot,verified)
    for c in cmds: subprocess.run(c,check=True)
if __name__=='__main__': main()
