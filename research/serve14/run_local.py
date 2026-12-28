#!/usr/bin/env python3
"""Run actual pretrained, unofficial OpenD4RT on prepared NPZ inputs.
No model predictions are synthesized or substituted. Outputs use T,N,... order.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
VARIANT='OpenD4RT_32CLIP_9Dataset_NoAUG'
UPSTREAM_URL='https://github.com/Lijiaxin0111/Open-d4rt'
INSPECTED_COMMIT='973eb25f6197085ed50ff30e4a49292c2e7370ef'


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,nargs='+',required=True,help='Prepared shot NPZ(s).')
    p.add_argument('--repo',type=Path,default=HERE/'upstream_open_d4rt')
    p.add_argument('--config',type=Path,help='Defaults to the released 32-frame model.yaml.')
    p.add_argument('--checkpoint',type=Path,help='Defaults to the released 32-frame opend4rt.ckpt.')
    p.add_argument('--output-dir',type=Path,default=HERE/'output')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--query-chunk-size',type=int,default=1024)
    p.add_argument('--precision',choices=['float32','bfloat16'],default='float32',help='float32 follows upstream evaluation; BF16 uses CUDA autocast.')
    return p.parse_args()


def main():
    args=arguments();repo=args.repo.resolve();sys.path.insert(0,str(repo))
    import numpy as np
    import torch
    from src.core import load_checkpoint,load_yaml_config,seed_everything
    from src.model import build_model
    from infer_track_3d import _unwrap_state_dict,_infer_tracks

    cfgpath=(args.config or repo/'checkpoints'/VARIANT/'model.yaml').resolve()
    ckptpath=(args.checkpoint or repo/'checkpoints'/VARIANT/'opend4rt.ckpt').resolve()
    device=torch.device(args.device)
    if device.type!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('This runner requires an available CUDA GPU; no CPU or synthetic-output fallback is used.')
    torch.cuda.set_device(device)
    cfg=load_yaml_config(cfgpath);seed_everything(int(cfg.get_path('experiment.seed',42)),deterministic=True)
    print(f'Loading unofficial OpenD4RT from {ckptpath}',flush=True)
    model=build_model(cfg['model']).eval()
    payload=load_checkpoint(ckptpath,map_location='cpu')
    state_dict=_unwrap_state_dict(payload)
    # A complete state_dict is required: do not infer with randomly initialized missing layers.
    model.load_state_dict(state_dict,strict=True)
    del state_dict,payload
    model.to(device).eval()
    commit=(repo/'upstream.commit').read_text().strip() if (repo/'upstream.commit').exists() else subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    assert commit == INSPECTED_COMMIT
    print('Loaded strict. Parameters:',sum(x.numel() for x in model.parameters()),'Commit:',commit,flush=True)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    h,w=map(int,cfg.get_path('model.input.image_size',[256,256]));clip=int(cfg.get_path('model.input.clip_frames',32))


    import motion_local as motion_e,hashlib
    src=args.input[0]
    assert args.precision=='float32'
    args1=(model,device,src.parent,args.output_dir,args.query_chunk_size,commit,str(ckptpath))
    torch.cuda.reset_peak_memory_stats(device)

    motion_e.compute(*args1)
    jf=args.output_dir/'s_info.json'
    info=json.loads(jf.read_text())
    info.update(model_variant=cfg.get_path('experiment.name',''),precision=args.precision,
        sha256_input=hashlib.sha256(src.read_bytes()).hexdigest(),sha256_weights=(ckptpath.parent/'SHA256SUMS').read_text().strip().splitlines()[-1].split()[0],
        model_params=sum(x.numel() for x in model.parameters()),torch_version=torch.__version__,
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device),utc_completed=datetime.now(timezone.utc).isoformat())
    jf.write_text(json.dumps(info,indent=2))
    print(info,flush=True)
    return 0
if __name__=='__main__':raise SystemExit(main())
