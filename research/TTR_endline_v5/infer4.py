"""Query OpenD4RT in a fixed reference camera for each full 32-frame scene.
Upstream commit 973eb25f6197085ed50ff30e4a49292c2e7370ef on PYTHONPATH.
"""
from pathlib import Path
import os,time,json,sys,hashlib,argparse
import numpy as np
D=Path(__file__).resolve().parent
SHA='65936f72eb902f9a3629e25b2888e8cc2ebf87a89bee7103fe94313fb53dd179'
def read(f): return json.loads((D/f).read_text('utf8'))
def plan(k,width):
    path=D/f'inputs/{k}.npz'
    a=np.load(path if path.is_file() else D/f'metadata/{k}.npz',allow_pickle=False)
    x=read(f'cases/{k}.json')
    rec=read('palm4.json')[k]
    f=a['frame_ids']
    assert np.array_equal(f[a['qi']],x['frames'])
    box=a['crop_xyxy']
    wh=box[2:]-box[:2]
    def normalize(uv):return ((np.asarray(uv)+.5-box[:2])*256/wh-.5)/255
    uv=np.asarray(x['uv']); tq=a['qi'];T=len(f)
    assert np.max(abs(normalize(uv)-a['quv']))<1e-6
    anchor=np.load(D/'anchors.npz')[k]
    g=np.arange(width);h=width//2
    gy,gx=np.meshgrid((np.arange(h)+.5)*256/h-.5,(g+.5)*256/width-.5,indexing='ij')
    grid=np.stack([gx.ravel(),gy.ravel()],-1)/255.
    # Radius from the local pixel scale at a near/far server. Sample within the ball.
    radius=.02*x['K'][0][0]/(x['T'][2]+(1 if x['server_end']=='far' else -1)*1.52*x['R'][2][1])
    theta=np.arange(8)*np.pi/4
    offset=np.vstack([[0.,0.],.52*radius*np.c_[np.cos(theta),np.sin(theta)]])
    buv=normalize(uv[:,None,:]+offset)
    hf=np.array([np.flatnonzero(f==row['frame'])[0] for row in rec])
    hb=np.array([r.get('ball') if r.get('ball') is not None else r['palm'] for r in rec])
    hp=np.array([r['palm'] for r in rec])
    huu=normalize(np.stack([hb,hp],1)[:,:,None,:]+offset[None,None,:5,:]*.6)
    valid=np.array([r.get('ball') is not None for r in rec])
    blocks={}
    def put(key,p,src,dst):
        shape=np.broadcast_shapes(p.shape[:-1],np.shape(src),np.shape(dst))
        u=np.broadcast_to(p,(*shape,2)).reshape(-1,2)
        assert u.min()>=0 and u.max()<=1
        q=np.c_[u,np.broadcast_to(src,shape).ravel(),np.broadcast_to(dst,shape).ravel()]
        blocks[key]=(shape,q)
    put('ball',buv[:,:,None,:],tq[:,None,None],np.arange(T)[None,None,:])
    put('hand',huu,hf[:,None,None],hf[:,None,None])
    contour=read('contour.json')[k]['detail']
    if contour:
        ci=np.array([np.flatnonzero(f==r['frame'])[0] for r in contour])
        cp=np.array([[r['cap_uv'],[r['edge_anchor'][0],r['edge_y']]] for r in contour])
        put('edge',normalize(cp),ci[:,None],ci[:,None])
    put('table',normalize(anchor[:,:2])[None,:,:],np.arange(T)[:,None],np.arange(T)[:,None])
    put('scene',grid[None,:,:],np.arange(T)[:,None],np.arange(T)[:,None])
    out=dict(frames=f,qi=tq,ref=a['ref'],grid=grid,hand_idx=hf,hand_valid=valid,radius_px=radius,
             offsets=offset,ball_norm=buv,hand_norm=huu,anchor=anchor,crop=box)
    return a,blocks,out

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb')as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()

def load(args):
    import torch
    from src.model import build_model
    from src.core import load_yaml_config
    torch.set_num_threads(args.threads)
    if args.device=='cuda':
        assert torch.cuda.device_count()==1
        torch.cuda.set_per_process_memory_fraction(args.cap*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(42)
    cfg=load_yaml_config(D/'model.yaml')
    if not args.tensor_only and digest(args.ckpt)!=SHA:raise ValueError('Unexpected checkpoint')
    state=torch.load(args.ckpt,weights_only=True,mmap=True,map_location='cpu')
    with torch.device('meta'):model=build_model(cfg['model'])
    # FourierFeatures stores its UV frequencies as a nonpersistent buffer.
    encoder=model.query_embedder.uv_encoder
    encoder.frequencies=type(encoder)(num_bands=encoder.num_bands).frequencies
    sd=state['model'] if 'model' in state else state
    assert len(sd)==627
    model.load_state_dict(sd,strict=True,assign=True)
    assert not any(t.is_meta for t in list(model.parameters())+list(model.buffers()))
    assert sum(p.numel() for p in model.parameters())==1162494733
    return model.eval().to(args.device)

def run(k,model,args,measure_only=False):
    import torch
    a,blocks,out=plan(k,args.width)
    t0=time.monotonic()
    if "video_rgb" not in a:
        raise FileNotFoundError(f"GPU inference needs the licensed RGB clip in inputs/{k}.npz")
    vid=torch.from_numpy(a['video_rgb']).to(args.device,torch.float32).permute(0,3,1,2)[None]/255
    ar=torch.tensor([[float(a['native_aspect_ratio'])]],device=args.device)
    ref=int(a['ref'])
    t=torch.inference_mode()
    with t:
        memory=model.encode_video(video=vid,aspect_ratio=ar)
        print(k,'encoded',tuple(memory.shape),round(time.monotonic()-t0,1),flush=True)
        fast=None
        if args.device=='cpu' and not args.stock:
            from cache_cpu import Decoder
            fast=Decoder(model,vid,memory)
        for name,(shape,q) in blocks.items():
            pred=[]
            for i in range(0,len(q),args.batch):
                u,v,s,d=torch.as_tensor(q[i:i+args.batch],device=args.device,dtype=torch.float32).T
                query=dict(u=u[None],v=v[None],t_src=s[None].long(),t_tgt=d[None].long(),t_cam=torch.full_like(s[None],ref,dtype=torch.long))
                if fast is not None:
                    r=fast(query)
                    if name=='ball' and i==0:
                        normal=model.decode_queries(video=vid,query=query,memory=memory)
                        err=max((normal[key]-r[key]).abs().max().item() for key in normal)
                        print('Max deviation from original decoder',err,flush=True)
                        if err>1e-4:raise ValueError('decoder mismatch')
                else:
                    r=model.decode_queries(video=vid,query=query,memory=memory)
                e=torch.cat((r['xyz_3d'],r['uv_2d'],r['visibility'][...,None],r['confidence'][...,None]),-1)
                pred.append(e[0].float().cpu().numpy())
            z=np.concatenate(pred,0).reshape(*shape,7)
            assert np.isfinite(z).all()
            out[name]=z if name!='scene' else z[...,:3].copy()
            print(k,name,shape,round(time.monotonic()-t0,1),flush=True)
            if name=='table' and measure_only:return out
    np.savez_compressed(D/f'raw/{k}.npz',**out)
    info=dict(variant='OpenD4RT_48CLIP_9Mix_NoCropAUG',commit='973eb25f6197085ed50ff30e4a49292c2e7370ef',
        released_archive_sha256=SHA,verified_full_archive=not args.tensor_only,torch=str(torch.__version__),precision='FP32',
        device=torch.cuda.get_device_name() if args.device=='cuda' else 'cpu',
        peak_torch_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
        queries={n:len(q)for n,(_,q)in blocks.items()},seconds=time.monotonic()-t0,source_hash=digest(D/f'inputs/{k}.npz'),
        result_hash=digest(D/f'raw/{k}.npz'),reference=int(out['frames'][ref]))
    (D/f'raw/{k}.json').write_text(json.dumps(info,indent=2),'utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ids',nargs='*')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--ckpt',default='weights.ckpt')
    p.add_argument('--tensor-only',action='store_true',help='Prevalidated model-only state dict')
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--cap',type=float,default=8.)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--stock',action='store_true')
    p.add_argument('--plan',action='store_true')
    args=p.parse_args()
    (D/'raw').mkdir(exist_ok=True)
    ids=args.ids or ['605123610','603353676','I11','I13','602895134','603250915']
    if args.plan:
        for k in ids:
            a,b,o=plan(k,args.width)
            print(k,{name:sh for name,(sh,q) in b.items()},o['radius_px'])
    else:
        model=load(args)
        for k in ids:run(k,model,args)
