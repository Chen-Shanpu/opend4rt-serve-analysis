"""Run the frozen calibration on another case folder. Optional CPU inference."""
import argparse,sys
from pathlib import Path
import json,numpy as np
from reconstruct import D,read,digest,convert
from timing import observe,predict
from align4 import Align,tracks
from flight4 import release

def surface(rgb,xy):
    # On a painted blue surface, estimate the table's colour within the
    # calibrated corners, using only the intersection of stable observations.
    i,j=np.floor(xy).astype(int).T
    stable=np.ptp(rgb,axis=0).max(axis=-1)<=20
    med=np.median(rgb,axis=0)
    colour=np.median(med[j,i][stable[j,i]],axis=0)
    keep=stable&(np.abs(med-colour).max(axis=-1)<=20)
    return keep[j,i]&keep[j+1,i]&keep[j,i+1]&keep[j+1,i+1]

def infer(folder,k,ckpt,src):
    import anchors,infer4
    from types import SimpleNamespace
    sys.path.insert(0,str(src.resolve()))
    if not (folder/'geometry.npz').exists():
        anchors.clear_surface=surface
        np.savez(folder/'anchors.npz',**{k:anchors.make(k,folder/'cases',folder/'inputs')})
    cfg=SimpleNamespace(device='cpu',threads=8,stock=False,tensor_only=True,ckpt=str(ckpt),width=64,batch=768)
    previous=infer4.D
    try:
        infer4.D=folder
        model=infer4.load(cfg)
        infer4.run(k,model,cfg)
    finally:
        infer4.D=previous

def run(folder,k):
    model=read('frozen.json')
    if k in model['fit_ids']:raise ValueError('Use run.py for development matches')
    for src,h in model['solver'].items():assert digest(D/src)==h
    def j(f):return json.loads((folder/f).read_text('utf8'))
    x=j(f'cases/{k}.json')
    meta=j(f'raw/{k}.json')
    assert digest(folder/f'inputs/{k}.npz')==meta['source_hash']
    assert digest(folder/f'raw/{k}.npz')==meta['result_hash']
    with np.load(folder/f'raw/{k}.npz')as data:z=dict(data)
    np.testing.assert_array_equal(z['frames'][z['qi']],x['frames'])
    a=Align(x,z)
    h=release(x,z,a,j('palm4.json')[k],j('contour.json')[k])
    r=tracks(x,z,a)
    c=observe(x,a,h,r)
    f,dt=predict(x,a,h,r,model['params'],c)
    out=dict(id=k,mode=c.mode,step=c.t,delta=dt,raw=c.base['angle'],prediction=f['angle'],
             ttr_calibration_sha256=digest(D/'frozen.json'),registration=a.info,contact=h,flight=f)
    (folder/f'{k}_prediction.json').write_text(json.dumps(convert(out),allow_nan=False,indent=2),'utf8')
    print(k,c.mode,'original',c.base['angle'],'v5',f['angle'],'effective step',f['release_step'])
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('id')
    p.add_argument('--ckpt',type=Path)
    p.add_argument('--src',type=Path)
    args=p.parse_args()
    if args.ckpt:infer(args.folder.resolve(),args.id,args.ckpt,args.src)
    run(args.folder.resolve(),args.id)
