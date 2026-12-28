"""Register the entire unmodified OpenD4RT point sequence with ONE Sim(3).
The sampled supports are used only to audit/fix the global transform. No support
test is ever applied as a visibility rule, a crop, or a replacement for XYZ.
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np

D = Path(__file__).resolve().parent
SRC = D.parent.parent
sys.path.insert(0,str(SRC))
if __package__:
    from .align import to_source, to_query
else:
    from align import to_source, to_query
from cal import camera4b as cam

def norm(a):
    return np.linalg.norm(a,axis=-1)

def pct(a):
    a = np.asarray(a)
    return np.nanpercentile(a,[10,50,90],axis=0)

def sample(a,xy):
    """Bilinear sample on pixel *centres*. No validity edits to original arrays."""
    p = np.ascontiguousarray(np.asarray(xy,'f').reshape(-1,1,2))
    return cv2.remap(a,p,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0]

def frame(i):
    bgr = cv2.imread(str(SRC/'frames'/f'{i:03d}.png'))
    if bgr is None:
        raise FileNotFoundError(i)
    return bgr

def world_grid():
    # Sample the real table, including edges. Ray test excludes intersections
    # with the net before reaching z=0, without a painted foreground region.
    x = np.linspace(-.7525,.7525,43)
    y = np.linspace(-1.36,1.36,77)
    xy = np.stack(np.meshgrid(x,y),-1).reshape(-1,2)
    table = np.c_[xy,np.zeros(len(xy))]
    tt = xy[:,1]/(xy[:,1]-cam.C[1])
    on_net = table+(cam.C-table)*tt[:,None]
    hidden = (tt>=0)&(on_net[:,2]<.1525)&(abs(on_net[:,0])<.915)
    table = table[~hidden]
    # Reserve physically separated blocks and the entire boundary as controls.
    boundary = ((.7625-abs(table[:,0]))<.060)|((1.37-abs(table[:,1]))<.060)
    control = ((np.floor(table[:,0]/.23) + 3*np.floor(table[:,1]/.30))%5==1)
    return table,boundary,control

def supports(ids,box,ref):
    table,border,control = world_grid()
    uv = cam.project(table,ids[ref])
    xx = np.arange(box[0]+12,box[2]-12,7)
    yy = np.arange(box[1]+12,box[3]-12,7)
    bg = np.stack(np.meshgrid(xx,yy),-1).reshape(-1,2)
    plane = cam.at_plane(bg,0,frame=ids[ref])
    bg = bg[(abs(plane[:,0])>.80)|(abs(plane[:,1])>1.41)]
    uref = np.concatenate([uv,bg])
    image_uv = np.array([cam.stabilize(uref,ids[ref],i) for i in ids])
    # A later unobstructed frame supplies the observed colour at each
    # candidate table coordinate. Player colours never need to be specified.
    clear = sample(frame(93),cam.project(table,93)).astype('f')
    rgb = np.stack([sample(frame(i),p) for i,p in zip(ids,image_uv)]).astype('f')
    k = len(uv)
    photometric = norm(rgb[:,:k]-clear)
    table_ok = (photometric<=31)
    rgb_bg = rgb[:,k:]
    change = norm(rgb_bg-np.median(rgb_bg,axis=0))
    background_ok = (np.percentile(change,80,axis=0)<14)&(change<14)
    q = to_query(image_uv,box)
    inside = ((q>=0)&(q<=1)).all(axis=2)
    good = np.concatenate([table_ok,background_ok],axis=1)&inside
    return table,border,control,uref,q,good

def similarity(x,y,w):
    w = w/np.sum(w)
    mx = w@x
    my = w@y
    xc = x-mx
    yc = y-my
    U,S,Vh = np.linalg.svd((yc*w[:,None]).T@xc)
    sign = np.sign(np.linalg.det(U@Vh))
    r = (U*[1.,1.,sign])@Vh
    s = np.dot(S,[1,1,sign])/(w@(norm(xc)**2))
    return s,r,my-s*(r@mx)

def robust(x,y):
    w = np.ones(len(x))
    for _ in range(18):
        s,r,t = similarity(x,y,w)
        residual = norm(s*x@r.T+t-y)
        w = 1 / (1+(residual/max(.02,1.5*np.median(residual)))**2)
    return s,r,t

def linear(x,y):
    a = np.c_[x,np.ones(len(x))]
    w = np.ones(len(x))
    for _ in range(9):
        u = np.linalg.lstsq(a*w[:,None],y*w,rcond=None)[0]
        err = abs(a@u-y)
        w = 1/np.sqrt(1+(err/max(.0001,2*np.median(err)))**2)
    return u,err

def camera_check(raw,xy):
    # Effective pinhole field of view from the raw predicted rays.
    ans = {}
    for k,name in enumerate(['x','y']):
        (f,c),err = linear(raw[:,k]/raw[:,2],xy[:,k])
        ans[name] = dict(f_pixels=f,principal_px=c,abs_px_p10_50_90=pct(err))
    return ans

def diagnostics(world,truth,ids,ref):
    e = world-truth
    cam_residual = e@cam.Rs[ids[ref]].T
    ep = norm(cam.project(world,ids[ref])-cam.project(truth,ids[ref]))
    return dict(n=len(e),distance_m=pct(norm(e)),abs_height_m=pct(abs(e[:,2])),
                abs_camera_z_m=pct(abs(cam_residual[:,2])),
                abs_projection_error_px=pct(ep),rms_m=np.mean(norm(e)**2)**.5)

def run():
    with np.load(D.parent/'motion_e.npz') as inp:
        ids,box = inp['frame_ids'],inp['crop_xyxy']
    with np.load(D.parent/'model'/'e_surface.npz') as data:
        assert np.array_equal(ids,data['frames']) and np.array_equal(box,data['box'])
        raw,ref = data['xyz'],int(data['cam'])
    assert ids[ref]==17 and np.isfinite(raw).all()
    n,h,w,_ = raw.shape
    table,border,control,uv,q,good = supports(ids,box,ref)
    pts = np.array([sample(a,p*[w-1,h-1]) for a,p in zip(raw,q)]).astype(float)
    k = len(table)
    good &= np.isfinite(pts).all(-1)&(pts[...,2]>0)
    # Hold back a set of consecutive frame pairs across the sequence as well.
    trainframe = (np.arange(n)//2)%4!=0
    enough = ((trainframe[:,None]&good[:,:k]).sum(0)>=len(ids)//5)
    train = enough&~border&~control
    raw_med = np.full_like(table,np.nan)
    for j in np.flatnonzero(enough):
        raw_med[j] = np.median(pts[trainframe&good[:,j],j],axis=0)
    if train.sum()<80:
        raise ValueError('Insufficient visible tabletop samples')
    s,R,t = robust(raw_med[train],table[train])
    world = s*pts@R.T + t
    truth = np.broadcast_to(table,(n,k,3))
    visible = good[:,:k]
    diag = lambda subset: diagnostics(world[:,:k][subset],truth[subset],ids,ref)
    rawcenter = np.median(pts[ref,:k][visible[ref]],axis=0)
    rawcenter[:2] = np.median(raw[ref,h//2-5:h//2+6,w//2-5:w//2+6,:2],axis=(0,1))
    # Motion in model units at the same static image anchors, not an ICP match.
    bg = good[:,k:]&good[ref,k:]
    bdelta = pts[:,k:]-pts[ref,k:]
    check = np.stack(np.meshgrid(np.linspace(0,1,w),np.linspace(0,1,h)),axis=-1)
    pred = raw[ref,::4,::4].reshape(-1,3).astype(float)
    pix = to_source(check[::4,::4],box).reshape(-1,2)
    cam_rotation = cam.Rs[ids[ref]].T
    angle = np.degrees(np.arccos(np.clip((np.trace(R.T@cam_rotation)-1)*.5,-1,1)))
    # Independent diagnostic of raw shape versus a known orthogonal table.
    axes = np.linalg.lstsq(np.c_[table[train,:2],np.ones(train.sum())],raw_med[train],rcond=None)[0][:2]
    axlen = norm(axes)
    axang = np.rad2deg(np.arccos(np.clip(axes[0]@axes[1]/np.prod(axlen),-1,1)))
    refK = cam.Ks[ids[ref]]
    summary = dict(frames=ids,reference_index=ref,box=box,
      definition='world_candidate = s * raw @ R.T + t. One similarity for the full clip. All triples in the diagnostics denote 10th / 50th / 90th percentiles.',
      method='A metric grid on the table is projected with the estimated camera. Exclude net-blocked rays. Require a colour match to the unobstructed F93 at the same site. Procrustes with iterated robust weights, trained on temporal median points. No changes to individual output points.',
      caution='A metric scale hypothesis fitted on the tabletop is not metric ground truth for players or the ball. Adjacent samples and frame groups are correlated.',
      points_total=np.prod(raw.shape[:-1]),model_fov_fit=camera_check(pred,pix),real_K=refK,
      model_raw_xyz_p01_50_99=np.percentile(raw,[1,50,99],axis=(0,1,2)),
      table_sample_sites=k,used_sites=int(train.sum()),n_train_frames=int(trainframe.sum()),
      s=s,R=R,t=t,origin_raw=rawcenter,estimated_raw_edge_aspect_m_per_raw=1/axlen,
      raw_edge_angle_deg=axang,rotation_difference_deg=angle,
      fit_sites=diagnostics(s*raw_med[train]@R.T+t,table[train],ids,ref),
      held_out_interior=diag(visible&~border&control),
      held_out_perimeter=diag(visible&border),
      held_out_time=diag(visible&~trainframe[:,None]&train),
      background_method='Fixed image lattice outside projected table. Keep locations with low temporal colour change under the existing calibrated image similarities. Raw XYZ differences use the exact same image sites relative to F17.',
      background_sites_ref=int(bg[ref].sum()),static_background_delta_raw=pct(norm(bdelta[bg])),
      static_background_delta_m=pct(norm(bdelta[bg]))*s,
      by_frame=[dict(i=int(ids[j]),visible_sites=int(visible[j].sum()),background_sites=int(bg[j].sum()),
                 abs_bg_motion_raw=pct(norm(bdelta[j,bg[j]])),
                 abs_held_out_error_m=pct(norm(world[j,:k]-table)[visible[j]&control&~border])) for j in range(n)])
    np.savez(D/'fit.npz',s=s,R=R,t=t,origin_raw=rawcenter,box=box,frames=ids,cam=ref,
             table_sites=table,raw_table_medians=raw_med,fit_sites=train,held_out_sites=control,
             border=border,table_visible=visible,table_queries=q[:,:k],static_uv_ref=uv[k:],static_valid=bg)
    (D/'report.json').write_text(json.dumps(summary,indent=2,allow_nan=False,default=lambda x:x.tolist()),encoding='utf8')
    print(json.dumps({k:v for k,v in summary.items() if k!='by_frame'},indent=2,default=lambda x:x.tolist()))

if __name__=='__main__':
    run()
