"""Optional, display-only hand contact prior. Never used as a ball observation."""
from pathlib import Path
import json
import numpy as np
D=Path(__file__).resolve().parent
def read(f):return json.loads((D/f).read_text('utf8'))
def line_distance(uv,a,b):
    tangent=b-a
    s=np.clip((uv-a)@tangent/max(tangent@tangent,1.),0,1)
    return np.linalg.norm(uv-a-s[:,None]*tangent,axis=1),s
def build(k,arm):
    c=read(f'cases/{k}.json')
    pose=read('palm4.json')[k]
    K,R,T=[np.asarray(c[v])for v in ('K','R','T')]
    C=-T@R
    with np.load(D/f'placement/{k}.npz')as m:uv=m['uv']
    rays=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T@R
    with np.load(D/f'clouds/{k}.npz')as z:
        scene=z['scene'];rgb=z['rgb'].astype(float);ids=z['person_id'];frames=z['frames']
        release=z['release'];start=float(z['release_step']);stance=z['stance_y']
    player=arm[0]['player']
    query_frames=[a['frame'] for a in arm]
    assert query_frames==[a['frame']for a in pose]
    pxm=K[0,0]/(release@R.T+T)[2]
    coords={}
    times=np.array([a['step'] for a in pose])
    duplicates={a['frame'] for a in read('exposure.json')[k] if a['duplicate']}
    # Neighbouring annotations may bound a duplicate or an unmarked frame.
    # Do not interpolate beyond the observed interval or through long gaps.
    for part in ('palm','wrist','elbow','shoulder'):
        coords[part]={a['frame']:np.array(a[part],float) for a in arm if a[part] is not None}
    def joint(part,t):
        values=coords[part]
        if t in values:return values[t]
        left=[j for j in values if j<t];right=[j for j in values if j>t]
        if not left or not right or min(right)-max(left)>3:return None
        l=max(left);r=min(right)
        return values[l]+(values[r]-values[l])*((t-l)/(r-l))
    samples=[];summary=[];output=scene.copy()
    for i,f in enumerate(frames):
        f=int(f)
        if not query_frames[0]<=f<=query_frames[-1]:continue
        pose_frame=f
        while pose_frame in duplicates and pose_frame not in query_frames:pose_frame-=1
        step=float(np.interp(pose_frame,query_frames,times))
        palm,wrist,elbow,shoulder=[joint(name,pose_frame) for name in coords]
        if palm is None or wrist is None:continue
        near=np.linalg.norm(uv-palm,axis=1)
        r,g,b=rgb[i].T
        skin=(r>65)&(r>g+3)&(r>b+9)&(g>b-6)&(g>.42*r)
        body=ids[i]==player
        # Work on existing pixels only. Adjacent players, the bat and printed
        # table texture are protected by instance membership and colour.
        dist,s=line_distance(uv,palm,wrist)
        along=np.zeros(len(uv))
        if elbow is not None:
            e,s=line_distance(uv,wrist,elbow)
            use=e<dist;dist[use]=e[use];along[use]=.55*s[use]
            if shoulder is not None:
                e,s=line_distance(uv,elbow,shoulder)
                use=e<dist;dist[use]=e[use];along[use]=.55+.45*s[use]
        radius=np.maximum(.055*pxm,3.3)
        local=(dist<radius)&(skin|(body&(dist<.65*radius)))
        local&=~((r>206)&(g>207)&(b>211)&(np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b])<28))
        # Use the interpolated depth of the fitted release, not the ball's
        # height or colour. Blend back towards the torso along the forearm.
        anchor=stance[i,player-1]
        if shoulder is not None:
            idx=np.where(body&(np.linalg.norm(uv-shoulder,axis=1)<.07*pxm))[0]
            if len(idx):anchor=float(np.median(scene[i,idx,1]))
        anchor=float(np.clip(anchor,release[1]-.50,release[1]+.50))
        contact=np.exp(-.5*((step-start)/2.15)**2)
        sync=release[1]*contact+anchor*(1-contact)
        new=sync+(anchor-sync)*along
        depth=(new-C[1])/rays[:,1]
        revised=C+rays*depth[:,None]
        use=np.flatnonzero(local)
        output[i,use]=revised[use]
        samples.extend((i,j,player,*output[i,j]) for j in use)
        if len(use):
            nearest=use[np.argmin(near[use])]
            summary.append(dict(frame=f,step=step,player=player,n=len(use),palm_dist_px=float(near[nearest]),
             delta_y_before_m=float(scene[i,nearest,1]-release[1]),delta_y_after_m=float(output[i,nearest,1]-release[1])))
    data=np.array(samples);t=data[:,0].astype(int);ix=data[:,1].astype(int)
    proj=(data[:,3:]@R.T+T)@K.T
    err=float(np.max(np.linalg.norm(proj[:,:2]/proj[:,2:]-uv[ix],axis=1)))
    assert err<.001
    np.savez_compressed(D/f'contact/{k}.npz',frame_index=t,grid_index=ix,player=data[:,2].astype('u1'),xyz=data[:,3:].astype('f'),frames=frames)
    return dict(release_step=start,max_ray_error_px=err,points=len(samples),frames=summary)
if __name__=='__main__':
    (D/'contact').mkdir(exist_ok=True)
    audit={k:build(k,v)for k,v in read('arm.json').items()}
    (D/'contact/audit.json').write_text(json.dumps(audit,indent=2),'utf8')
    for k,info in audit.items():
        print(k,info['points'],[(a['frame'],round(a['palm_dist_px'],2),round(a['delta_y_before_m'],2),round(a['delta_y_after_m'],2))for a in info['frames'] if abs(a['step']-info['release_step'])<1.6])
