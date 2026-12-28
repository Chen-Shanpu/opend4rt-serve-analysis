"""Matched binary experiments. Both hypotheses are supplied; this tests which
single extra observation to request, not end-to-end prediction of a new clip."""
import json,sys,csv
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
from functools import lru_cache
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'simulation'))
from simulate import CAMERAS, camera, apex, VZ, project, integrate, DRAG
TS=np.arange(1,13)/25
ANGLES=[0,2,5,10,15,20,30,45]
def chord(d):
    return np.degrees(np.arctan2(np.hypot(*d[:2]),d[2]))
def flight(v):
    t=brentq(lambda t:integrate([t],v,DRAG)[1][0,2],0.,.46)
    x=integrate([t],v,DRAG)[0][0]
    return chord(x),t,x
def slide(v,deg):
    theta,t,x=flight(v)
    if abs(theta-deg)<1e-8:return 0.
    return brentq(lambda t0:chord(x-integrate([t0],v,DRAG)[0][0])-deg,0,t*.40)
def change(v,ray,deg):
    # On a fixed ray bundle, take the smallest-magnitude solution in either direction.
    vals=[]
    for sign in [1.,-1.]:
        g=lambda s:flight(v+sign*s*ray)[0]-deg
        if g(1.2)>0:
            vals.append(sign*brentq(g,0.,1.2))
    lam=min(vals,key=abs)
    assert abs(flight(v+lam*ray)[0]-deg)<1.e-7
    return lam
def aux(x,y,A,deg):
    # Rotate the calibrated camera rigidly around the vertical through y.
    t=-np.deg2rad(deg);c,s=np.cos(t),np.sin(t)
    return project((x-y)@np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])+y,A)
def write(filename,items):
    with open(BASE/'scope'/filename,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0].keys());w.writeheader();w.writerows(items)
def score(g,sig=.25,time=5,deg=15):
    p=np.array([d['primary_norm']/sig for d in g])
    u=np.array([d['onset_ms']/time for d in g])
    v=np.array([d['view'+str(deg)]/sig for d in g])
    codes=['primary','time','view','select','both']
    delta=[p,np.hypot(p,u),np.hypot(p,v),np.hypot(p,np.maximum(u,v)),np.sqrt(p*p+u*u+v*v)]
    return {k:ndtr(-z/2)for k,z in zip(codes,delta)}, (u>=v).mean()
def build():
    speed=brentq(lambda u:apex(u)[0]-29,.01,3.)
    raw=[]
    for i,cam in enumerate(CAMERAS):
        A=camera(i)
        P=np.array([0,1.52 if A.end=='far' else -1.52,.50])
        ray=(P-A.C)/np.linalg.norm(P-A.C)
        for deg in range(0,360,15):
            a=np.deg2rad(deg);v=np.array([speed*np.cos(a),speed*np.sin(a),VZ])
            x=P+integrate(TS,v,DRAG)[0]
            pix0=project(x,A)
            for kind,target in [('time',29),('depth',31),('mixed',30)]:
                lam=0. if kind=='time' else change(v,ray,target)
                u=v+lam*ray
                dt=slide(u,31)
                theta,t,delta=flight(u)
                rel=integrate([dt],u,DRAG)[0][0]
                assert dt<TS[0] and abs(chord(delta-rel)-31)<1e-6 and delta[2]-rel[2]>.16
                z=P+integrate(TS,u,DRAG)[0]
                pix1=project(z,A)
                assert np.all(np.minimum(pix0,pix1)>0) and np.all(np.maximum(pix0,pix1)<(2*A.K[:2,2]+1))
                d=np.linalg.norm(pix1-pix0)
                obs=dict(cid=cam,az=deg,kind=kind,vx=v[0],vy=v[1],vz=v[2],lam=lam,onset_ms=dt*1000,
                         horizontal_height_m=delta[2]-rel[2],primary_norm=d,primary_rms=d/np.sqrt(len(TS)))
                for phi in ANGLES:
                    pp=aux(np.stack((x[5],z[5])),P,A,phi)
                    assert np.all(pp>0) and np.all(pp<2*A.K[:2,2]+1)
                    obs['view'+str(phi)]=np.linalg.norm(pp[0]-pp[1])
                raw.append(obs)
    write('twins.csv',raw)
    rows=[];mc=[]
    for kind in ('time','depth','mixed','all'):
        g=[q for q in raw if kind=='all' or q['kind']==kind]
        for phi in ANGLES:
            for sig in (.15,.25,.50,1.):
                for st in (2,5,10,20):
                    err,frac=score(g,sig,st,phi)
                    row=dict(kind=kind,n=len(g),yaw=phi,sigma_px=sig,sigma_ms=st,time_share=frac,**{k:100*float(x.mean())for k,x in err.items()})
                    rows.append(row)
                    if phi==15 and sig==.25 and st==5:
                        print(kind,[round(row[x],5) for x in ['time_share','primary','time','view','select','both']])
                        print('lambdas',max(abs(r['lam'])for r in g),'dt',max(r['onset_ms']for r in g),'rms',np.percentile([r['primary_rms']for r in g],[0,50,100]))
        # Actual 24-coordinate noisy observations and the two optional sensors.
        if kind=='all':continue
        rng=np.random.default_rng(6811)
        for ix,r in enumerate(g):
            A=camera(CAMERAS.index(r['cid']))
            p=np.array([0,1.52 if A.end=='far' else -1.52,.5])
            ray=(p-A.C)/np.linalg.norm(p-A.C)
            vv=np.array([r[q]for q in ('vx','vy','vz')])
            curves=np.array([p+integrate(TS,vect,DRAG)[0] for vect in [vv,vv+r['lam']*ray]])
            delta=(project(curves[1],A)-project(curves[0],A)).ravel()/.25
            side=np.diff(aux(curves[:,5],p,A,15),axis=0).ravel()/.25
            on=r['onset_ms']/5
            labels=np.r_[np.ones(2048),-np.ones(2048)]
            add=np.array([on,0]) if abs(on)>=np.linalg.norm(side) else side
            h=np.r_[delta,add]
            X=rng.normal(size=(len(labels),len(h)))+labels[:,None]*h[None]/2
            error=((X*h).sum(1)*labels<0).mean()
            mc.append(dict(cid=r['cid'],az=r['az'],kind=kind,n=len(labels),empirical=error,analytic=ndtr(-np.linalg.norm(h)/2)))
    print('MC',np.mean([r['empirical']for r in mc]),'expected',np.mean([r['analytic']for r in mc]))
    write('observation_policy.csv',rows);write('check_mc.csv',mc)
if __name__=='__main__':build()
