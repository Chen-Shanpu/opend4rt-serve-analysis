"""Three-dimensional D4RT queries. Reuse the stored selection weights and the same camera-axis registration as the original run. The trajectory never supplies point coordinates."""
from pathlib import Path
import numpy as np, cv2 as cv, sys, json
here=Path(__file__).resolve().parent
V=here.parent/'TTR_endline_v5'
def reconstruct(case):
 sys.path.insert(0,str(V))
 import align4
 track=np.load(V/f'tracks/{case}.npz')
 state=np.load(V/f'clouds/{case}.npz')
 x=json.loads((V/f'cases/{case}.json').read_text(encoding='utf-8'))
 z=np.load(V/f'raw/{case}.npz')
 A=align4.Align(x,z)
 q=z['qi']
 raw=z['ball'][:,:,q,:].astype('float64')
 # Source frame x tap x target frame. Register individual XYZ, without collapsing the taps.
 img=A.xyz_direction(raw[...,:3])
 dep=A.depth(raw[...,2],q[None,None,:])
 np.testing.assert_allclose(dep,track['registered_depth_m'],atol=1e-5)
 rays=np.concatenate([img,np.ones_like(img[...,:1])],-1)
 p=A.world(rays*dep[...,None]);w=track['weights']
 np.testing.assert_allclose(w.sum((0,1)),1,atol=1e-6)
 np.testing.assert_allclose(np.sum(w[...,None]*p,(0,1)),track['network_centroid'],atol=1e-6)
 # The run estimated one constant axial nuisance parameter per serve, shared by all target frames.
 delta=state['registered']-state['points']
 assert np.ptp(np.linalg.norm(delta,axis=1))<.0001
 targets=state['point_frames']
 np.testing.assert_equal(z['frames'][q],targets)
 return dict(unregistered_xyz=p,xyz=p+delta,weights=w,offset=delta,centers=state['registered'],frames=targets,step=state['step_ids'],apex_step=state['apex_step'],uv=x['uv'],taps=A.uv(z['ball_norm']),K=A.K,T=A.T,R=A.R)
def pt(x):return tuple(map(int,np.rint(x)))
def ease(x):
 s=min(1,max(0,x));return s*s*(3-2*s)
class BallCloud:
 def __init__(self,case):
  self.case=case
  path=here/f'ball_{case}.npz'
  if not path.is_file():np.savez_compressed(path,**reconstruct(case))
  self.d=dict(np.load(path))
  self.st=self.d['step']; self.n=int(sum(self.st<=float(self.d['apex_step'])))
  self.ac=[]
  for i in range(self.n):
   w=self.d['weights'][:,:,i].ravel()
   ids=np.flatnonzero(w>0)
   ids=ids[np.argsort(w[ids])]
   self.ac.append((self.d['xyz'][:,:,i,:].reshape(-1,3)[ids],w[ids]/w[ids].max()))
 def draw(self,im,P,D,step,ball,t,hero=False,showfit=True):
  # The orange samples are sparse observations. The small blue pointer belongs only to the fitted curve.
  fade=1-ease((t-(10.22 if hero else 2.8))/(.62 if hero else .42))*.68
  original=im.copy() if fade<1 else None
  rad=3.30 if hero else 2.65
  for idx,(xyz,weights) in enumerate(self.ac):
   dt=step-self.st[idx]
   if dt<0:continue
   strength=(.78+.22*max(0,1-dt/2.3))
   for pp,power in zip(P(xyz),weights):
    x,y=pt(pp)
    if x<0 or y<0 or x>=im.shape[1] or y>=im.shape[0]:continue
    alpha=strength*(.46+.54*power**.33)
    color=tuple(int(l*alpha+(1-alpha)*b) for l,b in zip((34,88,194),(255,255,255)))
    r=max(1,round(rad*(.46+.65*power**.33)))
    cv.circle(im,(x,y),r+1,(255,255,255),-1,cv.LINE_AA)
    cv.circle(im,(x,y),r,color,-1,cv.LINE_AA)
  if original is not None:cv.addWeighted(im,fade,original,1.-fade,0,im)
  if ball is not None and showfit:
   px=pt(P(ball));r=max(5,round(min(12,D*.010)))
   cv.circle(im,px,r+1,(255,255,255),-1,cv.LINE_AA)
   cv.circle(im,px,r,(128,86,34),2,cv.LINE_AA)
   cv.circle(im,px,3,(128,86,34),-1,cv.LINE_AA)
if __name__=='__main__':
 for k in ['I11','I13','602895134','605123610','603353676','603250915']:
  b=BallCloud(k);print(k,b.d['frames'][:b.n],sum(len(x[0]) for x in b.ac),flush=True)

