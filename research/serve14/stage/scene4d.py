"""Reconstruct a camera-registered view of the 32 RGB-D time slices.
Track positions are constrained by the 14 localized point-cloud rays.
Absolute depth is tied to the contact region of the OpenD4RT cloud.
"""
import numpy as np, cv2, json
from pathlib import Path
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
P=Path(__file__).resolve().parent
D=P.parent; S=D.parent; OUT=S.parents[1]/'outputs'/'serve4b_4d'
OUT.mkdir(exist_ok=True)
m=np.load(D/'motion_e.npz')
src=np.load(D/'model'/'e_surface.npz')
mxyz=src['xyz']
fr=src['frames']; j=m['qi'];raw=m['uv']
info=json.loads((D/'one'/'input.json').read_text('utf8'))
n=np.array([row['step'] for row in info['observations']])
assert np.array_equal(fr[j],[row['frame'] for row in info['observations']])
assert np.max(abs(raw-[row['uv_px'] for row in info['observations']]))<1e-6
c=np.load(S/'cal/cameras.npz')
K=c['K'][17];R=c['R'][17];A=c['from0'][17]@c['to0'][fr]
T=np.linalg.inv(K)@A
r=info['release_step']
up=R[:,2];F=np.array(info['output_forward_world'])
W=R@np.column_stack((np.cross(F,[0,0,1]),F,[0,0,1]))
h,w=mxyz.shape[1:3];xy=src['box'][:2];wh=src['box'][2:]-xy
uv=((np.mgrid[0:h,0:w][::-1].transpose(1,2,0)/[w-1,h-1])*255+.5)*wh/256+xy-.5
def pixels(p):
 v=p@K.T
 return v[...,:2]/v[...,2:]
def normalized(p):return p/p[...,2:]
# Backproject the actual 14 source queries along their calibrated camera rays.
coords=m['quv']*[w-1,h-1]
measured=np.array([map_coordinates(mxyz[i,:,:,2],[[y],[x]],order=1)[0] for i,(x,y) in zip(j,coords)])
ray=normalized(np.einsum('nij,nj->ni',T[j],np.c_[raw,np.ones(len(j))]))
query=ray*measured[:,None]
target=pixels(query)
assert len(target)==14
def curve(x,t):
 a=np.asarray(t)[...,None]
 return np.r_[x[:2],1.]+a*x[2:5]-.5*a*a*x[5]*up
def residual(x):return (pixels(curve(x,n))-target).ravel()
a,b,o=np.polyfit(n,normalized(query),2)
sol=least_squares(residual,np.r_[o[:2],b,-2*a@up],jac='cs',x_scale='jac',xtol=1.e-13,ftol=1.e-13,gtol=1.e-13)
# The primary solve uses the measured palm contact pivot in native model
# coordinates and an independently fitted foreground registration. The
# ray-only solve above is retained as a numerical cross-check on the angle.
import sys
sys.path.insert(0,str(P/'audit'))
from solve_in_cloud import solve as in_cloud
native=in_cloud()
scale=native['scale']; C=native['origin']
pos0=(native['anchor']-C-native['velocity_at_release']*r+.5*native['acceleration']*r*r)/scale
velocity0=(native['velocity_at_release']-native['acceleration']*r)/scale
x=np.r_[pos0[:2],velocity0,-native['acceleration']@up/scale]
assert abs(pos0[2]-1)<1e-7 and np.max(abs(x-sol.x))<1e-7

apex=(x[2:5]@up)/x[5]
start=curve(x,r)
rise=(curve(x,apex)-start)@up
def xyz(cam):return ((cam-start)@W)/rise
def at(t):return xyz(curve(x,t))
peak=at(apex);ang=np.degrees(np.arctan2(np.linalg.norm(peak[:2]),peak[2]))
anchors=at(n)
steps=np.unique(np.r_[np.linspace(r,n[-1],321),n,apex])
path=at(steps)
print('path',path.shape,'angle',ang,'apex',apex,'RMS',np.sqrt(np.mean(np.sum(residual(x).reshape(-1,2)**2,axis=1))),flush=True)
# Preserve point depths in native model space, correct lateral coordinates
# along the stabilized source rays before the global change of scale.
dzero=native['anchor'][2]
alpha=1/scale
assert abs(ang-native["angle_deg"])<1e-6
def depth(z):return (z-C[2])/scale
# Registered query observations retain their real pixels, with along-ray depth
# from the flight model. Retain both measured Z and corrected Z for audit.
observed=xyz(ray*curve(x,n)[:,2,None])
def render_data():
 xyzs=[];colors=[];masks=[]
 hom=np.dstack([uv,np.ones((h,w))])
 for k,frame in enumerate(fr):
  rays=normalized(hom@T[k].T)
  z=depth(mxyz[k,:,:,2].astype(float))
  mask=np.zeros((h,w),bool)
  if k in j:
   # Localize the small white return in the measured footprint. Re-assign
   # its depth alone, preserving UV and colour. Leave surrounding scene intact.
   i=int(np.where(k==j)[0][0])
   mask=np.linalg.norm(uv-raw[i],axis=-1)<=3.2
   z[mask]=curve(x,n[i])[2]
  points=xyz(rays*z[:,:,None])
  assert np.isfinite(points).all()
  xyzs.append(points.astype('f4'))
  im=cv2.imread(str(S/'frames'/f'{frame:03}.png'))[:,:,::-1]
  colors.append(cv2.remap(im,uv.astype('f4'),None,cv2.INTER_LINEAR))
  masks.append(mask)
 assert np.allclose(pixels((observed*rise@W.T)+start),target,atol=1e-6)
 np.savez(P/'scene.npz',xyz=np.stack(xyzs),rgb=np.stack(colors),frames=fr,anchors=anchors,observed=observed,path=path,steps=steps,peak=peak,mask=np.stack(masks),query=j,raw=raw,stabilized=target,depth_measured=measured,depth_corrected=curve(x,n)[:,2],n=n,r=r,apex=apex,params=x,up=up,basis=W,start=start,rise=rise,reference_K=K,angle=ang,native_origin=C,native_release=native["anchor"],native_scale=scale,depth_scale=alpha,depth_zero=dzero)
if __name__=='__main__':render_data()
