from inspectcloud import *
out=D.parents[1]/'outputs'/'serve4b_4d'
def arr(key):return dat[key].astype('f8')
apex,r=float(dat['apex']),float(dat['r'])
peak,ns=arr('peak'),arr('n')
N=arr('query').astype(int)
steps,obs=arr('steps'),arr('observed')
frames=arr('frames').astype(int)
angle=float(dat['angle'])
yaw=math.degrees(math.atan2(peak[1],peak[0]))
hor=np.linalg.norm(peak[:2])
zero=np.zeros(3); Z=np.array([0,0,1.])
params=dat['params']
def at(t):
 v=A(t)[...,None]
 return ((np.r_[params[:2],1.]+v*params[2:5]-.5*v*v*params[5]*dat['up']-dat['start'])@dat['basis'])/dat['rise']
assert np.allclose(at(steps),dat['path'])
def transform(i,scale,cam):
 return lambda pt:cam(pt)
class Lens:
 def __init__(self,ang,tilt,px,cx,cy):
  self.R=gl.f.look(ang-90,tilt)
  self.scale=px
  self.center=A([cx,cy])
  self.eye=self.R[2]*24
  E=np.eye(4)
  E[:3,:3]=self.R
  E[:3,3]=-self.R@self.eye
  K=np.array([[px/960,0,0,cx/960-1],[0,-px/540,0,1-cy/540],[0,0,-2/52,-1],[0,0,0,1]])
  self.M=K@E
 def __call__(self,v):return self.center+self.scale*(A(v)@self.R[:2].T)
@lru_cache(40)
def branch(k,res=2):
 # Interpolate neighbours only in continuous patches of the visible surface.
 p=x[k,4:-2,67:410];c=color0[k,4:-2,67:410]
 if res>1:
  h,w=p.shape[:2]; hh,ww=res*(h-1)+1,res*(w-1)+1
  v,u=np.mgrid[:hh,:ww].astype('f4')/res
  b=cv2.remap(p,u,v,cv2.INTER_LINEAR)
  rgb=cv2.remap(c,u,v,cv2.INTER_LINEAR)
  mz=cv2.remap(p[:,:,1],u,v,cv2.INTER_NEAREST)
  z=cv2.remap(p[:,:,1]**2,u,v,cv2.INTER_LINEAR)
  valid=(z-b[:,:,1]**2<.0064)&(np.abs(mz-b[:,:,1])<.11)
  p=b[valid];c=rgb[valid]
 else:p=p.reshape(-1,3);c=c.reshape(-1,3)
 keep=(np.abs(p[:,1]-.5)<9)&(np.abs(p[:,0]-.4)<5.6)&(np.abs(p[:,2]+.2)<3.8)
 p=p[keep];c=c[keep]
 xx,yy,zz=p.T
 # Soft world-space focus cone; all the weights are on the original RGB.
 tight=(1-ramp(np.abs(xx-1.25),1.48,2.09))*(1-ramp(np.abs(yy-.48),.91,2.12))*(1-ramp(np.abs(zz+.08),1.05,2.43))
 wide=(1-ramp(np.abs(xx-.58),2.82,5.55))*(1-ramp(np.abs(yy-.5),2.15,9.))*(1-ramp(np.abs(zz+.13),1.59,3.38))
 return p,c,tight,wide
def base(i,cam,focus=1,strength=.96,res=2,splat=1.25,edge=0):
 p,c,tight,wide=branch(i,res)
 v=(focus*tight+(1-focus)*wide)*strength
 if edge>0:
  u=cam(p)
  v*=1-edge*ramp(u[:,0],1050,1350)
 k=v>.02
 p=p[k];c=c[k];v=v[k]
 c=1-(1-c)*v[:,None]
 gl.begin(cam)
 g=gl.Geo(p,gl.Z,c)
 g.render(2,1.,1.,cam.scale*.0265*splat/res)
 g.release()
 return gl.finish()
def check(j):
 i,phi,el,scale,cx,cy,focus,opacity,res,splat=seq[j]
 cam=Lens(phi,el,scale,cx,cy)
 im=base(i,cam,focus,opacity,res,splat)
 stroke(im,cam(at(steps)),BLUE,6)
 for pt in cam(obs):point(im,pt,True,8)
 ring(im,cam(obs[i-8]),20)
 return im
seq=[
(8,0,5,200,773,588,.04,.93,2,1.25),(10,5,5,270,696,614,.33,.96,2,1.3),(12,9,7,350,669,681,.64,.97,2,1.22),
(14,12,8,410,677,755,.96,.99,2,1.19),(17,17,10,408,649,734,1,.99,2,1.38),(21,23,9,400,628,712,1,.93,2,1.21),
(8,33,7,451,557,753,1,.96,2,1.33),(11,47,6,458,517,733,1,.93,2,1.38),(14,55,6,445,507,780,1,.91,2,1.35),
(9,yaw,0,565,328,811,1,.74,2,1.22),(11,yaw,0,565,328,811,1,.6,2,1.25),(14,yaw,0,565,328,811,1,.6,2,1.18)]
if __name__=='__main__':preview(check,range(len(seq)),'d4/stage/variation')

