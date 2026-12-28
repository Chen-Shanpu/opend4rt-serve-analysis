"""I11 point-cloud orbit. Run from the project root with --render for the film."""
import json, subprocess, sys
from pathlib import Path
from functools import lru_cache
import cv2 as cv, numpy as np

cv.setNumThreads(2)
out=Path(__file__).resolve().parent
V=out.parent/'research/TTR_endline_v5'
out=out/'scene'
out.mkdir(exist_ok=True)
C=dict(np.load(V/'clouds/I11.npz'))
from range_points import BallCloud
BC=BallCloud('I11')
contact=np.load(V/'contact/I11.npz')
C['scene'][contact['frame_index'],contact['grid_index']]=contact['xyz']
M=json.loads((V/'cases/I11.json').read_text('utf8'))
K,R,T=[np.array(M[k]) for k in ('K','R','T')]
crop=np.load(V/'raw/I11.npz')['crop']
B=V.parents[1]/'revision'
frames=np.load(B/'texture_M1.npz')['bgr']
# Only colour comes from the input panels of the previous rendered video.
# Scene geometry, segmentation and the gestures come from the original point data.
C['rgb']=np.stack([cv.resize(fr,(128,64),interpolation=cv.INTER_AREA).reshape(-1,3)[:,::-1] for fr in frames])
W,H=1920,1080
bg=(255,255,255)
ocean=(128,86,34)
ink_blue=(58,40,19)
rng=np.random.default_rng(12345)
def pt(p): return tuple(np.rint(p).astype(int))
def sat(t):return np.clip(t,0.,1.)
def ease(t):
 t=sat(t);return t*t*(3-2*t)
def mix(a,b,s):return a+(b-a)*s
def remap(a,xy):return cv.remap(a,xy,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
def line(img,uv,col,w=1):cv.polylines(img,[np.rint(uv*16).astype('int32')],False,col,w,cv.LINE_AA,4)
# The points sample texture coordinates. Polar jitter avoids a visible grid in the zoom.
xy=np.mgrid[0:256,0:512][::-1].transpose(1,2,0).astype('float32').copy()
uv=xy+rng.uniform(-.325,.325,xy.shape).astype('float32')
rays=np.concatenate([(uv+.5)*(crop[2:]-crop[:2])/[512,256]+crop[:2]-.5,np.ones((256,512,1))],axis=2)@np.linalg.inv(K).T
noise3=np.random.default_rng(153).uniform(-.45,.45,(256,512,3,3))
grains=rng.uniform(.9,1.2,xy.shape[:2])
def blur(a,s):return cv.GaussianBlur(a,(0,0),s)
@lru_cache(None)
def photo(i):return cv.resize(frames[i],(512,256),interpolation=cv.INTER_CUBIC)
@lru_cache(None)
def moving(i,label):
 raw=photo(i)
 mask=(C['person_id'][i]==label).astype('float32').reshape(64,128)
 dep=(C['scene'][i]@R[2]+T[2]).astype('float32').reshape(64,128)
 # Normalized interpolation over the measured depth of each player separately.
 def expand(m):return cv.resize(m,(512,256),interpolation=cv.INTER_LINEAR)
 dep=expand(blur(dep*mask,.62)/np.maximum(1e-6,blur(mask,.62)))
 m=expand(mask)
 b,g,r=raw.astype('float32').transpose(2,0,1)
 court=(b>145)&(b-r>67)&(g>99)
 if label==1:
  x,y=xy.transpose(2,0,1)
  court|=(x>195)&(x<206)&(y<140)&(y>86)&(b>138)&(r>138)
  court|=(x>201)&(x<243)&(y<185)&(y>154)&(abs(b-r)<15)&(b>52)&(b<100)
 m=m*(~court)
 return np.dstack([raw.astype('float32'),m,dep])
@lru_cache(None)
def flow(i,j):
 a,b=[cv.cvtColor(photo(k),cv.COLOR_BGR2GRAY) for k in (i,j)]
 d=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
 d.setFinestScale(0)
 return d.calc(a,b,None)
def people(i,j,f,l):
 a,b=moving(i,l),moving(j,l)
 if f<=.001 or i==j: d=remap(a,uv)
 elif f>=.999:d=remap(b,uv)
 else:
  ab,ba=flow(i,j),flow(j,i)
  u=uv-remap(ab,uv-f*ab)*f
  v=uv-remap(ba,uv-(1-f)*ba)*(1-f)
  aa,bb=remap(a,u),remap(b,v)
  d=mix(aa,bb,f)
  wa,wb=aa[:,:,3]*(1-f),bb[:,:,3]*f
  d[:,:,4]=(wa*aa[:,:,4]+wb*bb[:,:,4])/np.maximum(.0001,wa+wb)
 m=(d[:,:,3]>.42)&(d[:,:,4]>35)
 d=d[m]
 # Three fibre samples per texture pixel, at subpixel ray positions.
 noise=noise3[m]
 noise[:,:,2]=0
 rd=rays[m,None,:]+noise*(crop[2]-crop[0])/512/K[0,0]
 xyz=(rd.reshape(-1,3)*np.repeat(d[:,4:5],3,axis=0)-T)@R
 shade=(d[:,:3]+[9,9,7])*grains[m,None]*1.07
 color=(shade[:,None,:]*(.90+.49*noise[:,:,:1])).reshape(-1,3).clip(0,255).astype('uint8')
 return xyz,color

# Register the central table samples to the regulation rectangle. Their colours
# come from the medians of visible tabletop observations at nearby positions.
def table():
 obs=[];cols=[]
 for i in range(2,17):
  m=C['surface_mask'][i]; q=C['scene'][i][m];col=C['rgb'][i][m,::-1]
  ok=(abs(q[:,2])<.018)&(col.max(1)<116)&(col.min(1)>35)&(np.ptp(col,axis=1)<33)
  obs.append(q[ok]);cols.append(col[ok])
 from scipy.spatial import cKDTree
 x,y=np.mgrid[-.7625:.7625:.008,-1.37:1.37:.008]
 q=np.stack([x.ravel(),y.ravel(),np.zeros(x.size)],axis=1)
 q[:,:2]+=rng.uniform(-.0038,.0038,(len(q),2))
 ix=cKDTree(np.vstack(obs)[:,:2]).query(q[:,:2],k=8)[1]
 c=np.median(np.vstack(cols)[ix],axis=1)
 c=(c*[1.1,1.04,1.0]+[10,7,4])*rng.uniform(.82,1.21,(len(q),1))
 return q,c.astype('uint8')
desk=table()
net=np.mgrid[-.91:.91:.009,0:.153:.009].reshape(2,-1).T
net=np.column_stack([net[:,0],np.zeros(len(net)),net[:,1]])
floor_x,floor_y=np.mgrid[-3.5:3.5:.023,-2.85:3.1:.023]
floor=np.column_stack([floor_x.ravel(),floor_y.ravel(),np.full(floor_x.size,-.76)])
floor[:,:2]+=rng.uniform(-.01,.01,(len(floor),2))
falloff=sat(1-(floor[:,0]/3.6)**2-(floor[:,1]/3.4)**2)
fcol=(bg-np.array([29,34,42])*falloff[:,None]*rng.uniform(.3,1.2,(len(floor),1))).astype('uint8')
def splat(img,coords,col,r=1):
 x,y=np.rint(coords).astype('int32').T
 valid=(x>=0)&(x<W)&(y>=0)&(y<H)
 if not valid.any():return
 x,y=x[valid],y[valid]
 l,h,t,b=max(0,x.min()-r),min(W,x.max()+r+1),max(0,y.min()-r),min(H,y.max()+r+1)
 im=img[t:b,l:h]
 if np.ndim(col)==2:col=col[valid]
 if r==0:im[y-t,x-l]=col;return
 arr=np.zeros_like(im);arr[y-t,x-l]=col
 if r==1:kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3))
 else: kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(r*2+1,r*2+1))
 arr=cv.dilate(arr,kernel)
 cv.copyTo(arr,arr[:,:,0],im)

release=C['release'];apex=C['apex']
delta=apex-release
yaw=np.arctan2(-delta[1],-delta[0])*180/np.pi
def camera(t):
 # Collapse from an oblique orthographic orbit into the true vertical plane only after the sweep.
 a0=ease(t/3.04)
 b0=ease((t-3.4)/2.20)
 orbit=ease((t-5.56)/2.19)
 u=ease((t-7.75)/2.52)
 az=-8*a0+20*b0+18*orbit+(yaw-30)*u
 el=19.21+1*a0+1*b0+14*orbit-35.21*u
 # Follow the same 3D fit through the official readout, then return to its vertical plane.
 swing=(np.sin(np.pi*sat((t-13.)/4.46))**2 if t>13. else 0.)
 az+=32*swing
 el+=16*swing
 a,e=np.deg2rad([az,el])
 right=np.array([np.cos(a),np.sin(a),0])
 up=np.array([-np.sin(a)*np.sin(e),np.cos(a)*np.sin(e),np.cos(e)])
 aim=mix(np.array([-.205,0.,-.03]),np.array([-.22,-1.48,.505]),ease(t/3.30))
 aim=mix(aim,np.array([-.23,-1.54,.575]),b0)
 aim=mix(aim,np.array([-.285,-1.54,.615]),u)
 D=398+315*a0+164*b0+54*orbit-31*u+48*swing
 offset=115*a0-115*u
 def project(x):
  q=(np.asarray(x)-aim)@np.stack([right,-up,np.cross(right,up)],axis=1)
  return q[...,:2]*D/(1-q[...,2:3]/38.)+[960-offset,540]
 return project,D
def construct(im,P,D,t,step):
 vis=ease((t-2.08)/.97)*(1-ease((t-9.45)/.75))
 if vis<=.001:return
 w=im.copy()
 origin=release.copy()
 def G(x,y):return origin+np.array([x,y,0])
 def ink(v,color,th=1):line(w,P(v),color,th)
 def dashed(a,b,clr,th=1,L=10):
  r=np.linalg.norm(P(a)-P(b))
  for k in np.arange(0,r,L*2): ink([mix(a,b,k/r),mix(a,b,min(1,(k+L)/r))],clr,th)
 blue=(157,133,111);ice=(131,105,78)
 wd=ease((t-2.16)/1.45)
 for i in range(-3,3):
  p=i*.10
  clr=(224,215,204) if i else (192,172,153)
  ink([G(p*wd,-.2*wd),G(p*wd,.2*wd)],clr,1)
 for i in range(-2,3):
  p=i*.1
  clr=(224,215,204) if i else (192,172,153)
  ink([G(-.3*wd,p*wd),G(.2*wd,p*wd)],clr,1)
 # In-world reference lines with 10 cm ticks.
 top=release+[0,0,.52*wd]
 ink([release,top],blue,2)
 for i in range(1,6):
  if i*.1>.52*wd:break
  q=release+[0,0,i*.1]
  ink([q+[-.007,0,0],q+[.007,0,0]],ice,2)
 for axis in (0,1,2):
  tip=release+np.eye(3)[axis]*[.30,.30,.52][axis]*wd
  A,B=P([release,tip])
  if np.linalg.norm(A-B)>48:
   cv.arrowedLine(w,pt(A),pt(B),blue,2,cv.LINE_AA,tipLength=12/np.linalg.norm(A-B))
   tip2=B+23*(B-A)/np.linalg.norm(B-A)+[-9,8]
   cv.putText(w,'XYZ'[axis],pt(tip2),cv.FONT_HERSHEY_SIMPLEX,.71,(120,97,72),2,cv.LINE_AA)
 if t>=2.20:
  q=np.array([np.interp(step,C['path_step'],d) for d in C['path'].T])
  base=q.copy();base[2]=origin[2]
  ink([origin,base],(170,142,120),1)
  dashed(q,base,(163,138,111),1,7)
  phi=np.linspace(0,2*np.pi,64)
  rad=.012
  ring=base+np.column_stack([rad*np.sin(phi),rad*np.cos(phi),np.zeros_like(phi)])
  ink(ring,ocean,2)
 cv.addWeighted(im,1-vis,w,vis,0,im)
def shot(t,report=False):
 im=np.full((H,W,3),bg,np.uint8)
 P,D=camera(t)
 # Variable frame cadence follows the archived observation steps.
 step=mix(C['release_step'],C['apex_step'],sat((t-2.)/3.5))
 timing=[0.,.81,1.52,2.,*list(2.+(C['step_ids'][:5]-C['release_step'])*3.5/(C['apex_step']-C['release_step']))]
 seq=[2,3,5,6,*list(C['point_frames'][:5]-16)]
 k=max(0,min(len(seq)-2,np.searchsorted(timing,min(t,5.5))-1))
 f=(min(t,5.5)-timing[k])/(timing[k+1]-timing[k])
 def actor(label):
  xyz,clr=people(6,6,0.,1) if label==1 and back else people(seq[k],seq[k+1],f,label)
  points=P(xyz)
  if label==2:
   clr=(clr*.90+22).astype('uint8')
  splat(im,points,(clr*.16+214).astype('uint8'),max(2,int(round(.0068*D))))
  splat(im,points,clr,max(2,int(round(.00405*D))))
 splat(im,P(floor),fcol,1)
 for z in np.arange(-2.5,2.51,.5):
  for p in ([[z,-2.6,-.76],[z,2.6,-.76]],[[-2.8,z,-.76],[2.8,z,-.76]]):
   line(im,P(p),(234,229,223))
 if t<2.95:
  pre=im.copy();actor(2)
  v=ease((t-1.3)/1.65)
  cv.addWeighted(im,1-v,pre,v,0.,im)
 # In-plane metric axes and net.
 x=.7625;y=1.37
 perimeter=[[-x,-y,0],[-x,y,0],[x,y,0],[x,-y,0],[-x,-y,0]]
 poly=P(perimeter)
 cv.fillConvexPoly(im,np.rint(poly).astype('int32'),(170,164,157))
 splat(im,P(desk[0]),desk[1],1)
 line(im,poly,(143,128,112),3)
 if cv.contourArea(poly.astype('float32'))>12000:line(im,poly,(236,234,232),1)
 line(im,P([[0,-y,0],[0,y,0]]),(223,216,214),2)
 splat(im,P(net),(109,94,75),1)
 line(im,P([[-.91,0,.1525],[.91,0,.1525]]),(117,104,87),2)
 for u in [-1,1]:line(im,P([[u*.91,0,-.02],[u*.91,0,.1525]]),(109,92,75),3)
 for q in [[1.05,0,0],[0,1.65,0],[0,0,.87]]:
  coords=P([[0,0,0],q])
  cv.arrowedLine(im,pt(coords[0]),pt(coords[1]),(176,153,131),1,cv.LINE_AA,tipLength=.026)
 # At the end of the orbit, return to the actual near-release exposure (F22).
 back=False
 dissolve=ease((t-8.42)/.66)
 if dissolve<=0.:actor(1)
 elif dissolve>=1.:back=True;actor(1)
 else:
  clean=im.copy();actor(1);before=im.copy();im=clean;back=True;actor(1)
  cv.addWeighted(before,1.-dissolve,im,dissolve,0.,im)
 seen=step
 # Hand, cloud and flight all advance on the same observation clock.
 construct(im,P,D,t,step)
 if t>=2.:
  path=C['path'][C['path_step']<step]
  ball=np.array([np.interp(step,C['path_step'],d) for d in C['path'].T])
  p=P(np.vstack([path,ball]))
  if len(p)>1:
   line(im,p,(251,253,255),6);line(im,p,ocean,4)
  if t>2.:cv.circle(im,pt(P(release)),5,ocean,-1,cv.LINE_AA)

  s=ease((t-10.06)/.57)
  if s>0:
   v=release+np.array([0,0,delta[2]])
   for u in np.arange(0,1,.042):
    if u+.021>s:break
    line(im,P([mix(release,v,u),mix(release,v,u+.021)]),(158,133,110),2)
   line(im,P([release,mix(release,apex,s)]),ink_blue,3)
   a=np.linspace(0,np.deg2rad(C['angle'])*s,80)
   plane=delta.copy();plane[2]=0;plane/=np.linalg.norm(plane)
   arc=release+.18*(np.sin(a)[:,None]*plane+np.cos(a)[:,None]*[0,0,1])
   line(im,P(arc),ink_blue,3)
   cv.circle(im,pt(P(release)),7,ink_blue,-1,cv.LINE_AA)
  BC.draw(im,P,D,seen,ball,10.90-.7*np.sin(np.pi*sat((t-13.)/4.46))**2 if t>13. else t,hero=True,showfit=t>=2.)
 if report:print(t,P([release,apex]),seq[k],seq[k+1],f,flush=True)
 return im
if __name__=='__main__':
 if '--orbit' in sys.argv:
  cmd=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','1920x1080','-framerate','30','-i','pipe:0','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','16','-vf','scale=flags=accurate_rnd+full_chroma_int','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'orbit.mp4')]
  with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
   for i in range(135):proc.stdin.write(shot(13.+i/30).tobytes())
   proc.stdin.close()
   if proc.wait()!=0:raise SystemExit('Encoding failed.')
 elif '--render' in sys.argv:
  cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','1920x1080','-framerate','30','-i','pipe:0','-an','-c:v','libx264','-threads','5','-preset','fast','-crf','15','-vf','scale=flags=accurate_rnd+full_chroma_int','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'hero.mp4')]
  with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
   for i in range(390):proc.stdin.write(shot(i/30).tobytes())
   proc.stdin.close()
   if proc.wait()!=0:raise SystemExit('Encoding failed.')
 else:
  samples=[]
  for t in [1.95,2.95,3.95,5.45,6.60,7.75,8.88,11.6]:
   im=shot(t,True)
   samples.append(cv.resize(im,(524,295),interpolation=cv.INTER_AREA))
   if t==11.6:cv.imwrite(str(out/'hold.jpg'),im)
  cv.imwrite(str(out/'contact.jpg'),np.vstack([np.hstack(samples[i:i+2]) for i in (0,2,4,6)]))
