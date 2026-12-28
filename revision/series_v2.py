"""Additional registered cases. Run from the project root with --render for the film."""
from range_points import BallCloud
import json, subprocess, sys
from pathlib import Path
from functools import lru_cache
import cv2 as cv, numpy as np

cv.setNumThreads(2)
out=Path(__file__).resolve().parent
V=out.parent/'research/TTR_endline_v5'
out=out/'scene'
out.mkdir(exist_ok=True)
name = sys.argv[1]
case,player,az0,zoom,dx = {
 'C1':('605123610',4,1.,1320.,.23),
 'C2':('603250915',1,-5.,1440.,-.207),
 'C3':('602895134',2,9.,1180.,.18),
 'C4':('603353676',1,8.,1270.,-.16),
 'M2':('I13',2,3.,1000.,.345),
}[name]
C=dict(np.load(V/f'clouds/{case}.npz'))
BC=BallCloud(case)
M=json.loads((V/f'cases/{case}.json').read_text('utf8'))
K,R,T=[np.array(M[k]) for k in ('K','R','T')]
crop=np.load(V/f'raw/{case}.npz')['crop']
B=V.parents[1]/'revision'
frames=np.load(B/f'texture_{name}.npz')['bgr']
# Only colour comes from the input panels of the previous rendered video.
# Scene geometry, segmentation and the gestures come from the original point data.
C['rgb']=np.stack([cv.resize(fr,(128,64),interpolation=cv.INTER_AREA).reshape(-1,3)[:,::-1] for fr in frames])
W,H=1260,900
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
def blur(a,s):return cv.GaussianBlur(a,(0,0),s)
meta={'frames':C['frames']}
palm=json.loads((V/'palm4.json').read_text('utf8'))[case]
exposure=min(palm,key=lambda rec:abs(rec['step']-float(C['release_step'])))
fi=int(exposure['frame']-C['frames'][0])
assert meta['frames'][fi]==exposure['frame']
contact=dict(np.load(V/f'contact/{case}.npz'))
assert fi in contact['frame_index']
# Hand silhouettes traced in the closest native exposure. Only these source
# pixels and the viewer hand-depth layer are used for the extended hand masks.
hands={
 'C1':[(67,87),(74,84),(78,83),(85,88),(87,80),(95,87),(98,97),(113,105),(135,113),(142,110),(148,120),(141,126),(128,124),(96,106),(82,101),(72,94)],
 'C2':[(71,109),(79,99),(118,87),(123,78),(129,78),(146,71),(151,74),(134,84),(129,92),(116,97),(79,111)],
 'C3':[(100,90),(106,95),(110,97),(117,98),(143,118),(152,121),(161,110),(171,120),(156,135),(147,135),(133,128),(117,110),(105,105)],
 'C4':[(49,60),(56,59),(86,59),(96,53),(100,55),(99,62),(92,65),(57,68),(46,67)],
 'M2':[(39,42),(46,43),(50,48),(63,55),(72,55),(73,61),(61,60),(50,54),(43,48)]}
@lru_cache(None)
def source_player():
 from scipy.spatial import cKDTree
 i=fi
 pose=(C['person_id'][i]==player)
 # Start in the source image and keep only this server.
 raw=cv.resize(frames[i],(512,256),interpolation=cv.INTER_CUBIC)
 native_bgr=frames[i]
 # Auxiliary hand-mask coordinates in the recovered source panels. Never used in the solve.
 palm_local=np.asarray(exposure['palm'])-crop[:2]
 hand_origin=palm_local-np.array({'C1':(82,92),'C2':(130,87),'C3':(107,96),'C4':(92,60),'M2':(45,46)}[name])

 # Densify by projecting subpixel native colours onto the recorded depth field.
 ij=np.mgrid[0:256:.5,0:512:.5][::-1].transpose(1,2,0).astype('float32').copy()
 ij+=rng.uniform(-.236,.236,ij.shape).astype('float32')-.25
 coords=(ij+.5)*(crop[2:]-crop[:2])/[512,256]+crop[:2]-.5
 pix=(coords-crop[:2]).astype('float32')
 handmask=np.zeros(native_bgr.shape[:2],np.uint8)
 cv.fillPoly(handmask,[(np.asarray(hands[name])+hand_origin).astype(np.int32)],1)
 hand=cv.remap(handmask,pix,None,cv.INTER_NEAREST,borderMode=cv.BORDER_CONSTANT)>0
 body=remap(cv.resize(pose.reshape(64,128).astype('float32'),(512,256)),ij)>.46
 rgb=remap(raw,ij)
 native_rgb=remap(native_bgr,pix)
 inside=(pix[:,:,0]>=1)&(pix[:,:,0]<native_bgr.shape[1]-2)&(pix[:,:,1]>=1)&(pix[:,:,1]<native_bgr.shape[0]-2)
 rgb[inside]=native_rgb[inside]
 pix=pix-hand_origin
 b,g,r=rgb.astype('float32').transpose(2,0,1)
 court=(b>115)&(b-r>65)&(g>90) if name=='M2' else (g-r>28)&(g-b>15)&(g>76)
 mask=(body|hand)&(~court)
 if name=='C2':
  # Restore the visible dark red rubber of the paddle beside the face.
  paddle=(pix[:,:,0]>49)&(pix[:,:,0]<84)&(pix[:,:,1]>76)&(pix[:,:,1]<112)&(r>46)&(r>2.2*g)&(r>1.65*b)
  mask|=paddle
 if name=='C3':
  mask=cv.morphologyEx(mask.astype('uint8'),cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(13,13))).astype(bool)
 if name=='C1':
  mask&=~((pix[:,:,0]>81)&(pix[:,:,0]<117)&(pix[:,:,1]>86)&(pix[:,:,1]<110)&(b>169)&(g>183)&(r>176)&(r-g<25))
  mask&=~((pix[:,:,0]<127)&(pix[:,:,1]>132))
  mask&=~((pix[:,:,0]>101)&(pix[:,:,0]<118)&(pix[:,:,1]<103)&(pix[:,:,1]>86))
 if name=='M2':
  mask&=~((ij[:,:,0]>326)&(ij[:,:,0]<342)&(ij[:,:,1]>159))
 p=coords[mask]
 indices=np.flatnonzero(pose)
 cloud=C['scene'][i,indices].astype(float)
 def project_cam(X):
  uvw=(X@R.T+T)@K.T
  return uvw[:,:2]/uvw[:,2:],uvw[:,2]
 def smooth(points,k=6):
  q,z=project_cam(points)
  dist,ids=cKDTree(q).query(p,k=min(k,len(q)))
  w=1./(dist**2+23)
  return np.sum(w*z[ids],axis=1)/np.sum(w,axis=1),dist[:,0]
 z,dd=smooth(cloud,12)
 # contact/*.npz is the archive's optional viewer layer. It preserves the
 # camera rays and uses a release-depth prior. It is never used for fitting.
 local=contact['xyz'][contact['frame_index']==i].astype(float)
 zhand,dist=smooth(local,5)
 blend=ease((29-dist)/19)
 # Restrict the arm prior to the hand and forearm, so no other part of
 # the server adopts forearm depth when those regions overlap in the image.
 blend*=blur(cv.dilate(hand.astype('float32'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(23,23))),4.)[mask].clip(0,.75)/.75
 z=mix(z,zhand,blend)
 # Continuous interpolation at the contact-mask boundary, on the original
 # image rays; no additional pixels are generated at the trajectory.
 dep=np.zeros(mask.shape,np.float32)
 dep[mask]=z
 z=blur(dep,4.)[mask]/np.maximum(1e-6,blur(mask.astype('float32'),4.)[mask])
 rd=np.c_[p,np.ones(len(p))]@np.linalg.inv(K).T
 xyz=(rd*z[:,None]-T)@R
 color=(rgb[mask].astype(float)+[5,5,4])*rng.uniform(.79,1.28,(len(p),1))
 return xyz,np.clip(color,1,255).astype('uint8')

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
yaw=np.arctan(delta[1]/delta[0])*180/np.pi
# All guides and splats use the same world-space projection. The camera
# arrives perpendicular to the fitted vertical plane at the angle freeze.
midaz={'C1':-4., 'C2':-22., 'C3':-12., 'C4':-22., 'M2':-24.}[name]
launch=7.5/30
top=64.5/30
settled=96/30
def camera(t):
 f=ease(t/3.14)
 peak=ease(t/1.47)
 final=ease((t-1.47)/(3.14-1.47))
 az=mix(az0,midaz,peak)+(yaw-midaz)*final
 peak_pitch={'C1':28.,'C2':28.,'C3':33.,'C4':26.,'M2':33.}[name]
 el=14.+(peak_pitch-14)*ease((t-.1)/1.53)-peak_pitch*ease((t-1.63)/1.51)
 a,e=np.deg2rad([az,el])
 right=np.array([np.cos(a),np.sin(a),0])
 up=np.array([-np.sin(a)*np.sin(e),np.cos(a)*np.sin(e),np.cos(e)])
 basis=np.stack([right,-up,np.cross(right,up)],axis=1)
 # Slightly wider field of view on the oblique passage, then orthographic.
 tilt=ease((t-.25)/1.35)*(1-final)
 # The server is held at the nearest actual exposure, the toss traverses
 # the observed flight above that single pose. Leave room for the table rim.
 zoom,endx,endy={
  'C1':(834.,329.,334.),
  'C2':(885.,905.,349.),
  'C3':(880.,338.,418.),
  'C4':(936.,906.,452.),
  'M2':(761.,286.,329.),
 }[name]
 D=mix(690. if name=='C1' else 467.,zoom,ease(t/2.86))
 start=release+delta*.5+right*dx*1.17-up*.205
 finish=release+right*((W/2-endx)/zoom)+up*((endy-H/2)/zoom)
 aim=mix(start,finish,f)
 if name=='C1':
  # The native lower torso is occluded by the table. Frame the crop so that
  # the missing backs of the legs never emerge above the rim as the view turns.
  aim+=up*((.177+.126*ease(t/1.32))*(1.-ease((t-1.41)/1.14)))
 invdist=.03*(1-f)+.16*tilt
 def project(x):
  q=(np.asarray(x)-aim)@basis
  return q[...,:2]*D/(1-q[...,2:3]*invdist)+[W/2,H/2]
 return project,D

def spatial_guides(im,P,t,ball):
 # Ten-centimetre intersections in the coordinate frame of the table,
 # translated to the height of the hand at release. No change to the fit.
 strength=ease((t-.12)/.54)*(1-ease((t-2.39)/.51))
 if strength<=0:return
 layer=im.copy()
 stride=.1
 for j in range(-3,4):
  v=j*stride
  for a in [0,1]:
   xyz=np.repeat(release[None,:],2,axis=0)
   xyz[:,a]+=[-.3,.3]
   xyz[:,1-a]+=v
   col=(174,154,138) if j==0 else (210,193,174)
   line(layer,P(xyz),col,1)
 for axis in [[.325,0,0],[0,.325,0],[0,0,delta[2]+.06]]:
  ends=P([release,release+axis])
  d=np.linalg.norm(ends[0]-ends[1])
  cv.arrowedLine(layer,pt(ends[0]),pt(ends[1]),(164,142,119),2,cv.LINE_AA,tipLength=12/max(1,d))
 shadow=ball.copy();shadow[2]=release[2]
 pts=P([release,shadow,ball])
 if np.linalg.norm(pts[1]-pts[0])>6:
  line(layer,pts[:2],(146,119,85),3)
  ring=np.linspace(0,np.pi*2,48)
  line(layer,P(shadow+.016*np.stack([np.cos(ring),np.sin(ring),np.zeros_like(ring)],axis=1)),ocean,2)
  cv.circle(layer,pt(pts[1]),4,ocean,-1,cv.LINE_AA)
  tail,tip=pts[1:]
  n=max(2,int(np.linalg.norm(tip-tail)/14.))
  for i in range(n):
   line(layer,np.vstack([mix(tail,tip,i/n),mix(tail,tip,(i+.48)/n)]),(173,151,121),2)
 cv.addWeighted(layer,strength*.82,im,1.-strength*.82,0,im)

def shot(t,report=False):
 im=np.full((H,W,3),bg,np.uint8)
 P,D=camera(t)
 step=mix(C['release_step'],C['apex_step'],sat((t-launch)/(top-launch)))
 def actor(label):
  xyz,clr=source_player()
  points=P(xyz)
  splat(im,points,(clr*.20+203).astype('uint8'),max(2,int(round(.0048*D))))
  splat(im,points,clr,max(1,int(round(.00254*D))))
 if M['server_end']=='far':actor(player)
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
 if M['server_end']=='near':actor(player)
 if t>=launch:
  path=C['path'][C['path_step']<step]
  ball=np.array([np.interp(step,C['path_step'],d) for d in C['path'].T])
  spatial_guides(im,P,t,ball)
  p=P(np.vstack([path,ball]))
  if len(p)>1:
   line(im,p,(251,253,255),6);line(im,p,ocean,3)
  cv.circle(im,pt(P(release)),7,ocean,-1,cv.LINE_AA)
  s=ease((t-2.74)/.44)
  if s>0:
   v=release+np.array([0,0,delta[2]])
   for u in np.arange(0,1,.042):
    if u+.021>s:break
    line(im,P([mix(release,v,u),mix(release,v,u+.021)]),(158,133,110),2)
   line(im,P([release,mix(release,apex,s)]),ink_blue,3)
   a=np.linspace(0,np.deg2rad(C['angle'])*s,80)
   plane=delta.copy();plane[2]=0;plane/=np.linalg.norm(plane)
   arc=release+delta[2]*.43*(np.sin(a)[:,None]*plane+np.cos(a)[:,None]*[0,0,1])
   line(im,P(arc),ink_blue,3)
   cv.circle(im,pt(P(release)),7,ink_blue,-1,cv.LINE_AA)
  BC.draw(im,P,D,step,ball,t)
 if report: print(name,t,P([release,apex]),flush=True)
 return im
if __name__=='__main__':
 if '--render' in sys.argv:
  cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','1260x900','-framerate','30','-i','pipe:0','-an','-c:v','libx264','-threads','5','-preset','fast','-crf','15','-vf','scale=flags=accurate_rnd+full_chroma_int','-pix_fmt','yuv420p','-movflags','+faststart',str(out/(name+'.mp4'))]
  with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
   for i in range(120):
    if i<=96:frame=shot(i/30)
    proc.stdin.write(frame.tobytes())
   proc.stdin.close()
   if proc.wait()!=0:raise SystemExit('Encoding failed.')
 else:
  samples=[]
  for t in [.3,1.5,2.28,3.3]:
   im=shot(t,True)
   samples.append(cv.resize(im,(378,270),interpolation=cv.INTER_AREA))
  cv.imwrite(str(out/(name+'.jpg')),np.hstack(samples))
