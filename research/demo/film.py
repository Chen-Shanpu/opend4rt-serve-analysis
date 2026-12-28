"""TossScope motion master. Camera crops + measured reconstruction + reference broadcasts.
See README.md for the original footage and local render dependencies.
"""
import numpy as np, cv2, sys, math, functools, subprocess, os, time, json
from pathlib import Path
from types import SimpleNamespace
from PIL import Image, ImageFont, ImageDraw
from math import sin,cos,pi
B=Path(__file__).resolve().parent
ROOT=B.parents[1]
OUT=ROOT/'outputs/Serve3D'
F=Path('C:/Windows/Fonts')
W,H,FPS=1920,1080,30
cv2.setNumThreads(3)
def bgr(c): return tuple(bytes.fromhex(c)[::-1])
BG=bgr('FFFFFF');VOID=bgr('FFFFFF');FG=bgr('172935');M=bgr('225680');G=bgr('BC511D')
MUT=bgr('506578');RULE=bgr('CBD6E0');DIM=bgr('8298A9')
def lerp(a,b,t):return a*(1-t)+b*t
def tint(a,b,t):return tuple(int(lerp(x,y,t)) for x,y in zip(a,b))
def clip(t):return min(max(t,0),1)
def ease(t):
 t=clip(t)
 return t*t*(3-2*t)
def step(t,a,b):return ease((t-a)/(b-a))
def flow(t,a,b):
 t=clip((t-a)/(b-a));return t*t*t*(10+t*(-15+6*t))
def window(t,a,b,c,d):return step(t,a,b)*(1-step(t,c,d))
def mix(a,b,s):return cv2.addWeighted(a,1-s,b,s,0) if .0001<s<.9999 else (a if s<=.0001 else b)
def ci(p):return tuple(np.rint(p).astype(int).tolist())
def line(im,p,q,col,width=1):cv2.line(im,ci(p),ci(q),col,width,cv2.LINE_AA)
def curve(im,p,col,width=1):
 if len(p)>1:cv2.polylines(im,[np.rint(np.asarray(p)*16).astype(np.int32)],False,col,width,cv2.LINE_AA,4)
def dot(im,p,r,col,w=-1):cv2.circle(im,ci(p),max(1,round(r)),col,w,cv2.LINE_AA)
def fill(im,x,y,xx,yy,c):cv2.rectangle(im,ci([x,y]),ci([xx,yy]),c,-1)
@functools.lru_cache(80)
def font(name,size):
 nf={'num':'times.ttf','ital':'timesi.ttf','sb':'segoeuib.ttf','r':'segoeui.ttf','b':'seguisb.ttf','l':'segoeuil.ttf','n':'arial.ttf','nb':'arialbd.ttf','t':'seguiemj.ttf','c':'Noto Sans SC Medium (TrueType).otf','cc':'Noto Sans SC Bold (TrueType).otf','cn':'Noto Sans SC (TrueType).otf','m':'consola.ttf'}
 return ImageFont.truetype(str(F/nf[name]),size)
@functools.lru_cache(520)
def label(s,sz,face,col,sp):
 size=sz*2;f=font(face,size);pad=8
 w=round(f.getlength(s)+2*sp*(len(s)-1))
 im=Image.new('L',(w+2*pad,2*size+2*pad))
 d=ImageDraw.Draw(im);x=pad
 if sp:
  for ch in s:
   d.text((x,size+pad+3),ch,255,font=f,anchor='ls')
   x+=f.getlength(ch)+sp*2
 else:d.text((x,size+pad+3),s,255,font=f,anchor='ls')
 m=cv2.resize(np.array(im),((w+2*pad)//2,size+pad),interpolation=cv2.INTER_AREA)
 u,v,r,h=cv2.boundingRect(m)
 m=m[v:v+h,u:u+r,None]
 return u-pad//2, v-(size+pad+3)//2,w/2, m.astype(np.float32)/255, np.array(col,np.float32)
def tx(im,s,x,y,sz=30,face='c',col=FG,a=1,align=0,sp=0):
 if a<.005:return
 dx,dy,ww,m,c=label(str(s),sz,face,col,sp)
 x,y=round(x+dx-align*ww),round(y+dy)
 x1,y1=max(x,0),max(y,0)
 x2,y2=min(x+m.shape[1],im.shape[1]),min(y+m.shape[0],im.shape[0])
 if x2<=x1 or y2<=y1:return
 sl=im[y1:y2,x1:x2];mm=m[y1-y:y2-y,x1-x:x2-x]
 if a<1:mm=mm*a
 sl[:]=sl*(1-mm)+c*mm+.5
def shadow(im,c=BG,v=.55):
 return cv2.addWeighted(im,1-v,np.full_like(im,c),v,0)
def blit(im,p,x,y,w,h,a=1,ip=cv2.INTER_LINEAR):
 if a<=0:return
 x,y,w,h=map(round,(x,y,w,h));l=max(0,x);u=max(y,0);r=min(x+w,im.shape[1]);d=min(y+h,im.shape[0])
 if l>=r or u>=d:return
 q=p if p.shape[:2]==(h,w) else cv2.resize(p,(w,h),interpolation=ip)
 q=q[u-y:d-y,l-x:r-x]
 im[u:d,l:r]=mix(im[u:d,l:r],q,a)
def centered(im,p,x,y,w,h,a=1,ip=cv2.INTER_LINEAR):blit(im,p,x-w/2,y-h/2,w,h,a,ip)
def tile(im,p,x,y,w,phi,rot,a=1):
 if a<=.004:return
 u,v=np.array([[-1,-1],[1,-1],[1,1],[-1,1]]).T
 k=1/(1+u*w/5400*sin(phi))
 pts=np.stack([k*u*w/2*cos(phi),k*v*w/4],1)@np.array([[cos(rot),sin(rot)],[-sin(rot),cos(rot)]])+[x,y]
 l=max(0,int(pts[:,0].min()-2));r=min(W,int(pts[:,0].max()+2));t=max(0,int(pts[:,1].min()-2));b=min(H,int(pts[:,1].max()+2))
 if r<=l or b<=t:return
 p2=np.float32(pts-[l,t])
 mat=cv2.getPerspectiveTransform(np.float32([[0,0],[p.shape[1]-1,0],[p.shape[1]-1,p.shape[0]-1],[0,p.shape[0]-1]]),p2)
 m=cv2.warpPerspective(p,mat,(r-l,b-t),borderMode=cv2.BORDER_REPLICATE)
 mask=cv2.fillConvexPoly(np.zeros((b-t,r-l),np.uint8),np.int32(p2*16),255,cv2.LINE_AA,4)
 sl=im[t:b,l:r]
 if a<.998:m=mix(sl,m,a)
 cv2.copyTo(m,mask,sl)
 cv2.polylines(im,[np.int32(p2+[l,t])],True,tint(BG,bgr('94A5B2'),.56*a),1,cv2.LINE_AA)
def mark(im,x=74,y=77,a=1):
 if a<=0:return
 c=tint(BG,M,a)
 p=np.arange(31)[:,None]/30
 curve(im,[x,y]+np.hstack((p*34, -33*(1-(1-p)**2))),c,3)
 line(im,(x,y),(x+34,y-33),tint(BG,DIM,a),1)
 dot(im,[x+34,y-33],5,tint(BG,M,a))
 tx(im,'TossScope',x+51,y,36,'b',M,a)
def brand(im,title,a=1):
 mark(im,a=a);tx(im,title,1845,76,29,'c',MUT,a,1,2)
def base():
 im=np.empty((H,W,3),np.uint8);im[:]=BG;return im
grid=base()
yy,xx=np.ogrid[:H,:W]
rad=np.exp(-((xx-W*.47)**2/(920**2)+(yy-H*.49)**2/(530**2)))
grid[:]=BG
def load(k):
 f=np.load(B/'source'/f'{k}.npz')
 q=SimpleNamespace(**{k:(f[k].item() if f[k].ndim==0 else f[k]) for k in f.files})
 q.id=k;q.err=abs(q.angle-q.ttr);q.n=len(q.uv)
 q.event=('澳门世界杯' if k.startswith('M') else '成都混合团体世界杯')
 q.h,q.w=q.images.shape[1:3]
 return q
ORDER=['M1','C3','C2','C1','C4','M2']
R={k:load(k) for k in ORDER}
one=R['M1']
mae=np.mean([o.err for o in R.values()])
assert abs(mae-.577)<.0005
def video(o,s):
 return o.images[min(31,max(0,int(s*o.fps+.001)))]
def get_frame(o,i):
 i=min(31,max(0,i))
 return o.images[int(i)]
def frames_at(o,t):
 return int(np.clip(round(t*o.fps),0,31))
@functools.lru_cache(6)
def stream(k):
 path=B/'scene'/('hero.mp4' if k=='M1' else k+'.mp4')
 assert path.is_file(),str(path)
 cap=cv2.VideoCapture(str(path))
 return [cap,-1,None]
def cloud(k,n):
 s=stream(k);cap=s[0];n=max(0,min(389 if k=='M1' else 134 if k=='orbit' else 119,int(n)))
 if n==s[1]:return s[2]
 if n<s[1] or n-s[1]>4:cap.set(1,n)
 elif n>s[1]+1:
  for _ in range(n-s[1]-1):cap.grab()
 ok,p=cap.read();assert ok,(k,n)
 s[1]=n;s[2]=p;return p
def rawtime(o,t):
 return min(31,int(t*o.fps+.001))
def stage(o,p,frame,xy,wh):
 h,w=p.shape[:2];x,y=xy;ww,hh=wh
 return (np.array([x-ww/2,y-hh/2])+(np.asarray(frame)+.5)*[ww/w,hh/h])
def target(im,pt,rad=26,c=M):
 dot(im,pt,rad+1,VOID,3)
 dot(im,pt,rad,c,2)
 for v in [[1,0],[0,-1],[0,1],[-1,0]]:
  line(im,pt+np.array(v)*(rad+4),pt+np.array(v)*(rad+10),c,2)
def overview(t,sel=0):
 o=one
 if t<=1.067:
  im=base();centered(im,video(o,t),960,540,1920,960)
  tx(im,'澳门世界杯     林诗栋    '+o.score,70,1062,24,'c',FG)
  tx(im,'1×',1848,1064,28,'b',M,align=1)
  return im
 im=grid.copy()
 a=step(t,1.08,1.52)
 b=step(t,1.24,2.74)
 zoom=flow(t,4.90,6.32)
 fade=1-step(t,4.9,5.42)
 u=step(t,1.60,2.8)*fade
 brand(im,'单目转播中的发球测角',u)
 if t<4.89:sel=1
 names=['C3','M1','C1','C2','M2','C4']
 for idx in ((5,3,4,2,1,0) if zoom>.006 and sel==0 else (5,3,4,2,0,1)):
  o=R[names[idx]]
  row=idx//3;col=idx%3-1;yy=row-.5
  pen=flow(t,1.04+(0 if idx==1 else .18+idx*.075),2.87+(0 if idx==1 else .19+idx*.09))
  rise=sin(pi*pen)
  x=960+col*(605*pen+90*rise)
  y=540+yy*395*pen-46*pen+rise*(-70+33*col)
  w=lerp(1920 if idx==1 else 1010,576,pen)
  if idx==sel:
   x=lerp(x,960,zoom);y=lerp(y,540,zoom);w=lerp(w,1664,zoom)
   xx=1
  else:
   y+=zoom*yy*1000;x+=zoom*col*970;xx=step(t,1.19,1.67)*(1-step(zoom,.10,.71))
  sec=(t-2.75)*.62
  fr=31 if idx==1 and t<1.71 else 0
  if 2.17<=t<2.75:fr=0
  if t>=2.75:fr=rawtime(o,sec)
  if idx==sel and zoom>0:
   fr=0 if zoom>.1 else fr
  tile(im,o.images[min(31,fr)],x,y,w,rise*(-.40+.12*col),rise*(col*.056-.022*yy),xx)
  f=step(pen,.88,1)*fade
  tx(im,o.player,x-286,y+191,30,'c',FG,f)
  tx(im,o.city+'    '+o.score,x+286,y+190,25,'c',MUT,f,1)
 if t<1.52:
  tx(im,'澳门世界杯     林诗栋    '+one.score,70,1062,24,'c',FG,1-a)
  tx(im,'1×',1848,1064,28,'b',M,1-a,1)
 return im

# The colour lookup is held fixed for the 32 real model depth fields.
@functools.lru_cache(36)
def depths(i):
 z=one.depth[i]
 n=np.uint8(np.clip((z-3.58)/1.83,0,1)*255)
 colors=np.float32([bgr(c) for c in ['FFBC7F','FBD79F','66E3C8','1E9AA8','285B80','101D3C']])
 lut=np.uint8(np.stack([np.interp(np.arange(256),[0,38,101,149,214,255],colors[:,c]) for c in range(3)],1))
 dep=cv2.resize(lut[n],(one.w,one.h),interpolation=cv2.INTER_CUBIC)
 lum=cv2.cvtColor(one.images[i],cv2.COLOR_BGR2GRAY).astype(np.float32)/255
 return np.clip(dep*(.57+.60*lum[:,:,None]),0,255).astype('uint8')
def inspection(t):
 o=one;im=grid.copy()
 j=step(t,6.28,6.58)
 b=flow(t,8.25,9.28)
 e=flow(t,11.60,12.65)
 tp=np.interp(t,[6.3,7.25,8.55,9.20,11.56,12.6],[0,3,6,9,25,25])
 ix=round(tp)
 s=np.searchsorted(o.qi,ix,side='right')-1
 if t>=9.17:
  s=min(11,max(0,int((t-9.17)/.20)))
  ix=o.qi[s]
 src=o.images[ix].copy()
 sweep=step(t,6.52,8.00)
 wipe=step(t,7.79,8.97)
 l=round(o.w*wipe);r=round(o.w*sweep)
 src[:,l:r]=depths(ix)[:,l:r]
 x,y=lerp(960,970,b),lerp(540,446,b)
 w=lerp(1664,1660,b)+1650*b*(1-e)
 p=lerp(np.array([o.w*.5,o.h*.5]),np.array([168.,87.]),b*(1-e))
 # Separate the cropped camera window from its motion so the samples retain a fixed aspect.
 h=w/2;xf=x-w*p[0]/o.w;yf=y-h*p[1]/o.h
 hh=round(lerp(832,646,b));ww=1664
 imv=np.empty((hh,ww,3),np.uint8);imv[:]=BG
 blit(imv,src,xf-128,yf-(y-hh/2),w,h,1,cv2.INTER_CUBIC if b<.3 else cv2.INTER_LINEAR)
 to=lambda q:(np.array(q)+.5)*(w/o.w)+[xf-128,yf-(y-hh/2)]
 if 0<r<o.w:
  xx=to([r,0])[0];line(imv,[xx,0],[xx,hh],BG,3)
 ag=window(t,6.67,7.45,8.23,8.75)
 if ag>0:
  over=imv.copy()
  for coord,uv in zip(o.anchors,to(o.anchors)):
   if coord[0]<=r:
    dot(over,uv,4,M);dot(over,uv,2.8,BG)
  imv=mix(imv,over,ag*.93)
 if s>=0:
  pv=to(o.uv[:s+1]);tr=to(o.trace[o.steps<=o.dt[s]+.004])
  overlay=imv.copy()
  curve(overlay,tr,VOID,6);curve(overlay,tr,M,3)
  for pt in pv[:-1]:dot(overlay,pt,6,M);dot(overlay,pt,4,BG)
  target(overlay,pv[-1],24)
  imv=mix(imv,overlay,step(t,9.,9.29)*(1-e))
 blit(im,imv,128,y-hh/2,1664,hh)
 alpha=step(t,6.31,6.56)*(1-step(t,12.03,12.53))
 mark(im,a=alpha)
 a=window(t,6.30,6.76,8.39,8.88)
 tx(im,'OpenD4RT    /    逐帧深度',1840,76,30,'c',FG,a,1)
 tx(im,'32 帧单目视频',128,1026,32,'c',FG,a)
 tx(im,'112 个球台锚点',1792,1026,32,'c',M,a,1)
 d=window(t,8.68,9.18,11.63,12.28)
 tx(im,'跨帧查询    /    球心追踪',1840,76,30,'c',FG,d,1)
 if d>0:
  for f,qi in enumerate(o.qi):
   v=step(t,8.76+.036*f,9.18+.036*f)*d
   cx=201+138*f;cy=892+(1-v)*40
   pt=o.uv[f]
   crop=cv2.getRectSubPix(o.images[qi],(35,35),tuple(pt.astype(float)))
   k=int(qi<=ix);amt=.36+.62*k
   centered(im,crop,cx,cy,128,128,v*amt,cv2.INTER_CUBIC)
   if f==s or f<s:
    dot(im,(cx,cy),15,tint(BG,BG,v),2 if f==s else 1)
   if f==s:
    cv2.rectangle(im,ci((cx-65,cy-65)),ci((cx+65,cy+65)),M,2,cv2.LINE_AA)
   tx(im,'F'+str(o.fs[qi]),cx,cy+105,24,'m',FG if f==s else MUT,v,.5)
 return im
def ball_key(im,x,cy,alpha):
 if alpha<.001:return
 c=tint(BG,G,alpha)
 for dx,dy in [(-7,-3),(2,-7),(9,2),(-2,5)]:
  dot(im,[x+dx,cy+dy],3,c)
 tx(im,'球体查询点',x+26,cy+9,25,'c',MUT,alpha)
 line(im,(x+212,cy),(x+253,cy),tint(BG,M,alpha),3)
 tx(im,'三维拟合',x+272,cy+9,25,'c',MUT,alpha)

def evidence(im,z):
 # Observed centers in the source camera and projections of the independent 3D fit.
 alpha=window(z,2.07,2.63,9.39,10.13)
 if alpha<=0:return
 v=one
 step0=float(v.steps[0]);apex=float(v.steps[50])
 at=lerp(step0,apex,clip((z-2.)/3.5))
 n=sum(v.dt<=at)
 # Target-time alignment uses the same selected exposure indices as the query cloud.
 idx=7 if n==0 else int(v.qi[n-1])
 fr=v.images[idx]
 x=1363;y=349
 w=478;h=320
 x0,y0=103,50;ww,hh=120,80
 chip=fr[y0:y0+hh,x0:x0+ww]
 pane=cv2.resize(chip,(w,h),interpolation=cv2.INTER_CUBIC)
 def pp(q):return (np.array(q)-[x0,y0]+.5)*[w/ww,h/hh]-.5
 if n>0:
  # This ring identifies the observed center of the ball in the broadcast.
  pt=pp(v.uv[n-1])
  dot(pane,pt,14,BG,3);dot(pane,pt,14,G,2)
 if z>5.7:
  s=lerp(step0,apex,step(z,5.70,7.32))
  path=pp(v.trace[v.steps<=s+.00001])
  curve(pane,path,BG,4);curve(pane,path,M,2)
  for xy in pp(v.uv[:n]):
   dot(pane,xy,4,BG);dot(pane,xy,3,G)
 # The source window is locked to the camera while the point cloud turns.
 for x1 in range(1160,1920,16):
  im[:,x1:x1+16]=shadow(im[:,x1:x1+16],BG,alpha*.94*step(x1,1160,1362))
 tx(im,'原机位',x,y-32,30,'c',FG,alpha)
 tx(im,'F'+str(v.fs[idx]),x+w,y-32,29,'m',G,alpha,1)
 blit(im,pane,x,y,w,h,alpha)
 cv2.rectangle(im,(x-1,y-1),(x+w,y+h),tint(BG,RULE,alpha),1,cv2.LINE_AA)
 ball_key(im,x+15,y+h+62,alpha)

def hero(t):
 z=(t-12.5)
 im=cloud('M1',round(30*z)).copy()
 if z<.76:
  im=lift(im,z)
 v=step(z,.17,.72)
 mark(im,a=v)
 tx(im,'四维点云重建',1844,76,30,'c',FG,v*(1-step(z,2.04,2.45)),1,2)
 a=window(z,.36,.93,1.68,2.22)
 tx(im,'澳门世界杯',1818,895,29,'c',MUT,a,1,2)
 tx(im,'林诗栋    5–2',1818,968,50,'c',FG,a,1)
 evidence(im,z)
 a=step(z,10.30,10.76)
 tx(im,'最高点',811,266,28,'c',FG,a,1)
 tx(im,'离手',1135,661,28,'c',FG,a)
 b=step(z,10.51,10.95)
 tx(im,'回抛角',1330,417,30,'c',MUT,b)
 tx(im,f'{one.angle:.3f}°',1323,535+18*(1-b),98,'b',M,b)
 return im

replays=json.loads((B/'replay/index.json').read_text('utf8'))
@functools.lru_cache(2)
def feed(k):
 p=cv2.VideoCapture(str(B/'replay'/(k+'.mp4')))
 return [p,-1,None]
def official(o,t):
 if o.id=='M2':return o.official
 d=replays[o.id]
 if o.id=='M1':i=round(min(1.,t/1.35)*(d['frames']-1))
 elif o.id=='C1':
  i=int(round(np.interp(t,[0,1.6,3.52,4.33,4.78],[0,d['turn'],d['angle'],d['decision'],d['frames']-1])))
 else:
  # Synchronise the release and apex with the rotating cloud, then expose the original TTR verdict.
  i=int(round(np.interp(t,[0,1.25,3.15,3.40,3.83,4.19,4.82],[0,d['release'],d['apex'],d['turn'],d['angle'],d['decision'],d['frames']-1])))
 q=feed(o.id);p=q[0]
 if q[1]==i:return q[2]
 if q[1]>i or i-q[1]>10:p.set(1,i)
 else:
  for _ in range(i-q[1]-1):p.grab()
 ok,im=p.read();assert ok,(o.id,i)
 q[1]=i;q[2]=im
 return im
def strip(im,idx,a,p,x,y,w):
 # One common degree scale throughout the match cuts.
 if a<.01:return
 xs=x+6; width=w-12
 line(im,(xs,y),(xs+width,y),tint(BG,DIM,a*.76),2)
 for j in range(11):
  h=6 if j%5 else 11
  xj=xs+width*j/10
  line(im,(xj,y-h),(xj,y+h),tint(BG,DIM,a),1)
  if j%5==0:tx(im,['0°','0.5°','1°'][j//5],xj,y+46,23,'r',MUT,a,.5)
 for n in range(idx):
  pt=(xs+width*R[ORDER[n]].err,y)
  dot(im,pt,8,BG);dot(im,pt,6,tint(BG,bgr('91ADBF'),a),2)
 if p<=0:return
 xx=xs+width*R[ORDER[idx]].err*p
 line(im,(xs,y),(xx,y),tint(BG,M,p),3)
 dot(im,(xx,y),16,tint(BG,M,p*.13))
 dot(im,(xx,y),10,BG)
 dot(im,(xx,y),8,tint(BG,M,p))
def compare(o,t,idx):
 first=idx==0
 s=flow(t,0.,.91) if first else 1.
 im=base()
 y=563
 if first:
  pic=cloud('orbit',round(t*30))
  if t<.91:pic=mix(hero(25.46),pic,step(t,0,.25))
  centered(im,pic,lerp(960,589,s),lerp(540,y,s),lerp(1920,1178,s),lerp(1080,662.625,s))
 else:
  duration=32/o.fps
  ts=step(t,duration-.19,duration+.22)
  if ts<1:
   pic=video(o,min(t,duration-.001))
   centered(im,pic,595,y,1050,525,1,cv2.INTER_CUBIC)
   tx(im,'原速回放',72,888,25,'c',MUT,1-ts)
   tx(im,'1×',1118,888,29,'b',M,1-ts,1)
  if ts>0:
   pic=cloud(o.id,round(30*max(0,t-1.)))
   if ts<1:prior=im;im=base()
   # A short dolly in on the newly reconstructed serve instead of a still hold.
   w=1112+38*flow(t,1.53,4.95)
   centered(im,pic,592,y,w,w/1.4)
   if ts<1:im=mix(prior,im,ts)
 if not first and ts>0:
  roi=im[135:234,:1180]
  fade=np.clip((np.arange(135,234,dtype=np.float32)-188)/45,0,1)[:,None,None]
  roi[:]=np.uint8(255-(255-roi)*fade)
 a=step(t,.35,.94) if first else step(t,0,.24)
 mark(im,a=a)
 tx(im,o.player,74,172,47,'cc',FG,a)
 tx(im,o.event+'    '+o.score,74+len(o.player)*50+35,169,27,'c',MUT,a)
 legend=window(t,.7,1.22,4.85,5.6) if first else step(t,1.29,1.71)
 ball_key(im,414,1010,legend)
 i=s if first else step(t,.02,.34)
 x=1216;w=614
 tx(im,'TTR 鹰眼回放',x,149,29,'c',FG,i)
 tx(im,'%02d  /  06'%(idx+1),x+w,149,24,'m',MUT,a,1)
 pic=official(o,t)
 hh=round(w*pic.shape[0]/pic.shape[1])
 centered(im,pic,x+w/2,364,w,hh,i,cv2.INTER_CUBIC)
 # Order of appearance follows the algorithm and the official replay. No count-up of measurements.
 tr=step(t,.71,1.08) if first else step(t,.44,.8) if o.id=='M2' else step(t,3.50,3.76) if o.id=='C1' else step(t,3.74,4.0)
 fit=step(t,.86,1.25) if first else step(t,3.10,3.56)
 result=step(t,1.29,1.96) if first else step(t,3.72,4.24)
 aa=i
 if o.id.startswith('C'):
  aa=step(t,3.25,3.51)
  fit=step(t,3.32,3.61)
  n=int(np.argmin(abs(o.dt-o.steps[50])))+1
  sw=min(w-4,n*131)
  progress=np.interp((t-1.25)/1.90*o.steps[50],o.dt[:n],np.arange(n))
  framestrip(im,o,range(n),x+(w-sw)/2,645,sw,round((sw/n-8)*45/58),progress,window(t,.16,.5,3.08,3.32))
 tx(im,'TTR',x,618,26,'b',MUT,aa)
 tx(im,'TossScope',x+w,618,26,'b',M,aa,1)
 tx(im,'%.2f°'%o.ttr,x-2,699,64,'r',FG,tr)
 tx(im,'%.3f°'%o.angle,x+w,699,64,'b',M,fit,1)
 tx(im,'绝对误差',x,820,29,'c',MUT,s)
 tx(im,'%.3f°'%o.err,x+w,822,45,'b',M,step(result,.25,1),1)
 strip(im,idx,s,result,x,875,w)
 return im

ENDS={k:[v['settled_release_px'],v['settled_apex_px']] for k,v in json.loads((B/'scene/shots.json').read_text('utf8')).items()}
def end(t):
 im=base()
 if t<.48:im=mix(compare(R['M2'],4.98,5),im,step(t,0,.48))
 u=step(t,.18,.86)
 mark(im,a=u)
 tx(im,'逐场留出    /    5 场比赛，6 次发球',1845,75,27,'c',MUT,u,1)
 sx=181;sy=883;unit=15.2
 rise=step(t,3.02,4.16)
 if rise>0:
  # Six tosses share a single physical origin and the same centimetre scale.
  for j in range(5):
   yy=sy-unit*10*j
   line(im,(sx-6,yy),(sx+unit*30,yy),tint(BG,DIM if j==0 else bgr('E6EDF2'),rise),1)
   tx(im,str(j*10),sx-23,yy+8,23,'n',MUT,rise,1)
  for j in range(4):
   xx=sx+unit*10*j
   line(im,(xx,sy+6),(xx,sy-unit*44),tint(BG,DIM if j==0 else bgr('E6EDF2'),rise),1)
   tx(im,str(j*10),xx,sy+40,23,'n',MUT,rise,.5)
  tx(im,'上升高度  (cm)',sx-6,162,25,'c',MUT,rise)
  tx(im,'水平位移  (cm)',sx+unit*30,977,25,'c',MUT,rise,1)
 arcs=[]
 for idx,k in enumerate(ORDER):
  o=R[k]
  col=idx%3;row=idx//3
  s=flow(t,.04+idx*.033,1.16+.033*idx)
  cx=365+col*595;cy=306+row*437
  if k=='M2':
   s=flow(t,0,1.38)
   x=lerp(592,cx,s);y=lerp(563,cy,s);w=lerp(1150,471,s)
   a=step(t,0,.38)
  else:
   x=lerp(945,cx,s);y=cy+(-520+row*1040)*(1-s)
   w=lerp(578,471,s);a=s
  if k=='M1':w=575
  pic=cloud(k,389 if k=='M1' else 119)
  h=w*pic.shape[0]/pic.shape[1]
  fade=step(t,2.19+.045*idx,3.05+.045*idx)
  if fade<1:
   centered(im,pic,x,y,w,h,a*(1-fade),cv2.INTER_AREA)
   b=step(t,.80+.023*idx,1.36+.023*idx)*(1-fade)
   tx(im,o.player+'   '+o.score,cx-225,cy+208,27,'c',FG,b)
   tx(im,'%.3f°'%o.err,cx+225,cy+209,31,'b',M,b,1)
  if t<1.53:continue
  v=flow(t,2.10+idx*.076,3.70+idx*.102)
  imgpts=np.array(ENDS[k])*w/pic.shape[1]+[x-w/2,y-h/2]
  trace=o.profile/o.profile[-1]*(imgpts[1]-imgpts[0])+imgpts[0]
  dest=o.profile*np.array([unit*100,-unit*100])+[sx,sy]
  mid=sin(v*pi)
  pp=lerp(trace,dest,v)+[80*mid*(1.3-row),(-90.-col*32)*mid]
  a=step(t,1.62+.05*idx,2.06+.05*idx)
  if 0<v<1:
   tail=[]
   for j in range(13,-1,-1):
    vt=flow(t-.016*j,2.10+idx*.076,3.70+idx*.102)
    xy=lerp(trace[-1],dest[-1],vt)+np.array([80*(1.3-row),-90.-col*32])*sin(vt*pi)
    tail.append(xy)
    if len(tail)>1:line(im,tail[-2],tail[-1],tint(BG,M,.38*(1-j/14)),max(1,round((14-j)*.48)))
  arcs.append((pp,tint(M,bgr('7CA8BA'),.09*idx),a,mid))
 for pp,c,a,mid in arcs:
  if a<.01:continue
  curve(im,pp,tint(BG,c,a),round(3+mid*2))
  dot(im,pp[-1],8,tint(BG,c,a));dot(im,pp[-1],4.8,BG)
  dot(im,pp[0],4,tint(BG,c,a))
 # The error strips use one unchanged angular scale. Rows enter in broadcast order.
 x=1152;w=522;yt=484;sep=73
 q=step(t,3.08,3.86)
 if q:
  tx(im,'与 TTR 的绝对误差',841,391,31,'c',FG,q)
  for j in [0,1,2]:
   xx=x+j*w/2
   tx(im,['0°','0.5°','1°'][j],xx,430,22,'r',MUT,q,.5)
   line(im,(xx,446),(xx,yt+sep*5+28),tint(BG,RULE,.82*q),1)
 for j,k in enumerate(ORDER):
  o=R[k]
  v=step(t,3.37+.10*j,4.26+.10*j)
  if not v:continue
  yy=yt+sep*j
  tx(im,o.player,841,yy+10,28,'c',FG,v)
  tx(im,o.score,1071,yy+10,25,'r',MUT,v,1)
  line(im,(x,yy),(x+w,yy),tint(BG,RULE,v*.65),1)
  xx=x+w*o.err*v
  line(im,(x,yy),(xx,yy),tint(BG,bgr('8EABBE'),v),2)
  dot(im,(xx,yy),10,BG);dot(im,(xx,yy),7,tint(BG,M,v))
  tx(im,'%.3f°'%o.err,1845,yy+11,29,'b',M,step(v,.36,1),1)
 a=step(t,4.05,4.80)
 tx(im,'平均绝对误差',842,263,38,'c',FG,a)
 tx(im,'%.3f°'%mae,1140,269+18*(1-a),96,'b',M,a)
 tx(im,'六球均小于 1°',1845,263,30,'c',MUT,step(t,4.63,5.1),1)
 xm=x+w*mae
 b=step(t,4.5,5.18)
 if b>0:
  for y in np.arange(444,444+455*b,12):line(im,(xm,y),(xm,y+5),tint(BG,G,b),2)
  tx(im,'平均值',xm,950,23,'c',G,b,.5)
 return mix(im,base(),step(t,7.14,7.49))


@functools.lru_cache(1)
def figassets():
 import fitz
 diagram=B/'diagram.pdf'
 if not diagram.is_file():diagram=B.parent/'Serve3D/paper/figures/pipeline.pdf'
 with fitz.open(diagram) as doc:
  mat=fitz.Matrix(1080*5/504,1080*5/504)
  px=doc[0].get_pixmap(matrix=mat,alpha=False)
  graph=np.frombuffer(px.samples,np.uint8).reshape(px.height,px.width,3)[:,:,::-1].copy()
 a=dict(np.load(B/'pipeline_C3.npz'))
 assert a['col']==5 and a['ref']==184
 assert abs(a['angle']-R['C3'].angle)<1e-5
 return graph,a

def framestrip(im,o,indices,x,y,w,h,progress,a,traces=None,active=-1):
 if a<.008:return
 gap=w/len(indices)
 for n,j in enumerate(indices):
  pulse=step(progress,n-.88,n+.06)
  amt=a*(.24+.76*pulse)
  x0=x+(n+.5)*gap
  uv=o.uv[j]
  # Pixel samples, centred at the ball in the original broadcast crop.
  chip=cv2.getRectSubPix(o.images[o.qi[j]],(58,45),tuple(uv.astype(float)))
  ww=round(gap-8)
  y0=y+7*(1-pulse)
  centered(im,chip,x0,y0,ww,h,amt,cv2.INTER_CUBIC)
  clr=G if j==active else M
  if progress-n<1.0 or traces is None:
   if pulse>.09:dot(im,(x0,y0),max(7,ww*.081),BG,2)
  if j==active or (n==int(progress) and active<0):
   cv2.rectangle(im,ci((x0-ww/2-1,y0-h/2-1)),ci((x0+ww/2+1,y0+h/2+1)),tint(BG,clr,a),3,cv2.LINE_AA)
  tx(im,'F'+str(o.fs[o.qi[j]]),x0,y+h/2+33,22,'r',clr if j==active else MUT,a,.5)
  if traces is not None:
   hh=traces[j]*pulse*191
   if hh>0:
    fill(im,x0-ww*.29,y-h/2-8-hh,x0+ww*.29,y-h/2-8,tint(BG,clr,a*.85))
def animate_readouts(im,t,a):
 o=R['C3']
 if 4.12<t<6.84:
  # Travel with different query times in the same 32-frame encoded memory.
  v=window(t,4.14,4.91,6.26,6.81)
  framestrip(im,o,list(range(12)),285,818,1350,76,(t-4.46)*6.47,v)
 if 10.05<t<12.48:
  v=window(t,10.05,10.58,11.97,12.46)
  j=int(a['col'])
  framestrip(im,o,list(range(12)),258,231,1404,74,(t-10.30)*8.04,v,a['weights'][:,j],j)
 if 12.17<t<14.88:
  v=window(t,12.17,12.72,14.13,14.69)
  im[544:935]=shadow(im[544:935],BG,v*.9)
  # Animate all 25 retained velocity sweeps. Project the recovered metric curves,
  # and use the stored table to display velocity offset and fitted angle.
  data=a['orbits']
  u=step(t,12.32,14.22)
  # Constant spatial scale for all orbits. Index by the tested longitudinal velocity along the receding axis.
  p=data-data[:,0:1,:]
  P=p*np.array([815.,-815.])
  P[:,:,0]+=594+(a['profile'][:,0,None]+.30)*678
  P[:,:,1]+=895.-(a['profile'][:,0,None]+.30)*101
  last=min(len(data)-1,int(26*u))
  for j,path in enumerate(P):
   if j>last:break
   p0=path[:max(2,min(len(path),int(101*step(26*u,j-1,j+1))))]
   c=tint(BG,M,v*(.29 if j!=12 else 1))
   curve(im,p0,c,(1 if j%4 else 2) if j!=12 else 4)
   dot(im,p0[-1],3,c)
  curve(im,P[last][:round(1+100*step(26*u,last-1,last+1))],tint(BG,M,v),3)
  if v>0:
   tx(im,'纵深初速变化',506,727,27,'c',MUT,v,1)
   tx(im,('%+.3f m/s'%a['profile'][last,0]).replace('-','−'),506,791,38,'r',M,v,1)
   tx(im,'回抛角',1380,727,27,'c',MUT,v)
   tx(im,'%.2f°'%a['profile'][last,1],1377,794,48,'b',M,v)

@functools.lru_cache(1)
def particles():
 return dict(np.load(B/'lift.npz'))
def lift(ref,z):
 # Pull calibrated RGB samples away from the camera plane into the recovered scene.
 data=particles()
 u=step(z,-.87,.24)
 alpha=window(z,-.91,-.42,.16,.38)
 if alpha<=0:return ref
 def paint(key):
  xyz=data[key+'p']
  c=data[key+'c']
  px=data[key+'src']
  # View change in world space; no change of scale along the depth axis.
  az=.67*sin(u*pi)
  el=.335+.30*sin(u*pi)
  ca,sa,ce,se=cos(az),sin(az),cos(el),sin(el)
  q=(xyz-[-.205,0,-.03])@np.float32([[ca,sa,0],[sa*se,-ca*se,-ce],[-sa*ce,ca*ce,-se]]).T
  proj=q[:,:2]*(398+u*(1-u)*248)/(1-q[:,2:3]/38.)+[960,540]
  # Original footage retained at its native aspect ratio.
  m=step(z,-.84,.06)
  start=(px+.5-[192,96])*4.3333+[960,495]
  screen=lerp(start,proj,m)
  p=np.rint(screen).astype(np.int32)
  ok=(p[:,0]>0)&(p[:,0]<W)&(p[:,1]>0)&(p[:,1]<H)
  p=p[ok];c=c[ok]
  im=base();im[p[:,1],p[:,0]]=c
  return cv2.erode(im,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
 v=step(z,-.37,-.25)
 im=paint('25') if v==0 else paint('2') if v==1 else mix(paint('25'),paint('2'),v)
 return mix(ref,im,alpha)
def unfold(ref,t,xy,scale):
 # Peel the 32 actual model exposures into two stacks. The front-most images
 # land exactly on the two sample stacks in the camera-ready diagram.
 im=base()
 seq=R['C3']
 s=flow(t,.30,1.58);collapse=flow(t,1.55,2.86)
 u=window(t,.20,.69,1.63,2.08)
 if t>1.63:im=mix(im,ref,step(t,2.16,2.63)).copy()
 n=min(31,int(t*24))
 for j in range(n,-1,-1):
  if t<.4 and j>0:continue
  group=int(j>=16)
  f=j/31
  # Depth foreshortening on parallel exposure planes, with smooth tracking along time.
  fly=1-.29*s*f
  x=lerp(960,618+1010*f,s)
  y=lerp(540,606-223*f,s)
  w=lerp(1664,946,s)*fly
  phi=s*(.67+.18*(f-.5))*(1-collapse)
  roll=(-.055*s)*(1-collapse)
  if collapse>0:
   pos=xy([86.1+101.7*group-(j%16)*.72,385.8-(j%16)*.75])
   x=lerp(x,pos[0],collapse);y=lerp(y,pos[1],collapse)
   w=lerp(w,scale*62.3,collapse)
  p=seq.images[n-j]
  if j and t<.55:continue
  tile(im,p,x,y,w,phi,roll,1-step(t,2.31,2.70))
 if u>0:
  tx(im,'32 帧单目视频',960,986,34,'c',FG,u,.5,1)
  x=485;wid=950
  line(im,(x,909),(x+wid,909),tint(BG,RULE,u),2)
  for j in range(32):
   xx=x+wid*j/31;line(im,(xx,898),(xx,920),tint(BG,M if j<=t*24 else DIM,u),2)
  tx(im,'F175',x-31,919,24,'m',MUT,u,1)
  tx(im,'F206',x+wid+31,919,24,'m',MUT,u)
 return im

def walk(t):
 fig,a=figassets()
 # The camera is defined in the actual paper diagram's 1080 × 437 coordinate system.
 # Each shot moves to the arrow's destination. The graphic stays at a fixed scale within each hold.
 keys=[(0.,86.1,385.8,1664/62.3),(.45,86.1,385.8,1664/62.3),
       (1.99,131,363,5.15),(2.4,132,361,5.13),
       (3.37,252,361,3.67),(3.7,253,359,3.68),
       (4.83,247,233,3.76),(6.32,253,225,3.79),
       (7.61,259,80,3.60),(8.83,259,80,3.62),
       (9.74,522,218,1.70),(10.63,805,335,3.43),(11.85,807,335,3.54),
       (13.03,765,297,2.95),(13.94,765,294,2.93),
       (14.9,805,84,3.46),(16.78,806,84,3.47),
       (17.94,540,218.5,1.64),(18.9,540,218.5,1.69),(20.,540,218.5,1.69)]
 l=max(0,min(len(keys)-2,np.searchsorted([x[0] for x in keys],t)-1))
 key,nextkey=keys[l:l+2]
 sm=step(t,key[0],nextkey[0])
 xa,ya=lerp(np.array(key[1:3]),np.array(nextkey[1:3]),sm)
 scale=math.exp(lerp(math.log(key[3]),math.log(nextkey[3]),sm))
 off=np.array([960.,540.])-np.array([xa,ya])*scale
 def xy(pos):return np.array(pos)*scale+off
 im=base()
 k=scale/5
 Mtx=np.float32([[k,0,off[0]],[0,k,off[1]]])
 cv2.warpAffine(fig,Mtx,(W,H),dst=im,flags=cv2.INTER_LINEAR,borderValue=BG)
 if t<2.9:
  fr=video(R['C3'],min(t,31/24))
  v=step(t,.0,1.29)
  if t<1.11:im=mix(grid.copy(),im,step(t,.54,1.11))
  centered(im,fr,*xy([86.1,385.8]),62.30*scale,31.15*scale,1-step(t,2.23,2.83),cv2.INTER_CUBIC)
 # Directly animate the two embeddings, the K/V streams and real 12x12 source weights.
 blue=bgr('2D609B');orange=bgr('CD5923');violet=bgr('824DAD')
 def beacons(p,c,r=3):
  dot(im,xy(p),scale*(r+1.13),BG);dot(im,xy(p),scale*r,c)
  dot(im,xy(p),scale*r*.43,BG)
 def travel(P,start,stop,c,r=2.45):
  if t<start or t>=stop:return
  pts=np.asarray(P)
  lens=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
  ss=(t-start)/(stop-start)
  def loc(f):return np.array([np.interp(f*lens[-1],lens,v) for v in pts.T])
  if (len(P)>=3 and 315<loc(ss)[1]<347) or (99<loc(ss)[1]<128 and P[0][1]==182.):return
  for z in range(9,0,-1):
   if ss-z*.013<0:continue
   dot(im,xy(loc(ss-z*.013)),max(1,scale*(r*.83)*(1.-z/12)),c)
  beacons(loc(ss),c,r)
 def outline(x,y,w,h,u,c,stroke=2):
  if u<=0:return
  seq=np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h],[x,y]])
  lens=np.r_[0,np.cumsum(np.linalg.norm(np.diff(seq,axis=0),axis=1))]
  target=u*lens[-1]
  pts=np.vstack([seq[lens<target],[np.interp(target,lens,arr) for arr in seq.T]])
  curve(im,xy(pts),c,stroke)
 # Source pixels and the true tap geometry of C3.
 if 1.9<t<4.24:
  for j in range(3):
   travel([[129,352.7],[129,344],[129,323.5],[129,298],[129,276]],1.90+.21*j,2.75+.21*j,blue)
  def pulse(pt,c,age):
   if age<=0 or age>1.05:return
   dot(im,xy(pt),scale*(3+7*age),tint(c,BG,age*.78),2)
  for pt,tm,c in [(a['ball'][0,0],2.80,orange),(a['palm'][0],2.94,blue)]:
   pulse(np.array([301.4,359.])+(pt-[63,24]+.5)*44/118,c,t-tm)
  for j in range(9):
   pt=[402.55,381.1]+(a['ball'][0,j]-a['ball'][0,0])/np.linalg.norm(a['ball'][0,1]-a['ball'][0,0])*10.15
   if 3.04+.046*j<t<3.37+.046*j:beacons(pt,orange,1.8)
  for j in range(5):
   pt=[450.,388.3]+(a['palm'][j]-a['palm'][0])/np.linalg.norm(a['palm'][1]-a['palm'][0])*10.85
   if 3.33+.036*j<t<3.58+.056*j:beacons(pt,blue,1.6)
 if 3.6<t<5.30:
  for j in range(3):
   travel([[383,353],[383,313],[383,276]],3.62+.18*j,4.6+.18*j,orange)
   travel([[265.45,323],[265.45,289]],3.84+.2*j,4.52+.2*j,G)
 if 4.29<t<6.95:
  for j in range(8):
   z=4.44+j*.211
   for yy in [213,227.35]:travel([[229,yy],[303,yy]],z,z+.40,blue if yy==213 else orange,2.55)
   if 0<t-z-.27<.22:
    x=348.2+(j%3)*18.6;y=226.1+int(j/3)%2*18.6
    outline(x,y,16.3,16.3,1,orange,2)
 if 6.12<t<9.22:
  for j in range(3):
   travel([[383,182],[383,173.6],[129,173.6],[129,95]],6.12+.16*j,7.55+.16*j,blue)
   travel([[383,182],[383,95]],6.52+.16*j,7.49+.16*j,orange)
  if t>7.32:
   # Fix colours across all predicted depths. Paint the actual decoded trajectory with a growing head.
   u=step(t,7.32,8.93)
   cur=np.array(a['decoded_xy'])
   q=(cur-[788,111]+.5)/3+[314.6,43.5]
   cx=cur.min(0);ran=np.ptp(cur,axis=0)
   smq=(cur-cx-.5*ran)*(36.7/max(ran))+[429.5,66.]
   n=1+int(u*11.99)
   for q0 in (q,smq):
    curve(im,xy(q0[:n]),orange,3)
    beacons(q0[n-1],FG,1.75)
   for xx in (37.5,151.2):
    x=xx+79*u
    line(im,xy([x,45]),xy([x,84.5]),FG,2)
 if 9.82<t<12.68:
  for j in range(2):
   travel([[576,385.9],[779.3,385.9]],10.24+.44*j,11.54+.44*j,blue)
  pts=a['table_xy']
  for x in [574.6,681.3]:
   for xx,yy in pts:
    g,v=(yy+1.37)/2.74,(xx+.7625)/1.525
    if abs(g-step(t,10.20,11.77))<.08:dot(im,xy([x+g*69+24.9*(1-v),326+v*45]),1.0*scale,FG)
  idx=int(a['col'])
  if t>10.52:
   # Highlight contributing source rows in their actual column for F184.
   outline(831.4+idx*5.75,327.7,5.75,69,step(t,10.52,11.41),G,3)
   for i,w in enumerate(a['weights'][:,idx]):
    if w>0 and t>10.71+.068*i:dot(im,xy([831.4+(idx+.5)*5.75,327.7+(i+.5)*5.75]),max(1,scale*1.45*min(1,np.sqrt(w*8))),G if i==idx else FG)
 if 11.67<t<14.6:
  for j in range(4):
   travel([[674,311],[674,264]],11.85+j*.17,12.68+j*.17,M)
   travel([[475,235],[654,235]],12.14+j*.21,13.11+j*.21,violet)
   travel([[475,253],[654,253]],12.14+j*.21,13.11+j*.21,M)
   travel([[808,225],[808,214],[808,195],[808,182]],13.18+.2*j,13.95+.2*j,M)
 if 13.76<t<17.32:
  for j in range(3):
   for side in (-1,1):
    travel([[808,134.8],[808,126.8],[808+side*34,114.8],[808+side*69,114.8]],13.99+.22*j,14.68+.22*j,M)
  for j in range(2):
   xx=[579.5,691.5][j]
   pts=[xx,43.5]+(a['contact_uv'][j]-[778,115]+.5)/3
   if t>14.69+j*.20:
    for idx,q in enumerate(pts):
     dot(im,xy(q),scale*(2.9+.9*sin(t*7)),BG,2)
   # The second depth-velocity solution is a sensitivity check in the paper.
   xx=[847.,960.][j]
   q=np.array([xx,43.5])+(a['projected'][0,j]-[827,115]+.5)*(78/182)
   n=max(1,round(101*step(t,15.41,16.81)))
   if t>15.41:
    curve(im,xy(q[:n]),FG if j==0 else orange,2)
    beacons(q[n-1],G,1.44)

 # Only the branches traversed by the camera are in focus. Matte edges remain in graph coordinates.
 cuts=[
  (0.,1.47,2.39,3.32,(20,295,248,438)),
  (2.50,3.22,3.75,4.70,(20,289,489,438)),
  (3.69,4.76,6.30,7.56,(14,180,474,285)),
  (6.21,7.46,8.79,9.71,(8,0,510,158)),
  (9.74,10.60,11.8,12.91,(545,297,1075,438)),
  (11.83,12.98,13.85,14.9,(465,182,1068,282)),
  (13.89,14.84,16.72,17.93,(541,0,1076,155))]
 if 0<t<17.95:
  # Suppress unrelated parts at the stationary stops and let the connections open on each move.
  gx=(np.arange(480,dtype='float32')*4+2-off[0])/scale
  gy=(np.arange(270,dtype='float32')*4+2-off[1])/scale
  mat=np.zeros((270,480),np.float32)
  amt=0
  for start,hold,end,fade,rect in cuts:
   u=window(t,start,hold,end,fade)
   if u<=.001:continue
   x1,y1,x2,y2=rect
   dx=np.clip(np.minimum(gx-x1,x2-gx)/9.+1.,0,1)
   dy=np.clip(np.minimum(gy-y1,y2-gy)/9.+1.,0,1)
   active=dy[:,None]*dx[None,:]
   if start==0:
    # Keep the whole right frame stack and the 32-frame count, reveal the query-time box with the decoder.
    zz=np.clip((gx-196)/7,0,1)[None,:]*np.clip((gy-314)/6,0,1)[:,None]*np.clip((353-gy)/6,0,1)[:,None]
    active*=1-zz
   mat=np.maximum(mat,(active*u).astype('float32'))
   amt=max(u,amt)
  mask=np.clip(1-.985*(amt-mat),.015,1)
  # Isolate the title tab whenever a close-up crosses its baseline.
  if (7.0<t<9.7) or (14.<t<17.8):
   extra=np.clip(np.minimum(gx-451,620-gx)/6,0,1)[None,:]*np.clip((gy[:,None]-141)/6,0,1)
   mask=np.minimum(mask,1-extra*amt*.97)
  if 11.89<t<14.67:
   trim=window(t,11.89,12.62,14.13,14.67)
   mask=np.minimum(mask,1-np.clip((183.-gy[:,None])/1.5,0.,1.)*trim)
  if 4.0<t<6.86:
   xstrip=np.clip((gx-465)/10,0,1)[None,:]
   mask=np.minimum(mask,1-xstrip*amt*.94)
  m8=cv2.resize(np.uint8(mask*255),(W,H))
  m8=cv2.cvtColor(m8,cv2.COLOR_GRAY2BGR)
  image0=np.full_like(im,BG)
  im=cv2.add(cv2.multiply(im,m8,scale=1/255),cv2.multiply(image0,255-m8,scale=1/255))

 # Edge mattes keep the same reading area when moving between densely packed elements.
 h0=118;hh=125
 g=step(t,.62,1.24)
 if g>0:
  im[:h0]=shadow(im[:h0],BG,g)
  im[-hh:]=shadow(im[-hh:],BG,g)
  for j in range(12):
   oe=g*(1-step(j,0,11))
   im[h0+4*j:h0+4*j+4]=shadow(im[h0+4*j:h0+4*j+4],BG,oe)
   im[-hh-4*j-4:-hh-4*j]=shadow(im[-hh-4*j-4:-hh-4*j],BG,oe)
  x=step(t,.90,1.42)
  mark(im,a=x)
  tx(im,'成都混合团体世界杯    /    张本美和    1–1',1844,75,26,'c',MUT,x,1)
 stages=[
  (1.04,4.16,'多点查询','在 32 帧视频中采样球面和掌缘'),
  (4.16,6.72,'交叉注意力','点查询通过 8 层交叉注意力读取视频特征'),
  (6.72,9.42,'深度与轨迹','逐帧解码场景深度，跟踪 12 次曝光中的球心'),
  (9.42,12.28,'跨帧融合','用 112 个球台锚点统一坐标，F184 的跨帧深度贡献为 72.6%'),
  (12.28,14.50,'三维弹道','结合深度与图像轨迹，在重力和空气阻力约束下拟合球路'),
  (14.50,17.40,'离手与纵深','由球掌间距定位离手，改变纵深初速检验角度变化'),
  (17.40,18.93,'TossScope','单目视频中的三维发球测角')]
 for j,(start,stop,title,caption) in enumerate(stages):
  aa=window(t,start,start+.26,stop-.21,stop)
  if aa<=0:continue
  tx(im,title,84,1028+8*(1-aa),36,'c' if j<6 else 'b',M,aa)
  tx(im,caption,392,1029+8*(1-aa),32,'c',FG,aa)
  line(im,(320,998),(320,1032),tint(BG,DIM,aa),2)
 for j,(start,stop,_,_) in enumerate(stages):
  frac=clip((t-start)/(stop-start))
  x0=74+253*j
  if t>1.04:
   line(im,(x0,956),(x0+239,956),tint(BG,RULE,g),1)
   if frac>0:line(im,(x0,956),(x0+239*frac,956),tint(BG,M,g),2)
 animate_readouts(im,t,a)
 if t<2.89:im=unfold(im,t,xy,scale)
 if t>=18.49:
  # Return to the same six-source layout, then push into the next serve.
  ww=flow(t,18.49,19.2)
  cut=overview(4.46+1.86*flow(t,18.96,20.0),1)
  im=mix(im,cut,ww)
 return im


def frame(i):
 t=i/FPS
 if t<6.3:return overview(t)
 if t<26.3:return walk(t-6.3)
 t-=20
 if t<12.5:
  im=inspection(t)
  return lift(im,t-12.5) if t>11.59 else im
 if t<25.5:return hero(t)
 t-=5
 if t<25:return compare(one,t-20.5,0)
 if t<50:
  idx=int((t-25)/5)+1
  tm=(t-25)%5
  im=compare(R[ORDER[idx]],tm,idx)
  if tm<.27:
   last=compare(R[ORDER[idx-1]],4.98 if idx>1 else 4.49,idx-1)
   v=step(tm,-.02,.27)
   im=mix(last,im,v)
  return im
 return end(t-50)
def render(n):
 pieces=[(0,189),(189,489),(489,789),(789,975),(975,1500),(1500,1875),(1875,2250),(2250,2475)]
 start,stop=pieces[n]
 dest=B/f'cut{n}.mp4'
 cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','30','-i','-','-an','-vf','scale=flags=accurate_rnd+full_chroma_int:in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-crf','17.0','-preset','fast','-threads','5','-movflags','+faststart',str(dest)]
 t=time.perf_counter()
 with subprocess.Popen(cmd,stdin=subprocess.PIPE) as pipe:
  for i in range(start,stop):
   im=frame(i)
   assert im.shape==(1080,1920,3)
   pipe.stdin.write(im.tobytes())
  pipe.stdin.close()
  assert pipe.wait()==0
 print(n,dest.stat().st_size,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='render':
  import concurrent.futures
  with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
   list(pool.map(render,list(map(int,sys.argv[2:])) or range(8)))
 if sys.argv[1]=='still':
  for tm in map(float,sys.argv[2:]):
   cv2.imwrite(str(B/(str(tm)+'.png')),frame(int(tm*30)))


