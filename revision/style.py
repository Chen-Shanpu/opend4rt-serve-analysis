"""TossScope motion master. Camera crops + measured reconstruction + reference broadcasts.
See README.md for the original footage and local render dependencies.
"""
import numpy as np, cv2, sys, math, functools, subprocess, os, time, json
from pathlib import Path
from types import SimpleNamespace
from PIL import Image, ImageFont, ImageDraw
from math import sin,cos,pi
B=Path(__file__).resolve().parent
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
def video(o,s):
 return o.images[min(len(o.images)-1,max(0,int(s*o.fps+.001)))]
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
ENDS={k:[v['settled_release_px'],v['settled_apex_px']] for k,v in json.loads((B.parent/'research/demo/scene/shots.json').read_text('utf8')).items()}
def end(t,previous):
 im=base()
 if t<.48:im=mix(previous,im,step(t,0,.48))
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
