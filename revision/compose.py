"""Make the revised 82.5 s presentation from the published v1 and numeric replay."""
import sys,math,json,subprocess,functools
from pathlib import Path
from types import SimpleNamespace
import numpy as np,cv2
import style
from style import (B,BG,FG,MUT,M,G,base,mark,tx,ci,step,clip,flow,lerp,mix,window,blit,centered,cloud,curve,fill,line,dot,shadow,tint,framestrip)
from textures import cases,V
def load(k,key):
 f=np.load(V/f'metadata/{key}.npz')
 x=json.loads((V/f'cases/{key}.json').read_text('utf8'))
 c=np.load(V/f'clouds/{key}.npz')
 rf=next(row for row in __import__('csv').DictReader((V/'comparison.csv').open(encoding='utf-8-sig')) if row['id']==key)
 K,R,T=map(np.asarray,(x['K'],x['R'],x['T']))
 path=c['path'][:51]-c['release']
 profile=np.stack([np.linalg.norm(path[:,:2],axis=1),path[:,2]],1)
 angle=np.rad2deg(np.arctan2(*profile[-1]))
 assert abs(angle-float(rf['v5'])) < 1.e-6
 crop=f['crop_xyxy']
 cam=(c['path']@R.T+T)@K.T
 uv=cam[:,:2]/cam[:,2:]-crop[:2]
 return SimpleNamespace(id=k,key=key,score=rf['score'].replace('-','–'),player=rf['player'],
  steps=c['path_step'],dt=c['step_ids'],trace=uv,uv=np.array(x['uv'])-crop[:2],profile=profile,
  event='澳门世界杯' if k.startswith('M') else '成都混合团体世界杯',
  images=np.load(B/f'texture_{k}.npz')['bgr'],err=abs(angle-float(rf['TTR'])),
  angle=angle,ttr=float(rf['TTR']),fps=round(31/(f['pts_s'][-1]-f['pts_s'][0])),qi=f['qi'],fs=f['frame_ids'])
ORDER=style.ORDER=list(cases)
R=style.R={k:load(k,key)for k,key in cases.items()}
style.mae=np.mean([o.err for o in R.values()])
one=R['M1']
samples=np.load(B.parent/'research/demo/ball_I11.npz')
check=np.load(B/'checks/I11.npz')
dist=np.linalg.norm(samples['xyz']-check['eye'],axis=-1)
weights=samples['weights']
def key(im,x,y,a):
 if a<.01:return
 dot(im,(x,y),6,tint(BG,G,a))
 for dx,dy in [(0,10),(0,-10),(-10,0),(10,0)]:dot(im,(x+dx,y+dy),1.8,tint(BG,G,a*.8))
 tx(im,'反投影球心',x+24,y+9,25,'c',MUT,a)
 line(im,(x+201,y),(x+244,y),tint(BG,M,a),3)
 tx(im,'三维拟合',x+262,y+9,25,'c',MUT,a)
def evidence(im,z):
 # The time in this panel and in the hero geometry is the same observation step.
 a=window(z,2.0,2.53,9.12,9.8)
 if a<.001:return
 f=clip((z-2.)/3.5)
 at=lerp(one.steps[0],one.steps[50],f)
 n=sum(one.dt<=at+1e-8)
 idx=6 if n==0 else int(one.qi[n-1])
 x=1360;y=206;w=480;h=320
 pane=cv2.resize(one.images[idx,50:130,103:223],(w,h),interpolation=cv2.INTER_CUBIC)
 def pp(q):return (np.array(q)-[103,50]+.5)*4-.5
 seg=one.trace[one.steps<=at+.00001]
 if len(seg)>1:
  curve(pane,pp(seg),BG,4);curve(pane,pp(seg),M,2)
 if n>0:
  for uv in pp(one.uv[:n]):
   dot(pane,uv,4,BG);dot(pane,uv,3,G)
  uv=pp(one.uv[n-1])
  dot(pane,uv,14,BG,4);dot(pane,uv,14,G,2)
 # Show the true raw sample distribution along the viewing ray.
 for x0 in range(1176,1920,12):
  im[:,x0:x0+12]=shadow(im[:,x0:x0+12],BG,a*.98*step(x0,1176,1352))
 tx(im,'原机位',x,y-28,30,'c',FG,a)
 tx(im,'F'+str(one.fs[idx]),x+w,y-28,29,'m',G,a,1)
 blit(im,pane,x,y,w,h,a)
 key(im,x+45,y+h+51,a)
 tx(im,'视线距离',x,680,27,'c',FG,a)
 dot(im,[1543,670],4,tint(BG,MUT,a))
 tx(im,'球面查询',1557,678,22,'c',MUT,a)
 dot(im,[1694,670],5,tint(BG,G,a))
 tx(im,'留一帧估深',1708,678,22,'c',MUT,a)
 px=lambda d:x+80+(d-36)*772
 for j in range(3):
  xx=px(36+j*.25)
  line(im,(xx,705),(xx,895),tint(BG,(227,223,217),a*.74),1)
  tx(im,['36.0','36.25','36.5 m'][j],xx,923,22,'r',MUT,a,.5 if j!=2 else 1)
 for j in range(4):
  yy=735+j*45
  b=a*step(at,one.dt[j]-.16,one.dt[j]+.16)
  clr=tint(BG,FG,.25*a+.75*b)
  tx(im,'F'+str(check['frames'][j]),x,yy+7,22,'m',clr)
  line(im,(px(36.),yy),(px(36.5),yy),tint(BG,(235,230,226),a),1)
  if b<.005:continue
  Wj=weights[:,:,j];sel=Wj>0
  ds=dist[:,:,j][sel];ww=Wj[sel]/Wj.max()
  for order,(u,v) in enumerate(sorted(zip(ds,ww))):
   dot(im,(px(u),yy+((order*7)%13)-6),1.9+v**.5,tint(BG,MUT,b*(.42+.45*v**.3)))
  dot(im,(px(check['range_m'][j]),yy),7,BG)
  dot(im,(px(check['range_m'][j]),yy),5.5,tint(BG,G,b))
def hero(z):
 im=cloud('M1',round(z*30)).copy()
 a=step(z,.16,.66);mark(im,a=a)
 tx(im,'四维点云重建',1844,76,30,'c',FG,a*(1-step(z,2.04,2.45)),1,2)
 v=window(z,.36,.93,1.68,2.22)
 tx(im,'澳门世界杯',1818,895,29,'c',MUT,v,1,2)
 tx(im,'林诗栋    5–2',1818,968,50,'c',FG,v,1)
 evidence(im,z)
 b=window(z,2.12,2.78,8.99,9.59)
 tx(im,'其余帧估深，当前帧定位球心',1844,76,28,'c',MUT,b,1)
 a=step(z,10.30,10.76)
 tx(im,'最高点',812,269,27,'c',FG,a,1)
 tx(im,'离手',1136,652,27,'c',FG,a)
 b=step(z,10.51,10.95)
 tx(im,'回抛角',1330,417,30,'c',MUT,b)
 tx(im,f'{one.angle:.3f}°',1323,535+18*(1-b),98,'b',M,b)
 return im
def left(o,t,idx):
 first=idx==0
 im=base()
 if first:
  s=flow(t,0.,.91)
  pic=cloud('orbit',round(t*30))
  if t<.27:pic=mix(hero(12.96),pic,step(t,0,.25))
  centered(im,pic,lerp(960,589,s),lerp(540,563,s),lerp(1920,1178,s),lerp(1080,662.625,s))
 else:
  w=1112+38*flow(t,1.53,4.95)
  centered(im,cloud(o.id,round(30*max(0,t-1.))),592,563,w,w/1.4)
  roi=im[135:234,:1180]
  fade=np.clip((np.arange(135,234,dtype=np.float32)-188)/45,0,1)[:,None,None]
  roi[:]=np.uint8(255-(255-roi)*fade)
 a=step(t,.35,.94) if first else step(t,0,.24)
 mark(im,a=a)
 tx(im,o.player,74,172,47,'cc',FG,a)
 tx(im,o.event+'    '+o.score,74+len(o.player)*50+35,169,27,'c',MUT,a)
 key(im,414,1010,window(t,.7,1.22,4.85,5.6) if first else step(t,1.29,1.71))
 return im
def compare(frame,t,idx):
 o=R[ORDER[idx]]
 if idx==0:
  im=left(o,t,0)
  # V1 embeds the original official replay and its time remapping.
  # The M1 orbit moves fully left of this crop before the reveal.
  x=1190
  im[:,x:]=frame[:,x:]
  return im
 if t<.27:
  prior=left(R[ORDER[idx-1]],4.98 if idx>1 else 4.49,idx-1)
  # V1's crossfade is complete by frame 9. Make a matched incoming exposure.
  q=base()
  if t>.016:
   sample=o.images[max(2,int(t*o.fps+.001))]
   centered(q,sample,595,563,1050,525,1,cv2.INTER_CUBIC)
   tx(q,'原速回放',72,888,25,'c',MUT)
   tx(q,'1×',1118,888,29,'b',M,1,1)
   a=step(t,0,.24)
   mark(q,a=a)
   tx(q,o.player,74,172,47,'cc',FG,a)
   tx(q,o.event+'    '+o.score,74+len(o.player)*50+35,169,27,'c',MUT,a)
  frame[:,:1183]=mix(prior[:,:1183],q[:,:1183],step(t,-.02,.27))
 elif t>32/o.fps-.19:
  # Replace the complete 3D viewport, keeping the replay and its original grade.
  blend=step(t,32/o.fps-.19,min(1.42,32/o.fps+.14))
  view=left(o,t,idx)
  frame[:,:1183]=mix(frame[:,:1183],view[:,:1183],blend)
 # Update the exposure strip at the measured action steps, including gaps.
 if o.id.startswith('C') and t<3.33:
  frame[555:758,1202:1853]=255
  n=int(sum(o.dt<=o.steps[50]))
  sw=min(610,n*131)
  moment=lerp(o.steps[0],o.steps[50],clip((t-1.25)/1.9))
  p=np.interp(moment,np.r_[o.steps[0],o.dt[:n]],np.arange(-1,n))
  framestrip(frame,o,range(n),1216+(614-sw)/2,645,sw,round((sw/n-8)*45/58),p,window(t,.16,.5,3.08,3.30))
 return frame

@functools.lru_cache(1)
def reader():
 return [cv2.VideoCapture(str(B/'original.mp4')),-1,None]
def at(i):
 s=reader();cap=s[0]
 if s[1]==i:return s[2].copy()
 if i!=s[1]+1:cap.set(1,i)
 ok,im=cap.read();assert ok,i
 s[1]=i;s[2]=im
 return im.copy()
@functools.lru_cache(1)
def last():
 return compare(at(2249),149/30,5)
def frame(i):
 if i<975:return at(i)
 if i<1365:
  z=(i-975)/30
  out=hero(z)
  if z<.47:out=mix(at(i),out,step(z,.02,.47))
  return out
 if i<2250:
  idx=(i-1350)//150
  sec=(i-1365)/30 if idx==0 else ((i-1350)%150)/30
  return compare(at(i),sec,idx)
 return style.end((i-2250)/30,last())
def render(idx):
 start,end=[(975,1365),(1365,1800),(1800,2250),(2250,2475)][idx-1]
 cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','1920x1080','-framerate','30','-i','pipe:0','-an','-vf','scale=flags=accurate_rnd+full_chroma_int:in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-crf','16','-preset','fast','-threads','5','-movflags','+faststart',str(B/f'part{idx}.mp4')]
 with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
  for i in range(start,end):p.stdin.write(frame(i).tobytes())
  p.stdin.close()
  assert not p.wait()
 print('render',idx,'done',flush=True)
def run(*args):
 subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y',*args],cwd=B,check=True)
def export():
 run('-i','original.mp4','-an','-map','0:v:0','-c:v','copy','-frames:v','975','part0.mp4')
 (B/'pieces.txt').write_text(''.join(f"file 'part{i}.mp4'\n" for i in range(5)),encoding='ascii')
 run('-f','concat','-safe','0','-i','pieces.txt','-i','original.mp4','-map','0:v','-map','1:a','-c','copy','-movflags','+faststart','-metadata','title=TossScope | 三维球心与弹道复核','-metadata','comment=Reconstructed ball centres use measured rays and leave-one-exposure-out ranges. Blue trajectories retain the original complete fit.','TossScope_v1.1.mp4')
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(max_workers=3) as p:list(p.map(render,[int(j) for j in sys.argv[1:]] or range(1,5)))
 export()
