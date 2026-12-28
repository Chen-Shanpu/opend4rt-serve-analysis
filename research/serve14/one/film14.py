import sys
sys.path.insert(0,"d4")
from viz import *
from measured import all14 as fit, fr, n, raw, r, obs, ROOT
from cal.camera4b import stabilize
from flight_movie import cropped
import hand_part
out=ROOT.parents[2]/'outputs'/'serve4b_14'
out.mkdir(exist_ok=True,parents=True)
px=fit.pixels(r)
peak=fit.xyz(fit.t); hor=np.linalg.norm(peak[:2]); yaw=np.degrees(np.arctan2(peak[1],peak[0]))
theta=math.degrees(math.atan2(hor,peak[2]))
rms=np.sqrt(np.mean(np.sum((fit.pixels(n)-obs)**2,axis=1)))
assert len(fr)==len(n)==14 and abs(theta-fit.angle)<.00001
assert np.max(np.abs(stabilize(raw,fr,17)-obs))<.01
orig=A([1120.,819.])
def flat(p):return orig+(p-px)*11.
def axes(im):
 for y in range(0,51,10):
  at=orig+[0,-11*y]
  line(im,[at-[9,0],at],SL,2)
  label(im,at-[20,1],str(y),26,SL,'rm')
  if y:line(im,[at,at+[555,0]],(224,231,236),2)
 for x in range(0,51,10):
  at=orig+[x*11,0]
  line(im,[at,at+[0,9]],SL,2)
  label(im,at+[0,64],str(x),26,SL)
 line(im,[orig+[0,-620],orig,orig+[555,0]],SL,3)
 label(im,[1104,151],'向上（像素）',28,SL,'lm')
 label(im,[1400,951],'向右（像素）',28,SL)
def legend(im):
 point(im,[1418,156],False,9)
 label(im,[1440,155],'原片球心',27,SL,'lm')
 line(im,[[1604,156],[1653,156]],BLUE,5)
 label(im,[1671,155],'轨迹回投',27,SL,'lm')
def state(t):
 m=np.interp(t,[.32,5.55,5.99,8.28,9.12,14.08],[n[0],n[-1],n[-1],n[0],n[0],n[-1]])
 return int(np.argmin(abs(n-m)))
def photo(tmp,t,j):
 frame=int(fr[j])
 u=cropped(tmp,frame,[80,157,880,877],[525.,294.],132.)
 to=lambda z:u(stabilize(z,17,frame))
 k=sm(t,5.77,8.36)
 if k:
  path=to(fit.pixels(np.linspace(8,8+(r-8)*k,245)))
  stroke(tmp,path,BLUE,4)
 if t<8.5:
  for pt in to(obs[:j]):point(tmp,pt,False,6)
 else:
  for pt in to(obs):point(tmp,pt,True,6)
 ring(tmp,u(raw[j]),23)
 label(tmp,[478,931],f'原片    第 {frame} 帧',31)
 if t<5.8:
  a=1-sm(t,5.36,5.8)
  for i,x in enumerate(np.linspace(195,765,len(n))):
   dot(tmp,[x,997],8 if i==j else 4,color(BLUE if i<=j else LIGHT,a))
 else:
  text(tmp,[480,997],'从飞行轨迹反推离手位置',window(t,5.8,8.86,.36),28,SL)
  text(tmp,[480,997],f'14 点回投均方根误差    {rms:.2f} 像素',sm(t,8.83,9.39),28,SL)
zero=np.zeros(3)
Z=A([0.,0.,1.])
camdata=PchipInterpolator([8.34,9.78,11.64,13.95,15.6,17.67],
 A([[0.,3.4,540,1120,815],[24.,12.,442,1041,718],[46.,17.,406,1015,708],[57.,13.,416,1014,715],[33.,13.,531,501,756],[yaw,0.,630,262,855]]),axis=0)
def view(t):
 phi,el,scale,x,y=camdata(np.clip(t,8.34,17.67))
 c,s=np.cos(np.radians(phi)),np.sin(np.radians(phi))
 e=np.radians(el)
 rot=A([[c,s,0],[-s*math.sin(e),c*math.sin(e),-math.cos(e)]])
 return lambda p:A([x,y])+scale*(A(p)@rot.T)
def worldgrid(im,pr):
 soft=(222,230,235)
 for i in range(6):line(im,pr([[.2*i,0,0],[.2*i,1.8,0]]),soft,2)
 for i in range(10):line(im,pr([[0,.2*i,0],[1,.2*i,0]]),soft,2)
 for end,txt,off in [([0,0,1.19],'竖直',[0,-35]),([1.08,0,0],'横向',[-15,-31]),([0,1.73,0],'纵深',[0,34])]:
  a,b=pr([zero,end]);line(im,[a,b],SL,2,10 if end[2] else 0)
  v=(b-a)/np.linalg.norm(b-a);w=A([-v[1],v[0]])*6
  line(im,[b-v*16-w,b,b-v*16+w],SL,3)
  label(im,b+off,txt,26,SL)
 line(im,pr([peak,peak*[1,1,0],zero]),(137,160,176),2,9)
def measurement(im,t,pr):
 p,b=pr([zero,peak])
 vert=pr(Z)
 a=sm(t,17.23,18.22)
 def guides(tmp):
  line(tmp,[p,vert],SL,3,12)
  line(tmp,[vert,b],(138,158,174),3,10)
 layer(im,guides,a)
 line(im,[p,mix(p,b,sm(t,17.56,18.75))],INK,4)
 point(im,p,False,11);point(im,b,False,11)
 text(im,p+[0,58],'离手点',a,31)
 text(im,b+[32,-1],'最高点',a,31,INK,'lm')
 text(im,vert+[-21,-2],'竖直',a,28,SL,'rm')
 layer(im,lambda tmp:mt(tmp,(p+vert)/2+[-26,0],r'\Delta h=1.000',28,SL,'rm'),a)
 layer(im,lambda tmp:mt(tmp,(b+vert)/2+[0,-38],r'\Delta r=%.3f'%hor,29,SL),a)
 u=sm(t,18.18,19.23)
 if u:
  angle=np.linspace(0,math.radians(theta)*u,71)
  line(im,p+166*np.c_[np.sin(angle),-np.cos(angle)],INK,4)
  layer(im,lambda tmp:mt(tmp,p+[78,-205],r'\theta',39,INK),sm(t,18.72,19.31))
 x=1423
 text(im,[x,301],'三维回抛角',sm(t,17.65,18.32),42,INK,'mm',True)
 text(im,[x,488],f'{theta:.2f}°',sm(t,18.81,19.56),108,BLUE,'mm',True)
 layer(im,lambda tmp:mt(tmp,[x,682],r'\theta = \arctan\!\left(\frac{\Delta r}{\Delta h}\right)',47,INK),sm(t,18.21,18.8))
 text(im,[x,809],'单机位    14 点轨迹拟合',sm(t,19.0,19.62),30,SL)
 text(im,[x,872],'以离手至最高点的上升高度为 1',sm(t,19.0,19.62),27,SL)
def draw(t):
 im=page();j=state(t);pr=view(t)
 heading(im,'逐帧定位 14 个球心',window(t,.1,5.69,.45))
 heading(im,'用 14 个球心拟合三维轨迹',window(t,5.6,9.06,.42))
 heading(im,'将三维轨迹投回原片',window(t,8.98,14.61,.53))
 heading(im,'从离手点到最高点',sm(t,14.73,15.43))
 layer(im,lambda a:photo(a,t,j),1-sm(t,14.09,14.95))
 layer(im,axes,1-sm(t,8.32,9.04))
 layer(im,legend,window(t,5.51,8.94,.43))
 a=sm(t,8.35,10.15)
 layer(im,lambda tmp:worldgrid(tmp,pr),window(t,9.44,16.31,.78))
 def here(v):return mix(flat(fit.pixels(v)),pr(fit.xyz(v)),a)
 k=sm(t,5.77,8.36)
 if k and t<=14.7:line(im,here(np.linspace(8,8+(r-8)*k,270)),BLUE,5)
 if t>14.7:
  n0=8+(fit.t-8)*sm(t,14.76,17.)
  line(im,here(np.linspace(r,n0,220)),BLUE,6)
 if t<=15.9:
  uv=mix(flat(obs),here(n),sm(t,8.35,9.96))
  def markers(tmp):
   for pt in uv[:(j+1 if t<5.65 else 14)]:point(tmp,pt,False,9)
  layer(im,markers,1-sm(t,14.22,14.8))
  layer(im,lambda tmp:ring(tmp,uv[j],21),max(1-sm(t,5.32,5.65),window(t,9.,14.55,.37)))
 if 7.95<t<17.3:
  pt=here(r)
  layer(im,lambda tmp:point(tmp,pt,False,10),sm(t,7.95,8.43))
  text(im,pt+[-22,38],'离手',window(t,8.85,16.9,.46),27,INK,'rm')
 if 9.8<t<17.32:
  layer(im,lambda tmp:point(tmp,here(fit.t),False,10),sm(t,9.8,10.45))
  text(im,here(fit.t)+[0,-44],'最高点',window(t,10.2,16.84,.48),27,INK)
 if t>17.26:measurement(im,t,pr)
 if t<.6:return Image.blend(hand_part.draw(10.72),im,sm(t,0,.58))
 return im
if __name__=='__main__':
 print(theta,hor,rms)
 if 'preview' in sys.argv:
  preview(draw,[1.35,5.52,7.4,8.31,9.55,10.28,11.14,13.9,14.76,15.42,16.31,17.21,18.28,19.25,21.3],'d4/one/endpr')
 else:
  draw(21.).save(out/'angle14.png')
  draw(11.45).save(out/'reprojection14.png')
  encode('d4/one/flight14',draw,23.1)

