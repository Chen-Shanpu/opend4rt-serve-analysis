"""One continuous shot: 14 observations, 4D fit, release and angle."""
from dynamic import *
import hand_part
from PIL import ImageFont
RMS=np.sqrt(np.mean(np.sum(((lambda x:x[:,:2]/x[:,2:])((at(ns)*dat['rise']@dat['basis'].T+dat['start'])@dat['reference_K'].T)-dat['stabilized'])**2,axis=1)))
assert len(obs)==14 and abs(angle-np.degrees(np.arctan2(hor,peak[2])))<1e-6
def lin(t,x,y):return np.interp(t,x,y)
# An orthographic camera rotates around the actual flight. Its final optical
# axis is normal to the flight plane. The vertical and chord need no correction.
kf=A([
 [0.,-4.5,4.1,156,765,535,.06,.94],
 [1.18,-3,4.5,180,751,552,.12,.98],
 [3.04,3.3,5.2,332,684,682,.88,.99],
 [5.48,9.8,7.1,447,683,734,1.,.98],
 [8.35,17.,7.85,426,637,704,1.,.94],
 [10.19,23.8,8.5,449,607,735,1.,.94],
 [11.3,26.,8.9,464,591,759,1.,.92],
 [13.22,20.,6.,481,578,768,1.,.93],
 [14.70,13.5,4.6,490,564,764,1.,.94],
 [15.97,19.6,5.2,505,628,787,1.,.91],
 [17.53,40.3,7.4,516,768,784,1.,.79],
 [18.99,61.2,1.31,544,877,813,1.,.7],
 [19.8,yaw,0.,562,884,814,1.,.68],
 [23.1,yaw,0.,562,884,814,1.,.68]])
params_cam=PchipInterpolator(kf[:,0],kf[:,1:],axis=0)
track=PchipInterpolator([0.,.9,2.22,2.74,3.15,8.27,8.82,10.68,11.31,14.15,14.68,15.21,15.75,18.13,18.64,23.1],[-9.,-9.,r-.62,r,r+.8,7.16,8.,8.,6.67,-7.28,r,r,-6.88,-.7,apex,apex])
def head(im,pt,txt,weight,sz=29,anchor='mm',col=INK,bold=False):
 if weight<.002:return
 def show(tmp):
  ImageDraw.Draw(tmp).text(tuple(np.rint(pt).astype(int)),txt,font=font(sz,bold),fill=col,stroke_fill=WHITE,stroke_width=4,anchor=anchor)
 layer(im,show,weight)
def triad(im,cam):
 p=A([160.,862.])
 # Scale and origin are fixed on screen. Pose is the scene pose.
 for v,txt,disp in [(Z,'Z',[0,-21]),(A([0,1,0]),'Y',[21,-21]),(A([1,0,0]),'X',[17,2])]:
  v=cam(v)-cam(zero)
  e=p+107*v/cam.scale
  vec=(e-p)/np.linalg.norm(e-p);axis=A([-vec[1],vec[0]])
  stroke(im,[p,e],SL,3)
  line(im,[e-vec*13+axis*4,e,e-vec*13-axis*4],SL,3)
  label(im,e+disp,txt,22,INK)
 dot(im,p,4,BLUE)
@lru_cache(100)
def marble(Radius):
 # Analytic lighting of an orthographically projected 3D sphere.
 rr=int(Radius); k=(rr+6)*4; coord=(np.arange(2*k)+.5-k)/(rr*4)
 X,Y=np.meshgrid(coord,coord)
 R2=X*X+Y*Y;Z=np.sqrt(np.maximum(0.,1.-R2))
 L=np.clip(-.48*X-.6*Y+.65*Z,-.48,1)
 high=np.clip(-.28*X-.33*Y+.9*Z,0,1)**24
 light=(np.clip(.61+.36*L+.19*high+.16*(1.-Z)**4,0.,1.))[:,:,None]
 c=A([60,80,112])+(A([255.,255.,255.])-A([60,80,112]))*light
 c[R2>1]=INK;c[R2>(1+2./rr)**2]=WHITE
 alpha=255*(R2<=(1+4./rr)**2)
 return Image.fromarray(np.dstack((c,alpha)).astype('uint8'),'RGBA').resize((2*rr+12,2*rr+12),Image.Resampling.LANCZOS)
def ball(im,p,radius):
 k=round(radius);v=marble(k)
 im.paste(v,(round(p[0])-k-6,round(p[1])-k-6),v)
def windowtext(im,txt,a):
 if a>.002:heading(im,txt,a)
def legend(im,t,frame):
 # Show an acquisition tick at each actual observation time, with gaps at dropped frames.
 a=window(t,3.03,9.69,.34)
 def ticks(tmp):
  Y=1017;left=616;right=1304
  ix=lambda z:left+(z-ns[0])/(ns[-1]-ns[0])*(right-left)
  u=ix(max(frame,ns[0]))
  line(tmp,[[left,Y],[right,Y]],LIGHT,2)
  if u>left:line(tmp,[[left,Y],[u,Y]],BLUE,3)
  for k,g in enumerate(ns):dot(tmp,[ix(g),Y],7 if g<=frame else 5,BLUE if g<=frame else LIGHT)
  dot(tmp,[u,Y],11,WHITE,BLUE,4)
  m=(ns<=(frame+.0001)).sum()
  label(tmp,[left-39,Y-2],'球心观测',28,SL,'rm')
  label(tmp,[right+46,Y-2],f'{m:02d}  /  14',28,INK,'lm')
 layer(im,ticks,a)
 b=window(t,9.69,14.27,.45)
 text(im,[960,1011],f'14 点拟合     回投均方根误差  {RMS:.2f} 像素',b,29,SL)
 text(im,[960,1011],'离手位置由球心与掌缘的相对运动确定',window(t,14.21,17.39,.45),28,SL)
def measure(im,t,cam):
 p,tip,vert=cam([zero,peak,Z])
 b=sm(t,17.64,18.54)
 def guide(tmp):
  stroke(tmp,[p,mix(p,vert,sm(t,17.59,18.65))],SL,3,11)
  if t>18.56:stroke(tmp,[vert,mix(vert,tip,sm(t,18.56,19.46))],SL,3,10)
 layer(im,guide,b)
 a=sm(t,18.74,19.76)
 if a>0:stroke(im,[p,mix(p,tip,a)],INK,4)
 if t>=19.74:
  ang=math.radians(angle)*np.linspace(0,sm(t,19.74,20.44),64)
  arc=np.cos(ang[:,None])*Z+np.sin(ang[:,None])*(peak-Z)/hor
  stroke(im,cam(arc*.308),INK,4)
  layer(im,lambda tmp:mt(tmp,p+[48,-207],r'\theta',39,INK),sm(t,20.16,20.56))
 point(im,p,False,10)
 head(im,p+[-22,36],'离手点',1.,29,'rm')
 head(im,tip+[0,-63],'最高点',sm(t,18.34,18.86),29)
 head(im,vert+[-20,0],'竖直',sm(t,18.61,19.37),27,'rm',SL)
 layer(im,lambda tmp:mt(tmp,(p+vert)/2+[-21,1],r'\Delta h',32,SL,'rm'),sm(t,19.06,19.65))
 layer(im,lambda tmp:mt(tmp,(tip+vert)/2+[0,-29],r'\Delta r',32,SL),sm(t,19.47,19.92))
 x0=413
 text(im,[x0,300],'三维回抛角',sm(t,18.57,19.37),42,INK,'mm',True)
 layer(im,lambda tmp:mt(tmp,[x0,636],r'\theta=\arctan\!\left(\frac{\Delta r}{\Delta h}\right)',47,INK),sm(t,19.2,19.98))
 text(im,[x0,466],f'{angle:.2f}°',sm(t,20.13,20.81),109,BLUE,'mm',True)
 text(im,[x0,774],'单机位   ·   14 点三维拟合',sm(t,20.21,20.94),28,SL)
@lru_cache(2)
def opening():return hand_part.draw(10.72)
def draw(t):
 phi,el,scale,cx,cy,focus,strength=params_cam(t)
 cam=Lens(phi,el,scale,cx,cy)
 frame=float(track(t))
 im=render(frame,cam,focus,strength,0.,1.55+.05*sm(t,15.,19.8),3)
 windowtext(im,'在动态点云中定位球心',window(t,.26,8.96,.55))
 windowtext(im,'用 14 个观测点拟合三维轨迹',window(t,8.88,14.55,.51))
 windowtext(im,'从离手到最高点',sm(t,14.59,15.11))
 layer(im,lambda tmp:triad(tmp,cam),window(t,4.28,17.7,.55))
 pos=cam(at(frame))
 legend(im,t,frame)
 # Accumulate actual samples. Reveal the fitted line backwards to release.
 length=sm(t,8.82,11.53)
 if length>0:
  hi=8-(8-apex)*sm(t,14.81,16.84)
  segment=cam(at(np.linspace(8+(r-8)*length,hi,205)))
  stroke(im,segment,BLUE,6)
  if length<1:point(im,segment[0],False,8)
 alpha=1-sm(t,14.73,16.33)
 if t>3 and alpha>.002:
  def markers(tmp):
   for k,o in enumerate(cam(obs)):
    if ns[k]<=frame+1e-4 or t>8.8:
     point(tmp,o,True,8)
  layer(im,markers,alpha)
 if t>11.52 and t<=17.55:
  point(im,cam(zero),False,10)
  head(im,cam(zero)+[-40,40],'离手点',sm(t,11.52,12.14),29,'rm')
 if t>17.55:measure(im,t,cam)
 # A hollow locator during acquisition and a solid, lit ball on fitted replay.
 locator=window(t,3.04,9.29,.36)
 if locator>0:
  q=cam(PchipInterpolator(ns,obs,axis=0)(max(frame,ns[0])))
  def locate(tmp):
   ball(tmp,q,cam.scale*.054)
   ring(tmp,q,round(cam.scale*.054+11))
  layer(im,locate,locator)
 if t>=11.47:
  layer(im,lambda tmp:ball(tmp,pos,cam.scale*.059),sm(t,11.47,12.16))
 if t<.74:return Image.blend(opening(),im,sm(t,0,.72))
 return im
if __name__=='__main__':
 print('angle',angle,'rms',RMS,flush=True)
 if 'preview' in sys.argv:preview(draw,[1.2,2.58,3.7,4.94,6.09,7.7,8.92,10.,11.49,13.65,14.69,16.7,17.9,18.82,19.59,20.01,20.56,22.9],'d4/stage/cut')
 else:
  draw(21.7).save(out/'angle.png')
  draw(12.84).save(out/'fit.png')
  encode('d4/stage/finale',draw,23.1)

