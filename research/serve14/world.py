from viz import *
import hand_part
ROOT=D/'d4'
class Shot:
 def __init__(self,k,depth):
  src=np.load(ROOT/f'motion_{k}.npz')
  z=np.load(ROOT/f'model/{k}_surface.npz')
  self.pts=z['xyz'][...,[0,2,1]] * np.float32([1,1,-1])
  self.pts[...,1]-=depth
  self.frames=z['frames']
  self.Z=depth
  self.xy=z['box'][:2];self.wh=z['box'][2:]-self.xy
  self.q=src['qi'];self.uv=src['uv']
  h,w=self.pts.shape[1:3]
  uv=np.mgrid[:h,:w][::-1].transpose(1,2,0)/[w-1,h-1]
  self.grid=uv
  self.source=((uv*255+.5)*self.wh/256+self.xy-.5).astype('f4')
  with np.load(ROOT/f'model/{k}_temporal.npz') as v:
   self.real=v['track_xyz_3d'][self.q,np.arange(len(self.q))][:,[0,2,1]]*[1,1,-1]-[0,depth,0]
   self.track=(v['track_uv_2d'][:,:len(self.q)]*255+.5)*self.wh/256+self.xy-.5
 @lru_cache(70)
 def colors(self,j):
  return cv2.remap(rgb(self.frames[j]),self.source,None,cv2.INTER_LINEAR).astype('f4')/255
 def view(self,j):
  x,y=self.xy;w,h=self.wh
  return rgb(self.frames[j])[y:y+h,x:x+w]
 def render(self,j,cam,dia,lift=1):
  p=self.pts[j]
  if lift<1:
   q=cam.dist/cam.focal
   plane=np.zeros_like(p)
   plane[...,0]=(self.grid[...,0]-.5)*1920*q
   plane[...,2]=(.5-self.grid[...,1])*960*q
   p=mix(plane,p,lift)
  gl.begin(cam)
  g=gl.Geo(p,gl.Z,self.colors(j).reshape(-1,3))
  g.render(2,1.,1.,dia*cam.dist)
  g.release()
  return gl.finish()
e=Shot('e',4.94);s=Shot('s',4.35)
def camicon(im,pos,w=75,c=INK,flip=False):
 # Perspective frame and camera centre
 pts=A([[0,0],[.75,-.38],[1,-.27],[1,.3],[.75,.40]])*[(-w if flip else w),w]+pos
 line(im,pts[[1,2,3,4,1]],c,3)
 for i in range(1,5):line(im,pts[[0,i]],c,2)
 dot(im,pts[0],5,c)
 line(im,[pts[1]*.66+pts[2]*.34,pts[1]+[w*.125,-.072*w],pts[1]*.25+pts[2]*.75],c,2)
def timebar(im,x0,x1,y,j,count=32):
 xx=np.linspace(x0,x1,count)
 line(im,[[x0,y],[x1,y]],LIGHT,2)
 line(im,[[x0,y],[xx[j],y]],BLUE,3)
 for i,x in enumerate(xx):dot(im,[x,y],8 if i==j else 4,BLUE if i<=j else LIGHT)
def rawpic(im,j,where,detail=0,mark=0):
 a,b,c,d=where
 box=np.r_[e.xy,e.wh]
 if detail>0:box=mix(box,np.r_[s.xy,s.wh],detail)
 sc=A([c-a,d-b])/box[2:]
 mat=np.column_stack([np.diag(sc),sc*(.5-box[:2])-.5])
 arr=cv2.warpAffine(rgb(int(e.frames[j])),mat,(round(c-a),round(d-b)),flags=cv2.INTER_CUBIC)
 im.paste(Image.fromarray(arr),(round(a),round(b)))
 def transform(pt):return (pt+.5-box[:2])*sc+[a,b]
 if mark>0:
  top=transform(s.xy-.5);bot=transform(s.xy+s.wh-.5)
  def win(tmp):
   line(tmp,[top,[bot[0],top[1]],bot,[top[0],bot[1]],top],INK,6)
   line(tmp,[top,[bot[0],top[1]],bot,[top[0],bot[1]],top],WHITE,3)
  layer(im,win,mark)
 return transform
def keymap():
 return createcam([
 (0,-90,0,4.94, 0,0,0, 2960,960,540),
 (1.15,-90,0,4.94, 0,0,0, 2960,960,540),
 (2.65,-80,4,5.46, 0,0,.02, 2350,940,535),
 (4.45,-76,5,6.4, 0,0,.02, 1650,1325,518),
 (7.2,-87,2,6.28, 0,0,.05, 1710,1325,518),
 (10.8,-103,5,6.25, 0,0,.055, 1680,1324,518),
 (12.95,-95,3,6.0, 0,0,.01, 1700,1310,515)])
camera=keymap()
def start(t):
 if t<=4.2:j=14
 elif t<=10.8:j=min(31,max(0,round(31*(t-4.2)/6.6)))
 else:j=14
 c=camera(t)
 im=e.render(j,c,5.9-2.15*sm(t,1.6,4.46),sm(t,.08,1.54))
 if t<.97:
  src=page();paste(src,e.view(j),[0,60,1920,1020]);im=Image.blend(src,im,sm(t,.1,.96))
 heading(im,'OpenD4RT 逐帧重建动态场景',sm(t,2.86,3.49)*(1-sm(t,11.14,11.67)))
 a=sm(t,3.7,4.21);b=sm(t,10.8,11.38)
 def overlay(tmp):
  rawpic(tmp,j,[58,337,750,683],mark=sm(t,10.95,11.46))
  camicon(tmp,[222,770],67)
  label(tmp,[313,770],f'原片    第 {e.frames[j]} 帧',31,INK,'lm')
  label(tmp,[1330,913],f'第 17 帧相机坐标系     每帧 131,072 点',29,SL)
  timebar(tmp,80,723,873,j)
  label(tmp,[402,936],f'模型输入    {j+1} / 32',27,SL)
 layer(im,overlay,a)
 if 4.2<t<4.48 or 10.8<t<11.14:
  k=4.2 if t<6 else 10.8
  old=start(k)
  im=Image.blend(old,im,sm(t,k,k+(.28 if t<6 else .34)))
 return im
ids=np.arange(11,20)
err=np.linalg.norm(s.track[ids,3:12]-s.uv[3:12,None],axis=-1)
mask=~np.eye(9,dtype=bool)
hits=np.sum(err[mask]<=3.2)
assert hits==34
def close(t):
 tau=sm(t,11.55,13.08)
 j=14 if t<13.55 else min(19,11+int((t-13.55)*9/4.96))
 if t>18.65:j=7
 im=page()
 heading(im,'放大球区，核对跨帧跟踪',sm(t,11.5,12.08)*(1-sm(t,18.19,18.75)))
 rect=mix([58,337,750,683],[104,198,754,848],tau)
 trans=rawpic(im,j,rect,tau,window(t,10.8,12.63,.3))
 cam=gl.Cam(-90-10*math.sin((t-11.93)*.93),4.3,5.25,[0,0,.0],1550,1378,491)
 model=s.render(j,cam,5.2)
 im.paste(model.crop((830,130,1920,884)),(830,130))
 a=window(t,12.4,18.67,.4)
 text(im,[1378,906],'局部点云与逐帧球心查询',a,30)
 if j in ids:
  p=trans(s.uv[j-8]);q=trans(s.track[j,6])
  def marks(tmp):
   path=cam(s.real[3:j-7])
   if len(path)>1:stroke(tmp,path,BLUE,3)
   for v in path[:-1]:point(tmp,v,True,6)
   ring(tmp,path[-1],19)
   ring(tmp,p,24)
   for a1 in ([16,0],[0,16]):stroke(tmp,[q-a1,q+a1],INK,3)
   label(tmp,[423,908],f'第 {e.frames[j]} 帧',30)
   dot(tmp,[184,987],14,None,INK,3)
   label(tmp,[212,986],'原片球心',28,SL,'lm')
   for u in (A([14,0]),A([0,14])):line(tmp,[A([427,987])-u,A([427,987])+u],INK,3)
   label(tmp,[455,986],'从第 17 帧跟踪',28,SL,'lm')
  layer(im,marks,a)
 text(im,[1378,980],'9 帧交叉跟踪    72 次中有 34 次落在球半径内',window(t,14.25,18.7,.45),29,BLUE)
 if t<12.35:
  prev=start(min(t,11.86))
  # Densify the same region of interest as it fills the left view.
  im=Image.blend(prev,im,sm(t,11.55,12.32))
 return im
def draw(t):
 if t<11.55:return start(t)
 if t<18.57:return Image.blend(close(13.54),close(t),sm(t,13.55,13.85)) if 13.55<t<13.85 else close(t)
 return Image.blend(close(18.56),hand_part.draw(.25),sm(t,18.57,19.4))
if __name__=='__main__':
 if 'preview' in sys.argv:preview(draw,[.7,2.45,3.5,4.1,6.6,10.1,11.48,12.5,13.34,15.5,18.36,19.36],'d4/scenepro')
 else:encode('d4/world',draw,19.4)

