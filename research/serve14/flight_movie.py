from viz import *
from measured import *
from cal.camera4b import stabilize
import hand_part
origin=A([1140.,832.])
scale=11.3
def flat(uv):return origin+(uv-px0)*scale
def cropped(tmp,frame,where,focus,width):
 x,y,x2,y2=where
 w,h=x2-x,y2-y;z=w/width
 rot=np.c_[np.eye(2)*z,[(w-1)/2,(h-1)/2]-z*A(focus)]
 pic=cv2.warpAffine(rgb(frame),rot,(w,h),flags=cv2.INTER_CUBIC)
 tmp.paste(Image.fromarray(pic),(x,y))
 return lambda uv:(A(uv)-focus)*z+[(x+x2-1)/2,(y+y2-1)/2]
def axes(im):
 for y in range(0,51,10):
  at=origin+[0,-y*scale]
  line(im,[at-[10,0],at],SL,2)
  label(im,at-[23,1],str(y),25,SL,'rm')
  if y:line(im,[at,at+[50*scale,0]],(224,231,236),2)
 for x in range(0,51,10):
  at=origin+[x*scale,0]
  line(im,[at,at+[0,10]],SL,2)
  label(im,at+[0,39],str(x),25,SL)
 line(im,[origin-[0,60*scale],origin,origin+[50*scale,0]],SL,3)
 label(im,[1143,123],'向上（像素）',27,SL,'lm')
 label(im,[1422,940],'向右（像素）',27,SL)
def points(im,arr,j,t):
 for i,pt in enumerate(arr):
  if i>j:break
  g=1 if i<=11 else sm(t,8.64+.79*(i-12),9+.79*(i-12))
  layer(im,lambda tmp:point(tmp,pt,not clear[i],9),g)
def compare(im,t):
 for k,j in enumerate([12,13]):
  g=sm(t,8.48+.79*k,9+.79*k)
  def pic(tmp):
   x=54+439*k;w=405
   uv=cropped(tmp,fr[j],[x,280,x+w,280+w],raw[j],31)
   label(tmp,[x+w/2,218],f'第 {fr[j]} 帧',31)
   a=uv(raw[j]);b=uv(stabilize(plane(n[j]),17,fr[j]))
   ring(tmp,a,44)
   for vec in (A([19,0]),A([0,19])):stroke(tmp,[b-vec,b+vec],INK,3)
   label(tmp,[x+w/2,744],f'偏差  {np.linalg.norm(plane(n[j])-obs[j]):.2f} 像素',31)
  layer(im,pic,g)
 text(im,[479,854],f'两帧回投均方根误差    {test:.2f} 像素',sm(t,9.92,10.42),32,INK,'mm',True)
 def key(tmp):
  dot(tmp,[281,956],15,None,INK,3);label(tmp,[311,954],'原片球心',28,SL,'lm')
  line(tmp,[[519,956],[549,956]],INK,3);line(tmp,[[534,941],[534,971]],INK,3)
  label(tmp,[563,954],'轨迹回投',28,SL,'lm')
 layer(im,key,sm(t,8.93,9.34))
def trace(im,j,t):
 uv=cropped(im,fr[j],[80,157,880,877],[526,293],132)
 P=lambda v:uv(stabilize(v,17,fr[j]))
 if t>=5.45:
  a=sm(t,5.45,7.65)
  stroke(im,P(plane(np.linspace(5,5+(r-5)*a,141))),BLUE,4)
 for k,pt in enumerate(P(obs[:j])):point(im,pt,not clear[k],6)
 ring(im,uv(raw[j]),23)
 label(im,[480,935],f'第 {fr[j]} 帧',31)
 if t<5.81:
  text(im,[480,1002],('球与手掌重叠' if j<3 else '球心清晰可见'),1-sm(t,5.32,5.81),27,SL)
 else:
  text(im,[480,1002],'把清晰段的轨迹延伸到离手时刻',sm(t,5.81,6.24),27,SL)
def proj(t):
 im=page()
 heading(im,'逐帧定位球心，校正镜头移动',window(t,.1,5.32,.4))
 heading(im,'用 9 帧清晰球心拟合画面轨迹',window(t,5.26,8.58,.4))
 heading(im,'用后两帧核对下降段',window(t,8.46,12.37,.46))
 stage=np.interp(t,[.4,5.21,5.66,7.59],[n[0],n[11],n[11],n[0]])
 j=int(np.argmin(abs(n-stage)))
 a=1-sm(t,7.99,8.54);b=sm(t,8.43,8.94)
 layer(im,lambda tmp:trace(tmp,j,t),a)
 layer(im,lambda tmp:compare(tmp,t),b*(1-sm(t,11.69,12.46)))
 layer(im,axes,1-sm(t,11.9,12.61))
 def legend(tmp):
  for x,name,style in [(1459,'拟合',False),(1605,'未参与拟合',True)]:
   point(tmp,[x,133],style,8);label(tmp,[x+21,132],name,26,SL,'lm')
 layer(im,legend,window(t,.51,12.48,.4))
 a=sm(t,5.45,7.65);last=5+2*sm(t,8.2,8.84)+sm(t,9.02,9.63)
 if a>0:line(im,flat(plane(np.linspace(last,5+(r-5)*a,201))),BLUE,5)
 layer(im,lambda tmp:points(tmp,flat(obs),j if t<5.4 else 13,t),1-sm(t,12.22,12.96))
 if t<5.55:layer(im,lambda tmp:ring(tmp,flat(obs[j]),21),1-sm(t,5.21,5.55))
 if t>=7.23:
  layer(im,lambda tmp:point(tmp,origin,False,10),sm(t,7.23,7.68))
  text(im,origin+[-28,47],'离手',window(t,7.34,12.48,.45),27,INK,'rm')
 if t<.58:im=Image.blend(hand_part.draw(10.72),im,sm(t,0,.58))
 return im
if __name__=='__main__':
 if 'preview' in sys.argv:preview(proj,[1.08,2.72,4.71,5.95,7.72,8.96,9.72,11.02,12.96],'d4/fitpre')
 else:encode('d4/fit',proj,13.)

