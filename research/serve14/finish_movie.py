from flight_movie import *
from PIL import ImageDraw
O=np.zeros(3)
AZ=np.array([0.,0.,1.])
def rig(t):
 s=sm(t,1.05,5.23)-sm(t,8.95,11.4)
 return gl.Cam(-90+67*s,3.55+15*s,12,[.4,.73,.465],12*(582-80*s),580,544)
def posfall(t):
 center=mix([1361.,538.],[594,546],sm(t,0,1.84))
 return center+(flat(plane(np.linspace(r,8,250)))-[1361.,538.])
def tints(j):return [BLUE,INK][j]
def ground(im,cam):
 c=(220,230,236)
 for i in range(0,6):
  line(im,cam([[.2*i,0,0],[.2*i,1.8,0]]),c,2)
 for i in range(0,10):
  line(im,cam([[0,.2*i,0],[1,.2*i,0]]),c,2)
 for end,name,delta in [([0,0,1.12],'竖直',[0,-38]),([1.08,0,0],'横向',[30,18]),([0,1.45,0],'纵深',[-5,-38])]:
  a,b=cam([O,end]);line(im,[a,b],SL,2,10 if end[2] else 0)
  v=(b-a)/np.linalg.norm(b-a)
  side=A([-v[1],v[0]])*6
  line(im,[b-16*v-side,b,b-16*v+side],SL,3)
  if name!='纵深' or b[0]-a[0]>485:text(im,b+delta,name,sm(b[0]-a[0],485,560) if name=='纵深' else 1.,27,SL)
 for j,fit in enumerate(fits):
  peak=fit.xyz(fit.t)
  line(im,cam([peak,peak*[1,1,0],O]),(157,179,194),2,8)
with (OUT/'sensitivity.csv').open(encoding='utf-8-sig') as f:
 removed=float(next(row[2] for row in csv.reader(f) if row[:2]==['14','26']))
def right(im,t):
 a=window(t,1.51,10.1,.62)
 b=window(t,4.03,10.1,.7)
 g=window(t,5.31,8.27,.46)
 x=1498
 text(im,[x,220],'离手到最高点的三维回抛角',a,33,INK,'mm',True)
 for j,m in enumerate(fits):
  y=371+j*198
  w=window(t,1.79+j*.65,10.1,.55)
  layer(im,lambda tmp:line(tmp,[[1175,y],[1266,y]],tints(j),6,14*j),w)
  text(im,[1299,y],['全部 14 点','清晰 9 点'][j],w,33,tints(j),'lm')
  text(im,[1798,y-5],f'{m.angle:.2f}°',window(t,3.79+j*.53,10.1,.57),61,tints(j),'rm',True)
  text(im,[1299,y+66],['含手掌重叠帧和下降末段','仅用第 14 至 23 帧中的清晰球心'][j],w,26,SL,'lm')
 text(im,[x,794],'两条轨迹投回同一组 9 帧',g,29,SL)
 text(im,[x,861],f'均方根误差分别为 {all14.rmse:.2f} 和 {core.rmse:.2f} 像素',g,30,INK)
 a=window(t,8.27,10.12,.32)
 text(im,[x,794],'只从全部 14 点中去掉第 26 帧',a,29,SL)
 text(im,[x,866],f'回抛角从 {all14.angle:.2f}° 变为 {removed:.2f}°',a,33,INK,'mm',True)
def spin(t):
 im=page();cam=rig(t)
 heading(im,'让纵深自由变化，比较两组三维轨迹',window(t,.06,6.03,.51))
 heading(im,'画面中的轨迹接近，纵深差异很大',window(t,5.99,10.42,.57))
 layer(im,lambda tmp:ground(tmp,cam),window(t,2.04,9.91,.71))
 rise=sm(t,.49,1.91)
 leave=sm(t,9.42,11.29)
 z=posfall(t)
 for j,m in enumerate(fits):
  a=1 if j==0 else window(t,1.6,10.95,.66)
  p=m.xyz(np.linspace(r,8,250));xy=mix(z,cam(p),rise)
  xy=mix(xy,overlay_uv(plane(np.linspace(r,8,250))),leave)
  def path(tmp):
   w=tints(j);peak=m.xyz(m.t);top2=cam(peak)
   def detail(pic):
    # True angle arc in the individual vertical plane of each 3D candidate.
    theta=np.deg2rad(m.angle)*np.linspace(0,sm(t,3.57,4.89),66)
    h=peak*[1.,1.,0.];h/=np.linalg.norm(h)
    arc=np.sin(theta[:,None])*h+np.cos(theta[:,None])*AZ
    line(pic,cam([O,peak]),w,3,0)
    line(pic,cam(arc*(.29+.095*j)),w,4)
    dot(pic,top2,10,w,WHITE,3)
   stroke(tmp,xy,w,6 if not j else 5,14 if j else 0)
   layer(tmp,detail,window(t,3.46,9.4,.57))
  layer(im,path,a)
 point(im,xy[0],False,10)
 text(im,xy[0]+[-31,29],'离手',window(t,2.15,9.6,.46),27,INK,'rm')
 right(im,t)
 return im
def overlay_uv(coords):
 return (A(coords)-px0)*11.39+[363.,840.]
def imgbox(t):
 # A single stabilized frame. Only the drawn curve represents different times.
 im=page();j=6
 h=sm(t,10.35,11.52)*(1-sm(t,13.82,15.22))
 rect=(112,142,1057,950)
 left,upper,x,y=rect
 w=x-left;hh=y-upper
 if h>.001:
  transform=overlay_uv(np.zeros(2))-[left,upper]
  tile=cv2.warpAffine(rgb(fr[j]),np.c_[np.eye(2)*11.39,transform],(w,hh),flags=cv2.INTER_CUBIC)
  paste(im,tile,rect,h)
 uv=overlay_uv
 p=uv(px0);b=uv(px1)
 trail=uv(plane(np.linspace(r,8,250)))
 v=sm(t,12.,13.99)

 main=uv(plane(np.linspace(r,top,188)))
 layer(im,lambda tmp:stroke(tmp,trail,BLUE,5),1-v)
 stroke(im,main,BLUE,6)
 if h>.01:
  def samples(tmp):
   for k,pt in enumerate(uv(obs)):point(tmp,pt,not clear[k],7)
  layer(im,samples,h)
 uprd=upr
 end=p+uprd*597
 def axis(tmp):
  for col,w in ((WHITE,7),(SL,3)):
   line(tmp,[p,end],col,w,11)
  line(tmp,[end,b],(169,187,199),2,8)
  stroke(tmp,[p,mix(p,b,sm(t,12.58,13.86))],INK,4)
  theta0=math.atan2(uprd[1],uprd[0])
  a=theta0+np.linspace(0,np.deg2rad(A0)*sm(t,13.3,14.29),80)
  arc=p+205*np.c_[np.cos(a),np.sin(a)]
  stroke(tmp,arc,INK,4)
 layer(im,axis,sm(t,12.05,12.86))
 point(im,p,False,11)
 layer(im,lambda tmp:point(tmp,b,False,11),sm(t,12.16,12.46))
 v=sm(t,14.88,15.39)
 text(im,p+[0,56],'离手点',v,31)
 text(im,b+[43,0],'画面最高点',v,31,INK,'lm')
 text(im,end+[-31,1],'竖直投影',v,28,SL,'rm')
 if v>.001:layer(im,lambda tmp:mt(tmp,p+[44,-250],r'\theta',38,INK),v)
 heading(im,'从离手点到画面最高点',sm(t,10.47,11.24))
 x=1395
 text(im,[x,282],'相对竖直方向的投影角',sm(t,11.46,12.12),36,INK,'mm',True)
 g=sm(t,13.46,14.37)
 text(im,[x,456],f'{A0:.2f}°',g,101,BLUE,'mm',True)
 text(im,[x,623],'离手时刻前后各移动一个动作步',sm(t,14.48,15.16),29,SL)
 text(im,[x,702],f"{p0['timing'][0]['angle_deg']:.2f}°  –  {p0['timing'][-1]['angle_deg']:.2f}°",sm(t,14.58,15.24),45,INK)
 text(im,[x,871],'单机位下，三维回抛角对选帧敏感',sm(t,15.53,16.24),30,SL)
 return im
def draw(t):
 if t>=8.6:t=8.6+(t-8.6)*.05 if t<=11.6 else t-2.85
 if t<=10.53:return spin(t)
 if t>=11.43:return imgbox(t)
 return Image.blend(spin(t),imgbox(t),sm(t,10.53,11.43))
if __name__=='__main__':
 if 'preview' in sys.argv:
  preview(draw,[0,1.8,2.55,3.46,4.4,5.6,8.38,9.4,10.6,11.76,13.26,14.56,15.4,16.5,18.4],'d4/finalpre')
 else:encode('d4/final',draw,21.4666666667)

