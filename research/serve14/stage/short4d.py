"""Single forward flight. Reveal all observations in the registered volume,
trace the fitted arc once, and end perpendicular to its vertical plane."""
from movie4d import *
from pathlib import Path
LENGTH=11.1
camposes=A([
 [0.,-2.,4.,242,728,583,.51,.96],
 [.5,.2,4.5,275,703,631,.68,.96],
 [1.83,9.,6.1,405,620,721,.995,.97],
 [3.3,15.,6.6,459,571,764,1.,.94],
 [4.67,21.5,7.1,482,619,780,1.,.92],
 [6.20,40.,6.9,516,752,797,1.,.84],
 [7.74,61.5,1.48,550,868,812,1.,.71],
 [8.33,yaw,0.,562,884,814,1.,.68],
 [LENGTH,yaw,0.,562,884,814,1.,.68]])
view=PchipInterpolator(camposes[:,0],camposes[:,1:],axis=0)
motion=PchipInterpolator([0.,.46,1.8,2.15,2.94,3.26,3.75,6.64,7.28,LENGTH],[-9.,-9.,r-.13,r,r,r+.29,r+1.38,apex-.91,apex,apex])
assert np.min(np.diff(motion(np.linspace(0,LENGTH,1000))))>=-1.e-11
def finale(t):
 phi,el,z,cx,cy,f,s=view(t)
 cam=Lens(phi,el,z,cx,cy)
 frame=float(motion(t))
 im=render(frame,cam,f,s,0,1.55+.05*sm(t,5,8.3),3)
 heading(im,'14 点三维轨迹拟合',window(t,.13,6.56,.53))
 layer(im,lambda tmp:triad(tmp,cam),window(t,1.55,6.25,.51))
 # The fourteen marks represent the complete fitted interval. The ball
 # advances from the release event to the apex exactly once.
 advance=sm(t,1.78,3.52)
 if advance>0:
  end=r+(8-r)*advance
  stroke(im,cam(at(np.linspace(r,min(apex,end),125))),BLUE,6)
  if end>apex:
   tail=cam(at(np.linspace(apex,end,138)))
   layer(im,lambda tmp:stroke(tmp,tail,BLUE,6),1-sm(t,5.35,6.58))
 for k,pt in enumerate(cam(obs)):
  alpha=sm(t,.92+.077*k,1.14+.077*k)*(1-sm(t,5.06,5.89))
  if alpha>.18:
   point(im,pt,True,max(1,9*alpha))
 text(im,[960,1015],f'回投均方根误差    {RMS:.2f} 像素',window(t,3.46,6.29,.4),28,SL)
 where=cam(zero)
 if t<6.48:
  fade=sm(t,1.63,2.16)
  layer(im,lambda tmp:point(tmp,where,False,10),fade)
  head(im,where+[-34+12*sm(t,4,6.4),38-2*sm(t,4,6.4)],'离手点',fade,29,'rm')
 else:
  # Same measurement, same geometry, without the repeated replay.
  clock=np.interp(t,[6.48,7.3,8.33,9.00,LENGTH],[17.56,18.66,19.80,20.95,23.1])
  measure(im,clock,cam)
 if t>1.67:layer(im,lambda tmp:ball(tmp,cam(at(frame)),cam.scale*.059),sm(t,1.67,2.10))
 if t<.58:return Image.blend(opening(),im,sm(t,0,.58))
 return im
if __name__=='__main__':
 print(LENGTH,angle,RMS,flush=True)
 if 'preview' in sys.argv:
  preview(finale,[.74,1.7,2.59,3.53,4.7,5.6,6.5,7.1,7.9,8.48,9.,10.4],'d4/stage/short_check')
 else:
  encode('d4/stage/short4d',finale,LENGTH)

