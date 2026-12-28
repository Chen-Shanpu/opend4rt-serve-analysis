from pathlib import Path
import numpy as np,cv2 as cv
B=Path(__file__).resolve().parent
class BallCloud:
 def __init__(self,k):
  self.points=dict(np.load(B/f'checks/{k}.npz'))
  q=np.load(B.parent/'research'/f'demo/ball_{k}.npz')
  self.st=q['step']
  np.testing.assert_array_equal(self.points['frames'],q['frames'])
  self.n=int(np.count_nonzero(self.st<=q['apex_step']))
 def draw(self,im,P,D,step,ball,t,hero=False,showfit=True):
  # Coordinates from independent, held-exposure ranging and the actual
  # input rays. Draw the centre and its measured 9-point sampling support.
  amber=(29,86,193);navy=(128,86,34)
  def ring(q,r,c,width=-1):
   xy=tuple(np.rint(q*16).astype('int32'))
   cv.circle(im,xy,round(16*r),c,width,cv.LINE_AA,4)
  if ball is not None and showfit:
   pos=P(ball);r=9.8 if hero else 7.3
   ring(pos,r,(255,255,255),4)
   ring(pos,r,navy,2)
   ring(pos,2.3,navy)
  for i in range(self.n):
   dt=step-self.st[i]
   if dt < -1e-8: continue
   sp=P(self.points['taps'][i])
   mid=P(self.points['centres'][i])
   np.testing.assert_allclose(sp[0],mid,atol=1e-5)
   a=np.clip((t-9.5)/.8 if hero else (t-2.7)/.45,0,1)
   strength=1.-a*.56
   if D>500:
    for xy in sp[1:]:
     ring(xy,2.05,(255,255,255))
     ring(xy,1.40,tuple(int(255-(255-j)*strength) for j in amber))
   r=5.6 if hero else 5.0
   ring(mid,r+2,(255,255,255));ring(mid,r,amber)
