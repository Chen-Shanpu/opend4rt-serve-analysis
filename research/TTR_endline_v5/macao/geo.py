import cv2,numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
S=Path('evidence')
frames=np.arange(4,36)
# x of left and centre line at far and near, y of far/near/net at x=420
knots=np.array([[4,211,481,53,348,36,282,98],[5,211,484,54,349,36,283,99],[8,218,490,65,356,38,284,100],
 [12,235,504,78,371,40,286,104],[16,250,520,97,387,42,286,105],
 [20,267,531,121,400,47,283,107],[23,285,536,146,408,52,275,110],
 [27,298,528,160,413,58,267,112],[30,301,527,171,415,61,265,113],
 [34,310,534,178,423,61,265,113],[38,317,539,184,427,61,265,113]])
def detect(j):
 im=cv2.imread(str(S/f'{j:03d}.png')).astype('f')
 m=im.min(2)
 lf,cf,lb,cb,f,b,n=[np.interp(j,knots[:,0],v) for v in knots[:,1:].T]
 t=[]
 for k in range(5):
  horizontal=k<3
  if horizontal:
   xx=np.arange(334 if k==0 else 260,579,2)
   exp=[f,b,n][k]+(xx-420)*.032
  else:
   xx=np.r_[np.arange(f+6,n-9,1),np.arange(n+63,b-14,1)].astype(int)
   x1,x2=(lf,lb) if k==3 else (cf,cb)
   exp=x1+(x2-x1)*(xx-(f+(x1-420)*.032))/(b-f+(x2-x1)*.032)
  rad=[6,6,6,14,12][k]
  d=exp.astype(int)[:,None]+np.arange(-rad,rad+1)
  g=m[d.clip(0,295),xx[:,None]] if horizontal else m[xx[:,None],d]
  valid=g.max(1)>[147,145,170,195,135][k]
  w=np.maximum(g-[107,107,120,145,94][k],0)
  yy=(w*d).sum(1)/np.maximum(w.sum(1),1.)
  if k==2:yy-=2.3
  u=xx[valid];v=yy[valid]
  a,beta=np.polyfit(u,v,1)
  for _ in range(4):
   mask=abs(a*u+beta-v)<1.5
   if mask.sum()<10:break
   a,beta=np.polyfit(u[mask],v[mask],1)
  q=np.array([350,540])if horizontal else np.array([70,239])
  line=np.c_[q,q*a+beta]
  if not horizontal:line=line[:,::-1]
  if mask.sum()<10: print('bad',j,k,mask.sum())
  t.append(line)
 return np.array(t)
lines=np.stack([detect(i) for i in frames])
world=np.array([[[-.6,1.36,0],[.6,1.36,0]],[[-.6,-1.36,0],[.6,-1.36,0]],
 [[-.6,0,.1525],[.6,0,.1525]],[[-.7525,-1,0],[-.7525,1,0]],[[0,-1,0],[0,1,0]]])
def camera(p):
 cx,cy,cz,yaw,tilt,roll,f=p
 c,s=np.cos([yaw,tilt,roll]),np.sin([yaw,tilt,roll])
 R=np.array([[c[0],-s[0],0],[-s[1]*s[0],-s[1]*c[0],-c[1]],[c[1]*s[0],c[1]*c[0],-s[1]]])
 R=np.array([[c[2],-s[2],0],[s[2],c[2],0],[0,0,1]])@R
 return np.array([[f,0,319.5],[0,f,147.5],[0,0,1]]),R,-R@p[:3]
def err(p,target):
 K,R,T=camera(p)
 pix=(world@R.T+T)@K.T
 pix=pix[:,:,:2]/pix[:,:,2:]
 seg=pix[:,1]-pix[:,0]; normal=seg[:,[1,0]]*[1,-1]
 normal/=np.linalg.norm(normal,axis=1,keepdims=True)
 return ((target-pix[:,:1])*normal[:,None]).sum(2)
init=np.array([-4.4,-26,6.4,.14,.23,0,9500.])
def first(target):
 def cost(p):
  return np.r_[err(p,target).ravel(),p[5]/.005]
 return least_squares(cost,init,x_scale='jac',loss='soft_l1',f_scale=.5).x
if __name__=='__main__':
 np.save('lines.npy',lines)
 for j,target in zip(frames,lines):
  p=first(target)
  print(j,np.round(p[:3],2),round(p[-1]),np.round(np.max(abs(err(p,target)),axis=1),2))


