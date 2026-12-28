import sys
sys.path.insert(0,"d4")
from viz import *
DIR=D/'d4/stage'
dat=dict(np.load(DIR/'scene.npz'))
x=dat['xyz'];color0=dat['rgb'].astype('f4')/255
def ramp(x,l,u):
 s=np.clip((x-l)/(u-l),0,1);return s*s*(3-2*s)
def project(i,phi,el,scale,X=780,Y=710,mode=0):
 p=x[i].reshape(-1,3)
 c=color0[i].reshape(-1,3)
 g=gl.Cam(phi-90,el,22,[0,0,0],22*scale,X,Y)
 a=1-ramp(np.abs(p[:,1]-.4),1.4,4.5)
 b=1-.9*ramp(np.abs(p[:,0]-.52),1.64,3.4)
 d=1-.9*ramp(np.abs(p[:,2]),1.25,2.68)
 op=a*b*d
 if mode==0:op=op*.9+.1
 if mode==1:op=op*.95+.03
 if mode==2:op=op*.68
 c=1-(1-c)*op[:,None]
 k=op>.02
 gl.begin(g)
 z=gl.Geo(p[k],gl.Z,c[k]);z.render(2,1.,1.,22*scale*.035)
 z.release();im=gl.finish()
 stroke(im,g(dat['path']),BLUE,6)
 for pt in g(dat['observed']):point(im,pt,False,10)
 return im
if __name__=='__main__':
 seq=[(8,1,3.5,310),(10,6,4,368),(12,11,9,410),(14,17,8,413),(17,26,10,405),(19,31,11,400),(21,37,11,436),(8,40,13,433),(14,55,8,445),(8,65,0,565,529,818,2),(11,65,0,565,529,818,2),(14,65,0,565,529,818,2)]
 preview(lambda j:project(*seq[j]),range(len(seq)),'d4/stage/probe')

