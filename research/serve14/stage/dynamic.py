from lens import *
cv2.setNumThreads(2)
# Use optical flow solely for interframe correspondences in the human cloud.
# Both end frames are unmodified registered 3D samples. Suppress interpolation
# through occlusions, and never use an interpolated sample in the ballistic fit.
yy,xx=np.mgrid[0:256,0:512].astype('f4')
grid=np.stack((xx,yy),axis=-1)
def rem(a,coord,mode=1):
 return cv2.remap(a,coord,None,mode,borderMode=cv2.BORDER_REPLICATE)
@lru_cache(34)
def flow(i,j):
 dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
 get=lambda k:cv2.cvtColor(dat['rgb'][k],cv2.COLOR_RGB2GRAY)
 return dis.calc(get(i),get(j),None)
def inbetween(i,j,u):
 if u==0:return x[i],color0[i]
 if u==1:return x[j],color0[j]
 fa,fb=flow(i,j),flow(j,i)
 au,bu=grid-u*fa,grid-(1-u)*fb
 for _ in range(2):au,bu=grid-u*rem(fa,au),grid-(1-u)*rem(fb,bu)
 def sample(d,k):
  # Avoid crossing a model depth step when resampling a single frame.
  p=rem(x[k],d);p0=rem(x[k],d,0)
  oc=abs(p[...,1]-p0[...,1])>.14
  p[oc]=p0[oc]
  c=rem(color0[k],d)
  return p,c
 pa,ca=sample(au,i);pb,cb=sample(bu,j)
 bad=(np.abs(pa[...,1]-pb[...,1])>.76)|(np.sum((rem(fa,au)+rem(fb,bu))**2,axis=-1)>3)
 a=pa*(1-u)+pb*u
 c=ca*(1-u)+cb*u
 # At depth discontinuities use actual geometry from the nearest slice.
 a[bad]=(pa if u<.5 else pb)[bad];c[bad]=(ca if u<.5 else cb)[bad]
 return a,c
@lru_cache(10)
def maps(h,w,r):
 v,u=np.mgrid[:r*(h-1)+1,:r*(w-1)+1].astype('f4')/r
 # Stratified subpixel footprints on the original image grid; keep the
 # native query lattice fixed. The same sampling pattern is used over time.
 if r>=2:
  a,b=np.mgrid[:u.shape[0],:u.shape[1]]
  ux=(a*.754877666+b*.569840296)%1-.5
  vy=(b*.754877666-a*.569840296)%1-.5
  uu=((a%r!=0)|(b%r!=0))*.71/r
  u+=ux*uu;v+=vy*uu
 return u,v
def focus_volume(p,c,res,frame):
 # Surface subdivisions never cross sharp depth edges. These samples serve
 # as smaller splats at render time only, not additional independent points.
 u,v=maps(*p.shape[:2],res)
 q=cv2.remap(p,u,v,cv2.INTER_LINEAR)
 cc=cv2.remap(c,u,v,cv2.INTER_LINEAR)
 dz=cv2.remap(p[:,:,1]**2,u,v,cv2.INTER_LINEAR)-q[:,:,1]**2
 take=(dz<.007)&(abs(q[:,:,1]-.55)<8.5)
 q=q[take];cc=cc[take]
 a,b,d=q.T
 near=(1-ramp(abs(a-1.35),1.56,2.10))*(1-ramp(abs(b-.5),1.05,2.12))*(1-ramp(abs(d+.12),1.1,2.1))
 wide=(1-ramp(abs(a-.6),3.42,5.6))*(1-ramp(abs(b-.55),3.,8.5))*(1-ramp(abs(d+.06),1.6,3.46))
 return q,cc,near,wide
curveFrames=np.r_[5,6,7,N]
curveTimes=np.r_[-11.,-10.,-9.,ns]
def sliceid(f):
 t=float(np.interp(f,curveTimes,curveFrames));i=int(np.floor(t+1e-8))
 return i,min(i+1,21),max(t-i,0)
@lru_cache(16)
def still(k,res):
 return focus_volume(x[k,31:251,44:378],color0[k,31:251,44:378],res,k)
def sample(f,res):
 i,j,u=sliceid(f)
 if u<=1e-5:return still(i,res)
 if u>0.99999:return still(j,res)
 p,c=inbetween(i,j,u)
 return focus_volume(p[31:251,44:378],c[31:251,44:378],res,i)
# OpenGL point silhouettes with soft coverage. Perspective and camera pose
# are shared between the colour samples and the complete 3D flight.
prog=gl.ctx.program(vertex_shader="""
#version 330
in vec3 pos;
in vec3 col;
uniform mat4 m;
uniform float size;
out vec3 c;
void main(){
 gl_Position=m*vec4(pos,1.);
 gl_PointSize=size;
 c=col;
}""",fragment_shader="""
#version 330
in vec3 c;
out vec4 F;
void main(){
 vec2 p=gl_PointCoord*2.-1.;
 float r=dot(p,p);
 if(r>=1.)discard;
 F=vec4(c,1.-smoothstep(.32,.98,r));
}""")
def render(frame,cam,focus,strength,fade,splat=1.42,res=2):
 p,c,near,wide=sample(frame,res)
 a=(focus*near+(1-focus)*wide)*strength
 u=cam(p)
 if fade>0:a*=1.-fade*ramp(u[:,0],980,1330)
 a*=1-ramp(np.abs(u[:,1]-550),394,452)
 k=(a>.026)&(u[:,0]>-16)&(u[:,0]<1936)
 cc=1-(1-c[k])*a[k,None]
 data=gl.ctx.buffer(np.column_stack([p[k],cc]).astype('f4').tobytes())
 g=gl.ctx.vertex_array(prog,[(data,'3f 3f','pos','col')])
 prog['m'].write(cam.M.astype('f4').T.tobytes())
 prog['size'].value=max(2.5,cam.scale*.0263*splat/res)
 gl.begin(cam)
 g.render(gl.gl.POINTS)
 g.release();data.release()
 return gl.finish()
def test(j):
 i,phi,el,scale,cx,cy,focus,opacity,res,splat=seq[j]
 cam=Lens(phi,el,scale,cx,cy)
 im=render(ns[i-8],cam,focus,opacity,1 if j>=9 else 0,1.52,2)
 stroke(im,cam(at(steps)),BLUE,6)
 for pt in cam(obs):point(im,pt,True,8)
 ring(im,cam(obs[i-8]),20)
 return im
if __name__=='__main__':preview(test,range(len(seq)),'d4/stage/move')

