from geo import *
import sys,shutil
V=Path('..').resolve()
sys.path.insert(0,str(V))
import anchors
B=V/'macao'
for sub in ('raw','cases','inputs'):(B/sub).mkdir(parents=True,exist_ok=True)
shutil.copy2(V/'model.yaml',B/'model.yaml')
k='M01'
# Estimate one centre for the pan / tilt / zoom broadcast shot.
poses=np.array([first(target) for target in lines])
C=np.median(poses[:,:3],axis=0)
def fixed(p,target):
 def cost(v):return err(np.r_[C,v],target).ravel()
 return np.r_[C,least_squares(cost,p[3:],x_scale='jac',loss='soft_l1',f_scale=.5).x]
sol=np.array([fixed(p,l) for p,l in zip(poses,lines)])
opt=[camera(q)for q in sol]
K,R,T=opt[16]
print('C',C,'f',sol[:,6].min(),sol[:,6].max())
def transform(j,points):
 h=rot[j-4]
 pix=np.c_[points,np.ones(len(points))]@h.T
 return pix[:,:2]/pix[:,2:]
rot=np.array([K@R@ri.T@np.linalg.inv(ki)for ki,ri,ti in opt])
rgb=[]
res=[]
for j,l,q,h in zip(frames,lines,sol,rot):
 im=cv2.imread(str(S/f'{j:03d}.png'))
 im[:,:58]=0;im[:,582:]=0
 rgb.append(cv2.warpPerspective(im,h,(640,296))[:,:,::-1])
 res.append(err(q,l))
print('line rms, max (px)',np.sqrt(np.mean(np.square(res))),np.max(abs(np.array(res))))
# Use observed table samples only. The right sideline is outside the crop.
crop=np.array([66,-8,578,304])
native=np.array(rgb)
video=np.array([cv2.resize(cv2.copyMakeBorder(im[:,66:578],8,8,0,0,cv2.BORDER_CONSTANT),(256,256),interpolation=cv2.INTER_AREA)for im in native])
xyz,uv=anchors.grid(K,R,T)
sel=(uv[:,0]>78)&(uv[:,0]<566)&(uv[:,1]>8)&(uv[:,1]<284)
xyz=xyz[sel];uv=uv[sel]
i,j=np.floor(anchors.pixels256(uv,crop)).astype(int).T
stable=(np.ptp(video.astype(float),axis=0).max(-1)<22)&(np.ptp(video,axis=-1).max(0)<=35)&(video.min((0,3))>=24)&(video.max((0,3))<=133)
sel=stable[j,i]&stable[j+1,i]&stable[j,i+1]&stable[j+1,i+1]
xyz=xyz[sel];uv=uv[sel]
ii=anchors.spread(xyz,144)
xyz=xyz[ii];uv=uv[ii]
hold=np.zeros(144);hold[anchors.spread(xyz,32)]=1
print('control span',xyz.min(0),xyz.max(0))
np.savez(B/'anchors.npz',M01=np.c_[uv,xyz,hold])
np.savez(B/'geometry.npz',frame_ids=frames,poses=sol,K=K,R=R,T=T,homographies=rot,lines=lines,residuals=res,crop=crop)
np.savez('cam.npz',frames=frames,video=video,crop=crop,K=K,R=R,T=T,rot=rot)
cv2.imwrite('warp.jpg',np.vstack([np.hstack([cv2.resize(im[:,:,::-1],(400,185))for im in rgb[i:i+2]]) for i in (0,7,13,20,29)]))
