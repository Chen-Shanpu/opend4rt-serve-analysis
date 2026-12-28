from pathlib import Path
import numpy as np,sys,json,shutil
V=Path('..').resolve()
S=Path('evidence')
B=V/'macao'
k='M01'
data=json.loads((B/'centers.json').read_text('utf8'))

time=np.array(json.loads((S/'times.json').read_text('utf8')))
cam=np.load('cam.npz')
crop=cam['crop']
frames=cam['frames']
def point(j,u):
 v=cam['rot'][j-4]@[*u,1.]
 return v[:2]/v[2]
raw={r['frame']:r['uv'] for r in data['rows']}
raw.update({4:[309,163],5:[307,148],6:[304,135]})
center={j:point(j,raw[j]).tolist() for j in frames}
# Wrist-to-finger palm centres in the unwarped images.
palm=[[299,167],[294,153],[289,141],[284,132],[279,123],[277,115],[275,106],
      [271,101],[267,96],[264,92],[261,88],[259,86],[257,85],[254,85],[251,86]]
# The observable gap at the fingers brackets 14/15. Include the earlier
# palm positions so the hinge may detect an earlier shift at the palm.
rows=[dict(frame=j,step=j-15,palm=point(j,p).tolist(),ball=center[j]) for j,p in enumerate(palm,4)]
ids=[int(j)for j in frames if j>=15 and str(j) not in data['duplicate_of']]
uv=np.array([center[j]for j in ids])
dx=abs(np.diff(uv[:,0]))
step=np.r_[0,np.cumsum(np.rint(dx/np.median(dx)).astype(int))]
assert np.all((np.diff(step)>=1)&(np.diff(step)<=2))
x=dict(K=cam['K'].tolist(),R=cam['R'].tolist(),T=cam['T'].tolist(),server_end='near',nominal_hz=75,
       frames=ids,uv=uv.tolist(),times=step.tolist(),release_step=-.5,contact_span=1.)
print(ids,step.tolist())
for name,v in [('cases/M01',x),('contour',{k:dict(detail=[])}),('palm4',{k:rows}),('native_palm',palm)]:
 (B/(name+'.json')).write_text(json.dumps(v,indent=2),'utf8')
quv=((uv+.5-crop[:2])*256/(crop[2:]-crop[:2])-.5)/255
np.savez_compressed(B/'inputs/M01.npz',video_rgb=cam['video'],frame_ids=frames,pts_s=time[frames],qi=np.array(ids)-4,quv=quv,
       uv=uv,crop_xyxy=crop,native_aspect_ratio=(crop[2]-crop[0])/(crop[3]-crop[1]),ref=22)
sys.path.insert(0,str(V))
import infer4
infer4.D=B
print({k:v[0] for k,v in infer4.plan(k,64)[1].items()})
