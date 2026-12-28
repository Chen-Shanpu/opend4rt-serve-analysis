"""Obtain colour textures from the published v1 demo. No broadcast file is needed."""
from pathlib import Path
import json,numpy as np, cv2 as cv
base=Path(__file__).resolve().parent
root=base.parent/'research'
V=root/'TTR_endline_v5'
cases={'M1':'I11','C3':'602895134','C2':'603250915','C1':'605123610','C4':'603353676','M2':'I13'}
def step(t,a,b):
 x=np.clip((t-a)/(b-a),0.,1.);return x*x*(3-2*x)
def rawset():
 cap=cv.VideoCapture(str(base/'original.mp4'))
 for idx,(id,k) in enumerate(cases.items()):
  v=np.load(V/f'metadata/{k}.npz')
  x,y,u,w=v['crop_xyxy'];fps=round(31/(v['pts_s'][-1]-v['pts_s'][0]))
  C=np.load(V/f'clouds/{k}.npz'); start=30*(45+5*idx if idx else 0)
  n=int(min(31,fps*0.8)) if idx else 31
  cap.set(1,max(start-1,0))
  if idx:
   ok,prev=cap.read()
  frames=[]
  for i in range(n+1):
   if idx:t=round(np.ceil(i*30/fps-.0001))
   else:t=i
   if idx and i:
    for _ in range(t-old-1): cap.grab()
   old=t
   ok,pic=cap.read();assert ok
   if idx:
    roi=np.s_[300:825,70:1120]
    im=pic[roi].copy()
    if t<9:
     val=step(t/30,-.02,.27)
     if val>.1: im=np.clip((im.astype('float32')-(1-val)*prev[roi])/val,0,255).astype('uint8')
    # Only textures from the steady section are used, at an actual exposure.
    if t<2:im=np.full_like(im,255)
   else:im=pic[60:1020]
   frames.append(cv.resize(im,(u-x,w-y),interpolation=cv.INTER_AREA))
  source=np.stack(frames)
  np.savez_compressed(base/f'texture_{id}.npz',bgr=source)
  palm=json.loads((V/'palm4.json').read_text('utf8'))[k]
  row=min(palm,key=lambda r: abs(r['step']-float(C['release_step'])))
  fi=int(row['frame']-v['frame_ids'][0]); print(id,'fi',fi,'palm',np.array(row['palm'])-[x,y],flush=True)
  cv.imwrite(str(base/(id+'.jpg')),source[fi],[cv.IMWRITE_JPEG_QUALITY,98])
 cap.release()
if __name__=='__main__':rawset()
