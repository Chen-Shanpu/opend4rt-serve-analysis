"""Recreate the camera-native model inputs, retain the verified TTR frames and measure every displayed angle from the two 3-D endpoints."""
from pathlib import Path
import numpy as np,json,csv,cv2,sys
B=Path(__file__).resolve().parent
ROOT=B/'media'
V=B.parent/'TTR_endline_v5'
D=B/'source'
D.mkdir(exist_ok=True)
refs=json.loads((B/'review/review.json').read_text('utf-8'))
rows={u['id']:u for u in list(csv.DictReader((V/'comparison.csv').open(encoding="utf-8-sig")))[:6]}
def extract(k):
 j=refs[k];i=j['id'];rec=rows[i]
 z=np.load(V/'inputs'/f'{i}.npz')
 c=json.loads((V/'cases'/f'{i}.json').read_text('utf-8'))
 cl=np.load(V/'clouds'/f'{i}.npz')
 r=np.load(V/'raw'/f'{i}.npz')
 tr=np.load(V/'tracks'/f'{i}.npz')
 x,y,x2,y2=z['crop_xyxy'];dx,dy=x2-x,y2-y
 native=[]
 if k.startswith('C'):
  cap=cv2.VideoCapture(str(ROOT/j['source']));cap.set(1,int(z['frame_ids'][0]))
 for ix,frame in enumerate(z['frame_ids']):
  if k.startswith('C'): ok,im=cap.read()
  else: im=cv2.imread(str(ROOT/f'work/ttr/find_intl/{i}/{frame:03d}.png'))
  native.append(im[y:y2,x:x2].copy())
 if k.startswith('C'):cap.release()
 m=np.mean([abs(cv2.resize(f,(256,256),interpolation=cv2.INTER_AREA)[:,:,::-1].astype(float)-z['video_rgb'][ix]).mean() for ix,f in enumerate(native)])
 assert m<2
 path=cl["path"][:51]-cl['release']
 profile=np.stack([np.linalg.norm(path[:,:2],axis=1),path[:,2]],axis=1)
 angle=np.rad2deg(np.arctan2(*profile[-1]))
 assert abs(float(rec['v5'])-angle)<1e-6 and abs(float(rec['TTR'])-j['ttr'])<1e-6
 cam=(cl['path']@np.array(c['R']).T+c['T'])@np.array(c['K']).T
 uv=cam[:,:2]/cam[:,2:3]-[x,y]
 q=r['anchor'][:,5]==0
 N=np.array(native)
 xy=np.array(c['uv'])-[x,y]
 depth=r['scene'][:,:,2].reshape(-1,64,128)
 fps=round(31/(z['pts_s'][-1]-z['pts_s'][0]))
 panel=cv2.imread(str(ROOT/j['file']))
 l,t,rr,bb=j["panel_roi"]
 official=panel[t:bb,l:rr].copy()
 # The figures on screen present angles only, preserving the original official graphic.
 np.savez(D/f'{k}.npz',images=N,angle=angle,profile=profile,score=rec["score"].replace('-','–'),city='成都' if k.startswith('C') else '澳门',player=rec['player'],ttr=j['ttr'],official=official,uv=xy,trace=uv,steps=cl['path_step'],dt=cl['step_ids'],fs=z['frame_ids'],qi=z['qi'],fps=fps,anchors=r['anchor'][q,:2]-[x,y],depth=depth,weights=tr['src_weights'],ball=(r['ball_norm']*255+.5)*[dx/256,dy/256]-.5)
 print(k,angle,j['ttr'],round(m,2),flush=True)
if __name__=='__main__':
 for k in refs:extract(k)

