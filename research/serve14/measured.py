from pathlib import Path
import numpy as np,json,csv,math
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parents[2]/'outputs'/'serve4b_opend4rt'
OUT.mkdir(parents=True,exist_ok=True)
phys=ROOT/'physics'
def read(name):return json.loads((phys/name).read_text('utf8'))
p=read('depth_check.json')
s=p['single_view']
p0=read('surface_check.json')['projection']
nom=p0['nominal']
profile=read('profile.json')
fr=np.array(p['frames']);n=np.array(p['n'])
obs=np.array(s['observed_uv_F17']);q=np.array(s['q']);r=p['release_n'];top=s['apparent_peak_n']
K=np.array(p['camera_K']);R=np.array(p['camera_R'])
D1=np.array(s['view_direction']);L1=np.array(s['lateral_direction']);H=np.array([0.,0.,1.])
upr=np.array(nom['projected_vertical_unit']);px0=np.array(nom['release_uv_F17']);px1=np.array(nom['peak_uv_F17'])
A0=nom['angle_deg']
raw=np.load(ROOT/'motion_e.npz')['uv']
clear=(fr>=14)&(fr<=23)
def pp(v):
 t=v@K.T
 return t[...,:2]/t[...,2:]
def plane(t):
 t=np.asarray(t)
 return pp(np.stack([t*t,t,np.ones_like(t)],-1)@q)
assert np.allclose(plane([r,top]),[px0,px1])
test=np.sqrt(np.mean((np.linalg.norm(plane(n)-obs,axis=1)[-2:])**2))
class Fit:
 def __init__(self,name):
  self.d=profile[name]['best_residual']
  x,y,b,c,d,g=self.d['normalized_camera_parameters']
  self.p=np.array([x,y,1])@R
  self.v=b*L1+c*D1+d*H
  self.a=-g*H
  self.t=d/g
  self.angle=self.d['angle_deg']
  self.rmse=self.d['clear_rms_px']
  self.base=self.world(r)
  self.rise=(self.world(self.t)-self.base)@H
  diff=self.world(self.t)-self.base
  assert abs(self.angle-np.degrees(np.arctan2(np.linalg.norm(diff[:2]),diff[2])))<1.e-7
  assert np.max(abs(np.linalg.norm(self.pixels(n)-obs,axis=1)-self.d['errors_px']))<1.e-7
 def world(self,t):
  t=np.asarray(t)[...,None]
  return self.p+self.v*t+self.a*.5*t*t
 def pixels(self,t):return pp(self.world(t)@R.T)
 def xyz(self,t):return (self.world(t)-self.base)@np.stack([L1,D1,H],axis=1)/self.rise
all14=Fit('all_obs');core=Fit('nominal');fits=[all14,core]
def export():
 with (OUT/'trajectory.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f)
  w.writerow(['原片帧号_从0起','动作步_相对F17','定位','原片u_px','原片v_px','F17配准u_px','F17配准v_px','二维回投误差_px','14点三维回投误差_px','9点三维回投误差_px']+['全景模型'+i for i in 'XYZ']+['局部模型'+i for i in 'XYZ'])
  def direct(k):
   inp=np.load(ROOT/f'motion_{k}.npz')
   xyz=np.load(ROOT/f'model/{k}_temporal.npz')['track_xyz_3d']
   return xyz[inp['qi'],np.arange(len(fr))]
  e=direct("e");s0=direct("s")
  for j,i in enumerate(fr):
   w.writerow([i,n[j],'手掌重叠' if i<14 else '清晰' if i<=23 else '下降段留出']+[round(float(v),7) for v in [*raw[j],*obs[j],np.linalg.norm(plane(n[j])-obs[j]),*[a.d['errors_px'][j] for a in fits],*e[j],*s0[j]]])
 with (OUT/'flight.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f)
  w.writerow(['动作步_相对F17','F17画面轨迹u_px','F17画面轨迹v_px']+[f'{k}点拟合_{axis}_以各自上升高度为1' for k in [14,9] for axis in ['横向','沿视线远离相机','竖直']])
  for t in np.unique(np.r_[np.linspace(r,8,321),n,top,all14.t,core.t]):
   w.writerow(np.round([t,*plane(t),*all14.xyz(t),*core.xyz(t)],8))
 print(OUT,all14.angle,core.angle,A0,test,'RMS',all14.rmse,core.rmse)
 for a in fits:print(a.xyz(a.t),a.xyz(8))
if __name__=='__main__':export()
