"""Per-exposure cross-fit of optical range for the TossScope verification overlay.
No TTR verdicts, fitted samples or smoothed path are used to construct the markers.
"""
from pathlib import Path
import sys,json,csv
import numpy as np
from textures import cases,V,base
sys.path.insert(0,str(V))
from align4 import Align
from ray_holdout import estimate
def rays(xy,K,R):
 a=np.concatenate([xy,np.ones_like(xy[...,:1])],axis=-1)@np.linalg.inv(K).T@R
 return a/np.linalg.norm(a,axis=-1,keepdims=True)
def localize(k):
 x=json.loads((V/f'cases/{k}.json').read_text(encoding='utf8'))
 raw=dict(np.load(V/f'raw/{k}.npz'));A=Align(x,raw)
 m=json.loads((V/f'tracks/{k}.json').read_text(encoding='utf8'))
 t0=float(m['observed_release']['decision']['step']+m['calibration']['delta'])
 h=estimate(x,raw,A,t0)
 assert not h['train_mask'].diagonal().any()
 with np.load(V/f'ray_check/{k}.npz') as prev:
  np.testing.assert_array_equal(h['frames'],prev['frames'])
  np.testing.assert_allclose(h['range_m'],prev['range_m'],atol=.00025)
 # Model input coordinates, not the XY of a fitted or predicted sample.
 pix=A.uv(raw['ball_norm'])
 np.testing.assert_allclose(pix[:,0],x['uv'],atol=1e-7)
 cam=-A.T@A.R
 rr=rays(pix,A.K,A.R)
 ctr=cam+rr[:,0]*h['range_m'][:,None]
 np.testing.assert_allclose(ctr,h['conditional'],atol=1e-7)
 # For each measured tap, lift the image ray to the local centre-depth cross
 # section of the ball. These samples are neither raw XYZ nor extra observations.
 scale=h['range_m'][:,None]/np.sum(rr*rr[:,:1],axis=-1)
 lifted=cam+rr*scale[...,None]
 assert np.max(np.linalg.norm(lifted-ctr[:,None],axis=-1))<.020
 def project(pts):
  a=(pts@A.R.T+A.T)@A.K.T
  return a[...,:2]/a[...,2:]
 np.testing.assert_allclose(project(lifted),pix,atol=1e-7)
 return dict(centres=ctr,taps=lifted,pixels=pix,held=h['predicted'],mask=h['train_mask'],
       range_m=h['range_m'],frames=h['frames'],pixerr=h['uv_error_px'],eye=cam)
def main():
 out=base/'checks';out.mkdir(exist_ok=True)
 rows=[]
 for name,k in cases.items():
  result=localize(k)
  np.savez_compressed(out/(k+'.npz'),**result)
  with np.load(V/f'clouds/{k}.npz')as c:
   assert np.array_equal(result['frames'],c['point_frames'])
   delta=c['fitted']-result['centres']
   for j,t in enumerate(c['step_ids']):
    if not c['release_step']<=t<=c['apex_step']:continue
    rows.append([name,k,int(result['frames'][j]),float(t),float(result['range_m'][j]),*result['centres'][j],*c['fitted'][j],np.linalg.norm(c['registered'][j]-c['fitted'][j])*1000,
             np.linalg.norm(delta[j])*1000,result['pixerr'][j],np.linalg.norm(c['fitted'][j]-result['held'][j])*1000])
 with (base/'TossScope_Exposure_Checks.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f)
  w.writerow('case,id,frame,step,held_range_m,backproject_x_m,backproject_y_m,backproject_z_m,fit_x_m,fit_y_m,fit_z_m,registered_vs_fit_mm,backproject_vs_fit_mm,held_reprojection_px,held_vs_fit_mm'.split(','))
  w.writerows(rows)
 for tag in [*cases,'all']:
  t=np.array([r[-4:] for r in rows if r[0]==tag or tag=='all'])
  print(tag,len(t),np.sqrt(np.mean(t*t,axis=0)).round(4),t.max(axis=0).round(4))
if __name__=='__main__':main()
