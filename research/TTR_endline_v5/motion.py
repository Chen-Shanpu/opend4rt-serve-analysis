"""Two-stage fit for a moving camera. No score or angle input.
Sources and destinations are excluded together during scale estimation.
Camera calibration, shared encoder memory and v5 onset stay fixed.
"""
from pathlib import Path
import numpy as np
from reconstruct import D,read,write
from align4 import Align,tracks
from flight4 import fit3
from timing import SIGMA
from ray_holdout import estimate
from run import dump_csv

def solve(folder,k):
    x=read(f'{folder}/cases/{k}.json')
    pred=read(f'{folder}/{k}_prediction.json')
    with np.load(D/f'{folder}/raw/{k}.npz')as file:z=dict(file)
    A=Align(x,z)
    t=pred['flight']['release_step']
    r=tracks(x,z,A)
    initial=fit3(x,r,A,t)
    assert abs(initial['angle']-pred['prediction'])<.001
    loo=estimate(x,z,A,t)
    moving=(D/f'{folder}/geometry.npz').exists()
    # Motion-compensated frames carry shared pan/zoom measurement error.
    # Use the observed radial prediction RMS as an isotropic error floor.
    scale=max(SIGMA,loo['uv_rms_px']) if moving else SIGMA
    fit=fit3(x,r,A,t,noise_px=scale)
    check=estimate(x,z,A,t,noise_px=scale)if moving else loo
    fields=('release','apex','fitted','angle','registered','path','path_step','release_step','apex_step')
    with np.load(D/f'{folder}/inputs/{k}.npz')as f:cloud,rgb=A.full(z,f['video_rgb'])
    np.savez_compressed(D/f'{folder}/cloud.npz',scene=cloud,rgb=rgb,frames=z['frames'],point_frames=x['frames'],
        points=r['points'],table=A.table_points,step_ids=x['times'],table_truth=z['anchor'][:,2:5],
        **{s:fit[s]for s in fields})
    np.savez_compressed(D/f'{folder}/held.npz',**check,first_stage_errors=loo['uv_error_px'])
    write(f'{folder}/result.json',dict(id=k,variable_camera=moving,initial_held_uv_rms=loo['uv_rms_px'],
        noise_px=scale,v5=initial['angle'],v51=fit['angle'],flight=fit,uv_rms_px=fit['uv_rms_px'],
        conditional_held_uv_rms=check['uv_rms_px']))
    line=[]
    for j,frame in enumerate(x['frames']):
        u,v=x['uv'][j]
        line.append(dict(frame=frame,step=x['times'][j],u=u,v=v,
                  fit_u=fit['uv_pred'][j][0],fit_v=fit['uv_pred'][j][1],
                  fit_x=fit['fitted'][j][0],fit_y=fit['fitted'][j][1],fit_z=fit['fitted'][j][2],
                  initial_held_error_px=loo['uv_error_px'][j]))
    dump_csv(f'{folder}/trajectory.csv',line)
    print(folder,k,'stage one',initial['angle'],'noise',scale,'final',fit['angle'],
          'held RMS',loo['uv_rms_px'],check['uv_rms_px'],flush=True)
    return fit

if __name__=='__main__':
    solve('macao','M01')
    solve('domestic','605498321')
