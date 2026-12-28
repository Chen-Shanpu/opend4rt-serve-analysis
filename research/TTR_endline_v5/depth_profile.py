"""Diagnostic only. Hold the depth velocity fixed, then refit the other
seven parameters of the same trajectory. No labels or calibration changes."""
from unittest.mock import patch
import numpy as np
from scipy.optimize import least_squares
import flight4
from align4 import Align,tracks
from reconstruct import D,read,IDS
from run import dump_csv

def fixed_vy(x,r,a,t,vy):
    def solver(fun,initial,bounds,**options):
        mask=np.arange(8)!=4
        def expanded(p):return np.insert(p,4,vy)
        sol=least_squares(lambda p:fun(expanded(p)),initial[mask],
                 bounds=tuple(np.asarray(b)[mask]for b in bounds),**options)
        sol.x=expanded(sol.x)
        return sol
    with patch.object(flight4,'least_squares',solver):
        return flight4.fit3(x,r,a,t)

def main():
    rows=[]
    for k in IDS+['605498321']:
        d='' if k in IDS else 'domestic/'
        x=read(f'{d}cases/{k}.json')
        with np.load(D/f'{d}raw/{k}.npz')as data:z=dict(data)
        a=Align(x,z)
        r=tracks(x,z,a)
        target=read(f'tracks/{k}.json'if k in IDS else f'domestic/{k}_prediction.json')['flight']
        t=target['release_step']
        base=flight4.fit3(x,r,a,t)
        assert abs(base['angle']-target['angle'])<.001
        for dv in [-.45,-.3,-.15,0,.15,.3,.45]:
            sol=fixed_vy(x,r,a,t,base['velocity'][1]+dv)
            if dv==0:assert abs(sol['angle']-base['angle'])<.001
            rows.append(dict(id=k,dy_m_s=dv,vy_m_s=sol['velocity'][1],
                angle=sol['angle'],reprojection_px=sol['uv_rms_px'],
                objective_change=sol['cost']-base['cost'],apex_y=sol['apex'][1]))
    dump_csv('depth_profile.csv',rows)

if __name__=='__main__':main()
