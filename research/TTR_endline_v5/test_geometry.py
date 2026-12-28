"""Numerical unit tests only. Generated observations never enter the match data."""
from pathlib import Path
import json, unittest
import numpy as np
from scipy.integrate import solve_ivp
from align4 import Align, tracks
from flight4 import fit3
from infer4 import plan, read
D=Path(__file__).resolve().parent
class Checks(unittest.TestCase):
    def setUp(self):
        self.k='605123610'
        self.x=x=read(f'cases/{self.k}.json')
        self.a,self.blocks,self.z=plan(self.k,32)
        z=self.z
        self.R=R=np.array(x['R']);self.T=T=np.array(x['T'])
        self.K=K=np.array(x['K'])
        world=z['anchor'][:,2:5]
        p=world@R.T+T
        self.bias=4.+np.sin(np.arange(32))*.012
        self.gain=.42
        d=(p[:,2]-T[2])[None,:]*self.gain+self.bias[:,None]
        v=np.concatenate([np.broadcast_to((p[None,:,:2]-T[:2])*self.gain,(*d.shape,2)),d[...,None]],-1)
        z['table']=v
        self.align=Align(x,z)
    def test_scale_and_drift(self):
        self.assertAlmostEqual(self.align.s,self.gain,places=8)
        np.testing.assert_allclose(self.align.b,self.bias,atol=1.e-8)
        self.assertLess(self.align.info['holdout_rmse_m'],1.e-7)
        self.assertGreater(self.align.info['temporal_std_before_m'],.01)
        self.assertLess(self.align.info['temporal_std_after_m'],1.e-8)
    def test_withheld(self):
        z=self.z
        z['table'][:,z['anchor'][:,5]>0,2]+=.21
        test=Align(self.x,z)
        self.assertAlmostEqual(test.s,self.align.s,places=8)
        np.testing.assert_allclose(test.b,self.align.b)
        self.assertGreater(test.info['holdout_median_m'],.49)
    def test_flight(self):
        init=np.array([-.4,1.52,.22,.64,-.25,2.48])
        func=lambda t,a:np.r_[a[3:],[0.,0.,-9.80665]-.13*np.linalg.norm(a[3:])*a[3:]]
        sol=solve_ivp(func,(0,.6),init,rtol=1e-11,atol=1.e-13,dense_output=True,events=lambda t,x:x[-1])
        peak=sol.y_events[0][0][:3];dist=peak-init[:3]
        truth=np.degrees(np.arctan2(np.linalg.norm(dist[:2]),dist[2]))
        t=(np.arange(14)+1.35)/30
        pts=sol.sol(t).T[:,:3]
        p=(pts@self.R.T+self.T)@self.K.T
        case=dict(self.x,uv=p[:,:2]/p[:,2:])
        cloud=dict(points=pts,depth_m=p[:,2],spread_m=np.full(14,.001))
        sol=fit3(case,cloud,self.align,-1.35,prior=1e5,noise_px=.005)
        self.assertLess(abs(sol['angle']-truth),.01)
        self.assertLess(np.linalg.norm(sol['apex']-peak),.0002)
        self.assertLess(np.linalg.norm(sol['release']-init[:3]),.0002)
        self.assertAlmostEqual(sol['hz'],30.,places=2)
    def test_multi_target(self):
        z=self.z
        q=z['qi'];n=len(q)
        xx=np.zeros((n,9,32,7))
        direction=(np.array(self.x['uv'])-self.K[:2,2])/np.diag(self.K)[:2]
        xx[:,:,q,:2]=direction*(self.bias[q]+.42*1.2)[:,None]
        xx[:,:,q,3:5]=self.a['quv'][None,None,:,:]
        xx[:,:,q,5:]=7
        xx[:,:,q,2]=self.bias[q]+.42*1.2
        z['ball']=xx
        a=tracks(self.x,z,self.align)
        self.assertGreater(a['off_frame_weight'].min(),.3)
        xx[2,:,q,3:5]=.99
        xx[2,:,q,2]+=1.
        r=tracks(self.x,z,self.align)
        self.assertLess(np.median(abs(r['depth_m']-a['depth_m'])),1.e-5)
    def test_all_scenes(self):
        for k in read('palm4.json'):
            data,blocks,z=plan(k,128)
            N=len(z['qi'])
            self.assertEqual(blocks['ball'][0],(N,9,32))
            self.assertEqual(blocks['scene'][0],(32,8192))
            np.testing.assert_allclose(z['ball_norm'][:,0],data['quv'])
            self.assertEqual(z['anchor'][:,5].sum(),32)
if __name__=='__main__':unittest.main()

