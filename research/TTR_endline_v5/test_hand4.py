"""CPU-only tests for a 3D opening and explicit fallback cases."""
from pathlib import Path
import json, sys, unittest
import numpy as np

root = Path(__file__).resolve().parent

from hand4 import onset


def synthetic(step=-1.42):
    t = np.arange(-4.,3.)
    z = 1.1 + .07*t - .006*t**2
    ball = np.c_[.01*t, .02+.005*t, z]
    diff = [.01,.008,.028] + np.maximum(t-step,0)[:,None]*[.014,-.004,.066]
    palm = ball - diff
    rows = [dict(frame=20+i,step=float(s),ball=[250,200.-200*zz],
                 palm=[245,200.-200*(zz-gap)]) for i,(s,zz,gap) in enumerate(zip(t,z,diff[:,2]))]
    return rows,ball,palm


class Release(unittest.TestCase):
    def decision(self, rows, b, p, old=-.5):
        d=onset(rows,b,p,old)
        json.dumps(d,allow_nan=False)
        return d

    def test_exact(self):
        for tau in [-2.1,-1.42,-.35]:
            for old in [-.5,-1.1]:
                d=self.decision(*synthetic(tau),old)
                self.assertEqual(d['mode'],'3d_hinge')
                self.assertAlmostEqual(d['step'],tau)

    def test_small_noise(self):
        rows,b,p=synthetic()
        p+=np.random.default_rng(19).normal(0,.002,p.shape)
        d=self.decision(rows,b,p)
        self.assertEqual(d['mode'],'3d_hinge')
        self.assertLess(abs(d['step']+1.42),.1)

    def test_bad_depth(self):
        rows,b,p=synthetic()
        p[0,1]+=.15
        self.assertEqual(self.decision(rows,b,p)['reason'],'no_near_contact_in_3d')
        rows,b,p=synthetic()
        p[4:,1]+=[-.18,.2,-.09]
        d=self.decision(rows,b,p)
        self.assertEqual(d['mode'],'fallback_v3')
        self.assertEqual(d['step'],-.5)

    def test_unresolved_contact(self):
        rows,b,p=synthetic()
        p[0]=b[0]
        self.assertEqual(self.decision(rows,b,p)['reason'],'collapsed_ball_and_palm_queries')

    def test_each_query_inside_model_clip(self):
        samples=json.loads((root/'palm4.json').read_text())
        for tag,rows in samples.items():
            with np.load(root/'metadata'/f'{tag}.npz',allow_pickle=False) as raw:
                x0,y0,x1,y1=raw['crop_xyxy']
                for r in rows:
                    self.assertIn(r['frame'],raw['frame_ids'])
                    for key in ('palm','ball'):
                        if key in r:
                            x,y=r[key]
                            self.assertTrue(x0<=x<x1 and y0<=y<y1)

    def test_image_does_not_open(self):
        rows,b,p=synthetic()
        for r in rows:r['palm'][1]=r['ball'][1]+5
        self.assertEqual(self.decision(rows,b,p)['reason'],'missing_opening_signal')

    def test_unobserved_and_duplicate(self):
        rows,b,p=synthetic()
        rows[2].pop('ball')
        b[1:3]=np.nan
        d=self.decision(rows,b,p)
        self.assertEqual(d['n_pairs'],5)
        rows[0].pop('ball')
        self.assertEqual(self.decision(rows,b,p)['mode'],'fallback_v3')
        rows[1]['step']=rows[0]['step']
        self.assertEqual(self.decision(rows,b,p)['reason'],'invalid_exposure_order')

    def test_real_rows_missing_xyz(self):
        samples=json.loads((root/'palm4.json').read_text())
        self.assertEqual(len(samples),6)
        for rows in samples.values():
            xyz=np.full((len(rows),3),np.nan)
            d=self.decision(rows,xyz,xyz,-1.)
            self.assertEqual(d['mode'],'fallback_v3')
            self.assertEqual(d['n_pairs'],0)
            self.assertEqual(d['step'],-1.)

    def test_real_rows_omit_unknown_centres(self):
        samples=json.loads((root/'palm4.json').read_text())
        for rows in samples.values():
            n=len(rows)
            d=self.decision(rows,np.zeros((n,3)),np.zeros((n,3)))
            self.assertEqual(d['mode'],'fallback_v3')
            self.assertEqual(d['n_pairs'],sum('ball' in r for r in rows))

if __name__=='__main__':
    unittest.main(verbosity=2)
