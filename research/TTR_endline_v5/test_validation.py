import csv,unittest
import numpy as np
from reconstruct import D,IDS,read,load_case
from timing import observe,train,MAIN
from run import pack,score

class Validation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows={r['id']:r for r in csv.DictReader((D/'comparison.csv').read_text('utf-8-sig').splitlines())}
        cls.scores=read('validation.json')
        cls.match={k:r['match']for k,r in cls.rows.items()}
        cls.y={k:float(r['TTR'])for k,r in cls.rows.items()}

    def test_group_separation(self):
        for split in ['match','event']:
            found=[]
            for g,f in self.scores[split]['folds'].items():
                tr,te=f['train'],f['holdout']
                self.assertFalse(set(self.match[k]for k in tr)&set(self.match[k]for k in te))
                self.assertFalse(set(tr)&set(te))
                self.assertEqual(set(tr+te),set(IDS))
                found+=te
            self.assertCountEqual(found,IDS)

    def test_shots(self):
        for k,r in self.rows.items():
            with np.load(D/f'clouds/{k}.npz')as c:
                np.testing.assert_allclose(c['path'][[0,50]],[c['release'],c['apex']])
                d=c['apex']-c['release']
                angle=np.degrees(np.arctan2(np.linalg.norm(d[:2]),d[2]))
                self.assertAlmostEqual(angle,float(r['v5']),places=6)
                self.assertLessEqual(abs(c['time_adjustment']),.500001)
                self.assertLessEqual(c['release_step'],0.)
                self.assertGreater(c['apex_step'],0.)
                self.assertEqual(np.argmax(c['path'][:,2]),50)
                self.assertEqual(c['registered'].shape,c['points'].shape)

    def test_predictions_ignore_withheld_labels(self):
        obs={}
        for k in IDS:
            x,z,A,h,r=load_case(k)
            obs[k]=observe(x,A,h,r)
        for group,fold in self.scores['match']['folds'].items():
            changed=dict(self.y)
            for k in fold['holdout']:changed[k]=-12345.
            weights=pack(fold['train'],obs,changed,self.match,MAIN)
            for k in fold['holdout']:
                self.assertAlmostEqual(obs[k].angle(weights[obs[k].mode]),float(self.rows[k]['v5']),places=3)

    def test_summary(self):
        for split,col in [('match','v5'),('event','event_holdout')]:
            result=score({k:float(v[col]) for k,v in self.rows.items()},self.y,self.match)
            for item,val in result.items():
                self.assertAlmostEqual(val,self.scores[split]['metrics'][MAIN][item],places=6)

    def test_external_cases(self):
        frozen=read('frozen.json')
        for key,folder in [('605498321','domestic'),('M01','macao')]:
            self.assertNotIn(key,frozen['fit_ids'])
            a=read(f'{folder}/{key}_prediction.json')
            from reconstruct import digest
            self.assertEqual(a['ttr_calibration_sha256'],digest(D/'frozen.json'))
            with np.load(D/f'{folder}/raw/{key}.npz') as z:
                self.assertEqual(z['table'].shape[:2],(32,144))
                self.assertEqual(z['ball'].shape[1:3],(9,32))
                self.assertTrue(np.all(np.isfinite(z['ball'])))

    def test_motion(self):
        final=read('macao/result.json')
        x=read('macao/cases/M01.json')
        self.assertTrue(set(x['frames']).isdisjoint({24,27,32,36,39}))
        self.assertEqual(len(x['frames']),18)
        with np.load(D/'macao/held.npz') as z:
            self.assertAlmostEqual(final['noise_px'],np.sqrt(np.mean(z['first_stage_errors']**2)))
            self.assertFalse(np.any(np.diag(z['train_mask'])))
        with np.load(D/'macao/cloud.npz') as c:
            disp=c['apex']-c['release']
            self.assertAlmostEqual(final['v51'],np.degrees(np.arctan2(np.linalg.norm(disp[:2]),disp[2])))
        self.assertEqual(read('domestic/result.json')['noise_px'],.30)

if __name__=='__main__':unittest.main()
