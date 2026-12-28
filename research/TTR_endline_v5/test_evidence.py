from pathlib import Path
import numpy as np
import unittest,json,zipfile,struct
from reprojection import evidence_for_viewer
D=Path(__file__).resolve().parent
class Evidence(unittest.TestCase):
    @unittest.skipUnless((D/"native_crops.zip").is_file() and (D/"viewer_textures.zip").is_file(),
                         "Requires local broadcast crops and textures")
    def test_frames_and_masks(self):
        n=0
        with zipfile.ZipFile(D/'native_crops.zip')as f,zipfile.ZipFile(D/'viewer_textures.zip')as t:
            self.assertEqual(len(t.namelist()),192)
            for path in (D/'clouds').glob('*.npz'):
                k=path.stem
                with np.load(path)as a,np.load(D/f'ray_check/{k}.npz')as lo:
                    data=evidence_for_viewer(D,k,f,a['frames'].tolist())['proof']
                    x,y,w,h=data['box']
                    uv=np.array(data['uv'])
                    self.assertTrue(np.all((uv>=[x,y]) & (uv<[x+w,y+h])))
                    self.assertTrue(np.all(lo['train_mask']==~np.eye(len(uv),dtype=bool)))
                    self.assertTrue(np.isfinite(data['cvErr']).all())
                    self.assertLess(data['begin'],a['point_frames'][0])
                    self.assertFalse(set(data['duplicate'])&set(a['point_frames']))
                    n+=len(uv)
                for i in range(32):
                    im=f.read(f'{k}/{i:02}.png')
                    self.assertEqual(struct.unpack('>II',im[16:24]),(w,h))
                    self.assertEqual(t.read(f'{k}/{i:02}.webp')[8:12],b'WEBP')
        self.assertEqual(n,73)
    def test_contact_rays(self):
        for p in (D/'contact').glob('*.npz'):
            k=p.stem;x=json.loads((D/f'cases/{k}.json').read_text('utf8'))
            K,R,T=[np.array(x[n])for n in ('K','R','T')]
            with np.load(p)as s,np.load(D/f'placement/{k}.npz')as m,np.load(D/f'clouds/{k}.npz')as c:
                self.assertTrue(np.array_equal(c['frames'],s['frames']))
                q=(s['xyz']@R.T+T)@K.T
                self.assertLess(np.max(abs(q[:,:2]/q[:,2:]-m['uv'][s['grid_index']])),.001)
                self.assertTrue((s['frame_index']<32).all())
if __name__=='__main__':unittest.main()
