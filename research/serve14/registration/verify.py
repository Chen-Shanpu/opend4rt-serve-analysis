"""Check the source mapping, withheld supports, transform, and shape preservation."""
import numpy as np

if __package__:
    from . import register as reg
    from . import align
else:
    import register as reg
    import align

def run():
    f = align.fit()
    d = reg.D.parent
    with np.load(d/'motion_e.npz') as source:
        uv,query = source['uv'],source['quv']
        assert np.allclose(align.to_source(query),uv,atol=1e-9,rtol=0)
        assert np.allclose(align.to_query(uv),query,atol=1e-9,rtol=0)
    xyz = f['table_sites']
    uv = np.stack([reg.cam.project(xyz,i) for i in f['frames']])
    diff = abs(uv-align.to_source(f['table_queries'])).max()
    assert diff < 1.e-8, diff
    print('maximum sampled image mapping error in pixels',diff)
    assert not np.any(f['fit_sites']&(f['border']|f['held_out_sites']))
    assert np.max(abs(f['R'].T@f['R']-np.eye(3))) < 1e-8
    assert f['s']>0 and np.linalg.det(f['R'])>.999999
    with np.load(d/'model'/'e_surface.npz') as src:
        raw = src['xyz']
        assert np.array_equal(f['frames'],src['frames'])
    for transform,gain in [(align.model_view,1.),(align.apply,f['s'])]:
        output = transform(raw)
        assert output.shape==raw.shape and np.isfinite(output).all()
        def distance(a):
            return reg.norm(a[:,::9,::13]-a[:,::-9,::-13])
        maxdiff = abs(distance(output) - gain*distance(raw)).max()
        assert maxdiff<2.e-5
        print(transform.__name__,output.shape,'max pair-distance discrepancy',maxdiff)

if __name__=='__main__':
    run()
