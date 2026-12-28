"""Verify main tables and check a paper rebuild. Use --redraw in a working copy."""
from pathlib import Path
import sys, subprocess, csv, json, re
import numpy as np
from scipy.special import ndtr
ROOT=Path(__file__).resolve().parent
A=ROOT/'analysis'
V=ROOT.parent/'TTR_endline_v5'
def run(cwd,*args):
    print('Running',*args,flush=True)
    subprocess.run([sys.executable,'-B',*args],cwd=cwd,check=True)
def table(f):
    with f.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def check_results():
    cases=json.loads((A/'predictions.json').read_text())['cases']
    dec=[r for r in table(A/'scope/decisions.csv')if float(r['budget'])==.30]
    assert len(dec)==9
    assert [sum(int(x[mode])for x in dec[:6])for mode in 'TVJ']==[3,3,5]
    for row in dec:
        c=cases[row['case']]
        assert abs(c['nominal']['theta_deg']-float(row['nom']))<1.e-5
        for mode,pref in zip('TVJ',['t','v','']):
            assert c[mode]['cross']==bool(int(row[mode]))
            for end in ('lo','hi'):
                assert abs(c[mode][end+'_deg']-float(row[pref+end]))<1.e-5
    mesh=table(A/'profile/mesh.csv')
    assert len(mesh)==108 and all(r['cross025']==r['cross0025']for r in mesh)
    assert abs(max(float(x['max_diff'])for x in mesh if float(x['epsilon'])==.30 and x['mode']=='full')-.0020262)<.000001
    twins=table(A/'scope/twins.csv');trials=table(A/'scope/check_mc.csv')
    assert len(twins)==432 and len(trials)==432
    x=np.array([[float(r[u]) for u in ('primary_norm','onset_ms','view15')] for r in twins])
    x=x/np.array([.25,5.,.25])
    p,t,v=x.T
    z=np.array([np.hypot(p,d) for d in (np.zeros_like(t),t,v,np.maximum(t,v),np.hypot(t,v))])
    np.testing.assert_allclose(np.round(ndtr(-z*.5).mean(1)*100,2),[44.29,19.26,27.26,8.75,7.58])
    assert int(np.sum(t>=v))==240
    assert abs(np.mean([float(r['empirical']) for r in trials])-.08738878)<1e-6
    assert np.max(p[[r['kind']=='time' for r in twins]])<1e-12
    print('9 nominal angles, 54 endpoints, 27 decisions, 108 mesh comparisons, 432 matched pairs: OK.')
def check_pdf():
    import fitz
    book=fitz.open(ROOT/'TossScope.pdf')
    assert len(book)==9 and '参考文献' in book[8].get_text()
    assert all('??' not in pg.get_text() for pg in book)
    assert len([u for pg in book[:8] for u in pg.get_links() if u.get('uri')])>=8
    aux=(ROOT/'paper/main.aux').read_text('utf8')
    assert aux.count('\\bibcite{')==21
    log=(ROOT/'paper/main.log').read_text('utf8',errors='replace')
    assert not any(k in log for k in ['Overfull','Missing character','undefined references','multiply defined'])
    print('Paper verified: 9 pages, 21 references and linked replays.')
if __name__=='__main__':
    check_results()
    if '--redraw' in sys.argv:
        run(V,'-m','unittest','-q','test_hand4','test_geometry','test_evidence','test_validation')
        for fn in ['profile/check.py','teaser.py','cloud_asset.py','pipeline.py --refresh','plates.py','design.py','release.py','motion_figure.py']:
            run(A,*fn.split())
    if '--paper' in sys.argv or '--redraw' in sys.argv:
        run(ROOT,'build.py','--check')
        check_pdf()
