"""Build a single offline HTML. Coordinates and camera crops are lossless."""
from pathlib import Path
import base64
import hashlib
import json
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

D = Path(__file__).resolve().parent
S = D.parents[1]
OUT = D.parents[3] / 'outputs' / 'serve4b_14' / 'serve.html'
sys.path.insert(0,str(S))
from cal.camera4b import stabilize
cv2.setNumThreads(1)

def b64(data):
    return base64.b64encode(data).decode('ascii')

def digest(data):
    return hashlib.sha256(data).hexdigest()

def pack(j):
    # Predict uint32 bit patterns across a scanline, split by significance
    # and deflate. All float32 coordinates must be recoverable bit-for-bit.
    v = xyz[j]
    x = v.view('<u4')
    dx = x.copy()
    dx[:,1:] = x[:,1:]-x[:,:-1]
    payload = zlib.compress(dx.view('u1').reshape(-1,4).T.copy(),5)
    rgb = cv2.imread(str(S/'frames'/f'{ids[j]:03d}.png'))[y0:y1,x0:x1].copy()
    success,buf = cv2.imencode('.webp',rgb,[cv2.IMWRITE_WEBP_QUALITY,101])
    assert success and np.array_equal(rgb,cv2.imdecode(buf,cv2.IMREAD_COLOR))
    return dict(z=b64(payload),im=b64(buf),sha=digest(v.tobytes()),
                image_sha=digest(rgb[:,:,::-1].tobytes()))

def gravity14(observed,raw):
    # Only this one all-observation solution enters the page.
    phys = D.parent/'physics'
    case = json.loads((phys/'profile.json').read_text('utf8'))['all_obs']
    best = case['best_residual']
    assert list(observed)==case['frames'] and len(raw)==14
    data = json.loads((phys/'depth_check.json').read_text('utf8'))
    assert list(observed)==data['frames']
    K,R = [np.asarray(data['camera_'+k]) for k in ('K','R')]
    n = np.asarray(data['n'])
    start = case['release_n']
    x,y,b,c,d,g = best['normalized_camera_parameters']
    p = np.array([x,y,1.])@R
    ex,ey = [np.asarray(data['single_view'][k+'_direction']) for k in ('lateral','view')]
    ez = np.array([0.,0.,1.])
    v = b*ex+c*ey+d*ez
    def position(t):
        t = np.asarray(t)[...,None]
        return p+t*v-.5*g*t*t*ez
    def project(t):
        q = position(t)@R.T@K.T
        return q[...,:2]/q[...,2:]
    apex = d/g
    origin = position(start)
    rise = (position(apex)-origin)@ez
    def xyz(t):
        return (position(t)-origin)@np.stack([ex,ey,ez],axis=1)/rise
    err = np.linalg.norm(project(n)-stabilize(raw,observed,anchor=17),axis=1)
    angle = np.degrees(np.arctan2(np.linalg.norm(xyz(apex)[:2]),xyz(apex)[2]))
    assert np.allclose(err,best['errors_px'],atol=1e-7)
    assert abs(angle-best['angle_deg'])<1.e-7
    assert np.allclose(position(n),best['trajectory_xyz_over_F17_depth'])
    t = np.unique(np.r_[np.linspace(start,n[-1],301),n,apex])
    return dict(curve=xyz(t).tolist(),anchors=xyz(n).tolist(),peak=xyz(apex).tolist(),
                angle=angle,rms=float(np.mean(err**2)**.5),error=err.tolist()),project(t)

if __name__=='__main__':
    with np.load(D.parent/'model'/'e_surface.npz') as src:
        ids = src['frames']
        xyz = np.ascontiguousarray(src['xyz'],dtype='<f4')
        x0,y0,x1,y1 = map(int,src['box'])
        ref = int(src['cam'])
        assert xyz.shape==(32,256,512,3) and ids[ref]==17 and np.isfinite(xyz).all()
    data = json.loads((S/'data4.json').read_text(encoding='utf8'))
    observed = np.asarray(data['frames'])
    raw = np.asarray(data['raw'])
    assert (x0,y0,x1,y1)==(282,114,954,450) and set(observed)<=set(ids)
    fit,uvcurve = gravity14(observed,raw)
    records = []
    for i in ids:
        # Map every measured image location into the displayed camera.
        p = stabilize(raw,observed,anchor=i)
        k = list(observed).index(i) if i in observed else -1
        if k>=0:
            assert np.linalg.norm(raw[k]-p[k])<1e-7
        projected = stabilize(uvcurve,17,anchor=i)-[x0,y0]+.5
        records.append(dict(id=int(i),projection=projected.round(6).tolist(),track=(p-[x0,y0]+.5).round(6).tolist(),selected=k,
                            uv=raw[k].tolist() if k>=0 else None))
    meta = dict(fit=fit,frames=records,ref=ref,obs=observed.tolist(),offset=[x0,y0],
                size=[x1-x0,y1-y0],shape=list(xyz.shape))
    template = (D/'serve14_template.html').read_text(encoding='utf8')
    html = template.replace('__META__',json.dumps(meta,separators=(',',':')))
    front,tail = html.split('<!--INLINE_FRAMES-->')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        packed = list(pool.map(pack,range(len(ids))))
    with (D/'serve14.tmp').open('w',encoding='utf8',newline='\n') as file:
        file.write(front)
        for j in [ref]+[i for i in range(len(ids)) if i!=ref]:
            file.write(f'<script type="application/json" id="f{j}">')
            file.write(json.dumps(packed[j],separators=(',',':')))
            file.write('</script>\n')
        file.write(tail)
    (D/'serve14.tmp').replace(OUT)
    print(OUT,OUT.stat().st_size)
