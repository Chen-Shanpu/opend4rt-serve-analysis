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
S = D.parents[2]
OUT = D.parents[4] / 'outputs' / 'serve4b_4d' / 'serve.html'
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
    return dict(color=b64(zlib.compress(colors[j].tobytes(),4)),color_sha=digest(colors[j].tobytes()),z=b64(payload),im=b64(buf),sha=digest(v.tobytes()),
                image_sha=digest(rgb[:,:,::-1].tobytes()))

def gravity14(obs_ids,raw):
    # Use the same camera transform, optical depth and all 14 rays as the 4D stage.
    with np.load(D.parent/'scene.npz') as a:
        path,anchors,t,peak=[a[k].astype(float) for k in ('path','anchors','steps','peak')]
        observed,n,cam0,K,R=[a[k] for k in ('observed','n','start','reference_K','basis')]
        rise=float(a['rise'])
        assert np.array_equal(a['frames'][a['query']],obs_ids)
        assert np.max(abs(a['raw']-raw))<1.e-6
    cam = K @ np.column_stack([R,cam0/rise])
    def project(points):
        q = np.c_[points,np.ones(len(points))] @ cam.T
        return q[:,:2]/q[:,2:]
    target = stabilize(raw,obs_ids,anchor=17)
    assert np.max(abs(project(observed)-target))<1.e-6
    assert np.max(abs(anchors-path[np.abs(t[:,None]-n).argmin(axis=0)]))<1.e-7
    assert np.max(abs(path[0]))<1.e-7 and abs(peak[2]-1)<1.e-7
    err = np.linalg.norm(project(anchors)-target,axis=1)
    angle = np.degrees(np.arctan2(np.linalg.norm(peak[:2]),peak[2]))
    print('14-ray fit',angle,'RMS',float(np.mean(err**2)**.5))
    return dict(curve=path.tolist(),anchors=anchors.tolist(),peak=peak.tolist(),
                observed=observed.tolist(),focal=K[0,0],camera=cam.tolist(),n=n.tolist(),t=t.tolist(),
                angle=angle,rms=float(np.mean(err**2)**.5),error=err.tolist()),project(path)

if __name__=='__main__':
    with np.load(D.parent/'scene.npz') as src:
        colors = np.ascontiguousarray(src['rgb'])
        assert colors.shape==(32,256,512,3) and colors.dtype==np.uint8
        ids = src['frames']
        xyz = np.ascontiguousarray(src['xyz'],dtype='<f4')
        with np.load(D.parents[1]/'motion_e.npz') as data:
            assert np.array_equal(ids,data['frame_ids'])
            x0,y0,x1,y1 = map(int,data['crop_xyxy'])
        ref = list(ids).index(17)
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
    template = (D/'serve4d_template.html').read_text(encoding='utf8')
    html = template.replace('__META__',json.dumps(meta,separators=(',',':')))
    front,tail = html.split('<!--INLINE_FRAMES-->')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        packed = list(pool.map(pack,range(len(ids))))
    with (D/'serve4d.tmp').open('w',encoding='utf8',newline='\n') as file:
        file.write(front)
        for j in [ref]+[i for i in range(len(ids)) if i!=ref]:
            file.write(f'<script type="application/json" id="f{j}">')
            file.write(json.dumps(packed[j],separators=(',',':')))
            file.write('</script>\n')
        file.write(tail)
    (D/'serve4d.tmp').replace(OUT)
    print(OUT,OUT.stat().st_size)
