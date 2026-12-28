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
OUT = D.parents[3] / 'outputs' / 'serve4b_opend4rt' / 'serve.html'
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
    records = []
    for i in ids:
        # Map every measured image location into the displayed camera.
        p = stabilize(raw,observed,anchor=i)
        k = list(observed).index(i) if i in observed else -1
        if k>=0:
            assert np.linalg.norm(raw[k]-p[k])<1e-7
        records.append(dict(id=int(i),track=(p-[x0,y0]+.5).round(6).tolist(),selected=k,
                            uv=raw[k].tolist() if k>=0 else None))
    meta = dict(frames=records,ref=ref,obs=observed.tolist(),offset=[x0,y0],
                size=[x1-x0,y1-y0],shape=list(xyz.shape))
    template = (D/'serve_template.html').read_text(encoding='utf8')
    html = template.replace('__META__',json.dumps(meta,separators=(',',':')))
    front,tail = html.split('<!--INLINE_FRAMES-->')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        packed = list(pool.map(pack,range(len(ids))))
    with (D/'serve.tmp').open('w',encoding='utf8',newline='\n') as file:
        file.write(front)
        for j in [ref]+[i for i in range(len(ids)) if i!=ref]:
            file.write(f'<script type="application/json" id="f{j}">')
            file.write(json.dumps(packed[j],separators=(',',':')))
            file.write('</script>\n')
        file.write(tail)
    (D/'serve.tmp').replace(OUT)
    print(OUT,OUT.stat().st_size)
