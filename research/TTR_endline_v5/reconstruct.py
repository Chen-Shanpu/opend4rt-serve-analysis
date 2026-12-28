"""One calibrated 3D cloud and trajectory per input. Reads no angle labels."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from align4 import Align,tracks

from flight4 import fit3,release
from infer4 import D,read,digest
from toss import integrate
from scipy.optimize import least_squares,brentq
IDS=['605123610','603250915','602895134','603353676','I11','I13']
def convert(a):
    if isinstance(a,(np.ndarray,list,tuple)):return [convert(v) for v in a]
    if isinstance(a,dict):return {k:convert(v) for k,v in a.items()}
    if isinstance(a,np.generic):a=a.item()
    return None if isinstance(a,float) and not np.isfinite(a) else a
def write(f,v):
    (D/f).write_text(json.dumps(convert(v),indent=2,ensure_ascii=False,allow_nan=False),'utf8')
def load_case(k):
    x=read('cases/'+k+'.json')
    fp=D/f'raw/{k}.npz'
    meta=read('raw/'+k+'.json')
    if digest(fp)!=meta['result_hash']:
        raise ValueError(f"{k}: query checksum mismatch")
    source=D/f'inputs/{k}.npz'
    if source.is_file() and digest(source)!=meta['source_hash']:
        raise ValueError(f"{k}: RGB input checksum mismatch")
    with np.load(fp)as f:z=dict(f)
    assert np.array_equal(z['frames'][z['qi']],x['frames'])
    assert np.array_equal(z['anchor'],np.load(D/'anchors.npz')[k])
    A=Align(x,z)
    hand=release(x,z,A,read('palm4.json')[k],read('contour.json')[k])
    track=tracks(x,z,A)
    return x,z,A,hand,track
