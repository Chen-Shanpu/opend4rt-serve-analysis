"""Calibrate a shared effective release time, with the 3-D solver frozen."""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar
from flight4 import fit3

# v4's transverse image uncertainty, in pixels. No per-clip exceptions.
SIGMA=0.30
HALF=0.50
MAIN='quality_steps'
VARIANTS=('v4','angle_offset','steps','seconds','span','sqrt_span',
          MAIN,'quality_span','quality_sqrt_span')

@dataclass
class Response:
    mode: str
    t: float
    scale: float
    span: float
    rate: float
    base: dict
    curve: object

    def shift(self, offset, method=MAIN):
        if method in ('v4','angle_offset'):return 0.
        s=self.scale if method.startswith('quality_') else 1.
        method=method.removeprefix('quality_')
        s*=dict(steps=1.,seconds=self.rate/25.,span=self.span,sqrt_span=np.sqrt(self.span))[method]
        return float(np.clip(offset*s,-HALF*self.span,min(-self.t,HALF*self.span)))

    def angle(self, offset, method=MAIN):
        if method=='angle_offset':return float(self.base['angle']+offset)
        return float(self.curve(self.shift(offset,method)))

def observe(x,A,h,r):
    t=float(h['decision']['step'])
    mode=h['decision']['mode']
    if mode=='3d_hinge':mode='cloud_transverse'
    span=float(x['contact_span'])
    base=fit3(x,r,A,t)
    scale=SIGMA/max(SIGMA,float(base['uv_rms_px']))
    # Only interpolate inside the measured support. The reported solution
    # will be recomputed with the full nonlinear 3-D solver.
    grid=np.unique(np.r_[np.linspace(-HALF*span,min(HALF*span,-t),21),0.])
    vals=[(base if dt==0 else fit3(x,r,A,t+dt))['angle'] for dt in grid]
    return Response(mode,t,scale,span,float(x['nominal_hz']),base,
                    PchipInterpolator(grid,vals,extrapolate=False))

def train(responses, labels, matches, method=MAIN):
    """labels and responses must both have only training IDs."""
    assert responses.keys()==labels.keys()==matches.keys()
    params={}
    for mode in sorted(set(c.mode for c in responses.values())):
        group={}
        for k,c in responses.items():
            if c.mode==mode:group.setdefault(matches[k],[]).append(k)
        def loss(a):
            return np.mean([np.mean([(responses[k].angle(a,method)-labels[k])**2 for k in keys])
                            for keys in group.values()])
        if method=='v4':
            params[mode]=0.
            continue
        lim=5. if method=='angle_offset' else HALF
        result=minimize_scalar(loss,bounds=(-lim,lim),method='bounded',options={'xatol':1.e-8})
        params[mode]=float(min((0.,result.x,-lim,lim),key=loss))
    return params

def predict(x,A,h,r,params,response=None):
    c=response if response is not None else observe(x,A,h,r)
    dt=c.shift(params.get(c.mode,0.))
    return fit3(x,r,A,c.t+dt),dt

