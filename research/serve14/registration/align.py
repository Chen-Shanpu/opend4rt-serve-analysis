"""Use the stored fit without loading any video or model outputs."""
from pathlib import Path
from functools import lru_cache
import numpy as np

D = Path(__file__).resolve().parent

@lru_cache(1)
def fit():
    with np.load(D/'fit.npz') as f:
        return dict(f)


def to_source(uv,box=None):
    """Map a normalized (u,v) query to original frame pixel centres."""
    box = np.asarray(fit()['box'] if box is None else box)
    return (np.asarray(uv)*255+.5)*(box[2:]-box[:2])/256+box[:2]-.5


def to_query(xy,box=None):
    box = np.asarray(fit()['box'] if box is None else box)
    return ((np.asarray(xy)+.5-box[:2])*256/(box[2:]-box[:2])-.5)/255


def apply(xyz):
    """Conditional table similarity. Check report.json before using metre labels."""
    f = fit()
    return (np.asarray(xyz,dtype='f') @ f['R'].T.astype('f')) * np.float32(f['s']) + f['t'].astype('f')


def model_view(xyz):
    """Centred cloud in the model's own units, +Z up, +Y toward the scene."""
    return (np.asarray(xyz,dtype='f')-fit()['origin_raw'].astype('f'))[...,[0,2,1]] * np.array([1,1,-1],'f')
