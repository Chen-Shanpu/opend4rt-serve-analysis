"""Fixed table calibration for input.mp4, frames 85–120, zero-based.
World metres, origin at table centre, +X to image right, +Y towards far end, +Z up.
Pixel centres are integer coordinates in the original 576 x 1280 raster.
The principal point is assumed, not independently observable from one planar target.
"""

from pathlib import Path
import json
import numpy as np

D = Path(__file__).resolve().parent
INFO = json.loads((D / "camera.json").read_text(encoding="utf-8"))
K, R, t = (np.asarray(INFO[key], float) for key in ("K", "R", "t"))
C = -R.T @ t
P = K @ np.column_stack([R, t])


def get_camera(frame=100):
    """Return K (3x3), world-to-camera R (3x3), t (3,). Xcam = X @ R.T + t."""
    # Estimated over 85–120. An additional static-mask check covers all frame
    # IDs used by the 32-frame input sequence, including the interval edges.
    if np.any((np.asarray(frame) < 83) | (np.asarray(frame) > 130)):
        raise ValueError("Frames outside [83,130] were not checked for camera shifts")
    return K.copy(), R.copy(), t.copy()


def project(xyz, frame=100, camera=None):
    """(...,3) metres to (...,2) pixels in the recorded full frame."""
    k, r, b = get_camera(frame) if camera is None else camera
    q = (np.asarray(xyz, float) @ r.T + b) @ k.T
    return q[..., :2] / q[..., 2:3]


def ray(uv, frame=100, camera=None, unit=False):
    """World ray directions. By default the scale is one camera-depth metre."""
    k, r, _ = get_camera(frame) if camera is None else camera
    uv = np.asarray(uv, float)
    q = (
        np.concatenate([uv, np.ones((*uv.shape[:-1], 1))], axis=-1)
        @ np.linalg.inv(k.T)
        @ r
    )
    return q / np.linalg.norm(q, axis=-1, keepdims=True) if unit else q


def unproject(uv, z=0.0, frame=100, camera=None):
    """Intersect rays through uv with given world height z (metres). This needs a height assumption."""
    crt = get_camera(frame) if camera is None else camera
    k, r, b = crt
    o = -r.T @ b
    v = ray(uv, frame, crt)
    h = (np.asarray(z) - o[2]) / v[..., 2]
    return o + v * h[..., None]


def at_y(uv, y, frame=100, camera=None):
    """Intersect rays through uv with a user-specified world Y plane."""
    crt = get_camera(frame) if camera is None else camera
    _, r, b = crt
    o = -r.T @ b
    v = ray(uv, frame, crt)
    h = (np.asarray(y) - o[1]) / v[..., 1]
    return o + v * h[..., None]


def crop_camera(xyxy=(0, 214, 576, 958), wh=(256, 256), frame=100, camera=None):
    """Camera in resampled pixel centres. Defaults match motion_e.npz."""
    k, r, b = get_camera(frame) if camera is None else camera
    x, y, x1, y1 = xyxy
    sx, sy = wh[0] / (x1 - x), wh[1] / (y1 - y)
    warp = np.array(
        [[sx, 0, (0.5 - x) * sx - 0.5], [0, sy, (0.5 - y) * sy - 0.5], [0, 0, 1]]
    )
    return warp @ k, r.copy(), b.copy()


def camera_samples():
    """Yield conditional perturbation scenarios, not posterior draws."""
    with np.load(D / "sensitivity.npz", allow_pickle=False) as a:
        yield from zip(a["K"], a["R"], a["t"])
