"""Leave one ball exposure out of a physical trajectory fit.

Import estimate(x, z, A, t0) next to align4.py and flight4.py, call estimate with the fitted release.

Each fold drops the exposure from BOTH source and target ball queries before
recomputing votes, robust depths, nuisance terms and the flight solution.
Camera calibration, table registration, release time and the 32-frame encoder
memory are shared. This is conditional resampling of observed ball centres,
not leave-video-out validation. No reference angles are used.

'predicted' is a dynamical prediction before reading the held pixel.
'conditional' uses a measured pixel and a predicted distance. Its reprojection
is exact by construction. Only 'predicted' is scored against the held pixel.
Neither point is a separate three-dimensional measurement.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np


def _fold(x, z, A, t0, j, **options):
    from align4 import tracks
    from flight4 import fit3
    from toss import integrate

    q = np.asarray(z["qi"])
    steps = np.asarray(x["times"], float)
    steps = steps - steps[0]
    # Handle repeated observation times even when their video indices differ.
    keep = (steps != steps[j]) & (q != q[j])
    if keep.sum() < 6:
        raise ValueError("Too few distinct exposures for a held-out fit")
    # The query destination axis has 32 entries. Keep it on the original
    # time grid to index per-frame calibrations. Blank the omitted destination
    # and remove its index from qi before the consensus routine runs.
    block = z["ball"][keep].copy()
    block[:, :, q[~keep], :] = np.nan
    reduced = dict(qi=q[keep], ball=block, offsets=z["offsets"], radius_px=z["radius_px"])
    train = dict(times=steps[keep], uv=np.asarray(x["uv"])[keep],
                 nominal_hz=x["nominal_hz"], server_end=x["server_end"])
    obs = tracks(train, reduced, A)
    if not np.isfinite(obs["registered_depth_m"]).all():
        raise RuntimeError("Excluded target leaked into training")
    # fit3 resets the first retained sample to time zero. If the original
    # first frame is held out, the release step must be moved by the same amount.
    t0_train = float(t0 - steps[keep][0])
    sol = fit3(train, obs, A, t0_train, **options)
    sec = float((steps[j] - t0) / sol["hz"])
    predicted = sol["release"] + integrate([sec], sol["velocity"], options.get("drag", 0.13))[0][0]
    return predicted, sol["hz"], sol["bias_m"], sol["uv_rms_px"], keep


def estimate(x, z, A, t0, **fit_options):
    """Return held-out predictions and ray-conditional positions in metres.

    Input t0 is the release step relative to the first observed exposure.
    Fits use the original V4 priors unless explicitly overridden. A row i of
    train_mask records the subset used in fold i.
    """
    from align4 import ray

    frames = np.asarray(x["frames"])
    if not np.array_equal(frames, z["frames"][z["qi"]]):
        raise ValueError("Frame identities disagree between observations and raw queries")
    if len(frames) != len(x["uv"]) or len(frames) != len(x["times"]):
        raise ValueError("Mismatched observations")
    if "ignored" in fit_options:
        raise ValueError("Exposures are excluded before constructing the track")
    rows = [_fold(x, z, A, t0, j, **fit_options) for j in range(len(frames))]
    predicted, hz, bias, train_error, keep = map(np.asarray, zip(*rows))
    cam = predicted @ A.R.T + A.T
    if not np.isfinite(cam).all() or not (cam[:, 2] > 0).all():
        raise ValueError("Invalid predicted positions")
    projected = cam @ A.K.T
    uv_pred = projected[:, :2] / projected[:, 2:]
    uv = np.asarray(x["uv"], float)
    uv_delta = uv_pred - uv
    err = np.linalg.norm(uv_delta, axis=1)
    # Preserve Euclidean range, measured from the perspective centre.
    centre = -A.T @ A.R
    dist = np.linalg.norm(cam, axis=1)
    rays = ray(uv, A.K) @ A.R
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    conditional = centre + dist[:, None] * rays
    check = (conditional @ A.R.T + A.T) @ A.K.T
    np.testing.assert_allclose(check[:, :2] / check[:, 2:], uv, rtol=0, atol=1e-7)
    return dict(
        predicted=predicted, conditional=conditional, range_m=dist, frames=frames,
        uv_pred=uv_pred, uv_delta_px=uv_delta, uv_error_px=err,
        uv_rms_px=float(np.sqrt(np.mean(err**2))), uv_max_px=float(err.max()),
        uv_median_px=float(np.median(err)), train_mask=keep, train_rms_px=train_error,
        hz=hz, bias_m=bias, release_step=float(t0),
    )


