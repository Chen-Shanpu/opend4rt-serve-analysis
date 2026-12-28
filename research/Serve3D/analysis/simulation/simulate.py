"""Synthetic per-bearing stress test. Real camera matrices, synthetic flights."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.optimize import brentq, least_squares

HERE = Path(__file__).resolve().parent
V5 = HERE.parents[2] / "TTR_endline_v5"
sys.path.insert(0, str(V5))
from align4 import ray
import flight4
from toss import integrate

CAMERAS = ("605123610", "603250915", "602895134", "603353676", "I11", "I13")
SEEDS = (101, 202, 303)
HZ, VZ, DRAG, DEG = 25., 2.5, .13, 30.
PX, SD = .25, .005
STEPS = np.arange(12)
TIMES = STEPS / HZ
TESTS = ("clean_free", "clean_known", "noisy_free", "noisy_known", "noisy_range",
         "clean_no_vy_prior", "noisy_no_vy_prior")


def apex(h):
    v = np.array([h, 0., VZ])
    t = brentq(lambda u: integrate([u], v, DRAG)[1][0, 2], 0., TIMES[-1])
    dx = integrate([t], v, DRAG)[0][0]
    return np.degrees(np.arctan2(dx[0], dx[2])), t, dx


@lru_cache(None)
def speed():
    return brentq(lambda h: apex(h)[0] - DEG, .01, 5., xtol=1e-13)


@lru_cache(None)
def camera(idx):
    case = json.loads((V5 / "cases" / (CAMERAS[idx]+".json")).read_text("utf8"))
    K, R, T = (np.array(case[s], float) for s in ("K", "R", "T"))
    return SimpleNamespace(K=K, R=R, T=T, axial=1., s=1., noise=0., field_error=0.,
                           end=case["server_end"], C=-T @ R)


def project(X, A):
    p = (X @ A.R.T + A.T) @ A.K.T
    assert np.all(p[:, 2] > 0)
    return p[:, :2] / p[:, 2:]


def fit(A, uv, known, ranges=None, prior=.45):
    """Keep the V5 transverse fit. Optional independent Euclidean sensor."""
    directions = ray(uv, A.K) @ A.R
    y = 1.52 if A.end == "far" else -1.52
    z = (y-A.C[1]) / directions[:, 1]
    assert np.all(z > 0)
    r = dict(points=A.C + directions*z[:, None], depth_m=z, spread_m=np.zeros_like(z))
    x = dict(uv=uv, times=STEPS, server_end=A.end, nominal_hz=HZ)
    def augment(fun, p0, **kwargs):
        if ranges is None:
            return least_squares(fun, p0, **kwargs)
        def objective(p):
            X = p[:3] + integrate(STEPS / p[6], p[3:6], DRAG)[0]
            dr = (np.linalg.norm(X-A.C, axis=1) - ranges)/SD
            return np.r_[fun(p), dr]
        return least_squares(objective, p0, **kwargs)
    with patch.object(flight4, "least_squares", augment):
        return flight4.fit3(x, r, A, 0., use_depth=False, drag=DRAG, prior=prior,
                            fixed_rate=HZ if known else None)


def trial(job):
    ci, bearing, seed = job
    A = camera(ci)
    h = speed()
    s = 1 if A.end == "far" else -1
    ux, uy = np.round([np.cos(np.deg2rad(bearing)), np.sin(np.deg2rad(bearing))], 14)
    P = np.array([0., 1.52*s, .50])
    V = np.array([h*ux, h*uy, VZ])
    truth = P + integrate(TIMES, V, DRAG)[0]
    uv = project(truth, A)
    assert (uv > 0).all() and (uv < 2*A.K[:2, 2] + 1).all()
    clean = seed == 0
    dist = np.linalg.norm(truth - A.C, axis=1)
    if not clean:
        rng = np.random.default_rng(np.random.SeedSequence([seed, ci, bearing]))
        uv = uv + rng.normal(0., PX, uv.shape)
        dist = dist + rng.normal(0., SD, dist.shape)
    out = []
    for mode in TESTS:
        if mode.startswith("clean") != clean:
            continue
        row = dict(camera=CAMERAS[ci], end=A.end, bearing=bearing,
                   azimuth=min(bearing % 180, 180 - bearing % 180),
                   vx=V[0], vy=V[1], seed=seed, mode=mode, failure="",
                   angle=None, error=None, abs_error=None, uv_rms_px=None,
                   hz=None, vy_fit=None, xyz_rms_m=None)
        try:
            sol = fit(A, uv, mode.endswith("known"), dist if mode == "noisy_range" else None,
                      np.inf if mode.endswith("no_vy_prior") else .45)
            assert np.isfinite(sol["angle"])
            delta = sol["angle"] - DEG
            rms = np.sqrt(np.mean(np.sum((sol["fitted"]-truth)**2, axis=1)))
            row.update(angle=sol["angle"], error=delta, abs_error=abs(delta),
                       uv_rms_px=sol["uv_rms_px"], hz=sol["hz"],
                       vy_fit=sol["velocity"][1], xyz_rms_m=rms)
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            row["failure"] = str(exc) or type(exc).__name__
        out.append(row)
    return out


def save(name, data):
    with (HERE / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)


def aggregate(rows, az, mode):
    group = [r for r in rows if r["mode"]==mode and (az == "all" or r["azimuth"]==az)]
    valid = [r for r in group if not r["failure"]]
    assert len(group)
    if not valid:
        return dict(mode=mode, azimuth=az, trials=len(group), failed=len(group), fail_rate=1.,
                    mae=np.nan, median=np.nan, p90=np.nan, worst=np.nan, bias=np.nan,
                    uv_rms_px=np.nan, xyz_rms_m=np.nan, hz_mean=np.nan, abs_vy_fit=np.nan)
    def col(name):
        return np.array([r[name] for r in valid])
    e = col("abs_error")
    return dict(mode=mode, azimuth=az, trials=len(group), failed=len(group)-len(valid),
                fail_rate=1-len(valid)/len(group), mae=e.mean(), median=np.median(e),
                p90=np.quantile(e,.9), worst=e.max(), bias=col("error").mean(),
                uv_rms_px=np.sqrt(np.mean(col("uv_rms_px")**2)),
                xyz_rms_m=np.sqrt(np.mean(col("xyz_rms_m")**2)),
                hz_mean=col("hz").mean(), abs_vy_fit=np.abs(col("vy_fit")).mean())


def main(workers):
    h = speed()
    a, t, d = apex(h)
    assert abs(a-DEG) < 1e-9
    print("Horizontal speed, true angle, apex time, displacement", h,a,t,d,flush=True)
    jobs = [(i,b,s) for i in range(len(CAMERAS)) for b in range(0,360,15)
            for s in (0,*SEEDS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for block in pool.map(trial, jobs, chunksize=3) for r in block]
    summary = [aggregate(rows, az, mode) for mode in TESTS for az in ("all",*range(0,91,15))]
    assert len(rows) == 6*24*(3+4*len(SEEDS))
    save("trials.csv", rows)
    save("summary.csv", summary)
    for r in summary:
        if r["azimuth"] in ("all",0,90):
            print(r["mode"],r["azimuth"],"mae %.5f uv %.5f failures %d" %
                  (r["mae"],r["uv_rms_px"],r["failed"]),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args().workers)
