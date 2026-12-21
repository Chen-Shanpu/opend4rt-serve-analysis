"""Inspect the ball and hand in the decoded screen recording. Run with python hand.py.

Frames and pixel centres are zero-based. The time index n below is a fitted
motion step. Neither PTS nor n are asserted to be the camera shutter time.
"""

import json
import itertools
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist

OUT = Path(__file__).resolve().parent
import os

SRC = (
    Path(os.environ.get("SERVE_VIDEO", OUT.parent / "input.mp4")).expanduser().resolve()
)
PTS = np.array(
    [
        float(f["pts_time"])
        for f in json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "frame=pts_time",
                    "-of",
                    "json",
                    str(SRC),
                ]
            )
        )["frames"]
    ]
)
cap = cv2.VideoCapture(str(SRC))
frames = {}
for k in range(121):
    ok, frame = cap.read()
    assert ok
    if k >= 83:
        frames[k] = frame
cap.release()
rg = {k: im[:, :, 1:].mean(axis=2) for k, im in frames.items()}

# Duplicates are re-encoded holds, not necessarily identical byte arrays.
motion = []
for k in range(84, 121):
    diff = cv2.absdiff(frames[k], frames[k - 1])[240:970]
    fraction = np.mean(diff > 20)
    motion.append(
        dict(
            frame=k,
            pts=PTS[k],
            mae=diff.mean(),
            frac_abs_over20=fraction,
            hold=bool(fraction < 0.005),
        )
    )
groups = []
for item in motion:
    if not item["hold"]:
        groups.append([item["frame"]])
    else:
        groups[-1].append(item["frame"])

# Human-selected integer ROI seeds. The local bright core is a proxy
# when skin occupies the same image pixels, not a full sphere silhouette.
seeds = {
    84: (201, 699),
    86: (201, 699),
    88: (202, 700),
    89: (206, 702),
    92: (206, 696),
    93: (201, 665),
    96: (204, 612),
    98: (212, 588),
    99: (220, 567),
    102: (235, 538),
    103: (243, 529),
    104: (251, 524),
    105: (258, 524),
    108: (273, 533),
    109: (281, 544),
    112: (295, 577),
    113: (302, 600),
    115: (309, 626),
    117: (317, 656),
}


def core(k, cut=None):
    x, y = seeds[k]
    h = 6 if k < 102 else 8
    yy, xx = np.mgrid[y - h : y + h + 1, x - 6 : x + 7]
    w = rg[k][yy, xx] - (cut if cut is not None else 240 if k < 102 else 175)
    w = w.clip(0)
    assert w.sum() > 0
    return np.array([(xx * w).sum(), (yy * w).sum()]) / w.sum()


uv = {k: core(k) for k in seeds}


def quadfit(t, points):
    p = np.polyfit(t, points, 2)
    residual = points - np.stack([t * t, t, np.ones_like(t)], axis=1) @ p
    return np.sqrt(np.mean(np.sum(residual**2, axis=1))), p


flight_ids = np.array([k for k in seeds if 99 <= k <= 117])
ball_uv = np.array([uv[k] for k in flight_ids])
pts_steps = flight_ids - flight_ids[0]
fits = []
for gaps in itertools.product(*(range(1, int(g + 1)) for g in np.diff(flight_ids))):
    t = np.cumsum([0] + list(gaps))
    rms, p = quadfit(t, ball_uv)
    fits.append((rms, p, t))
fits.sort(key=lambda x: x[0])
rms, coeff, steps = fits[0]


def pred(n):
    n = np.asarray(n)
    return np.stack([n * n, n, np.ones_like(n)], axis=-1) @ coeff


# Five palm samples. A 2-step interval 93 -> 96 is a working assumption
# checked separately. The few held-ball points cannot identify shutter cadence.
ids = [93, 96, 98, 99, 102]
T = np.array([-4.0, -2.0, -1.0, 0.0, 2.0])
yranges = {
    93: (645, 691),
    96: (594, 641),
    98: (568, 614),
    99: (552, 603),
    102: (555, 610),
}


def edge(k, point, threshold=93, offset=0, anchor="ball", sub=False):
    x, y = point
    y0, y1 = yranges[k]
    finger_left = 148 + int(
        np.argmax((rg[k][y0:y1, 148:245] > threshold).sum(axis=0) > 2)
    )
    sx = (round(x) if anchor == "ball" else finger_left + 23) + offset
    xx = np.arange(sx - 3, sx + 4)
    col = rg[k][y0:y1, xx]
    assert np.all((col > threshold).any(axis=0))
    yy = y1 - np.argmax(col[::-1] > threshold, axis=0) - 1
    assert (yy < y1 - 1).all()
    if sub:
        I0 = rg[k][yy, xx]
        I1 = rg[k][yy + 1, xx]
        yy = yy + (I0 - threshold) / (I0 - I1)
    m = np.median(yy)
    return dict(
        frame=k,
        ball_uv=point,
        lower_edge_uv=[sx, m],
        columns_uv=np.stack([xx, yy], axis=-1),
        finger_left_u=finger_left,
        d_px=m - y,
    )


def distances(centres=uv, **kw):
    return np.array([edge(k, centres[k], **kw)["d_px"] for k in ids])


def fixed(d, r, t=T, trend=False):
    X = [np.ones_like(t), np.maximum(0.0, t - r) ** 2]
    if trend:
        X.append(t)
    mat = np.stack(X, axis=1)
    b = np.linalg.lstsq(mat, d, rcond=None)[0]
    fit = mat @ b
    return dict(
        tR=r,
        d0=b[0],
        a=b[1],
        slope=b[2] if trend else 0.0,
        predicted_d_px=fit,
        rms_px=np.sqrt(np.mean((d - fit) ** 2)),
    )


def fit(d, t=T, trend=False, bounded=False):
    lo = -2.0 if bounded else -4.0
    res = minimize_scalar(
        lambda r: fixed(d, r, t, trend)["rms_px"],
        bounds=(lo, 0.0),
        method="bounded",
        options={"xatol": 1e-8},
    )
    return min(
        [fixed(d, r, t, trend) for r in [lo, res.x, 0.0]], key=lambda v: v["rms_px"]
    )


def pct(x):
    return np.percentile(x, [0, 5, 50, 95, 100])


def sweep():
    trials = []
    for anchor in ["ball", "palm"]:
        for shift in [-6, -3, 0, 3, 6]:
            for cut in range(60, 141, 5):
                d = distances(threshold=cut, offset=shift, anchor=anchor)
                flat = fit(d)
                drift = fit(d, trend=True)
                trials.append(
                    dict(
                        anchor=anchor,
                        shift=shift,
                        threshold=cut,
                        d_px=d,
                        tR=flat["tR"],
                        rms_px=flat["rms_px"],
                        tR_drift=drift["tR"],
                        rms_drift_px=drift["rms_px"],
                    )
                )
    summary = []
    for anchor in ["ball", "palm"]:
        for shift in [-6, -3, 0, 3, 6, None]:
            subset = [
                v
                for v in trials
                if v["anchor"] == anchor and (shift is None or v["shift"] == shift)
            ]
            row = dict(anchor=anchor, offset=shift, n=len(subset))
            row.update(
                {
                    k: pct([v[k] for v in subset])
                    for k in ["tR", "tR_drift", "rms_px", "rms_drift_px"]
                }
            )
            summary.append(row)
    return summary, trials


def gap102(cut=100):
    # Clip the top of the local crop below the white court line. This
    # retains the entire ball arc facing the hand. Use nearest pixel centres.
    a = (rg[102][534:610, 189:246] > cut).astype("uint8")
    _, label = cv2.connectedComponents(a, 8)
    b = label == label[538 - 534, 235 - 189]
    h = label == label[583 - 534, 233 - 189]
    assert not np.any(b & h)
    ball, hand = [np.argwhere(m)[:, ::-1] + [189, 534] for m in (b, h)]
    dd = cdist(ball, hand)
    i, j = np.unravel_index(np.argmin(dd), dd.shape)
    return dict(
        threshold=cut, ball_edge_uv=ball[i], finger_uv=hand[j], distance_px=dd[i, j]
    )


def report():
    base = distances()
    samples = [edge(k, uv[k]) for k in ids]
    for row, n in zip(samples, T):
        row["step"] = n
    # Model query inputs are compared separately. They do not seed the independent fit.
    query = {}
    input_path = OUT.parent / "motion_e.npz"
    if input_path.exists():
        with np.load(input_path) as q:
            qids = q["frame_ids"][q["qi"]].astype(int)
            if np.array_equal(qids, flight_ids):
                q_uv = q["uv"]
                dd = distances({**uv, **dict(zip(qids, q_uv))})
                query = dict(
                    query_uv=q_uv,
                    independent_minus_query_uv=ball_uv - q_uv,
                    d_px=dd,
                    fit=fit(dd),
                    drift=fit(dd, trend=True),
                )
    checks = []
    for shift in [-3.0, -4.0, -5.0]:
        t = T.copy()
        t[0] = shift
        checks.append(
            dict(F93_step=shift, fit=fit(base, t=t), drift=fit(base, t=t, trend=True))
        )
    perturbs = []
    for eps in (1.0, 2.0):
        # Deterministic stress cases, not confidence intervals.
        rows = [base + np.array(e) for e in itertools.product([-eps, eps], repeat=5)]
        perturbs.append(
            dict(
                perturbation_px=eps,
                tR=pct([fit(d)["tR"] for d in rows]),
                tR_drift=pct([fit(d, trend=True)["tR"] for d in rows]),
            )
        )
    sub = distances(sub=True)
    summary, trials = sweep()
    out = dict(
        convention="零起帧号和像素中心，原片 576×1280。n=0 对应第99帧，n为动作步。PTS只给出屏幕录像的播放时间。",
        timing=dict(
            pts_85_120_s=PTS[85:121],
            holds_including_84=groups,
            method="画面 y=240..969 的相邻 RGB 差超过20的通道占比低于0.5%时记为近重复。",
            per_frame=motion,
        ),
        observed=dict(
            seeds=seeds,
            centres=uv,
            method="独立亮芯加权质心。权重 max((R+G)/2−阈值,0)。99及以前阈值240，102及以后175。",
            comment="早期白球与手重叠时的亮芯是球心代理。118起亮斑与球拍、手臂合并，不纳入抛球轨迹。",
        ),
        flight=dict(
            frame_ids=flight_ids,
            step=steps,
            uv=ball_uv,
            gaps=np.diff(steps),
            coefficients_desc_uv=coeff,
            fitted_uv=pred(steps),
            rms_px=rms,
            first_runner_up_step=fits[1][2],
            first_runner_up_rms_px=fits[1][0],
            integer_step_tests=len(fits),
            pts_fit_rms_px=quadfit(pts_steps, ball_uv)[0],
            unique_frame_fit_rms_px=quadfit(np.arange(len(steps)), ball_uv)[0],
            polynomial_to_93_96_98_99_102=pred(T),
            method="对相邻独立画面尝试1至帧号差个动作步，按球心投影二次曲线的二维RMS选取。只能辨识相对步次。",
        ),
        separation_102=gap102(),
        separation_sensitivity=[gap102(cut) for cut in [65, 80, 100, 120, 145]],
        method="d 为球心到手掌下缘的图像竖向距离，含掌厚，不能直接视为物理间隙。下缘为球心竖线附近七列中 (R+G)/2>93 的最下像素，取纵坐标中位数。阈值扫描60至140，列中心平移±6像素。另以掌左缘+23为锚。",
        samples=samples,
        d_px=base,
        t_steps=T,
        model="d(n) = d0 + slope*n + a*max(0,n-tR)^2；常数基线时 slope=0。对 tR 做一维优化，其余系数线性最小二乘。",
        fit=fit(base),
        fit_drift=fit(base, trend=True),
        bounded=fit(base, bounded=True),
        bounded_drift=fit(base, trend=True, bounded=True),
        candidate_profiles=[
            fixed(base, t) for t in [-2.5, -2.25, -2, -1.75, -1.5, -1.0, -0.5, 0.0]
        ],
        subpixel=dict(d_px=sub, fit=fit(sub), drift=fit(sub, trend=True)),
        assumed_F93_step_checks=checks,
        query_cross_check=query,
        perturbations=perturbs,
        threshold_quantiles=[0, 5, 50, 95, 100],
        threshold_summary=summary,
        warning="拟合估计的是球与掌缘相对位移的变化点，手势、透视和模糊均有影响。非接触力测量。所有敏感性区间均非统计置信区间。",
    )

    def encode(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(str(type(obj)))

    for name, obj in [("hand.json", out), ("sweep.json", trials)]:
        (OUT / name).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, default=encode),
            encoding="utf8",
        )
    return out


if __name__ == "__main__":
    out = report()
    for k in ["d_px", "fit", "fit_drift", "bounded", "subpixel", "perturbations"]:
        print(k, out[k])
    print(
        out["flight"]["step"], out["flight"]["rms_px"], out["flight"]["pts_fit_rms_px"]
    )
    for item in out["threshold_summary"]:
        if item["offset"] in (None, 0):
            print(item["anchor"], item["offset"], item["tR"], item["tR_drift"])
