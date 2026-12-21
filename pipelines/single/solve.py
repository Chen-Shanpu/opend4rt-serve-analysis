"""End-line plane fit using camera rays, an independent validation split and a time model for replay gaps."""

import numpy as np, json, cv2
from pathlib import Path
from scipy.optimize import least_squares
from calib.camera import C, ray, project

D = Path(__file__).resolve().parent
F = np.array([96, 98, 99, 102, 103, 104, 105, 108, 109, 112, 113, 115, 117])
# local maxima search windows, original full-frame pixels, frame numbers start at zero
seed = np.array(
    [
        [204, 615],
        [212, 588],
        [220, 567],
        [235, 538],
        [243, 529],
        [250, 524],
        [258, 524],
        [273, 533],
        [280, 544],
        [295, 577],
        [302, 600],
        [309, 626],
        [317, 656],
    ]
)


def means(i, cen):
    x, y = cen
    yy, xx = np.mgrid[y - 12 : y + 13, x - 10 : x + 11]
    im = cv2.imread(str(D / f"f{i:03}.png"))
    rgb = im[yy, xx, ::-1].astype(float)
    if i <= 99:
        win = (abs(xx - x) <= 5) & (abs(yy - y) <= 6)
        wt = np.clip((rgb[..., 0] - 230) / 17, 0, 1) * win
        if i == 99:
            wt[yy > 570] = 0
        return np.array([np.average(q, weights=wt) for q in (xx, yy)])
    chan = rgb[..., 0]
    p = []
    for v in range(152, 185, 4):
        mask = (chan > v).astype("uint8")
        _, lab, stats, cen = cv2.connectedComponentsWithStats(mask)
        idx = lab[12, 10]
        if not idx:
            continue
        wt = (lab == idx).astype(float)
        if i == 115:
            wt[xx < 305] = 0
        if i == 117:
            wt[xx < 311] = 0
        p.append([np.average(q, weights=wt) for q in (xx, yy)])
    return np.median(p, axis=0)


hand = json.loads((D / "hand" / "hand.json").read_text(encoding="utf8"))
UV = np.vstack([[v["ball_uv"] for v in hand["samples"][1:3]], hand["flight"]["uv"]])
TR = hand["fit_drift"]["tR"] + 2

# Recover elapsed source intervals by the common horizontal step; interval count is integral.
dt = np.rint(np.diff(UV[:, 0]) / np.median(np.diff(UV[:, 0]))).astype(int)
tick = np.r_[0, np.cumsum(dt)]
hold = np.isin(F, [105, 112])


def back(uv, Y):
    v = ray(uv)
    return C + v * ((Y - C[1]) / v[..., 1])[..., None]


def fit(Y=-1.37, release=TR, xx=UV, keep=~hold, drift=0.0):
    # X and Z in a vertical plane parallel to the end line. The fitted acceleration defines the source time scale.
    def sample(p, q):
        x, z, vx, vz, ax, az = p
        q = np.asarray(q, dtype=float)
        return np.stack(
            [x + q * (vx + ax * q * 0.5), Y + drift * q, z + q * (vz + az * q * 0.5)],
            -1,
        )

    def delta(p):
        return (project(sample(p, tick)) - xx)[keep].ravel()

    pp = least_squares(
        delta, [-0.37, 0.41, 0.028, 0.1, -0.0002, -0.015], loss="soft_l1", f_scale=0.45
    ).x
    pk = -pp[3] / pp[5]
    t0 = sample(pp, release)
    top = sample(pp, pk)
    di = top - t0
    res = project(sample(pp, tick)) - xx
    rms = lambda k: np.sqrt(np.mean(np.sum(res[k] ** 2, 1)))
    return dict(
        parameters=pp.tolist(),
        interval_s=np.sqrt(-pp[-1] / 9.80665),
        depth_Y=Y,
        depth_slope=drift,
        release_tick=release,
        peak_tick=pk,
        release=t0.tolist(),
        peak=top.tolist(),
        peak_uv=project(top).tolist(),
        release_uv=project(t0).tolist(),
        angle_deg=np.degrees(np.arctan2(np.linalg.norm(di[:2]), di[2])),
        rise_cm=di[2] * 100,
        dx_cm=di[0] * 100,
        frames=F.tolist(),
        ticks=tick.tolist(),
        uv=xx.tolist(),
        xyz=back(xx, Y + drift * tick).tolist(),
        predicted_uv=project(sample(pp, tick)).tolist(),
        held=hold.tolist(),
        train_rms=rms(keep),
        test_rms=rms(~keep),
        errors=res.tolist(),
    )


if __name__ == "__main__":
    z = fit()
    z["secondary_red_detector_deg"] = fit(
        xx=np.array([means(k, q) for k, q in zip(F, seed)])
    )["angle_deg"]
    print("UV with residuals", np.round(np.c_[F, tick, UV, z["errors"]], 3))
    print({k: v for k, v in z.items() if np.size(v) <= 6})
    (D / "solution.json").write_text(json.dumps(z, indent=2), encoding="utf-8")
