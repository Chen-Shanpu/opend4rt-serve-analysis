"""Serve 4B registration diagnostic. Only writes files in this directory.

The all-14 free ballistic fit already lives in F17 camera coordinates up to
one positive scale. Anchor it at the measured palm on the e_surface point cloud.
Solve the remaining positive scale from foreground model XYZ and calibrated
pixel rays. Retain every model point. Optional calibrated-ray rectification
is intentionally separate from the raw geometry.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT.parent
ROI = (480, 255, 610, 380)
DEPTH = (3.60, 4.35)
LOSS = 0.012
RADIUS = 2.5
TRACK = json.loads((BASE / "tracking" / "track.json").read_text(encoding="utf-8"))
CENTERS = {r["frame"]: r for r in TRACK["centers"]}
RELEASE = float(TRACK["hand"]["nR"])

with np.load(BASE / "cal" / "cameras.npz") as d:
    KS, RS = d["K"], d["R"]
K, R = KS[17], RS[17]
with np.load(ROOT / "motion_e.npz") as m:
    UV = m["uv"].astype(float)
    INDEX = m["qi"].astype(int)
    FRAMES = m["frame_ids"][INDEX]
N = np.array([CENTERS[int(i)]["n"] for i in FRAMES], float)
assert len(INDEX) == 14


@lru_cache(1)
def cloud():
    with np.load(ROOT / "model/e_surface.npz") as d:
        ids, xyz, box = d["frames"], d["xyz"], d["box"]
        assert np.array_equal(FRAMES, ids[INDEX]) and int(ids[int(d["cam"])]) == 17
    h, w = xyz.shape[1:3]
    query = np.stack(np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h)), axis=-1)
    grid = (query * 255 + 0.5) * (box[2:] - box[:2]) / 256 + box[:2] - 0.5
    return ids, xyz, grid


def ray17(frame, uv):
    """F17 camera rays with optical z=1 at source-frame pixel centres."""
    pt = np.concatenate([uv, np.ones_like(uv[..., :1])], axis=-1)
    q = pt @ (np.linalg.inv(KS[frame]).T @ RS[frame] @ R.T)
    return q / q[..., 2:]


def project(xyz):
    p = xyz @ K.T
    return p[..., :2] / p[..., 2:]


def local(index, uv, radius, outer=None):
    _ids, xyz, grid = cloud()
    dy2 = (grid - uv) ** 2
    d2 = dy2[..., 0] + dy2[..., 1]
    mask = (d2 < radius**2) if outer is None else ((d2 >= radius**2) & (d2 < outer**2))
    return xyz[index][mask].astype(float)


@lru_cache(1)
def previous_fit():
    profile = json.loads(
        (ROOT / "physics" / "profile.json").read_text(encoding="utf-8")
    )["all_obs"]
    assert np.array_equal(profile["frames"], FRAMES)
    return profile["best_residual"]


@lru_cache(1)
def trajectory():
    # Read only the existing all-14 trajectory samples in the camera-normalized
    # coordinate system. This polynomial re-expression does not change the fit.
    FIT = previous_fit()
    points = np.asarray(FIT["trajectory_xyz_over_F17_depth"]) @ R.T
    coeff = np.polyfit(N, points, 2)
    assert np.max(abs(np.c_[N * N, N, np.ones_like(N)] @ coeff - points)) < 1e-12
    assert np.allclose(
        2 * coeff[0], -FIT["normalized_camera_parameters"][-1] * R[:, 2], atol=1e-12
    )
    return coeff


def position(step):
    n = np.asarray(step)
    return np.stack([n * n, n, np.ones_like(n)], -1) @ trajectory()


def palm_anchor(radius=RADIUS):
    # Use the two measured ball/palm exposures on either side of the missing
    # release step. The visible image locations can be mixed with the palm.
    ids, _, _ = cloud()

    def contact(f):
        i = np.flatnonzero(ids == f)[0]
        p = np.array(CENTERS[f]["raw_uv"])
        return np.median(local(i, p, radius), axis=0)

    a, b = contact(9), contact(10)
    t0, t1 = (CENTERS[k]["n"] for k in (9, 10))
    weight = (RELEASE - t0) / (t1 - t0)
    return a + (b - a) * weight, a, b


def foreground(rect=ROI, depth=DEPTH):
    ids, xyz, grid = cloud()
    selected = np.all(grid >= rect[:2], axis=-1) & np.all(grid < rect[2:], axis=-1)
    views = []
    for i in INDEX:
        mask = selected & (xyz[i, :, :, 2] > depth[0]) & (xyz[i, :, :, 2] < depth[1])
        point = xyz[i][mask].astype(float)
        ray = ray17(ids[i], grid[mask])
        views.append((int(ids[i]), point, ray))
    return views


def estimate(views, anchor, loss=LOSS):
    """Solve a single positive similarity scale with exact contact alignment.

    X_cam = X_model - A + s p_release
    (X_cam)_xy - ray_xy (X_cam)_z = 0
    Every correspondence contributes two linear residuals in s.
    """
    points = np.concatenate([v[1] for v in views])
    rays = np.concatenate([v[2] for v in views])
    delta = points - anchor
    base = position(RELEASE)
    a = rays[:, :2] * base[2] - base[:2]
    y = delta[:, :2] - delta[:, 2:] * rays[:, :2]
    scale = np.sum(a * y) / np.sum(a * a)
    for _ in range(30):
        error = np.linalg.norm(a * scale - y, axis=1)
        weight = (1 / np.sqrt(1 + (error / loss) ** 2))[:, None]
        nxt = np.sum(a * y * weight) / np.sum(a * a * weight)
        if abs(nxt - scale) < 1e-12:
            break
        scale = nxt
    assert scale > 0
    origin = anchor - scale * base
    reproj = np.linalg.norm(project(points - origin) - project(rays), axis=1)
    assert np.all(points[:, 2] > origin[2])
    return {
        "scale": scale,
        "origin": origin,
        "foreground_count": len(points),
        "registration_error_px_q50_q90": np.quantile(reproj, [0.5, 0.9]),
        "registration_rmse_px": float(np.mean(reproj**2) ** 0.5),
    }


def rectify_on_rays(index, origin):
    """Optional geometry for a calibrated-ray view. Never call it raw XYZ.

    Preserve the model optical Z of every point, recompute X and Y along
    the source pixel's calibrated ray, and express the result in F17.
    """
    ids, xyz, grid = cloud()
    z = xyz[index, :, :, 2:]
    rays = ray17(ids[index], grid)
    points = origin + (z - origin[2]) * rays
    assert np.max(abs(points[..., 2:] - z)) < 2e-6
    return points.astype(np.float32)


def main():
    FIT = previous_fit()
    PEAK = float(FIT["peak_n"])
    COEF = trajectory()
    _ids, xyz, _grid = cloud()
    anchor, before, after = palm_anchor()
    views = foreground()
    nominal = estimate(views, anchor)
    s, C = nominal["scale"], nominal["origin"]
    pos = C + s * position(N)
    release, peak = C + s * position([RELEASE, PEAK])
    angle = np.degrees(
        np.arctan2(
            np.linalg.norm(((peak - release) @ R)[:2]), ((peak - release) @ R)[2]
        )
    )
    assert abs(angle - FIT["angle_deg"]) < 1e-8
    rays = np.stack([ray17(f, u) for f, u in zip(FRAMES, UV)])
    target = project(rays)
    reproj = project(pos - C)
    err = np.linalg.norm(reproj - target, axis=1)
    assert np.max(abs(err - FIT["errors_px"])) < 1e-8
    # Query points lifted to the fitted Z are a downstream registration of
    # observed directions. They must not be called raw model predictions.
    lifted = C + (pos[:, 2:] - C[2]) * rays
    core = np.stack([np.median(local(i, u, RADIUS), axis=0) for i, u in zip(INDEX, UV)])
    ring = np.stack(
        [np.median(local(i, u, 4.5, 7.5), axis=0) for i, u in zip(INDEX, UV)]
    )
    with np.load(ROOT / "model/e_temporal.npz") as d:
        direct = d["track_xyz_3d"][INDEX, np.arange(len(INDEX))]
    rows = []
    for j, (f, pts, ray) in enumerate(views):
        residual = np.linalg.norm(project(pts - C) - project(ray), axis=1)
        rows.append(
            {
                "frame": f,
                "n": N[j],
                "uv_raw": UV[j],
                "uv_reference": target[j],
                "raw_center_F17": direct[j],
                "core_median": core[j],
                "core_count": len(local(INDEX[j], UV[j], RADIUS)),
                "ring_median": ring[j],
                "core_minus_fit_z": core[j, 2] - pos[j, 2],
                "player_foreground_count": len(pts),
                "player_z_q10_q50_q90": np.quantile(pts[:, 2], [0.1, 0.5, 0.9]),
                "foreground_error_px_q50_q90": np.quantile(residual, [0.5, 0.9]),
                "registered_observation_xyz": lifted[j],
                "fit_xyz": pos[j],
                "fit_uv": reproj[j],
                "fit_error_px": err[j],
            }
        )
    # Perturb correspondence selection, never the underlying ballistic fit.
    leave = [estimate([v for v in views if v[0] != f], anchor)["scale"] for f in FRAMES]
    checks = []
    for rect in [ROI, (460, 250, 630, 390), (474, 248, 570, 344)]:
        for zlim in [DEPTH, (3.75, 4.15)]:
            checks.append(
                dict(rect=rect, depth=zlim, **estimate(foreground(rect, zlim), anchor))
            )
    palmcheck = [
        dict(radius=r, **estimate(views, palm_anchor(r)[0]))
        for r in (1.6, 2.5, 3.2, 4.0)
    ]
    assert np.max(abs(lifted[:, 2] - pos[:, 2])) < 1e-12
    for i in INDEX:
        rect = rectify_on_rays(i, C)
        assert np.max(abs(rect[:, :, 2] - xyz[i, :, :, 2])) < 2e-6
    samples = np.unique(np.r_[np.linspace(RELEASE, N[-1], 321), N, PEAK])
    result = dict(
        method="Fit one positive similarity scale and a virtual optical origin to the raw e_surface foreground. Anchor at the palm overlap interpolated over F9 and F10. Use all 14 observations. The measured ball trajectory is untouched.",
        coordinate_system="Native model XYZ in F17 orientation, before render swap (X,Z,-Y). P_cloud(n)=origin+scale*P_cam(n). Use a virtual camera at origin with K17. Motion-model units, not metres.",
        important="No new ball depth observations. The model Z at the ball often follows the backdrop. The nominal registration ties the normalized single-view gravity fit to the player. The 14 measured rays are lifted to fitted depth for display only. Native 3D queries and registration residuals are supplied separately.",
        conditional_rectification="Optional Q'=origin+(Z_raw-origin_z)*ray17. This preserves Z, recalculates XY, and must be labeled as calibrated-ray registration.",
        roi=ROI,
        depth_window=DEPTH,
        contact_core_radius_px=RADIUS,
        robust_loss_scale=LOSS,
        K=K,
        R=R,
        frame_ids=FRAMES,
        steps=N,
        release_n=RELEASE,
        peak_n=PEAK,
        before=before,
        after=after,
        anchor=anchor,
        fit_coefficients_n2_n_1=COEF,
        **nominal,
        release_xyz=release,
        peak_xyz=peak,
        angle_deg=angle,
        rms_ball_px=float(np.mean(err**2) ** 0.5),
        observations=rows,
        leave_one_frame_out_scales=leave,
        nearby_foreground_variants=checks,
        core_radius_variants=palmcheck,
    )
    (HERE / "anchor.json").write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist(),
        ),
        encoding="utf-8",
    )
    np.savez(
        HERE / "registered.npz",
        origin=C,
        scale=s,
        K=K,
        R=R,
        coefficients=COEF,
        frames=FRAMES,
        steps=N,
        raw_uv=UV,
        registered_uv=target,
        fit_uv=reproj,
        raw_xyz=direct,
        fit_xyz=pos,
        registered_observation_xyz=lifted,
        curve_t=samples,
        curve_xyz=C + s * position(samples),
        release_xyz=release,
        peak_xyz=peak,
        release_n=RELEASE,
        peak_n=PEAK,
    )
    print("scale", s, "origin", C, "anchor", anchor, "peak", peak)
    print(
        "angle",
        angle,
        "RMSE",
        result["rms_ball_px"],
        "foreground",
        nominal["registration_error_px_q50_q90"],
    )
    print(
        "LOO",
        min(leave),
        max(leave),
        "foreground variants",
        [round(v["scale"], 4) for v in checks],
    )
    print("core radii", [round(v["scale"], 4) for v in palmcheck])


if __name__ == "__main__":
    main()
