"""Independent check: fit a trajectory in native e_surface coordinates.
No previously fitted angle, position or velocity enters the optimization.
The objective is the 14 observed ray reprojections, not model XYZ distance.
"""

import json

import anchor as a
import numpy as np
from scipy.optimize import least_squares


def solve():
    # Raw measured query pixels with their frame association.
    with np.load(a.ROOT / "model/e_temporal.npz") as data:
        box = data["box"]
        uv = (data["uv"][:14] * 255 + 0.5) * (box[2:] - box[:2]) / 256 + box[:2] - 0.5
        frames = data["frames"][data["source"][:14]]
        raw = data["track_xyz_3d"][data["source"][:14], np.arange(14)].astype(float)
    assert np.array_equal(frames, a.FRAMES) and np.allclose(uv, a.UV)
    rays = np.stack([a.ray17(f, p) for f, p in zip(frames, uv)])
    target = a.project(rays)
    # Contact pivot, release-relative time and up vector in raw cloud axes.
    anchor, _, _ = a.palm_anchor()
    release = a.RELEASE
    elapsed = a.N - release
    up = a.R[:, 2]

    # One similarity gauge remains. Initially choose unit F17 depth, then
    # determine its physical placement from the robust scene registration.
    def displacement(x, t):
        t = np.asarray(t)[..., None]
        return t * x[:3] - 0.5 * x[3] * t * t * up

    def position(x, t):
        return anchor + displacement(x, t)

    def optical_center(x):
        return np.r_[x[4:6], position(x, -release)[2] - 1.0]

    def error(x):
        return (a.project(position(x, elapsed) - optical_center(x)) - target).ravel()

    q2, v, p = np.polyfit(elapsed, rays, 2)
    guess = np.r_[v, -2 * q2 @ up, anchor[:2] - p[:2]]
    fit = least_squares(
        error, guess, jac="cs", x_scale="jac", ftol=1e-13, xtol=1e-13, gtol=1e-13
    )
    x = fit.x
    assert fit.success and x[3] > 0
    origin = optical_center(x)
    direction = anchor - origin
    # One-dimensional robust scene registration, independent of flight angle.
    views = a.foreground()
    pts = np.vstack([v[1] for v in views])
    view = np.vstack([v[2] for v in views])

    def loss(scale):
        q = pts - anchor + scale * direction
        err = q[:, :2] - q[:, 2:] * view[:, :2]
        return np.sum(np.sqrt(1 + np.sum(err * err, axis=1) / a.LOSS**2) - 1)

    from scipy.optimize import minimize_scalar

    scale = minimize_scalar(
        loss, bounds=(0.001, 100.0), method="bounded", options={"xatol": 1e-10}
    ).x
    C = anchor - scale * direction

    def cloud(t):
        return anchor + scale * displacement(x, t)

    peak = x[:3] @ up / x[3]
    d = cloud(peak) - anchor
    angle = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(up, d)), up @ d)))
    pred = cloud(elapsed)
    discrepancy = np.linalg.norm(a.project(pred - C) - target, axis=1)
    # Negative control. Directly fitting the 14 source XYZs with a gravity-
    # only curve is a different objective, so only its errors are compared.
    g = -2 * np.polyfit(elapsed, raw @ up, 2)[0]
    quadratic = -0.5 * g * elapsed[:, None] ** 2 * up
    velocity, intercept = np.polyfit(elapsed, raw - quadratic, 1)
    diff = raw - (intercept + elapsed[:, None] * velocity + quadratic)
    output = {
        "anchor": anchor,
        "origin": C,
        "scale": scale,
        "velocity_at_release": scale * x[:3],
        "acceleration": -scale * x[3] * up,
        "peak_step": peak + release,
        "peak": cloud(peak),
        "angle_deg": angle,
        "xyz": pred,
        "frame_ids": frames,
        "raw_query_uv": uv,
        "fit_uv": a.project(pred - C),
        "rmse_px": np.mean(discrepancy**2) ** 0.5,
        "direct_XYZ_residual_rms": np.mean(np.sum(diff**2, axis=1)) ** 0.5,
        "direct_XYZ_depth_rms": np.mean(diff[:, 2] ** 2) ** 0.5,
    }
    return output


if __name__ == "__main__":
    result = solve()
    # The pre-existing fit is checked only after the independent solve.
    with np.load(a.HERE / "registered.npz") as expected:
        result["max_registration_difference"] = np.max(
            abs(result["xyz"] - expected["fit_xyz"])
        )
    assert result["max_registration_difference"] < 1e-6
    (a.HERE / "in_cloud.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, default=lambda o: o.tolist()),
        encoding="utf-8",
    )
    for k in (
        "angle_deg",
        "rmse_px",
        "scale",
        "origin",
        "peak",
        "max_registration_difference",
        "direct_XYZ_residual_rms",
        "direct_XYZ_depth_rms",
    ):
        print(k, result[k])
