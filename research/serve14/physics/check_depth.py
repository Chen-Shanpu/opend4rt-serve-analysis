"""Clip 4B. Validate all registered OpenD4RT ball crops against the same exposures.
Only consumes saved arrays and metadata. No torch, remote access or rendering.
Run as python check_depth.py. Run with --partial while outputs are downloading.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.linalg import norm

HERE = Path(__file__).resolve().parent
D4 = HERE.parent
BASE = D4.parent
CROPS = ("e", "s", "m", "l")
TR = json.loads((BASE / "tracking" / "track.json").read_text(encoding="utf-8"))
TRACK = [r for r in TR["centers"] if r["frame"] >= 10]
FR = np.asarray([r["frame"] for r in TRACK])
N = np.asarray([r["n"] for r in TRACK], float)
RAW = np.asarray([r["raw_uv"] for r in TRACK])
CLEAR = (FR >= 14) & (FR <= 23)
A = np.flatnonzero(CLEAR)
RELEASE = float(TR["hand"]["nR"])
assert FR.tolist() == [10, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 26]
with np.load(BASE / "cal" / "cameras.npz") as c:
    K, R, T = (c[key][17] for key in ("K", "R", "t"))
    Ks, Rs = (c[key][FR] for key in ("K", "R"))
O = -T @ R
Z = np.array([0.0, 0.0, 1.0])
G = -9.80665 * Z
RADIUS_PX = 3.2  # Mean visible ball radius from the independent bright-patch fits.
RADIUS_M = 0.020
ACC_TOL = 0.3 * norm(G)
F17 = np.flatnonzero(FR == 17)[0]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def poly(n, v):
    return np.polyfit(n, v, 2)


def at(q, n):
    return np.array([n * n, n, 1.0]) @ q


def project_cam(x):
    p = x @ K.T
    return p[..., :2] / p[..., 2:]


def fixed_rays(uv):
    # Directions in F17 camera coordinates. No translation, since the table
    # calibration holds the optical centre fixed while the recording drifts.
    cam = np.einsum("tij,tj->ti", np.linalg.inv(Ks), np.c_[uv, np.ones(len(uv))])
    world = np.einsum("ti,tij->tj", cam, Rs)
    q = world @ R.T
    return q / q[:, 2, None]


def native(uv, box):
    # OpenD4RT receives 256x256 images. Account for pixel-centre resampling.
    return (uv * 255.0 + 0.5) * (box[2:] - box[:2]) / 256.0 + box[:2] - 0.5


def plane_limit(q, tr, peak):
    # The chord between two rays must be perpendicular to their cross product.
    a, b = at(q, tr) @ R, at(q, peak) @ R
    normal = np.cross(a, b)
    normal /= norm(normal)
    # Projection of vertical onto that plane, with positive depths checked.
    lift = Z - normal * normal[2]
    z = np.linalg.lstsq(np.stack([b, -a], axis=1), lift, rcond=None)[0]
    return {
        "release_n": tr,
        "apparent_peak_n": peak,
        "unit_normal": normal,
        "bound_deg": float(np.rad2deg(np.arcsin(abs(normal[2])))),
        "minimizing_depths_positive": bool(np.all(z > 0)),
        "minimizing_depth_ratio_peak_to_release": z[0] / z[1],
    }


def geometry(uv):
    rays = fixed_rays(uv)
    q = poly(N[A], rays[A])
    v = project_cam(rays)
    up = np.argmin(v[:, 1])
    peak = -q[1, 1] / (2 * q[0, 1])
    q0 = at(q, RELEASE)
    # The metric scale below is only a local reference to give the length
    # tests interpretable units. It never fixes or fits the radial component.
    depth = (-1.37 - O[1]) / (at(q, peak) @ R)[1]
    view = at(q, peak) @ R
    view[2] = 0
    view /= norm(view)
    side = np.cross(view, Z)
    g = R @ G
    g2 = g[:2] - at(q, peak)[:2] * g[2]
    dt = float(np.sqrt(2 * depth * q[0, :2] @ g2 / (g2 @ g2)))
    v_fit = np.array([project_cam(at(q, n)) for n in N])
    err = norm(v_fit - v, axis=1)
    checks = []
    for i in A:
        j = A[A != i]
        qi = poly(N[j], rays[j])
        p = -qi[1, 1] / (2 * qi[0, 1])
        checks.append(
            dict(
                frame=FR[i],
                error_px=norm(project_cam(at(qi, N[i])) - v[i]),
                **plane_limit(qi, RELEASE, p),
            )
        )
    summary = {
        "q": q,
        "reference_frame": 17,
        "observed_uv_F17": v,
        "release_uv_F17": project_cam(q0),
        "peak_uv_F17": project_cam(at(q, peak)),
        "nearest_observed_frame": FR[up],
        "apparent_peak_n": peak,
        "clear_rmse_px": rms(err[A]),
        "all_errors_px": err,
        "central_range_m": depth,
        "step_s": dt,
        "view_direction": view,
        "lateral_direction": side,
        "gravity_cam": g,
        "nominal": plane_limit(q, RELEASE, peak),
        "leave_one_out": checks,
        "sensitivity": [
            plane_limit(q, tr, pk)
            for tr in (-9.0, -8.0, -7.0)
            for pk in (peak - 0.5, peak, peak + 0.5)
        ],
    }
    return summary, rays


def load(tag):
    source = D4 / f"motion_{tag}.npz"
    output = D4 / "model" / f"{tag}_temporal.npz"
    count = len(FR)
    j = np.arange(count)
    with np.load(source, allow_pickle=False) as d:
        box = d["crop_xyxy"].astype(float)
        uv = d["uv"][:count].astype(float)
        quv = d["quv"][:count].astype(float)
        i = d["qi"][:count].astype(int)
        assert np.array_equal(d["frame_ids"][i], FR)
        assert np.max(np.abs(native(quv, box) - uv)) < 0.025
    with np.load(output, allow_pickle=False) as d:
        assert np.array_equal(d["frames"][i], FR)
        assert int(d["frames"][int(d["cam"])]) == 17
        assert np.allclose(d["uv"][:count], quv)
        assert np.array_equal(d["source"][:count], i)
        assert np.array_equal(d["box"], box)
        xyz = d["track_xyz_3d"][i, j].astype(float)
        local = d["direct_q"][i, j].astype(float)
        m_uv = native(d["track_uv_2d"][i, :count].astype(float), box)
        visibility = d["track_visibility"][i, :count].reshape(count, count)
        confidence = d["track_confidence"][i, j].reshape(count)
    assert np.all(np.isfinite(xyz))
    merit = norm(m_uv - uv[:, None, :], axis=2)
    co = np.ix_(A, A)
    temporal = ~np.eye(len(A), dtype=bool)
    return {
        "tag": tag,
        "crop_xyxy": box,
        "observed_uv": uv,
        "query_index": i,
        "xyz_F17": xyz,
        "local_xyz": local,
        "pred_uv": m_uv[j, j],
        "uv_errors": merit[j, j],
        "visibility_logit": visibility[j, j],
        "confidence_raw": confidence,
        "cross_time_errors": merit[co],
        "cross_time_visible": (visibility[co] > 0),
        "cross_time_fraction_within_radius": float(
            np.mean(merit[co][temporal] <= RADIUS_PX)
        ),
        "cross_time_rmse_px": rms(merit[co][temporal]),
    }


def linear_radial(n, v, npeak):
    c = np.polyfit(n, v, 1)
    e = np.polyval(c, n) - v
    return c[0] * (npeak - RELEASE), rms(e), c[0], e


def metric_fit(xyz, rays, geom, idx):
    # Positive isotropic scale from X and Y only. No axis correction and
    # no scaling to force a particular gravity curvature or tilt.
    s0 = geom["central_range_m"]
    dt = geom["step_s"]
    t = N[idx]
    delta = xyz - xyz[idx].mean(0)
    normray = rays[idx].mean(0)
    plane = (rays - normray) * s0
    scale = float(np.sum(delta[idx, :2] * plane[idx, :2]) / np.sum(delta[idx, :2] ** 2))
    metric = delta * scale
    world = metric @ R
    acc = 2 * poly(t, world[idx])[0] / dt**2
    center = normray * s0
    reproj = project_cam(center + metric)
    uv_err = norm(reproj - project_cam(rays), axis=1)
    r = world @ geom["view_direction"]
    disp, jitter, slope, _e = linear_radial(t, r[idx], geom["apparent_peak_n"])
    intercept = np.mean(r[idx] - slope * t)
    pred = intercept + slope * N
    # For positions predicted before the first clear exposure, numerical
    # agreement indicates consistency only. They are not held-out encodings.
    vel, b = np.polyfit(t, world[idx] - 0.5 * (dt * t[:, None]) ** 2 * G, 1)
    vel = vel / dt
    pk = -vel[2] / G[2] / dt

    def physical(s):
        x = np.asarray(s).reshape(-1, 1) * dt
        return O + center @ R + b + vel * x + 0.5 * x * x * G

    trajectory = physical(N)
    release, apex = physical([RELEASE, pk])
    apex - release
    return {
        "m_per_unit": scale,
        "world_relative_m": world,
        "world_raw_m": O + center @ R + world,
        "acc_mps2": acc,
        "acc_error_mps2": norm(acc - G),
        "accel_cam_mps2": R @ acc,
        "depth_curvature_sign_correct": bool((R @ acc)[2] * geom["gravity_cam"][2] > 0),
        "tilt_from_down_deg": np.degrees(
            np.arccos(np.clip(acc @ G / max(norm(acc) * norm(G), 1e-10), -1.0, 1.0))
        ),
        "reprojection_uv_F17": reproj,
        "raw_reprojection_error_px": uv_err,
        "raw_reprojection_rmse_px": rms(uv_err[idx]),
        "radial_m": r,
        "radial_rmse_m": jitter,
        "radial_displacement_m": disp,
        "radial_mps": slope / dt,
        "radial_prediction_m": pred,
        "radial_residuals_m": r - pred,
        "unconstrained_diagnostic": {
            "peak_n": pk,
            "release_xyz": release,
            "peak_xyz": apex,
            "trajectory_xyz": trajectory,
            "physical_3d_rmse_m": rms(
                norm((O + center @ R + world - trajectory)[idx], axis=1)
            ),
            "residual_by_frame_m": norm(O + center @ R + world - trajectory, axis=1),
        },
    }


def evaluate(tag):
    data = load(tag)
    geom, rays = geometry(data["observed_uv"])
    xyz = data["xyz_F17"]
    result = metric_fit(xyz, rays, geom, A)
    # A direct_q row uses its own camera. Report a weak sensitivity test after
    # converting each camera's axes to F17, without assuming shared lengths.
    local = np.einsum("ti,tij->tj", data["local_xyz"], Rs) @ R.T
    sanity = metric_fit(local, rays, geom, A)
    raw_z = xyz[:, 2]
    depth_ratio = raw_z / np.mean(raw_z[A]) * geom["central_range_m"]
    range_world = (rays * depth_ratio[:, None]) @ R
    along = range_world @ geom["view_direction"]
    alt = linear_radial(N[A], along[A], geom["apparent_peak_n"])
    loo = []
    for i in A:
        sub = A[A != i]
        r = metric_fit(xyz, rays, geom, sub)
        loo.append(
            {
                "frame": FR[i],
                "scale": r["m_per_unit"],
                "radial_displacement_m": r["radial_displacement_m"],
                "radial_error_m": r["radial_residuals_m"][i],
                "reprojection_error_px": r["raw_reprojection_error_px"][i],
            }
        )
    z_depth = result["radial_displacement_m"]
    max_leave = max(abs(t["radial_error_m"]) for t in loo)
    max_change = max(abs(t["radial_displacement_m"] - z_depth) for t in loo)
    checks = {
        "front_facing": bool(np.all(xyz[A, 2] > 0)),
        "uv_within_ball": bool(np.max(data["uv_errors"][A]) <= RADIUS_PX),
        "positive_scale": bool(result["m_per_unit"] > 0),
        "xyz_reprojects_within_ball": bool(
            np.max(result["raw_reprojection_error_px"][A]) <= RADIUS_PX
        ),
        "gravity_within_30pct": bool(result["acc_error_mps2"] <= ACC_TOL),
        "range_scatter_below_radius": bool(result["radial_rmse_m"] <= RADIUS_M),
        "leave_one_out_range_within_diameter": bool(
            max_leave <= 2 * RADIUS_M and max_change <= 2 * RADIUS_M
        ),
    }
    return {
        "input": data,
        "geometry": geom,
        "metric": result,
        "checks": checks,
        "passes_local": all(checks.values()),
        "uv_clear_rmse_px": rms(data["uv_errors"][A]),
        "uv_clear_max_px": np.max(data["uv_errors"][A]),
        "visible_clear_count": np.sum(data["visibility_logit"][A] > 0),
        "z_peak_to_peak_percent": 100 * np.ptp(raw_z[A]) / np.mean(raw_z[A]),
        "alternate_normalized_range": {
            "displacement_m": alt[0],
            "radial_rmse_m": alt[1],
            "radial_speed_mps": alt[2] / geom["step_s"],
        },
        "local_frame_sensitivity": {
            "m_per_unit": sanity["m_per_unit"],
            "radial_m": sanity["radial_displacement_m"],
            "rmse_m": sanity["radial_rmse_m"],
            "acceleration_mps2": sanity["acc_mps2"],
        },
        "leave_one_out": loo,
        "max_range_error_m": max_leave,
        "max_radial_displacement_change_m": max_change,
    }


def serial(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x.item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    opts = parser.parse_args()
    all_data = {}
    for tag in CROPS:
        if opts.partial and not (D4 / "model" / f"{tag}_temporal.npz").exists():
            continue
        r = all_data[tag] = evaluate(tag)
        d = r["metric"]
        print(
            tag,
            "UV RMS",
            round(r["uv_clear_rmse_px"], 3),
            "XYZ reproj RMS",
            round(d["raw_reprojection_rmse_px"], 3),
            "g_err/g",
            round(d["acc_error_mps2"] / norm(G), 2),
            "radial mm",
            round(d["radial_displacement_m"] * 1000, 1),
            "jitter mm",
            round(d["radial_rmse_m"] * 1000, 1),
            "max leave mm",
            round(r["max_range_error_m"] * 1000, 1),
            "cross time within radius %",
            round(r["input"]["cross_time_fraction_within_radius"] * 100, 1),
            "PASS",
            r["passes_local"],
        )
    representative = np.load(D4 / "motion_e.npz")["uv"][: len(FR)]
    assert all(
        np.allclose(item["input"]["observed_uv"], representative)
        for item in all_data.values()
    )
    geom, _ = geometry(representative)
    alt, _ = geometry(RAW)
    dz = np.array(
        [item["metric"]["radial_displacement_m"] for item in all_data.values()]
    )
    total = len(all_data) == len(CROPS)
    spread = np.ptp(dz) if len(dz) else None
    valid = bool(
        total
        and all(d["passes_local"] for d in all_data.values())
        and spread <= 2 * RADIUS_M
    )
    print(
        "nominal angular bound",
        round(geom["nominal"]["bound_deg"], 3),
        "depth accepted",
        valid,
    )
    result = {
        "complete": total,
        "crops": CROPS,
        "frames": FR,
        "n": N,
        "release_n": RELEASE,
        "clear_frames": FR[A],
        "diagnostic_frames": FR[~CLEAR],
        "camera_K": K,
        "camera_R": R,
        "camera_t": T,
        "camera_center_m": O,
        "threshold": {
            "ball_radius_px": RADIUS_PX,
            "ball_radius_m": RADIUS_M,
            "acc_vector_difference_mps2": ACC_TOL,
            "max_loo_residual_and_change_m": 2 * RADIUS_M,
            "max_cross_scale_spread_m": 2 * RADIUS_M,
        },
        "single_view": geom,
        "alternative_centroid_bound": alt["nominal"],
        "routes": all_data,
        "spread_radial_m": spread,
        "accept_direct_depth": valid,
        "notes": [
            "All 14 source queries are genuine diagonal (source=target) samples. Only the same nine separated exposures F14–23 enter fits in all four crops. Remove repeats and use unequal time steps.",
            "A shared, isotropic positive scale maps centered camera XY to measured pixel displacement times approximate range/focal length. Z gets that same factor. Camera Z is NOT scaled separately to force gravity. Mean range uses apex Y=-1.37 m only as the metric length reference.",
            "Check source UV within 3.2 px, common XYZ reprojection within 3.2 px, acceleration within 0.3g of downward gravity, horizontal radial linear-fit RMS <=20 mm, leave-one-out error and displacement change <=40 mm. All four scales must pass and agree in radial displacement within 40 mm. These are working resolution tests, not confidence intervals.",
            "Radial is horizontal along the F17 line of sight, positive away from the camera. LOO excludes one XYZ from scale and radial regressions. RGB encoding, measured rays and metric reference are shared. Cross-time diagnostics compare 72 off-diagonal predictions with actual centres, regardless of visibility.",
            "The reprojected UV head is queried with the input UV, hence agreement cannot independently validate depth. direct_q uses different cameras across time. Dividing by mean network Z and imposing camera range is a sensitivity check only.",
            "With fixed release and apparent-peak image rays, the chord must lie in their plane. The minimum angle from vertical is asin(abs(vertical dot unit_normal)). Positive minimizing depths are checked. Timing, camera and centroid uncertainty affect that bound. The apparent image peak can differ from the true 3D peak.",
            "No exact 3D throw angle is inferred when the decision is negative. No crop is selected based on a trajectory or angle.",
        ],
    }
    outfile = HERE / ("partial.json" if opts.partial else "depth_check.json")
    outfile.write_text(
        json.dumps(result, indent=2, allow_nan=False, default=serial), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
