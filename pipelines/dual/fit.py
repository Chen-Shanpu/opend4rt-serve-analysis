"""Conditional flight fit. All world coordinates are in metres above the table.
Run as python fit.py here.
"""

from pathlib import Path
import csv
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, brentq

BASE = Path(__file__).resolve().parent
DATA = BASE / "measurements"
calibration = json.loads(
    (DATA / "calibration/camera_b.json").read_text(encoding="utf8")
)
timing = json.loads(
    (DATA / "ball_tracking/cuts_visibility_timing.json").read_text(encoding="utf8")
)
obs = list(
    csv.DictReader(
        (DATA / "ball_tracking/ball_tracks_for_fit.csv").open(encoding="utf8")
    )
)
frame_ids = np.array([int(r["frame_index"]) for r in obs])
pts = np.array([float(r["pts_s"]) for r in obs])
uv = np.array([[r["u"], r["v"]] for r in obs], dtype=float)
sigma = np.array([r["sigma_px"] for r in obs], dtype=float)
idx = np.array([int(r["source_order"]) for r in obs])
assert (idx == np.arange(13)).all() and len(set(frame_ids)) == 13
g = 9.80665


def project(points, cam):
    K, R, t = (np.asarray(cam[k]) for k in ("K", "R", "t"))
    pix = (points @ R.T + t) @ K.T
    return pix[:, :2] / pix[:, 2:]


def integrate(vec, t1, k):
    def derivative(t, x):
        vx, vy, vz = x[3:]
        drag = k * (vx * vx + vy * vy + vz * vz) ** 0.5
        return [vx, vy, vz, -drag * vx, -drag * vy, -g - drag * vz]

    sol = solve_ivp(
        derivative,
        (0, t1),
        vec,
        method="DOP853",
        dense_output=True,
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.sol


def fit(
    ac,
    cam,
    vy=0.0,
    drag=0.13,
    y0=-1.55,
    frame=488,
    delta=0.0,
    apply_a=True,
    nobs=13,
    depth=None,
    details=False,
):
    # 488, 489, 491, 492 are the four unique source images preceding 493.
    # n is a latent elapsed time, not the difference between the recording timestamps.
    n = {487: 5, 488: 4}[frame] + delta
    M, b, am = (np.array(ac[str(frame)][k]) for k in ("M", "b", "sigma_m"))
    use = slice(nobs)

    def unpack(p):
        x, y, z, vx, vz, dt, gap = p
        return np.array([x, y, z, vx, vy, vz]), dt, gap

    def residual(p):
        vec, dt, gap = unpack(p)
        times = (idx[use] + gap) * dt
        xyz = integrate(vec, times[-1], drag)(times).T[:, :3]
        reproj = (project(xyz, cam) - uv[use]) / sigma[use, None]
        a = (M @ vec[:3] - b) / am if apply_a else np.zeros(0)
        prior = np.zeros(0)
        if depth is not None:
            mask = depth["accepted"][use]
            # All network XYZs share a pose and scale, so their residuals
            # receive one aggregate weight rather than n independent weights.
            if mask.any():
                prior = (xyz[mask, 1] - depth["y_m"][use][mask]) / (
                    depth["sigma_m"] * np.sqrt(mask.sum())
                )
        return np.r_[reproj.ravel(), a, (vec[1] - y0) / 0.25, (gap - n) / 0.5, prior]

    p0 = [-0.24, y0, 0.4, -0.8, 3.5, 0.04, n]
    result = least_squares(
        residual,
        p0,
        x_scale="jac",
        bounds=([-0.8, -3, 0, -2, 0.1, 0.03, 0.5], [0.7, -0.6, 1.2, 0, 7, 0.06, 7]),
    )
    if not result.success:
        raise RuntimeError(result.message)
    vec, dt, gap = unpack(result.x)
    times = (idx + gap) * dt
    path = integrate(vec, max(1.0, times[-1]), drag)
    ta = brentq(lambda t: path(t)[5], 0, times[-1])
    apex = path(ta)[:3]
    dis = apex - vec[:3]
    angle = np.degrees(np.arctan2(np.linalg.norm(dis[:2]), dis[2]))
    xyz = path(times).T[:, :3]
    reprojected = project(xyz, cam)
    errors = np.linalg.norm(reprojected - uv, axis=1)
    out = dict(
        p0_m=vec[:3],
        velocity_mps=vec[3:],
        apex_xyz_m=apex,
        time_to_apex_s=ta,
        apex_chord_deg=angle,
        horizontal_m=np.linalg.norm(dis[:2]),
        rise_m=dis[2],
        rms_px=np.sqrt(np.mean(errors[use] ** 2)),
        n_b=nobs,
        fit_dt_s=dt,
        gap_frames=gap,
        first_b_after_release_s=gap * dt,
        release_frame_hypothesis=frame if apply_a else None,
        release_y_prior_m=y0,
        gap_prior_frames=n,
        drag_per_m=drag,
        a_residual_m=M @ vec[:3] - b if apply_a else None,
        apex_b_source_order=ta / dt - gap,
        apex_uv=project(apex[None], cam)[0],
        total_weighted_cost=2 * result.cost,
    )
    if details:
        sample = np.unique(np.r_[np.linspace(0, times[-1], 401), times, ta])
        out.update(
            observations_xyz_m=xyz,
            observations_t_s=times,
            trajectory_t_s=sample,
            trajectory_xyz_m=path(sample).T[:, :3],
            reprojected_uv=reprojected,
            errors_px=errors,
            max_error_px=max(errors[use]),
            apex_nearest_measured_frame=frame_ids[np.argmin(abs(times - ta))],
            apex_chord_vector_m=dis,
        )
    return out


def analyse(align, depth=None, model=None):
    ac = align["a_constraints"]
    cam = calibration["nominal"]
    nominal = fit(ac, cam, depth=depth, details=True)
    scenarios = [
        ("vy_minus_0.8", {"vy": -0.8}),
        ("vy_minus_0.4", {"vy": -0.4}),
        ("vy_plus_0.4", {"vy": 0.4}),
        ("vy_plus_0.8", {"vy": 0.8}),
        ("earlier_A487", {"frame": 487}),
        ("later_3_exposures_to_B_no_A", {"delta": -1, "apply_a": False}),
        ("later_2_exposures_to_B_no_A", {"delta": -2, "apply_a": False}),
        ("later_1_exposure_to_B_no_A", {"delta": -3, "apply_a": False}),
        ("y_prior_near_end", {"y0": -1.37}),
        ("y_prior_53cm_behind_end", {"y0": -1.90}),
        ("no_drag", {"drag": 0}),
        ("drag_0.08", {"drag": 0.08}),
        ("drag_0.18", {"drag": 0.18}),
        ("clean_points_only", {"nobs": 11}),
        ("B_only_same_gap_prior", {"apply_a": False}),
    ]
    sensitivity = [
        dict(scenario=label, **fit(ac, cam, depth=depth, **params))
        for label, params in scenarios
    ]
    for c in calibration["fixed_focal_profile"]:
        if c["rms_table_corner_px"] <= 1:
            sensitivity.append(
                dict(
                    scenario="focal_%.0fpx" % c["focal_px"],
                    corner_rms_px=c["rms_table_corner_px"],
                    **fit(ac, c, depth=depth),
                )
            )
    out = dict(
        coordinate_system=calibration["coordinate_system"],
        angle_definition="atan2(norm(apex_xy - release_xy), apex_z - release_z) in degrees. Physical apex satisfies dz/dt = 0.",
        interpretation="Conditional examples of one flight. The depth component of velocity and the instant of release are not directly identified. The sensitivity cases are not bounds or confidence intervals.",
        release_visibility=timing["release_visibility"],
        source_time="Time t=0 at the hypothesized release. Recorded PTS are retained separately. Flight dt is fitted jointly on the deduplicated B frame order and is not a measurement of the original frame rate.",
        assumptions=[
            "A488 is the last blurry ball/hand cue, before the ball leaves the close-up. Contact is unresolved. A487 and later release times are tested separately.",
            "A uses the scaled orthographic approximation and local table-corner registration from align.json. The two shots are sequential. The shared corner does not define a complete independent 3D alignment.",
            "Soft priors: nominal release at Y=-1.55 m (18 cm behind the near end), scale 0.25 m. Four source-frame intervals from A488 to B493, scale 0.5 frame. Neither is independently measured.",
            "Nominal vy=0 fixes Y throughout this conditional trajectory. Other assumed launch velocities are tested.",
            "Post-release gravity 9.80665 m/s^2 and a quadratic drag acceleration -k |v|v with assumed k=0.13/m. No spin, lift, or contact is fitted.",
            "RMS pixel error is the unweighted root mean square 2D Euclidean distance on the fitted B points. B measurement residuals in the objective are scaled by the individual CSV sigma_px.",
        ],
        calibration=cam,
        frame_ids=frame_ids,
        recorded_pts_s=pts,
        observed_uv=uv,
        sigma_px=sigma,
        nominal=nominal,
        sensitivity=sensitivity,
        image_apex=timing["image_apex"],
        model_check=model,
        timing_check=timing_check(cam, nominal),
    )
    return out


def timing_check(cam, nominal):
    """Compare two time bases only over the 13 B observations. Keep the
    hypothesis of constant Y and the same drag law in both regressions."""
    frames_t = nominal["observations_t_s"]
    init = integrate(
        np.r_[nominal["p0_m"], nominal["velocity_mps"]],
        frames_t[-1],
        nominal["drag_per_m"],
    )(frames_t[0])

    def estimate(record):
        def unpack(x):
            times = pts - pts[0] if record else idx * x[-1]
            vec = np.array([x[0], init[1], x[1], x[2], 0, x[3]])
            return vec, times

        def error(x):
            vec, times = unpack(x)
            sol = integrate(vec, times[-1], nominal["drag_per_m"])
            return project(sol(times).T[:, :3], cam) - uv

        start = init[[0, 2, 3, 5]]
        if not record:
            start = np.r_[start, nominal["fit_dt_s"]]
        sol = least_squares(lambda x: (error(x) / sigma[:, None]).ravel(), start)
        if not sol.success:
            raise RuntimeError(sol.message)
        vec, times = unpack(sol.x)
        return dict(
            times_s=times,
            p493_m=vec[:3],
            v493_mps=vec[3:],
            rms_px=np.sqrt(np.mean(np.sum(error(sol.x) ** 2, axis=1))),
        )

    return dict(
        test="B-only 13-point comparison with constant Y and fixed drag. Free initial X, Z and velocities. One extra variable dt in the uniform-order fit.",
        recorded_PTS=estimate(True),
        uniform_source_cadence=estimate(False),
        times_relative_to_first_B_frame=True,
    )


def save(out, dest):
    Path(dest).write_text(
        json.dumps(out, indent=2, default=lambda x: x.tolist(), allow_nan=False),
        encoding="utf8",
    )
    for item in [out["nominal"], *out["sensitivity"]]:
        print(
            "%-34s angle %6.2f deg  RMS %.3f px   rise %.3f   horizontal %.3f   dt %.5f"
            % (
                item.get("scenario", "A488 conditional"),
                item["apex_chord_deg"],
                item["rms_px"],
                item["rise_m"],
                item["horizontal_m"],
                item["fit_dt_s"],
            )
        )


def audit_transfer(shot):
    """Compare the model's cross-frame point identities against independent image measurements."""
    path = BASE / "model" / f"shot_{shot}_opend4rt.npz"
    with np.load(path, allow_pickle=False) as data:
        kind = {"a": "ball_on_palm", "b": "ball_airborne"}[shot]
        ids = np.flatnonzero(data["query_types"] == kind)
        src = data["query_src_indices_global"][ids].astype(int)
        fid = data["frame_ids"][src]
        observed = data["query_uv_native"][ids].astype(float)
        if shot == "b":
            assert np.array_equal(fid, frame_ids) and np.allclose(observed, uv)
        actual = data["tracks_uv_norm"][np.ix_(src, ids)].astype(float)
        affine = data["resized_to_native_pixel_affine"]
        size = data["resized_size_wh"]
        pred = (actual * (size - 1)) @ affine[:2, :2].T + affine[:2, 2]
        vis = data["valid_ref0_visible"][np.ix_(src, ids)]
        errors = np.linalg.norm(pred - observed[:, None, :], axis=-1)
        diam = 2 * np.nanmedian(data["query_reference_radius_px"][ids])
        delta = np.linalg.norm(observed[:, None, :] - observed[None, :, :], axis=-1)
        # Half a diameter for a hit, at least one diameter of displacement to test identity.
        rad = max(4.0, diam / 2)
        independent = ~np.eye(len(ids), dtype=bool)
        transfer = independent & (delta >= 2 * rad)
        ok = vis & (errors <= rad)
        n = int(transfer.sum())

        def median(a):
            return float(np.median(a)) if a.size else None

        return dict(
            file=path.name,
            frame_ids=fid,
            observed_uv=observed,
            source_confidence=data["source_confidence"][ids],
            source_xyz_ref0=data["source_xyz_ref0"][ids].astype(float),
            source_valid_visible=data["source_valid_visible"][ids],
            source_uv_errors_px=np.diag(errors),
            median_source_error_px=median(np.diag(errors)),
            source_valid_hits=int(np.trace(ok)),
            n_sources=len(ids),
            matrix_layout="rows are target frames, columns are source frames",
            transfer_errors_px=errors,
            valid_visible=vis,
            transfer_uv_native=pred,
            hit_radius_px=rad,
            minimum_target_displacement_px=2 * rad,
            off_diagonal_valid_hits=int((independent & ok).sum()),
            off_diagonal_total=int(independent.sum()),
            transfer_tests=n,
            transfer_hits=int((transfer & ok).sum()),
            transfer_valid=int((transfer & vis).sum()),
            median_transfer_error_px=median(errors[transfer]),
            median_visible_transfer_error_px=median(errors[transfer & vis]),
            median_static_baseline_error_px=median(delta[transfer]),
            median_model_motion_px=median(
                np.linalg.norm(pred - observed[None, :, :], axis=-1)[transfer]
            ),
        )


def audit_world(audit, sim, nominal):
    """The network coordinate frame is a model output, never a replacement for the surveyed camera."""
    aligned = audit["source_xyz_ref0"] @ np.array(sim["R"]).T * sim["s"] + np.array(
        sim["t"]
    )
    cam = calibration["nominal"]
    observed_depth = (aligned @ np.asarray(cam["R"]).T + np.asarray(cam["t"]))[:, 2]
    uv_est = project(aligned, cam)
    residual_px = np.linalg.norm(uv_est - uv, axis=1)
    residual_m = aligned - nominal["observations_xyz_m"]
    return dict(
        formula=sim["formula"],
        corner_fit_rmse_m=sim["rmse_m"],
        source_aligned_xyz_m=aligned,
        depth_in_B_calibration_m=observed_depth,
        source_aligned_reprojection_uv=uv_est,
        source_aligned_reprojection_error_px=residual_px,
        source_aligned_reprojection_rms_px=np.sqrt(np.mean(residual_px**2)),
        median_abs_height_above_table_m=np.median(abs(aligned[:, 2])),
        median_aligned_height_m=np.median(aligned[:, 2]),
        median_conditional_height_m=np.median(nominal["observations_xyz_m"][:, 2]),
        source_aligned_minus_conditional_xyz_m=residual_m,
        median_abs_y_difference_m=np.median(abs(residual_m[:, 1])),
        median_abs_z_difference_m=np.median(abs(residual_m[:, 2])),
        note="Differences compare two estimates. No measured 3D ball ground truth exists for these frames.",
    )


def audit_a_blur(ac):
    with np.load(BASE / "model/shot_a_opend4rt.npz", allow_pickle=False) as data:
        ids = np.flatnonzero(data["query_types"] == "ball_on_palm")
        src = data["query_src_indices_global"][ids].astype(int)
        target = np.array([list(data["frame_ids"]).index(j) for j in [487, 488]])
        uv01 = data["tracks_uv_norm"][np.ix_(target, ids)].astype(float)
        affine = data["resized_to_native_pixel_affine"]
        pix = (uv01 * (data["resized_size_wh"] - 1)) @ affine[:2, :2].T + affine[:2, 2]
        observed = np.array([ac[str(j)]["ball_uv"] for j in [487, 488]])
        visible = data["valid_ref0_visible"][np.ix_(target, ids)]
        err = np.linalg.norm(pix - observed[:, None, :], axis=-1)
        return dict(
            target_frame_ids=[487, 488],
            source_frame_ids=data["frame_ids"][src],
            hand_blur_cues_uv=observed,
            uv_from_clear_queries=pix,
            valid_visible=visible,
            errors_to_blur_cue_px=err,
            median_error_to_blur_cue_px=np.median(err, axis=1),
            valid_hits_within_36px=np.sum((err <= 36) & visible, axis=1),
            note="Hand and ball boundaries overlap. These comparisons diagnose coverage only, not exact release or ground-truth motion.",
        )


def depth_order():
    """Test occlusion order before applying any Sim(3) or camera calibration.
    In the first 11 clean exposures the ball visibly occludes the blue table.
    The front surface must therefore be closer than the table on that ray.
    """
    with (
        np.load(BASE / "model/shot_b_dense.npz", allow_pickle=False) as dense,
        np.load(BASE / "model/shot_b_opend4rt.npz", allow_pickle=False) as sparse,
    ):
        ids = np.array([list(dense["frame_ids"]).index(i) for i in frame_ids])
        d = dense["xyz"][ids, :, :, 2].astype(float)
        ii = sparse["query_types"] == "ball_airborne"
        xy = sparse["query_uv_norm"][ii] * (sparse["resized_size_wh"] - 1)
        sparse_z = sparse["source_xyz_local"][ii, 2]
        yy, xx = np.indices(d.shape[1:])
        p = (
            np.stack([xx, yy, np.ones_like(xx)], axis=-1)
            @ sparse["resized_to_native_pixel_affine"].T
        )
    u, v = p[:, :, 0], p[:, :, 1]
    edge = calibration["edge_fits"]
    interior = (
        (v > np.polyval(edge["far"], u) + 3)
        & (v < np.polyval(edge["net_top"], u) - 3)
        & (u > np.polyval(edge["left"], v) + 3)
        & (u < np.polyval(edge["right"], v) - 3)
    )
    ref = (u > 810) & (u < 890) & (v > 292) & (v < 315)
    scales = np.median(d[:, ref], axis=1)
    normalized = d / scales[:, None, None]
    checks = []
    for i in np.flatnonzero([r["confidence"] == "high" for r in obs]):
        x, y = np.rint(xy[i]).astype(int)
        assert interior[y, x]
        r = np.hypot(u - uv[i, 0], v - uv[i, 1])
        ring = (r >= 7) & (r <= 12) & interior
        assert ring.sum() >= 30
        bg = np.linalg.norm(uv - uv[i], axis=-1) >= 12
        assert bg.sum() >= 5
        center = d[i, y, x]
        annulus = np.median(d[i, ring])
        other = np.median(normalized[bg, y, x]) * scales[i]
        checks.append(
            dict(
                frame_id=frame_ids[i],
                map_xy=[x, y],
                source_query_z=sparse_z[i],
                dense_center_z=center,
                median_annulus_z=annulus,
                n_annulus=ring.sum(),
                table_reference_z=scales[i],
                background_frames=frame_ids[bg],
                same_ray_z=other,
                rel_excess_same_ray=center / other - 1,
                reversed_against_both=bool(center > annulus and center > other),
                reversed_sparse_against_both=bool(
                    sparse_z[i] > annulus and sparse_z[i] > other
                ),
            )
        )
    return dict(
        depth_convention="Local target-camera Z. Larger is farther. Units are native model units before Sim(3).",
        test="11 high-quality ball centers inside the table, above the net line. Compare nearest dense pixel and exact sparse query with two local estimates of the table depth. This only checks relative order.",
        annulus="Median Z in a 7-12 native pixel annulus clipped at 3 px inside the measured table edges and net line.",
        same_ray="Median Z at the same map pixel in B observations where the ball is at least 12 native pixels away. Normalize each frame by its median Z in the static table patch (810,292)-(890,315) before comparison, then restore target-frame scale.",
        n=len(checks),
        reversed_count=sum(c["reversed_against_both"] for c in checks),
        reversed_sparse_count=sum(c["reversed_sparse_against_both"] for c in checks),
        median_rel_excess_same_ray=np.median(
            [c["rel_excess_same_ray"] for c in checks]
        ),
        checks=checks,
    )


def check_support(b, world, sim):
    """A transferred query must follow the ball in independent images.
    A same-frame query can merely return the pixel the user specified.
    Reject such unsupported depths before using them as a soft Y prior.
    """
    valid = b["valid_visible"]
    dist = np.linalg.norm(uv[:, None, :] - uv[None, :, :], axis=-1)
    test = dist >= b["minimum_target_displacement_px"]
    hits = test & valid & (b["transfer_errors_px"] <= b["hit_radius_px"])
    ratio = hits.sum(axis=0) / np.maximum(1, test.sum(axis=0))
    supported = b["source_valid_visible"] & (ratio >= 0.5)
    reproj_ok = world["source_aligned_reprojection_error_px"] <= 2 * b["hit_radius_px"]
    accepted = supported & reproj_ok
    return dict(
        rule="Use a model Y value only for a visible source whose cross-frame prediction hits a 4 px disk on at least half the B targets displaced by >=8 px AND whose Sim(3) XYZ reprojects within 8 px in the calibrated B camera. Thresholds are diagnostic choices, not calibrated probabilities.",
        independent_tests_per_source=test.sum(axis=0),
        hits_per_source=hits.sum(axis=0),
        supported_by_motion=supported,
        calibrated_reprojection_ok=reproj_ok,
        accepted=accepted,
        n_accepted=int(accepted.sum()),
        y_m=world["source_aligned_xyz_m"][:, 1],
        sigma_m=max(0.1, float(np.max(sim["held_out_corner_errors_m"]))),
        scale_note="Single aggregate soft Y constraint with a 0.1 m minimum scale or the largest held-out corner residual, whichever is greater.",
    )


def main():
    align = json.loads((BASE / "align.json").read_text(encoding="utf-8-sig"))
    sim = align["b_similarity"]
    a, b = audit_transfer("a"), audit_transfer("b")
    a_blur = audit_a_blur(align["a_constraints"])
    preliminary = fit(align["a_constraints"], calibration["nominal"], details=True)
    world = audit_world(b, sim, preliminary)
    support = check_support(b, world, sim)
    model = dict(
        a=a, b=b, a_blur=a_blur, b_sim3_vs_geometry_only=world, depth_support=support
    )
    if (BASE / "model/shot_b_dense.npz").is_file():
        model["depth_order"] = depth_order()
    out = analyse(align, support, model)
    out["model_check"]["without_model_depth_angle_deg"] = preliminary["apex_chord_deg"]
    out["model_check"]["model_depth_use"] = (
        "Use only accepted query Y values as a soft, correlated depth prior."
        if support["n_accepted"]
        else "No query passed both independent checks. The final angle examples use calibrated image and flight constraints. No ball depth from the network was forced into the fit."
    )
    print(
        "B valid hits on displaced targets: %d/%d. Accepted source depths: %d/%d."
        % (
            b["transfer_hits"],
            b["transfer_tests"],
            support["n_accepted"],
            len(frame_ids),
        )
    )
    print("A 487/488 blurry cue hits:", a_blur["valid_hits_within_36px"])
    print(
        "B median aligned Z (m), Sim(3) reprojection RMS (px):",
        world["median_aligned_height_m"],
        world["source_aligned_reprojection_rms_px"],
    )
    save(out, BASE / "fit.json")


if __name__ == "__main__":
    main()
