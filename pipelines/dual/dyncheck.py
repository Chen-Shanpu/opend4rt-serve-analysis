"""Direct test of OpenD4RT's 3D ball queries on the observed toss.

Usage: python dyncheck.py.  Reads real NPZ outputs, the A registration and
measured B table camera and pixel annotations. No hand-selected target angle
and no input from a previous trajectory solution. The dynamic depth scaling is
a conditional correction specific to the ball. Never apply it to the scene.
"""

from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import cv2
from scipy.optimize import least_squares
import fit  # Only shared CSV inputs and the B camera projection function.

ROOT = Path(__file__).resolve().parent
cam = fit.calibration["nominal"]
R, K, t = [np.array(cam[k]) for k in ["R", "K", "t"]]
C = -R.T @ t
g = 9.80665
M = -g * R[:, 2]
al = json.loads((ROOT / "align.json").read_text(encoding="utf-8-sig"))
ac = al["a_constraints"]
A = al["a_camera"]
Arot = np.array(A["r_world_to_camera"])
Aorigin = np.array(A["origin_xyz_m"])
As = A["scale_px_m"]
frame_ids = fit.frame_ids
assert len(frame_ids) == 13 and np.array_equal(
    frame_ids, [493, 494, 496, 497, 498, 499, 501, 502, 503, 504, 506, 507, 508]
)


@lru_cache(None)
def inputs(tag):
    ii = np.arange(len(frame_ids))
    if tag == "wide":
        path = ROOT / "motion/b_temporal.npz"
        with np.load(path) as d:
            assert np.array_equal(d["source"][:13], ii)
            assert np.array_equal(d["frames"][:13], frame_ids)
            box = d["box"]
            observed = (
                (d["uv"][:13] * 255 + 0.5) * (box[2:] - box[:2]) / 256 + box[:2] - 0.5
            )
            xyz = d["track_xyz_3d"][ii, ii]
            reported_uv = d["track_uv_2d"][ii, ii]
            visible = d["track_visibility"][ii, ii] > 0
    else:
        key = tag.split("_local")[0]
        path = ROOT / "model" / f"{key}_opend4rt.npz"
        with np.load(path) as d:
            assert np.array_equal(d["query_src_indices_global"][:13], ii)
            assert np.array_equal(d["query_original_frame_ids"][:13], frame_ids)
            assert np.all(d["query_types"][:13] == "ball_airborne")
            box = d["crop_xyxy"]
            observed = d["query_uv_native"][:13]
            source = "local" if tag.endswith("_local") else "ref0"
            xyz = d["tracks_xyz_" + source][ii, ii]
            assert np.allclose(xyz, d["source_xyz_" + source][:13])
            reported_uv = d["tracks_uv_norm"][ii, ii]
            visible = d["source_valid_visible"][:13]
    assert np.max(abs(observed - fit.uv)) < 0.02
    native = (reported_uv * 255 + 0.5) * (box[2:] - box[:2]) / 256 + box[:2] - 0.5
    return dict(
        file=str(path.relative_to(ROOT)),
        crop_xyxy=box,
        input_uv=observed,
        valid_visible=visible,
        raw_xyz=xyz.astype(float),
        model_uv=native,
        model_uv_error_px=np.linalg.norm(native - fit.uv, axis=1),
    )


def rmse(arr):
    return np.sqrt(np.mean(np.array(arr) ** 2))


def screen(tag, nwin=11):
    obs = inputs(tag)
    xyz = obs["raw_xyz"][:nwin]
    coeff = np.polyfit(np.arange(nwin) - 5, xyz, 2)
    acc = 2 * coeff[0]
    native_world = acc @ R
    tilt = np.degrees(np.arccos(-native_world[2] / np.linalg.norm(native_world)))
    return dict(
        shot=tag,
        n=nwin,
        quadratic_depth_coefficient=coeff[0, 2],
        native_acceleration_per_frame_squared=acc,
        tilt_from_down_in_degrees_before_axis_correction=tilt,
        positive_depth_scale=bool(M[2] / acc[2] > 0),
        measured_to_predicted_uv_rms_px=rmse(obs["model_uv_error_px"][:nwin]),
    )


def aproj(p, j):
    return (np.asarray(p) - Aorigin) @ Arot[:2].T * As + ac[str(j)]["corner_uv"]


def direct(
    tag="ball192",
    nwin=11,
    ref=488,
    exclude=None,
    soft=True,
    y_prior=-1.55,
    gap_prior=None,
    details=False,
):
    xyz = inputs(tag)["raw_xyz"]
    idx = np.arange(nwin)
    if exclude is not None:
        idx = idx[idx != exclude]
    n = idx - 5  # n=0 at B499. This is a time-coordinate origin, not the peak.
    c = np.polyfit(n, xyz[idx], 2)
    a = 2 * c[0]
    sxy = (M[:2] @ a[:2]) / (a[:2] @ a[:2])
    sz = M[2] / a[2]
    if min(sxy, sz) <= 0:
        raise ValueError(
            "Depth curvature inconsistent with the calibrated gravity projection"
        )
    L = np.array([sxy, sxy, sz])
    # From the observed deflections and the calibrated rays estimate a common
    # similarity and translation, leaving the final metric range unresolved.
    # Q_i / Z_center = o + h D_i, where h = dt^2 / Z_center.
    d = (xyz - c[2]) * L
    rays = (fit.uv - K[:2, 2]) / K[0, 0]
    J = (d[:, :2] - rays * d[:, 2:]).reshape(-1, 1)
    G = np.c_[J, np.tile(np.eye(2), (len(d), 1))]
    coeff = np.linalg.lstsq(
        G.reshape(-1, 2, 3)[idx].reshape(-1, 3), rays[idx].ravel(), rcond=None
    )[0]
    h = coeff[0]
    assert h > 0
    intercept = np.r_[coeff[1:], 1.0]
    q = d * h + intercept
    # Least-squares gravity-only flight with no assumption on longitudinal
    # velocity. Refit the linear and constant terms after fixing gravity.
    # In a symmetric window the linear term equals the original polynomial's.
    grav = np.array([0.0, 0.0, -g])
    vn, H = np.polyfit(n, d[idx] @ R - 0.5 * n[:, None] ** 2 * grav, 1)
    ca = ac[str(ref)]
    Am = np.array(ca["M"])
    b = np.array(ca["b"])
    sig = np.array(ca["sigma_m"])
    n0 = (4 if ref == 488 else 5) if gap_prior is None else gap_prior

    def leg(n, z):
        n = np.array(n)
        return C + z * (
            intercept @ R + h * (H + n[..., None] * vn + 0.5 * n[..., None] ** 2 * grav)
        )

    def residual(p):
        z, gap = p
        P = leg(-gap - 5, z)
        return np.r_[
            (Am @ P - b) / sig,
            (gap - n0) / 0.5,
            ((P[1] - y_prior) / 0.25 if soft else []),
        ]

    res = least_squares(residual, [33, 4], bounds=([30, 1], [37, 7]))
    assert res.success
    z, gap = res.x
    npk = vn[2] / g
    p0 = leg(-gap - 5, z)
    apex = leg(npk, z)
    delta = apex - p0
    theta = np.degrees(np.arctan2(np.linalg.norm(delta[:2]), delta[2]))
    dt = np.sqrt(z * h)
    tt = (np.arange(len(xyz)) + gap) * dt
    peak_t = (npk + gap + 5) * dt
    vel = (vn + (-gap - 5) * grav) * dt
    raw = C + q @ R * z
    smoothed = leg(np.arange(len(xyz)) - 5, z)
    raw_uv = fit.project(raw, cam)
    raw_err = np.linalg.norm(raw_uv - fit.uv, axis=1)
    pred_uv = fit.project(smoothed, cam)
    pred_err = np.linalg.norm(pred_uv - fit.uv, axis=1)
    diff = np.linalg.norm(smoothed - raw, axis=1)
    vals = dict(
        source=tag,
        training_indices=idx,
        n_b=len(idx),
        apex_chord_deg=theta,
        velocity_mps=vel,
        fit_dt_s=dt,
        center_camera_depth_m=z,
        scale_xy_m_per_unit=sxy * dt**2,
        scale_z_m_per_unit=sz * dt**2,
        rms_px=rmse(pred_err[idx]),
        raw_rms_px=rmse(raw_err[idx]),
        xyz_fit_rms_m=rmse(diff[idx]),
        p0_m=p0,
        apex_xyz_m=apex,
        horizontal_m=np.linalg.norm(delta[:2]),
        rise_m=delta[2],
        gap_frames=gap,
        release_frame_hypothesis=ref,
        first_b_after_release_s=gap * dt,
        time_to_apex_s=peak_t,
        apex_b_source_order=npk + 5,
        a_reprojected_uv=aproj(p0, ref),
        a_error_px=np.linalg.norm(aproj(p0, ref) - ca["ball_uv"]),
        y_prior_m=y_prior if soft else None,
        gap_prior_frames=n0,
    )
    if exclude is not None:
        vals.update(
            heldout_frame=frame_ids[exclude],
            heldout_xyz_residual_m=diff[exclude],
            heldout_error_px=pred_err[exclude],
            heldout_raw_error_px=raw_err[exclude],
            heldout_predicted_uv=pred_uv[exclude],
        )
    if details:
        sample = np.unique(np.r_[np.linspace(0, tt[-1], 401), tt, peak_t])
        trajectory = leg(sample / dt - gap - 5, z)
        # Checks on actual exported paths.
        assert np.allclose(trajectory[0], p0) and np.allclose(
            trajectory[np.argmax(trajectory[:, 2])], apex
        )
        assert np.allclose(
            trajectory, p0 + sample[:, None] * vel + 0.5 * (sample[:, None] ** 2) * grav
        )
        assert np.allclose(raw, C + (z * intercept + (xyz - c[2]) * L * dt**2) @ R)
        vals.update(
            raw_xyz_ref0=xyz,
            calibrated_xyz_m=raw,
            observations_xyz_m=smoothed,
            raw_reprojected_uv=raw_uv,
            reprojected_uv=pred_uv,
            raw_errors_px=raw_err,
            errors_px=pred_err,
            observation_residual_m=diff,
            observations_t_s=tt,
            trajectory_t_s=sample,
            trajectory_xyz_m=trajectory,
            trajectory_uv_B=fit.project(trajectory, cam),
            trajectory_uv_frozen_A488=aproj(trajectory, 488),
            table_camera_visibility_warning="A488 projection is frozen, for illustration of back-projection only. No claim of actual visibility at other times.",
            apex_uv=fit.project(apex[None], cam)[0],
            apex_chord_vector_m=delta,
            estimated_acceleration_before_correction=2 * c[0],
            camera_gravity_mps2=M,
            model_polynomial_descending=c,
            normalized_translation=intercept,
            calibrated_camera_translation_m=z * intercept - c[2] * L * dt**2,
            rms_px_all_13=rmse(pred_err),
            raw_rms_px_all_13=rmse(raw_err),
            later_two_rms_px=rmse(pred_err[-2:]),
        )
    return vals


def shot_a(nom):
    # A does not contain a sharp visual separation. Register its displacement
    # at a conditional release point rather than implying a stereo solution.
    with np.load(ROOT / "motion/a_temporal.npz") as src:
        j = np.arange(14)
        ids = src["source"][j]
        fid = src["frames"][ids]
        assert fid[-2:].tolist() == [487, 488]
        box = src["box"]
        uv = (src["uv"][j] * 255 + 0.5) * (box[2:] - box[:2]) / 256 + box[:2] - 0.5
        raw = src["track_xyz_3d"][ids, j].astype(float)
        visible = src["track_visibility"][ids, j] > 0
        origin_frame = src["frames"][int(src["cam"])]
    corners = np.array([ac[str(k)]["corner_uv"] for k in [487, 488]])
    offset = uv[-2:] - corners
    du = offset[1] - offset[0]
    dx = raw[-1, :2] - raw[-2, :2]
    scale = np.dot(du, dx) / (dx @ dx) / As
    assert scale > 0
    xyz = (raw - raw[-1]) @ Arot * scale + nom["p0_m"]
    pred = np.array([aproj(p, j) for p, j in zip(xyz[-2:], [487, 488])])
    return dict(
        frame_ids=fid,
        reference_frame=origin_frame,
        observed_uv=uv,
        raw_xyz=raw,
        visible=visible,
        attached_xyz_m=xyz,
        attached_487_488_uv=pred,
        residual_487_488_px=np.linalg.norm(pred - uv[-2:], axis=1),
        local_scale_m_per_unit=scale,
        observed_registered_step_px=du,
        fitted_registered_step_px=scale * dx * As,
        method="A has 14 same-frame queries expressed in the fixed A482 reference. Last four centers are blurred cues. Rotate into the approximate A table basis, estimate one local scale by projecting the 487-to-488 displacement after subtracting corner motion, and attach A488 to the conditional release. This visual continuation cannot independently verify A contact or metric depth. No samples during the occlusion.",
    )


def later(nom):
    """Check post-508 candidates without turning merged silhouettes into tracks."""
    regions = {
        509: (670, 358, 678, 375),
        510: (670, 358, 678, 375),
        511: (666, 379, 676, 396),
        512: (663, 400, 672, 417),
        514: (683, 395, 696, 410),
        516: (699, 390, 715, 404),
    }
    reasons = {
        509: "Blur against face and table edge.",
        510: "Near-repeat of 509 in the serve ROI. Do not use as independent time step.",
        511: "Partially merged with moving arm/jersey by the table stripe.",
        512: "Bright smear contiguous with moving paddle border, timing near contact unresolved.",
        514: "Direction already reversed, post-contact.",
        516: "Isolated but post-contact.",
    }
    source_order = {509: 13, 510: 13, 511: 14, 512: 15}
    cap = cv2.VideoCapture(str(ROOT / "input.mp4"))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    frames = {}
    for i in range(517):
        assert cap.grab()
        if i >= 505:
            ok, im = cap.retrieve()
            assert ok
            frames[i] = im
    cap.release()
    differences = {}
    for i in range(506, 517):
        differences[str(i)] = np.mean(
            cv2.absdiff(frames[i], frames[i - 1])[285:490, 580:765]
        )
    rows = {}
    for j, (x1, y1, x2, y2) in regions.items():
        v = np.min(frames[j][y1:y2, x1:x2], axis=-1).astype(float)
        y, x = np.indices(v.shape)

        def center(th):
            w = np.maximum(v - th, 0)
            return (
                np.array([x1 + (x * w).sum() / w.sum(), y1 + (y * w).sum() / w.sum()])
                if w.sum()
                else None
            )

        p = center(130)
        item = dict(
            bright_patch_uv=p,
            roi=[x1, y1, x2, y2],
            exclusion=reasons[j],
            centroid_sensitivity=[center(th) for th in [110, 130, 150, 170]],
        )
        if j in source_order:
            t = (nom["gap_frames"] + source_order[j]) * nom["fit_dt_s"]
            P = (
                nom["p0_m"]
                + nom["velocity_mps"] * t
                - 0.5 * t * t * np.array([0, 0, g])
            )
            uv = fit.project(P[None], cam)[0]
            item.update(if_continued_flight_uv=uv, delta_px=np.linalg.norm(uv - p))
        rows[str(j)] = item
    return dict(
        frames=rows,
        mean_abs_delta_native_roi_to_previous=differences,
        note="Diagnostic only. Native frame ROI (580,285)-(765,490). Candidate centers within manually inspected bounding boxes use weights max(0,min(B,G,R)-130), with sensitivity thresholds 110/130/150/170. None are used in any fit. Neither a new exposure nor a clean independent observation can be assumed at 510.",
    )


def drag_check(nom):
    """A downstream sensitivity test on the same calibrated 3D point set."""
    from scipy.optimize import brentq

    dt = nom["fit_dt_s"]
    times = np.arange(11) * dt
    points = nom["calibrated_xyz_m"][:11]
    k = 0.13

    def residual(q):
        return (fit.integrate(q, times[-1], k)(times).T[:, :3] - points).ravel()

    start = np.r_[
        points[0],
        nom["velocity_mps"] - np.array([0, 0, g]) * nom["first_b_after_release_s"],
    ]
    res = least_squares(residual, start)
    assert res.success
    back = fit.integrate(res.x, -0.4, k)
    forward = fit.integrate(res.x, 0.5, k)
    ta = brentq(lambda t: forward(t)[5], 0, 0.5)
    ca = ac["488"]

    def loss(x):
        p = back(-x[0] * dt)[:3]
        return np.r_[
            (np.asarray(ca["M"]) @ p - ca["b"]) / ca["sigma_m"], (x[0] - 4) / 0.5
        ]

    gap = least_squares(loss, [4], bounds=([1], [7])).x[0]
    p0 = back(-gap * dt)[:3]
    apex = forward(ta)[:3]
    disp = apex - p0
    return dict(
        assumed_drag_per_m=k,
        apex_chord_deg=np.degrees(np.arctan2(np.linalg.norm(disp[:2]), disp[2])),
        gap_frames=gap,
        p0_m=p0,
        apex_xyz_m=apex,
        time_to_apex_s=ta + gap * dt,
        xyz_fit_rms_m=rmse(np.linalg.norm(res.fun.reshape(-1, 3), axis=1)),
        note="Comparison only. The same points and dt were first calibrated under gravity. Fit them with an assumed quadratic drag law and refit the elapsed time with the same A cue. This does not provide an independent validation of depth or drag.",
    )


def main():
    tags = ["wide", "shot_b", "ball192", "ball128"]
    screens = [screen(k, n) for k in tags for n in [11, 13]]
    ok = [r["shot"] for r in screens if r["positive_depth_scale"] and r["n"] == 11]
    assert ok == ["ball192"], f"Review new data, passing crops {ok}"
    nom = direct(details=True)
    leave = [direct(exclude=j) for j in range(11)]
    angles = np.array([r["apex_chord_deg"] for r in leave])
    sensitivity = [
        dict(scenario=label, **direct(**kwargs))
        for label, kwargs in [
            ("all_13", dict(nwin=13)),
            ("local_coordinates_11", dict(tag="ball192_local")),
            ("first_10", dict(nwin=10)),
            ("earlier_A487", dict(ref=487)),
            ("omit_Y_prior", dict(soft=False)),
            ("Y_prior_near_end", dict(y_prior=-1.37)),
            ("Y_prior_53cm_behind_end", dict(y_prior=-1.90)),
            ("shift_cut_minus_1", dict(gap_prior=3)),
            ("shift_cut_plus_1", dict(gap_prior=5)),
        ]
    ]
    out = dict(
        label="OpenD4RT 192-pixel crop, per-frame independent 3D queries, gravity-calibrated conditional flight.",
        frame_ids=frame_ids,
        recorded_pts_s=fit.pts,
        observed_uv=fit.uv,
        routes=screens,
        forecasts={k: inputs(k) for k in tags},
        nominal=nom,
        leave_one_out=leave,
        sensitivity=sensitivity,
        shot_a=shot_a(nom),
        later_candidates=later(nom),
        drag_check=drag_check(nom),
        leave_one_out_summary=dict(
            min_deg=angles.min(),
            max_deg=angles.max(),
            heldout_rms_px=rmse([r["heldout_error_px"] for r in leave]),
            heldout_raw_rms_px=rmse([r["heldout_raw_error_px"] for r in leave]),
            heldout_rms_m=rmse([r["heldout_xyz_residual_m"] for r in leave]),
        ),
        calibration=cam,
        coordinate_system=fit.calibration["coordinate_system"],
        method=[
            "All 13 entries are genuine source-frame OpenD4RT XYZ from queries at measured visible ball pixels. The first 11 have clear centers, and 507-508 overlap the table/net. Use the latter two as a temporal check. Each source has its own query. No automatic long track is claimed.",
            "For each field of view fit a quadratic to the first 11 native XYZs against independent frame order n, centered at B499. The calibrated projection of downward gravity onto optical Z is positive. Reject crops that require a negative depth scale.",
            "Let a be twice the fitted quadratic coefficient in network units and G be gravity in the calibrated B camera. The image-plane scale is (a_xy dot G_xy)/(a_xy dot a_xy), and the depth scale is G_z/a_z, both multiplied by dt^2. The distinct depth scale corrects the ball motion only. It is not a scene similarity or an independent confirmation of gravity.",
            "For each model point subtract the constant coefficient, scale as above without dt^2 and call the result D. Fit normalized camera vectors q = (ox,oy,1)+h D by linear least squares enforcing qx=rx qz and qy=ry qz at measured pinhole rays r. h=dt^2/range. These are the query pixels, so reprojection is a consistency check.",
            "Rotate into the table frame using the measured B pose. Fit the constant and linear terms given gravity, no drag, no spin. All three velocity components are free. A488 is a release hypothesis, selected because it is the last identifiable untruncated core. Fit camera range and release time by A weak-perspective residuals, a 4+/-0.5 exposure gap and Y=-1.55+/-0.25 m soft prior. The alternate A487 case is reported.",
            "The angle is atan2(horizontal chord, vertical rise) at zero vertical velocity. No previous angle or target velocity is used. The displayed trajectory from the assumed release to the first B frame is extrapolated. Native XYZ is converted to metres by (raw * [scale_xy,scale_xy,scale_z] + calibrated_camera_translation_m - t) @ R.",
            "Leave one clear source out of the downstream regressions and predict its pixel without using its XYZ or UV in those regressions. The encoder still sees all RGB frames. This evaluates sensitivity, not external validation. Sign-based crop selection is itself conditional and the other crops do not agree.",
        ],
    )
    (ROOT / "dyncheck.json").write_text(
        json.dumps(out, indent=2, allow_nan=False, default=lambda a: a.tolist()),
        encoding="utf-8",
    )
    print({k: v for k, v in nom.items() if np.isscalar(v)})
    print(out["leave_one_out_summary"])
    print([(r["scenario"], r["apex_chord_deg"]) for r in sensitivity])


if __name__ == "__main__":
    main()
