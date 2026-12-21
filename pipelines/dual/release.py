"""Inspect the hand/ball contact window from native, zero-based frames.
This script tests a release hypothesis; it never changes fit.py or fit.json.
Run python release.py alongside align.py and fit.py.
"""

from pathlib import Path
import csv
import json
import numpy as np
import cv2
from scipy.optimize import least_squares, minimize_scalar
import fit

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "measurements"


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


alignment = load("align.json")
ac = alignment["a_constraints"]
A = alignment["a_camera"]
scale = A["scale_px_m"]
C = np.array(A["origin_xyz_m"])
M = np.array(A["r_world_to_camera"])[:2]
measurements = load("fit.json")
nom = measurements["nominal"]
with (DATA / "ball_tracking" / "ball_tracks_all.csv").open(encoding="utf-8-sig") as f:
    table = {int(row["frame_index"]): row for row in csv.DictReader(f)}


def native():
    cap = cv2.VideoCapture(str(ROOT / "input.mp4"))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    images = {}
    for j in range(494):
        assert cap.grab()
        if j >= 482:
            success, img = cap.retrieve()
            assert success and img.shape == (720, 1600, 3)
            images[j] = img
    cap.release()
    return images


def uv(j):
    return np.array([float(table[j][k]) for k in ("u", "v")])


def blob(im, roi, s_max=45, v_min=190):
    x1, y1, x2, y2 = roi
    hsv = cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    mask = np.uint8((hsv[:, :, 1] < s_max) & (hsv[:, :, 2] > v_min))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    valid = [k for k in range(1, n) if 80 <= stats[k, -1] and max(stats[k, 2:4]) < 150]
    if not valid:
        return None
    best = max(valid, key=lambda i: stats[i, 4])
    x, y, w, h, area = stats[best]
    curves = cv2.findContours(
        np.uint8(labels == best), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    contour = cv2.approxPolyDP(max(curves, key=cv2.contourArea), 1.25, True).reshape(
        -1, 2
    ) + [x1, y1]
    return dict(
        centroid_uv=centers[best] + [x1, y1],
        bbox_xywh=[x + x1, y + y1, w, h],
        mask_area_px=area,
        contour_uv=contour,
    )


def finger_highlight(img, q):
    # Track the secondary reddish streak on the finger side of the pale core.
    # This is NOT a segmented skin/ball contact surface.
    u, v = np.rint(q).astype(int)
    red = cv2.GaussianBlur(img[:, :, 2].astype(float), (5, 5), 1)
    ridge = []
    for y in range(v - 8, v + 31, 2):
        x = u + 27 + np.argmax(red[y, u + 27 : u + 48])
        ridge.append([x, y])
    ridge = np.asarray(ridge)
    middle = ridge[4]
    between = img[v, u : middle[0] + 1].astype(float)
    blue = between[:, 0] - between[:, 2] > 55
    return dict(
        ridge_uv=ridge,
        middle_uv=middle,
        dx_px=middle[0] - q[0],
        blue_gap_pixels_at_center_row=int(blue.sum()),
        caution="Finger-side highlight selected in a manually inspected strip. Its offset is not a geometric surface gap. The absence of a visible blue gap does not prove contact.",
    )


def palm_check(img):
    # Native B493 ROI contains the open palm and a dark blue background.
    center = uv(493)
    radius = float(table[493]["radius_px"])
    x1, y1, x2, y2 = 728, 337, 776, 367
    red = img[y1:y2, x1:x2, 2]

    def estimate(th):
        mask = np.uint8(red > th)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        curve = max(contours, key=cv2.contourArea).reshape(-1, 2) + [x1, y1]
        d = np.linalg.norm(curve - center, axis=1)
        edge = curve[np.argmin(d)]
        gap = d.min() - radius
        return dict(
            threshold=th,
            hand_uv=edge,
            ball_edge_uv=center + (edge - center) * radius / d.min(),
            center_to_hand_px=d.min(),
            projected_gap_px=gap,
        ), curve

    base, curve = estimate(120)
    variants = [estimate(t)[0] for t in range(90, 161, 10)]
    return dict(
        ball_uv=center,
        radius_px=radius,
        roi=[x1, y1, x2, y2],
        contour_uv=curve,
        **base,
        threshold_sensitivity=variants,
        interpretation="Nearest visible edge of the hand in this image, not the 3D distance from the palm. A clear projected gap is already present in B493.",
    )


def project_a(xyz, j=488):
    return np.asarray(ac[str(j)]["corner_uv"]) + (np.asarray(xyz) - C) @ M.T * scale


def b_only(y_fixed):
    """Fit only the measured B pixels. No A position, release frame, angle,
    or claimed interval from the camera cut enters this regression."""
    cam = fit.calibration["nominal"]
    k = 0.13

    def unpack(p):
        x, z, vx, vz, dt = p
        return np.array([x, y_fixed, z, vx, 0.0, vz]), dt

    def resid(p):
        p493, dt = unpack(p)
        ts = fit.idx * dt
        xyz = fit.integrate(p493, ts[-1], k)(ts).T[:, :3]
        return ((fit.project(xyz, cam) - fit.uv) / fit.sigma[:, None]).ravel()

    result = least_squares(
        resid,
        [-0.36, 0.8, -0.75, 1.8, 0.04],
        x_scale="jac",
        bounds=([-1.0, 0.0, -3.0, 0.1, 0.03], [0.3, 2.0, 0.0, 6.0, 0.06]),
    )
    assert result.success
    q, dt = unpack(result.x)
    reverse = fit.integrate(q, -0.5, k)

    def backward(n):
        return reverse(-np.asarray(n) * dt).T[..., :3]

    choices = {}
    for j in [487, 488]:

        def err(n):
            return project_a(backward(n), j) - uv(j)

        def loss(n):
            return np.linalg.norm(err(n))

        search = minimize_scalar(loss, bounds=(0.0, 6.0), method="bounded")
        assert search.success
        gap = search.x
        frames_prior = 5 if j == 487 else 4
        n_span = np.linspace(frames_prior - 0.9, frames_prior + 0.9, 91)
        a_span = project_a(backward(n_span), j)
        choices[str(j)] = dict(
            observed_uv=uv(j),
            closest_uv=project_a(backward(gap), j),
            closest_xyz_m=backward(gap),
            projected_miss_px=loss(gap),
            before_B493_frames=gap,
            before_B493_s=gap * dt,
            deduplicated_gap=frames_prior,
            exact_cadence_uv=project_a(backward(frames_prior), j),
            exact_cadence_miss_px=loss(frames_prior),
            search_n=n_span,
            search_uv=a_span,
        )
    # If both cues were in free flight and there was one exposure interval
    # between them, they must also agree under a single shared gap.
    joint = minimize_scalar(
        lambda n: sum(
            np.linalg.norm(project_a(backward(n + m), j) - uv(j)) ** 2
            for j, m in [(487, 1), (488, 0)]
        ),
        bounds=(0, 6),
        method="bounded",
    )
    n = joint.x
    return dict(
        fixed_y_m=y_fixed,
        assumed_vy_mps=0.0,
        dt_s=dt,
        x493_and_velocity=q,
        candidates=choices,
        apparent_intercue_frames=choices["487"]["before_B493_frames"]
        - choices["488"]["before_B493_frames"],
        if_both_already_airborne=dict(
            shared_488_before_493_frames=n,
            rms_miss_px=np.sqrt(joint.fun / 2),
            projected_487_uv=project_a(backward(n + 1), 487),
            projected_488_uv=project_a(backward(n), 488),
        ),
    )


def nominal_cue():
    obs = uv(488)
    ref = np.array(ac["488"]["corner_uv"])
    p0 = np.array(nom["p0_m"])

    # A alone yields a viewing line. Intersect at several candidate Y depths.
    def on_line(y):
        x, z = np.linalg.solve(M[:, [0, 2]], (obs - ref) / scale + M @ C - M[:, 1] * y)
        return [x, y, z]

    hit = project_a(p0)
    ray = np.array([on_line(y) for y in [-1.90, p0[1], -1.37]])
    assert np.max(abs(project_a(ray) - obs)) < 1.0e-6
    return dict(
        assumed_frame=488,
        observed_bright_core_uv=obs,
        reference_uv=ref,
        reference_xyz_m=C,
        scale_px_per_m=scale,
        M=M,
        uv_minus_corner_px=obs - ref,
        image_plane_offset_m=(obs - ref) / scale,
        projection="u_A = corner_A + scale M (P - C). A single 2D centroid gives a ray, not a 3D point.",
        ray_examples_xyz_m=ray,
        conditioned_xyz_m=p0,
        reprojected_uv=hit,
        residual_px=np.linalg.norm(hit - obs),
        time_before_493_s=nom["first_b_after_release_s"],
        time_before_493_effective_frames=nom["gap_frames"],
        fit_criteria="Joint least squares in fit.py using A488 as the last untruncated cue, A table geometry, B ball centers, gravity, drag, soft depth and elapsed-frame priors, and assumed vY=0.",
        angle_deg=nom["apex_chord_deg"],
    )


def main():
    images = native()
    frames = {}
    for j in range(482, 494):
        r = table[j]
        rec = dict(
            pts_s=float(r["pts_s"]),
            repeat_of=int(r["duplicate_of"]) if r["duplicate_of"] else None,
        )
        if j <= 488:
            core = blob(images[j], [1050, 100, 1440, 580])
            assert core is not None
            if j >= 483:
                # OpenCV builds may decode slightly different chroma values
                # near the HSV threshold. Retain and explicitly report both.
                rec["remeasured_core_shift_px"] = np.linalg.norm(
                    core["centroid_uv"] - uv(j)
                )
                assert rec["remeasured_core_shift_px"] < 3
            rec.update(
                uv=uv(j),
                core=core,
                meaning="Hough circle center"
                if j == 482
                else "bright core of the blurred hand/ball region",
            )
            if j in (487, 488):
                variants = [
                    blob(images[j], [1050, 100, 1440, 580], s, v)
                    for s in (35, 45, 55)
                    for v in (180, 190, 200)
                ]
                rec.update(
                    finger_side=finger_highlight(images[j], uv(j)),
                    corner_uv=ac[str(j)]["corner_uv"],
                    max_core_shift_px=max(
                        np.linalg.norm(d["centroid_uv"] - uv(j)) for d in variants if d
                    ),
                    core_shift_test="HSV S<35,45,55 and V>180,190,200. Segmentation sensitivity only.",
                )
        elif j <= 492:
            rec.update(
                uv=None,
                upper_strip=blob(images[j], [1270, 0, 1430, 16]),
                meaning="No usable full ball center. The top 16 pixels may contain a truncated streak above the red title overlay.",
            )
        else:
            rec.update(
                uv=uv(j),
                meaning="First clearly airborne observation",
                hand=palm_check(images[j]),
            )
        frames[str(j)] = rec
    delta = uv(488) - uv(487)
    dc = np.array(ac["488"]["corner_uv"]) - ac["487"]["corner_uv"]
    shift = delta - dc
    diagnostic = b_only(-1.55)
    checks = []
    for y in [-1.37, -1.43, -1.49, -1.55, -1.65, -1.8]:
        r = b_only(y)
        checks.append(
            dict(
                y_m=y,
                **{
                    j: {
                        k: v
                        for k, v in row.items()
                        if k in ("before_B493_frames", "projected_miss_px")
                    }
                    for j, row in r["candidates"].items()
                },
            )
        )
    out = dict(
        frame_convention="Native 1600x720, zero-based decoder indices. Arrays [u,v] use u right, v down.",
        status="Release is not directly visible. A488 is the last full hand/ball core available for a conditional reconstruction, not a proven contact break.",
        strict_pts_bracket_s=measurements["release_visibility"][
            "strict_recording_time_bracket_s"
        ],
        frames=frames,
        registration=dict(
            delta_core_px=delta,
            delta_corner_px=dc,
            registered_delta_px=shift,
            delta_on_A_image_plane_m=shift / scale,
            approx_radius_px=scale * 0.02,
            note="Corner locations extrapolated from two visible line segments. Screen-plane displacement after translation correction is not world Z.",
        ),
        independent_B_reprojection=diagnostic,
        fixed_Y_sensitivity=checks,
        comparison_warning="Independently matching the nearest point on an extrapolated trajectory in each image does not determine the release time. At least one cue can still be on the palm. Frame cadence across the cut is unobserved.",
        nominal=nominal_cue(),
        comparison=[
            dict(label=r["scenario"], angle_deg=r["apex_chord_deg"], rms_px=r["rms_px"])
            for r in measurements["sensitivity"]
            if r["scenario"]
            in ("earlier_A487", "later_3_exposures_to_B_no_A", "vy_minus_0.8")
        ],
    )
    (ROOT / "release.json").write_text(
        json.dumps(out, default=lambda a: a.tolist(), allow_nan=False, indent=2),
        encoding="utf8",
    )
    print("B493 gap px", frames["493"]["hand"]["projected_gap_px"])
    print("488 registered shift", shift)
    for j, c in diagnostic["candidates"].items():
        print(j, c["before_B493_frames"], c["projected_miss_px"])
    print("joint", diagnostic["if_both_already_airborne"])
    print(out["nominal"])


if __name__ == "__main__":
    main()
