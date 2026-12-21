"""Register the two sequential views via the near-left corner and two orthogonal edges.

Run python align.py. Inputs are relative to this file. The 3D B fit uses
only the four true corner queries. Camera A shares one point and two lines,
so its geometry is explicitly conditional on a scaled orthographic camera.
"""

from pathlib import Path
import csv
import json
import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "measurements"
CAL = json.loads((SOURCE / "calibration/camera_b.json").read_text(encoding="utf-8"))
ROWS = {
    int(r["frame_index"]): r
    for r in csv.DictReader((SOURCE / "ball_tracking/ball_tracks_all.csv").open())
}
CORNER = np.array(CAL["table_world_m"][3])
MROOT = ROOT / "model"


def frames(ids):
    vid = cv2.VideoCapture(str(ROOT / "input.mp4"))
    vid.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    found = {}
    for i in range(max(ids) + 1):
        if not vid.grab():
            break
        if i in ids:
            ok, img = vid.retrieve()
            if ok:
                found[i] = img
    vid.release()
    assert len(found) == len(ids)
    return found


def linefit(pts):
    pts = np.array(pts)
    x, y = pts.T
    fit = least_squares(
        lambda p: np.polyval(p, x) - y, np.polyfit(x, y, 1), loss="soft_l1", f_scale=0.8
    )
    keep = np.abs(fit.fun) < 3.5
    p = np.polyfit(x[keep], y[keep], 1)
    return dict(
        slope_intercept=p,
        rms_px=float(np.sqrt(np.mean((np.polyval(p, x[keep]) - y[keep]) ** 2))),
        count=int(keep.sum()),
        span_px=[float(x[keep].min()), float(x[keep].max())],
    )


def cross(vals, lo, hi, dirn):
    vals = vals.astype(float)
    k = int(lo + np.argmax(vals[lo:hi]))
    # The out-of-stripe sample is taken well past the motion-blurred halo.
    outside = np.median(vals[k + dirn * np.arange(43, 53)])
    top = np.median(vals[k - 1 : k + 2])
    if top - outside < 25:
        return None
    target = (top + outside) / 2
    for h in range(46):
        a = k + dirn * h
        b = a + dirn
        if vals[a] >= target > vals[b]:
            return a + dirn * (vals[a] - target) / (vals[a] - vals[b])
    return None


def lines(red, id):
    # ROIs manually selected on the three native video frames to avoid the
    # player, score overlay and subtitle. Positions are then measured from RGB.
    spans = {
        388: (np.r_[570:1320], np.r_[8:72, 414:489, 520:554], 526, 572),
        487: (np.r_[645:830, 1140:1316], np.r_[515:564], 445, 635),
        488: (np.r_[610:832], np.r_[428:585], 490, 682),
    }
    xs, ys, ux, vy = spans[id]
    h = []
    v = []
    for x in xs:
        cen = round((x - ux) * 0.04 + vy)
        vec = red[:, x]
        if cen + 55 >= len(vec):
            vec = np.pad(vec, (0, 75), mode="edge")
        p = cross(vec, cen - 18, cen + 10, 1)
        if p is not None and abs(p - cen) < 17:
            h.append([x, p])
    for y in ys:
        cen = round((vy - y) * 0.55 + ux)
        p = cross(red[y, :], cen - 5, cen + 30, -1)
        if p is not None and abs(p - cen) < 23:
            v.append([y, p])
    lh = linefit(h)
    lv = linefit(v)
    a, b = lh["slope_intercept"]
    c, d = lv["slope_intercept"]
    x = (c * b + d) / (1 - c * a)
    y = a * x + b
    return dict(
        near_v_vs_u=lh,
        left_u_vs_v=lv,
        corner_uv=[x, y],
        status="measured_line_intersection"
        if id == 388
        else "extrapolated_intersection_from_blurred_edge_segments",
    )


def approx_a(ls):
    # In a level scaled orthographic camera, m_x=tan(yaw)*sin(pitch)
    # and du/dv along Y is -tan(yaw)/sin(pitch). Use the sharp frame.
    mx = ls["388"]["near_v_vs_u"]["slope_intercept"][0]
    cy = ls["388"]["left_u_vs_v"]["slope_intercept"][0]
    pitch = np.arcsin(np.sqrt(-mx / cy))
    yaw = np.arctan(np.sqrt(-mx * cy))
    sa, ca = np.sin(pitch), np.cos(pitch)
    sy, cy = np.sin(yaw), np.cos(yaw)
    r = np.array([[cy, sy, 0.0], [sy * sa, -cy * sa, -ca], [-sy * ca, cy * ca, -sa]])
    ids = [
        i
        for i, d in ROWS.items()
        if d["cam"] == "A_close" and d["confidence"] == "high" and not d["duplicate_of"]
    ]
    radii = np.array([float(ROWS[i]["radius_px"]) for i in ids])
    s = np.median(radii) / 0.020
    geom = dict(
        model="scaled orthographic, zero roll, nominal 40 mm ball; shared orientation from frame 388 and local scale from clear on-palm frames; translation remeasured at each blurred frame",
        assumptions="Zoom, mild perspective, roll, ball boundary and cut timing make this a soft constraint. It does not yield independent 3D depth.",
        pitch_deg=np.rad2deg(pitch),
        yaw_deg=np.rad2deg(yaw),
        r_world_to_camera=r,
        scale_px_m=s,
        scale_reference_frames=ids,
        scale_reference_radii_px=radii,
        origin_xyz_m=CORNER,
    )
    obs = {}
    for id in (487, 488):
        p = np.array([float(ROWS[id][k]) for k in ("u", "v")])
        anchor = np.array(ls[str(id)]["corner_uv"])
        b = (p - anchor) / s + r[:2] @ CORNER
        obs[str(id)] = dict(
            M=r[:2],
            b=b,
            ball_uv=p,
            corner_uv=anchor,
            sigma_m=[0.040, 0.035],
            interpretation="(M @ xyz - b) / sigma_m; conservative sensitivity weights, not measured noise. Blur prevents precise ball/hand separation.",
        )
    return geom, obs


def sim3(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xc = x - x.mean(0)
    yc = y - y.mean(0)
    u, d, vt = np.linalg.svd(yc.T @ xc)
    q = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    r = (u * q) @ vt
    s = np.sum(d * q) / np.sum(xc * xc)
    t = y.mean(0) - s * r @ x.mean(0)
    fit = x @ r.T * s + t
    err = np.linalg.norm(fit - y, axis=1)
    assert np.isclose(np.linalg.det(r), 1.0) and s > 0.0
    return dict(
        s=s,
        R=r,
        t=t,
        formula="xyz_m = xyz_ref0 @ R.T * s + t",
        source_xyz_ref0=x,
        target_xyz_m=y,
        aligned_xyz_m=fit,
        errors_m=err,
        rmse_m=np.sqrt(np.mean(err**2)),
        max_error_m=err.max(),
        centered_source_singular_values=np.linalg.svd(xc, compute_uv=False),
        fitted_edges_m=np.linalg.norm(np.roll(fit, -1, axis=0) - fit, axis=1),
    )


def b_similarity():
    with np.load(MROOT / "shot_b_opend4rt.npz", allow_pickle=False) as pred:
        mask = pred["query_types"] == "table_corner"
        x = pred["source_xyz_ref0"][mask].astype(float)
        y = np.array(CAL["table_world_m"])
        assert x.shape == (4, 3) and np.allclose(
            y, pred["query_world_reference_m"][mask]
        )
        fit = sim3(x, y)
        fit.update(
            method="Unweighted least-squares similarity using all four measured table corners in B. Net samples, grid queries, and airborne points excluded.",
            source_uv=pred["query_uv_native"][mask],
            query_valid_visible=pred["source_valid_visible"][mask],
            source_confidence=pred["source_confidence"][mask],
            source_frame_ids=pred["query_original_frame_ids"][mask],
        )
        test = []
        for i in range(4):
            keep = np.arange(4) != i
            tmp = sim3(x[keep], y[keep])
            test.append(np.linalg.norm(tmp["s"] * tmp["R"] @ x[i] + tmp["t"] - y[i]))
        fit["held_out_corner_errors_m"] = test
        all_xyz = pred["source_xyz_ref0"] @ fit["R"].T * fit["s"] + fit["t"]
        fit["all_query_names"] = pred["query_names"]
        fit["all_aligned_source_xyz_m"] = all_xyz
        nominal = CAL["nominal"]
        p = (all_xyz @ np.array(nominal["R"]).T + np.array(nominal["t"])) @ np.array(
            nominal["K"]
        ).T
        uv = p[:, :2] / p[:, 2:]
        fit["all_reprojected_source_uv"] = uv
        fit["all_reprojection_errors_px"] = np.linalg.norm(
            uv - pred["query_uv_native"], axis=1
        )
        fit["b_local_corner_check"] = sim3(pred["source_xyz_local"][mask], y)
        fit["b_local_corner_check"]["formula"] = (
            "xyz_m = xyz_local_at_frame_504 @ R.T * s + t"
        )
        fit["b_local_corner_check"]["source_xyz_local"] = fit[
            "b_local_corner_check"
        ].pop("source_xyz_ref0")
        return fit


def key_frame(name, fid):
    src = (
        ROOT / "shot_ref.npz"
        if name == "ref"
        else SOURCE / "inference/input" / f"shot_{name}.npz"
    )
    with np.load(src, allow_pickle=False) as inp:
        ids = inp["frame_ids"]
        idx = list(ids).index(fid)
    with np.load(MROOT / f"shot_{name}_key.npz", allow_pickle=False) as d:
        assert fid == d["frame_ids"][0]
        t = idx // 2
        features = d["features"][t].astype(float)
        assert features.shape[:2] == (16, 16)
        crop = d["crop_xyxy"]
        return dict(
            fid=fid,
            crop=crop,
            pair=ids[t * 2 : t * 2 + 2],
            features=features,
            xyz=d["xyz"].astype(float),
            conf=d["confidence"].squeeze().astype(float),
            logits=d["visibility_logits"].squeeze().astype(float),
        )


def sample(view, uv):
    crop = view["crop"]
    q = (np.array(uv) + 0.5 - crop[:2]) * 256 / (crop[2:] - crop[:2]) - 0.5
    ix, iy = np.floor((q + 0.5) / 16).astype(int)
    assert 0 <= ix < 16 and 0 <= iy < 16
    x, y = np.rint(q).astype(int)
    p = view["xyz"][y, x]
    local_depth = view["xyz"][max(0, y - 2) : y + 3, max(0, x - 2) : x + 3, 2]
    return dict(
        uv_native=uv,
        resized_px=q,
        nearest_pixel_xy=[x, y],
        token_xy=[ix, iy],
        xyz_local=p,
        depth_5x5_minmax=[local_depth.min(), local_depth.max()],
        visibility_logit=view["logits"][y, x],
        confidence=view["conf"][y, x],
    )


def normalize(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-10)


def edge_profiles(view, near, left, us, vs, dx, dy):
    # Each sample is a query along the same physical line support. The index
    # of an A edge sample is never treated as its corresponding position in B.
    def profile(uv, d):
        vals = [sample(view, p) for p in uv]
        cloud = np.array([q["xyz_local"] for q in vals])
        design = np.stack([np.ones_like(d), d - d[0]], axis=-1)
        coeff = np.linalg.lstsq(design, cloud, rcond=None)[0]
        err = cloud - design @ coeff
        return dict(
            uv_native=uv,
            xyz_local=cloud,
            direction_camera=normalize(coeff[1]),
            line_fit_rms_raw=np.sqrt(np.mean(np.sum(err**2, axis=1))),
            sample_xy_model=np.stack([q["nearest_pixel_xy"] for q in vals]),
        )

    x = profile(np.c_[us, np.polyval(near, us) - dy], us)
    y = profile(np.c_[np.polyval(left, vs) + dx, vs], -vs)
    vx, vy = x["direction_camera"], y["direction_camera"]
    angle = np.degrees(np.arccos(np.clip(vx @ vy, -1.0, 1.0)))
    return dict(
        near=x,
        left=y,
        angle_between_fitted_rays_deg=angle,
        convention="Local camera units. A fitted ray uses visible samples from the interior of the painted stripe. Curvature, occlusion and edge mixing can bias the 3D angle. Expected orthogonal on the table.",
        inward_offset_uv_px=[dx, -dy],
    )


def feature_check(ls):
    a = key_frame("ref", 388)
    b = key_frame("b", 504)
    corners = np.array(CAL["table_corners_uv"])
    qa = sample(a, ls["388"]["corner_uv"])
    qb = [sample(b, p) for p in corners]
    ax, ay = qa["token_xy"]
    bx, by = qb[3]["token_xy"]
    fa = normalize(a["features"])
    fb = normalize(b["features"])
    sim = fb @ fa[ay, ax]
    rev = fa @ fb[by, bx]
    scores = np.array([sim[y, x] for x, y in [q["token_xy"] for q in qb]])
    c = sim[by, bx]
    chkb = sim3(np.stack([q["xyz_local"] for q in qb]), np.array(CAL["table_world_m"]))
    chkb["formula"] = "xyz_m = nearest_dense_xyz_local_at_frame_504 @ R.T * s + t"
    chkb["source_xyz_local"] = chkb.pop("source_xyz_ref0")
    la = ls["388"]
    prof_a = edge_profiles(
        a,
        la["near_v_vs_u"]["slope_intercept"],
        la["left_u_vs_v"]["slope_intercept"],
        np.arange(580.0, 1301.0, 30.0),
        np.arange(550.0, 413.0, -8.0),
        15.0,
        5.0,
    )
    prof_b = edge_profiles(
        b,
        CAL["edge_fits"]["near"],
        CAL["edge_fits"]["left"],
        np.arange(684.0, 919.0, 10.0),
        np.r_[426.0:402.0:-4.0, 320.0:281.0:-4.0],
        1.6,
        0.6,
    )
    return dict(
        method="Cosine of L2-normalized encoder tokens covering the measured physical corner. The tokens integrate frame pairs. The 2D geometry establishes correspondence; rank only tests the descriptors.",
        layout="cosine_map_b[y,x]. Row zero at upper edge of model crop. Token units, 16x16 spatial grid.",
        a_pair=a["pair"],
        b_pair=b["pair"],
        channels=fa.shape[-1],
        a_query=qa,
        b_queries=qb,
        a_corner_depth_model=qa["xyz_local"][2],
        b_corner_depth_model=qb[3]["xyz_local"][2],
        depth_convention="Independent local camera units. Raw values from different clips are not metric or directly comparable.",
        cosine_map_b=sim,
        corner_cosines_b=scores,
        correct_b_index=3,
        correct_corner_cosine=c,
        corner_rank_of_correct=int(1 + (scores > c).sum()),
        all_b_rank_of_correct=int(1 + (sim > c).sum()),
        all_a_reverse_rank_of_correct=int(1 + (rev > rev[ay, ax]).sum()),
        a_edge_profiles=prof_a,
        b_edge_profiles=prof_b,
        b_dense_corner_check=chkb,
    )


def main():
    imgs = frames([388, 487, 488])
    ls = {str(i): lines(im[:, :, 2], i) for i, im in imgs.items()}
    geom, obs = approx_a(ls)
    out = dict(
        coordinates=CAL["coordinate_system"],
        a_lines=ls,
        a_camera=geom,
        a_constraints=obs,
        b_image_corners=CAL["table_corners_uv"],
        b_calibration_rmse_px=CAL["nominal"]["rms_table_corner_px"],
        static_correspondences=[
            dict(
                id="C",
                entity="near-left outer corner",
                a_frame=388,
                a_uv=ls["388"]["corner_uv"],
                b_frame=504,
                b_uv=CAL["table_corners_uv"][3],
                world_m=CORNER,
            ),
            dict(
                id="X",
                entity="near end line, outer edge",
                a_frame=388,
                a_v_vs_u=ls["388"]["near_v_vs_u"]["slope_intercept"],
                b_frame=504,
                b_v_vs_u=CAL["edge_fits"]["near"],
                b_indices=[3, 2],
            ),
            dict(
                id="Y",
                entity="left side line, outer edge",
                a_frame=388,
                a_u_vs_v=ls["388"]["left_u_vs_v"]["slope_intercept"],
                b_frame=504,
                b_u_vs_v=CAL["edge_fits"]["left"],
                b_indices=[3, 0],
            ),
        ],
        limits="Single physically shared corner and two incident lines. Edge samples do not define independent point matches. No stereo triangulation, and no unrestricted inter-camera Sim(3) from these correspondences.",
    )
    if (MROOT / "shot_b_opend4rt.npz").is_file():
        out["b_similarity"] = b_similarity()
    if all((MROOT / f"shot_{name}_key.npz").is_file() for name in ("ref", "b")):
        out["feature_check"] = feature_check(ls)
    text = json.dumps(out, indent=2, default=lambda a: a.tolist(), allow_nan=False)
    (ROOT / "align.json").write_text(text, encoding="utf8")
    print("Corner observations", [(k, v["corner_uv"]) for k, v in ls.items()])
    if "b_similarity" in out:
        print(
            "B scale and RMSE (m)",
            out["b_similarity"]["s"],
            out["b_similarity"]["rmse_m"],
        )
    if "feature_check" in out:
        print(
            "Encoder cosine at four B corners", out["feature_check"]["corner_cosines_b"]
        )


if __name__ == "__main__":
    main()
