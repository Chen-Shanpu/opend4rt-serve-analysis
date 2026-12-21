"""Geometry-only local registration of two OpenD4RT point clouds.

All coordinates come from the dense local-camera XYZ outputs. Each cloud is
transformed by ONE positive, isotropic scale, proper rotation and translation.
Only the tabletop is used for fitting. No independent point matches are inferred
from coplanarity, correspondence of two lines or nearest-neighbour ICP.
Feature matches are calculated only AFTER registration, for audit compatibility.
Run: python geomfusion.py
"""

from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from scipy.optimize import least_squares

D = Path(__file__).resolve().parent
P = D / "measurements"
cal = json.loads((P / "calibration/camera_b.json").read_text(encoding="utf8"))
reg = json.loads((D / "align.json").read_text(encoding="utf8"))
C = np.array(cal["table_world_m"][3])
R_a = np.array(reg["a_camera"]["r_world_to_camera"])
ca = np.array(reg["a_lines"]["388"]["corner_uv"])
cb = np.array(cal["table_corners_uv"][3])
K, R, t = (np.array(cal[k]) for k in ["K", "R", "t"])


def unit(x):
    return x / np.maximum(1e-10, np.linalg.norm(x, axis=-1, keepdims=True))


def image_xy(crop, px):
    return (px + 0.5) / 256 * (crop[2:] - crop[:2]) + crop[:2] - 0.5


def model_xy(crop, pix):
    return (pix + 0.5 - crop[:2]) / (crop[2:] - crop[:2]) * 256 - 0.5


def project_b(xyz):
    q = (xyz @ R.T + t) @ K.T
    return q[..., :2] / q[..., 2:]


def to_table_b(uv):
    cam = -R.T @ t
    ray = (
        np.concatenate([uv, np.ones(uv.shape[:-1] + (1,))], -1) @ np.linalg.inv(K).T @ R
    )
    return cam - ray * (cam[2] / ray[..., 2:])


def to_table_a(uv, scale):
    xy = (uv - ca) @ np.linalg.inv(R_a[:2, :2]).T / scale
    return np.concatenate([xy, np.zeros(xy.shape[:-1] + (1,))], -1) + C


def stripe_scale():
    """Local A image scale from two independently observed painted widths."""
    import cv2

    v = cv2.VideoCapture(str(D / "input.mp4"))
    v.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    for _ in range(389):
        assert v.grab()
    r = v.retrieve()[1][:, :, 2].astype(float)
    v.release()

    def width(vec, start, end):
        lo = np.median(vec[start - 8 : start - 3])
        hi = np.median(vec[end + 4 : end + 9])
        peak = np.percentile(vec[start:end], 80)
        if peak < max(lo, hi) + 45:
            return np.nan
        mid = start + np.argmax(vec[start:end])

        def hit(step, bg):
            h = (bg + peak) / 2
            for d in range(48):
                i = mid + d * step
                j = i + step
                if vec[i] >= h > vec[j]:
                    return i + step * (vec[i] - h) / (vec[i] - vec[j])
            return np.nan

        return hit(1, hi) - hit(-1, lo)

    l = reg["a_lines"]["388"]
    a, b = l["near_v_vs_u"]["slope_intercept"]
    c, d = l["left_u_vs_v"]["slope_intercept"]
    front = np.array(
        [
            width(r[:, x], int(a * x + b) - 11, int(a * x + b) + 1)
            for x in range(700, 1310)
        ]
    )
    side = np.array(
        [width(r[y], int(c * y + d) - 1, int(c * y + d) + 31) for y in range(417, 488)]
    )
    v = np.nanmedian(front)
    u = np.nanmedian(side)
    inv = np.linalg.inv(R_a[:2, :2])
    estimates = np.array([v * inv[1, 1] * -1, u * inv[0, 0]]) / 0.020
    return dict(
        assumption="20 mm painted edge width, local scaled orthography, level camera, orientation from the two A388 outer edge slopes.",
        front_width_px=v,
        side_width_px=u,
        front_iqr_px=np.nanpercentile(front, [25, 75]),
        side_iqr_px=np.nanpercentile(side, [25, 75]),
        scale_estimates_px_m=estimates,
        scale_px_m=float(np.mean(estimates)),
    )


def cloud(name, scale):
    a = name == "ref"
    fid = 388 if a else 504
    z = np.load(D / f"model/shot_{name}_key.npz")
    s = np.load(D / "shot_ref.npz" if a else P / "inference/input/shot_b.npz")
    k = list(s["frame_ids"]).index(fid)
    rgb = s["video_rgb"][k]
    xyz = z["xyz"].astype(float)
    crop = z["crop_xyxy"]
    px = np.stack(np.meshgrid(np.arange(256), np.arange(256)), axis=-1)
    uv = image_xy(crop, px)
    valid = (
        np.isfinite(xyz).all(-1)
        & (xyz[..., 2] > 0)
        & (z["visibility_logits"].squeeze() > 0)
    )
    table = to_table_a(uv, scale) if a else to_table_b(uv)
    x, y, h = np.moveaxis(table - C, -1, 0)
    u, v = np.moveaxis(uv, -1, 0)
    r, g, b = np.moveaxis(rgb.astype(float), -1, 0)
    inside = (x >= 0) & (x <= 1.525) & (y >= 0) & (y <= 2.74)
    blue = (b > r * 1.35 + 8) & (b > g * 1.22 + 2)
    white = (np.minimum(np.minimum(r, g), b) > 110) & (np.abs(r - b) < 63)
    clear = blue | white
    if a:
        clear &= (u > 1115) | (v > 449) | ((u > 991) & (v < 312))
        clear &= ~((u > 1320) & (v > 553))
    else:
        clear &= ~((v > 325) & (v < 358))
        clear &= ~((u < 729) & (v > 363) & (v < 411))
        clear &= ~(((u - 695) ** 2 + (v - 307) ** 2) < 70)
    static = inside & clear & valid
    overlap = static & (x <= 0.605) & (y <= 0.98)
    clean = static & blue & (x > 0.023) & (y > 0.025) & (x < 0.635) & (y < 0.95)
    if a:
        clean &= (v > 460) | (u > 1120)
    # Each painted edge is a line support. No point positions along it are used.
    mx = static & (y > 0.004) & (y < 0.016) & (x > 0.028) & (x < (0.506 if a else 1.49))
    my = static & (x > 0.004) & (x < 0.016) & (y > 0.024) & (y < (0.34 if a else 1.25))
    # Wider sampling if the near line projects to only a single B row.
    if mx.sum() < 15:
        mx = static & (y < 0.025) & (x > 0.03) & (x < 1.49)
    if my.sum() < 8:
        my = static & (x < 0.024) & (y > 0.035) & (y < 1.25)
    raw_corner = xyz[tuple(np.rint(model_xy(crop, ca if a else cb)).astype(int)[::-1])]

    def subset(m, n):
        return xyz[m][np.linspace(0, m.sum() - 1, min(n, m.sum())).astype(int)]

    return dict(
        raw=xyz,
        rgb=rgb,
        uv=uv,
        px=px,
        crop=crop,
        valid=valid,
        static=static,
        table=table,
        fit=clean,
        overlap=overlap,
        corner=raw_corner,
        feature=z["features"][k // 2].reshape(256, -1).astype(float),
        near=xyz[mx],
        left=xyz[my],
        near_x=x[mx],
        left_y=y[my],
        plane=subset(clean, 540),
        frame_id=fid,
        feature_frames=s["frame_ids"][k // 2 * 2 : k // 2 * 2 + 2],
    )


def line(p, u):
    # Robust trend of observed edge geometry, with the image-plane ruler
    # used for local scale only. The abscissa is not a cross-view point match.
    z = np.stack([np.ones_like(u), u], -1)
    q = np.linalg.lstsq(z, p, rcond=None)[0]
    for i in range(7):
        err = np.linalg.norm(z @ q - p, axis=-1)
        w = 1 / np.sqrt(1 + (err / max(0.01, np.median(err))) ** 2)
        q = np.linalg.lstsq(z * w[:, None], p * w[:, None], rcond=None)[0]
    return q


def init(d):
    px, vx = line(d["near"], d["near_x"])
    py, vy = line(d["left"], d["left_y"])
    # Stable normal from the local plane, oriented toward the input camera.
    p = d["plane"]
    keep = np.ones(len(p), bool)
    for _ in range(5):
        cen = p[keep].mean(0)
        nz = np.linalg.svd(p[keep] - cen, full_matrices=False)[2][-1]
        dist = np.abs((p - cen) @ nz)
        keep = dist < max(np.percentile(dist, 82), 0.006)
    if nz @ cen > 0:
        nz = -nz
    rx = unit(vx - nz * (nz @ vx))
    r = np.array([rx, np.cross(nz, rx), nz])
    s = 1 / np.linalg.norm(vx)
    # A raw corner query falls on a depth discontinuity. Estimate its location
    # from incident line fits as well, and robustly balance them in refinement.
    p0 = px - 0.010 * r[1] / s
    d.update(
        scale0=s, rot0=r, corner_est=p0, corner_left=py - 0.010 * r[0] / s, normal=nz
    )
    return np.zeros(6)


def transform(d, p):
    # A plane-only objective would otherwise reward shrinking the scene.
    # Lock each robust one-dimensional near-edge scale during the 6-DoF fit.
    s = d["scale0"]
    r = Rotation.from_rotvec(p[:3]).as_matrix() @ d["rot0"]
    return s, r, C + p[3:] - s * r @ d["corner_est"]


def warp(d, p, q):
    s, r, t0 = transform(d, p)
    return s * q @ r.T + t0


def own(d, p):
    # Equalize the edge and surface families irrespective of crop resolution.
    def block(a, n):
        return a.ravel() * (n / max(1, len(a))) ** 0.5

    x = warp(d, p, d["near"]) - C
    y = warp(d, p, d["left"]) - C
    pl = warp(d, p, d["plane"])[:, 2]
    corner = warp(d, p, d["corner"]) - C
    return np.r_[
        p[:3] / 0.15,
        p[3:] / 0.009,
        corner / 0.037,
        block((x[:, 1:] - [0.010, 0]) / 0.015, 14),
        block((y[:, [0, 2]] - [0.010, 0]) / 0.020, 9),
        block(pl / 0.021, 24),
    ]


def features(a, b):
    sims = unit(a["feature"]) @ unit(b["feature"]).T
    ab = sims.argmax(1)
    ba = sims.argmax(0)
    i = np.flatnonzero(ba[ab] == np.arange(256))
    j = ab[i]

    def center(q):
        return np.stack([q % 16, q // 16], -1) * 16 + 7.5

    pa, pb = center(i), center(j)

    def pix(d, xy, key):
        return d[key][tuple(np.rint(xy).astype(int).T[::-1])]

    qa = to_table_a(image_xy(a["crop"], pa), a["scale_px_m"])
    vb = image_xy(b["crop"], pb)
    gate = np.linalg.norm(
        (project_b(qa) - vb) / ((b["crop"][2:] - b["crop"][:2]) / 16), axis=-1
    )
    on_both = pix(a, pa, "static") & pix(b, pb, "static")
    ok = on_both & (gate <= 1.0)
    return dict(
        a_match_uv=(pa + 0.5) / 256,
        b_match_uv=(pb + 0.5) / 256,
        match_cos=sims[i, j],
        match_on_table=on_both,
        match_ok=ok,
        match_error_tokens=gate,
        a_match_xyz=pix(a, pa, "raw"),
        b_match_xyz=pix(b, pb, "raw"),
    )


def refine(a, b):
    def independent(d):
        start = init(d)
        return least_squares(lambda p: own(d, p), start, loss="soft_l1", f_scale=0.8).x

    ia, ib = independent(a), independent(b)
    pa, pb = ia.copy(), ib.copy()
    hist = []
    for step in range(6):
        apts = warp(a, pa, a["plane"])
        bpts = warp(b, pb, b["plane"])
        distance, indices = cKDTree(bpts).query(apts)
        mask = distance < 0.060
        assert mask.sum() > 10
        hist.append(
            dict(inliers=int(mask.sum()), median_nn_m=np.median(distance[mask]))
        )

        # Frozen closest points refresh after every robust point-to-plane step.
        # No point-to-point tangential snapping on a textureless blue table.
        def joint(p):
            u, v = p[:6], p[6:]
            gap = warp(a, u, a["plane"][mask]) - warp(b, v, b["plane"][indices[mask]])
            n = unit(
                transform(a, u)[1] @ a["normal"] + transform(b, v)[1] @ b["normal"]
            )
            support = (gap @ n) / 0.015 * (18 / len(gap)) ** 0.5
            return np.r_[own(a, u), own(b, v), support]

        params = least_squares(joint, np.r_[pa, pb], loss="soft_l1", f_scale=0.85).x
        pa, pb = params[:6], params[6:]
    return pa, pb, ia, ib, hist


def audit_geometry(a, b, pa, pb, ia, ib, out):
    """Same source and reference IDs at all stages, for unbiased stage comparison.

    The gate is applied once, BEFORE the joint optimization. These samples are
    not ground truth feature pairs or independent validation observations.
    """
    first_a = warp(a, ia, a["plane"])
    first_b = warp(b, ib, b["plane"])
    dist, nn = cKDTree(first_b).query(first_a)
    ai = np.flatnonzero(dist < 0.060)
    bi = nn[ai]
    out.update(icp_a_index=ai, icp_b_index=bi)
    result = dict(
        sample_count=int(len(ai)),
        gate_m=0.060,
        definition="Freeze A and B sample indices at the first pre-ICP nearest-neighbor gate. n is the unit sum of aligned fitted plane normals. The signed gap is (Ta(Ai) - Tb(Bj)) dot n. Median absolute and RMS gaps diagnose fit to the same local plane, not point identity, metric accuracy or held-out error.",
    )
    rms = lambda r: np.sqrt(np.mean(r * r))
    for stage, sa, sb in [
        ("initialization", np.zeros(6), np.zeros(6)),
        ("before_icp", ia, ib),
        ("after_icp", pa, pb),
    ]:
        aa = warp(a, sa, a["plane"])
        bb = warp(b, sb, b["plane"])
        n = unit(transform(a, sa)[1] @ a["normal"] + transform(b, sb)[1] @ b["normal"])
        delta = aa[ai] - bb[bi]
        signed = delta @ n
        same = np.linalg.norm(delta, axis=1)
        corner_gap = warp(a, sa, a["corner"]) - warp(b, sb, b["corner"])
        out["icp_signed_" + stage] = signed
        result[stage] = dict(
            normal=n,
            median_abs_gap_m=np.median(abs(signed)),
            rms_gap_m=rms(signed),
            p90_abs_gap_m=np.percentile(abs(signed), 90),
            fixed_pairs_median_distance_m=np.median(same),
            fixed_pairs_rms_distance_m=rms(same),
            corner_separation_m=np.linalg.norm(corner_gap),
            plane_rms_a_m=rms(aa[:, 2]),
            plane_rms_b_m=rms(bb[:, 2]),
        )
    return result


def serialize(d, p, pre):
    s, r, tr = transform(d, p)
    pts = warp(d, p, d["raw"])
    # An effective model ray fan estimated in the predicted camera coordinates.
    z = d["raw"][..., 2]
    y, x = np.indices(z.shape)
    focal = [
        np.median(
            (
                (k - 127.5)
                * z
                / np.where(abs(d["raw"][..., i]) > 1e-5, d["raw"][..., i], np.nan)
            )[d["valid"] & (abs(k - 127.5) > 30)]
        )
        for i, k in enumerate([x, y])
    ]
    rays = np.c_[
        np.array([[-128, -128], [128, -128], [128, 128], [-128, 128]]) / focal,
        np.ones(4),
    ]
    length = np.median(z[d["static"]]) * s
    frustum = np.vstack([tr, tr + 0.22 * length * (rays @ r.T)])
    arrays = {k: d[k] for k in ["raw", "rgb", "static", "valid", "overlap"]}
    arrays.update(
        world=pts,
        init=warp(d, np.zeros(6), d["raw"]),
        frustum=frustum,
        frustum_far=np.vstack([tr, tr + length * (rays @ r.T)]),
    )
    arrays.update(
        raw_corner=d["corner"],
        edge_x_raw=d["near"],
        edge_y_raw=d["left"],
        plane_raw=d["plane"],
    )

    def params(p0):
        s0, r0, t0 = transform(d, p0)
        return dict(s=s0, R=r0, t=t0)

    summary = dict(
        s=s,
        R=r,
        t=tr,
        frame_id=d["frame_id"],
        feature_frames=d["feature_frames"],
        crop_xyxy=d["crop"],
        local_to_world_formula="world = s * raw_local_xyz @ R.T + t",
        initial_scale=d["scale0"],
        camera_center_model_m=tr,
        camera_forward=r[:, 2],
        camera_right=r[:, 0],
        camera_up=-r[:, 1],
        effective_focal_model_px=focal,
        frustum=frustum,
        raw_corner_world_m=warp(d, p, d["corner"]),
        corner_error_m=np.linalg.norm(warp(d, p, d["corner"]) - C),
        fitted_edge_origin_world_m=warp(d, p, d["corner_est"]),
        edge_origin_error_m=np.linalg.norm(warp(d, p, d["corner_est"]) - C),
        static_pixels=int(d["static"].sum()),
        counts=dict(near=len(d["near"]), left=len(d["left"]), plane=len(d["plane"])),
        initialization=params(np.zeros(6)),
        before_joint_icp=params(pre),
    )
    x = warp(d, p, d["near"]) - C
    y = warp(d, p, d["left"]) - C
    norm = lambda v: np.linalg.norm(v, axis=-1)
    summary.update(
        near_median_line_distance_m=np.median(norm(x[:, 1:] - [0.010, 0])),
        left_median_line_distance_m=np.median(norm(y[:, [0, 2]] - [0.010, 0])),
        median_abs_plane_height_m=np.median(abs(pts[d["fit"], 2])),
        p90_abs_plane_height_m=np.percentile(abs(pts[d["fit"], 2]), 90),
    )
    return arrays, summary


def fuse(out, meta, leaf=0.012):
    """Voxel means over the static ROI. Keep both camera counts and pixel IDs."""
    clouds = []
    colors = []
    source = []
    idx = []
    for i, name in enumerate("ab"):
        xyz = out[name + "_world"]
        mask = out[name + "_overlap"] & (np.abs(xyz[..., 2]) < 0.06)
        clouds.append(xyz[mask])
        colors.append(out[name + "_rgb"][mask])
        source.append(np.full(mask.sum(), i))
        idx.append(np.flatnonzero(mask))
    pts = np.vstack(clouds)
    rgb = np.vstack(colors)
    src = np.concatenate(source)
    no = np.concatenate(idx)
    cells = np.floor((pts - C) / leaf + 0.5).astype(np.int32)
    grid, gi = np.unique(cells, axis=0, return_inverse=True)
    gi = gi.reshape(-1)
    counts = np.zeros((len(grid), 2), np.int32)
    np.add.at(counts, (gi, src), 1)

    def agg(data):
        total = np.zeros((len(grid), 2, 3))
        np.add.at(total, (gi, src), data)
        mean = total / np.maximum(counts[..., None], 1)
        return mean, mean.sum(1) / np.count_nonzero(counts, axis=1)[:, None]

    per_view, vox = agg(pts)
    _, color = agg(rgb)
    bits = (counts[:, 0] > 0).astype(np.uint8) + 2 * (counts[:, 1] > 0).astype(np.uint8)
    both = bits == 3
    distances = np.linalg.norm(per_view[both, 0] - per_view[both, 1], axis=-1)
    ids = np.full((2, 256 * 256), -1, dtype=np.int32)
    ids[src, no] = gi
    out.update(
        fused_xyz=vox,
        fused_rgb=np.rint(color).astype(np.uint8),
        fused_counts=counts,
        fused_source=bits,
        fused_grid=grid,
        a_voxel_id=ids[0].reshape(256, 256),
        b_voxel_id=ids[1].reshape(256, 256),
    )
    nearest = cKDTree(clouds[1]).query(clouds[0])[0]
    mirrored = cKDTree(clouds[0]).query(clouds[1])[0]
    meta["fusion"] = dict(
        voxel_m=leaf,
        origin=C,
        static_roi="Near-left table only. Select estimated x<=605 mm, y<=980 mm from corner, z within 60 mm of plane. No players, trajectory estimates, or generated geometry added.",
        rule="Average points and sRGB within each camera first, then equal weight per contributing camera. One output per occupied cell.",
        tracing="fused_source bits 1=A, 2=B, 3=both. fused_counts columns A,B. a_voxel_id and b_voxel_id map each 256x256 source pixel to the fused array row, -1 if excluded.",
        input_points=[len(clouds[0]), len(clouds[1])],
        voxels=len(vox),
        a_only=int((bits == 1).sum()),
        b_only=int((bits == 2).sum()),
        both_views=int(both.sum()),
        same_cell_disagreement_median_m=float(np.median(distances))
        if len(distances)
        else None,
        nearest_a_to_b_median_p90_m=np.percentile(nearest, [50, 90]),
        nearest_b_to_a_median_p90_m=np.percentile(mirrored, [50, 90]),
        diagnostics="Nearest distances are density- and crop-dependent. Same-cell separations are capped by voxel size. Neither measure is a ground truth metric registration error.",
    )


def main():
    sc = stripe_scale()
    a = cloud("ref", sc["scale_px_m"])
    b = cloud("b", sc["scale_px_m"])
    a["scale_px_m"] = sc["scale_px_m"]
    pa, pb, ia, ib, hist = refine(a, b)
    out = {}
    meta = dict(scale_reference=sc)
    meta["geometry_audit"] = audit_geometry(a, b, pa, pb, ia, ib, out)
    for name, d, params, pre in [("a", a, pa, ia), ("b", b, pb, ib)]:
        arrays, meta[name] = serialize(d, params, pre)
        out.update({name + "_" + k: v for k, v in arrays.items()})
    glob = reg["b_similarity"]
    out["b_global"] = (
        np.load(D / "model/shot_b_key.npz")["xyz_ref0"]
        @ np.array(glob["R"]).T
        * glob["s"]
        + glob["t"]
    )
    matches = features(a, b)
    out.update(matches)
    out["match_used"] = np.zeros_like(matches["match_ok"])
    out["match_error_m"] = np.linalg.norm(
        warp(a, pa, matches["a_match_xyz"]) - warp(b, pb, matches["b_match_xyz"]),
        axis=1,
    )
    fuse(out, meta)
    meta["global_b_rmse_m"] = glob["rmse_m"]
    uv = model_xy(b["crop"], np.asarray(cal["table_corners_uv"]))
    cc = out["b_world"][tuple(np.rint(uv).astype(int).T[::-1])]
    meta["local_validation"] = dict(
        raw_corner_separation_m=np.linalg.norm(
            meta["a"]["raw_corner_world_m"] - meta["b"]["raw_corner_world_m"]
        ),
        b_four_corners_m=cc,
        b_edge_lengths_m=np.linalg.norm(cc - np.roll(cc, 1, 0), axis=1),
        b_four_corner_rms_m=np.sqrt(
            np.mean(np.sum((cc - np.asarray(cal["table_world_m"])) ** 2, axis=1))
        ),
        interpretation="Nearest dense XYZ samples at each physical image corner under the LOCAL surface registration. The model severely shortens the apparent length. Do not extrapolate this alignment to the entire table. b_global uses a different, four-point global transform.",
    )
    meta["feature_matching"] = dict(
        mutual_count=len(matches["match_ok"]),
        on_both_tables=int(matches["match_on_table"].sum()),
        supported_count=int(matches["match_ok"].sum()),
        correct_corner_cosine=reg["feature_check"]["correct_corner_cosine"],
        count_used_for_registration=0,
        filter="Diagnostic only, computed after registration. Keep old patch test fields to audit proposed feature matches. No token contributes to registration. match_ok only denotes proximity within one B token on the table; it does not establish point identity.",
        supported_indices=np.flatnonzero(matches["match_ok"]),
        corner_note="One manually identified corner and two incident edge lines supply independent physical support. The corner is not itself a mutual nearest token.",
    )
    meta["feature_matching"].update(
        supported_cosines=matches["match_cos"][matches["match_ok"]],
        supported_distances_after_alignment_m=out["match_error_m"][matches["match_ok"]],
        candidate_uv_rule="Normalized image coordinates are patch centres, (column+0.5,row+0.5)/16. XYZ uses the nearest dense pixel. Distances are not calibrated landmark errors.",
    )
    meta["iterations"] = hist
    meta["interpretation"] = (
        "Conditional near-left tabletop registration, not full-scene calibration. One isotropic similarity per unmodified local camera cloud. The effective frusta refer to these model reconstructions, not the physical lens. The independent B four-corner fit is saved in b_global. Do not triangulate the moving player or ball."
    )
    meta["fitting"] = (
        "Near-edge scale and plane normal initialization. A assumes a 20 mm stripe and B uses the known table width. Freeze scale to prevent shrinkage. Robust soft-L1 point-to-line, point-to-plane and corner residuals, six point-to-plane ICP updates within 60 mm. No encoder token or feature match enters the solver. No ground truth for the local reconstruction or the ball."
    )
    serial = json.dumps(meta, indent=2, default=lambda v: v.tolist(), allow_nan=False)
    (D / "geomfusion.json").write_text(serial, encoding="utf8")
    np.savez_compressed(
        D / "geomfusion.npz",
        **{
            k: (v.astype(np.float32) if v.dtype == np.float64 else v)
            for k, v in out.items()
        },
    )
    print(serial)


if __name__ == "__main__":
    main()
