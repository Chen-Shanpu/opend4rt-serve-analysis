"""Calibrate and cross-check a fixed long-lens view of the table."""

from solver import *
import json, hashlib


def gintercept(v, a, reverse=False):
    # Linear 50% crossing, with a monotonic envelope over a narrow support.
    y = np.asarray(v, dtype=float)
    if reverse:
        y = -y
    level = 0.5 * (np.mean(y[:2]) + np.mean(y[-2:]))
    return float(a + np.interp(level, np.maximum.accumulate(y), np.arange(len(y))))


def checks(crt, G, data):
    K, R, t = crt

    def intersect(uv, dim=2, a=0.0):
        q = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K.T) @ R
        c = -R.T @ t
        return c + q * ((a - c[dim]) / q[:, dim])[:, None]

    net = good("net", data["net"])[:, :2]
    netXYZ = intersect(net, 1, 0.0)
    vu = proj(crt, NET)
    residual = net[:, 1] - np.interp(net[:, 0], vu[:, 0], vu[:, 1])
    out = {
        "net": {
            "checking": "Projection of the top cord vs the BRIGHT TAPE CENTRE, a different observable. Caps and sag may offset this.",
            "assumed_height_m": Z,
            "predicted_outer_top_uv": vu.tolist(),
            "n": len(net),
            "median_tape_minus_top_px": float(np.median(residual)),
            "median_apparent_height_m": float(np.median(netXYZ[:, 2])),
        }
    }
    # Width check on the outer sides of the two post housings. Avoid the shiny fasteners.
    post = []
    for k, (x0, n) in enumerate([(57, "netpole_l"), (546, "netpole_r")]):
        y = np.arange(535, 546)
        x = np.array([gintercept(G[i, x0 : x0 + 8], x0, not k) for i in y])
        sb = np.array([NET[k], NET[k] - [0, 0, Z]])
        uv = proj(crt, sb)
        slope = (uv[1, 0] - uv[0, 0]) / (uv[1, 1] - uv[0, 1])
        predicted = np.interp(y, uv[:, 1], uv[:, 0])
        shaft = good(n, data[n])
        post.append(
            dict(
                outer_wall_uv=[float(x.mean()), float(y.mean())],
                offset_from_assumed_outer_wall_px=float(np.median(x - predicted)),
                predicted_vertical_dx_dy=float(slope),
                observed_shaft_dx_dy=float(np.polyfit(shaft[:, 0], shaft[:, 1], 1)[0]),
                observed_vertical_baseline_px=float(np.ptp(shaft[:, 0])),
            )
        )
    out["posts"] = post
    # Assumed front face is aligned with the near edge. Infer its thickness independently at both ends.
    ap = []
    for i, (x0, j) in enumerate([(97, 100), (514, 502)]):
        y = np.arange(707, 716)
        x = np.array([gintercept(G[k, x0 - 4 : x0 + 5], x0 - 4, not i) for k in y])
        bottom = np.array(
            [[j + k, gintercept(G[714:729, j + k], 714)] for k in range(9)]
        )
        thickness = -intersect(bottom, 1, -Y)[:, 2]
        uv = proj(crt, [CORNERS[i], CORNERS[i] - [0, 0, 0.075]])
        ap.append(
            dict(
                apron_bottom_uv=bottom.mean(0).tolist(),
                implied_depth_m=float(np.median(thickness)),
                x_at_y711_px=float(np.median(x)),
                observed_minus_corner_vertical_px=float(
                    np.median(x - np.interp(y, uv[:, 1], uv[:, 0]))
                ),
            )
        )
    out["apron"] = ap
    # Approximate support contact pixels only, determined visually. No unknown leg
    # offsets or aprons are treated as external metric constraints.
    feet = np.array([[168, 870.5], [441, 871.5]])
    xyz = intersect(feet, 2, -0.76)
    out["foot_check"] = {
        "approximate_uv": feet.tolist(),
        "assumed_floor_z_m": -0.76,
        "inferred_contacts_m": xyz.tolist(),
        "assumed_pixel_tolerance_xy": [4, 5],
        "inferred_near_inset_m": (xyz[:, 1] + Y).tolist(),
        "limits": "Shadow and player overlap limit the feet to rough visual cross-checks. Leg spacing is not known.",
    }
    # The maximum contrast ridge on the left support is approximately vertical.
    # Compare its change in x with a projected vertical through the inferred foot.
    vv = proj(crt, [xyz[0], xyz[0] + [0, 0, 0.76]])
    dxdv = (vv[1, 0] - vv[0, 0]) / (vv[1, 1] - vv[0, 1])
    y = np.arange(756, 865)
    centers = []
    for i in y:
        xx = np.arange(174, 187)
        b = G[i, xx]
        b = np.clip(b - np.percentile(b, 20), 0, None)
        if b.sum() > 10:
            centers.append([i, float((xx * b).sum() / b.sum())])
    y, x = np.array(centers).T
    pred = x.mean() + dxdv * (y - y.mean())
    out["left_support_vertical"] = {
        "baseline_px": float(np.ptp(y)),
        "measured_dx_dy": float(np.polyfit(y, x, 1)[0]),
        "predicted_dx_dy": float(dxdv),
        "median_deviation_from_vertical_px": float(np.median(np.abs(pred - x))),
        "limits": "Comparison of an intensity ridge with a model vertical. The ridge is not an exact geometric edge.",
    }
    return out


def overlay(pic, crt, data):
    # Supersampled raster comparison: a single image in registered coordinates.
    # Preserve source / fit / diagnostic overlay separately.
    im = pic[405:899, 32:568]
    big = cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(D / "source100.png"), im)
    lay = np.zeros((*big.shape[:2], 4), np.uint8)
    xy = lambda u: np.round(3 * (np.asarray(u) - [32, 405]) + 1).astype("int32")

    def link(uv, color=(58, 44, 28, 255), step=5):
        a, b = xy(uv)
        delta = b - a
        length = np.linalg.norm(delta)
        n = max(1, int(length / step))
        for j in range(0, n, 2):
            x = tuple(np.rint(a + delta * j / n).astype(int))
            y = tuple(np.rint(a + delta * (j + 1) / n).astype(int))
            cv2.line(lay, x, y, color, 2, cv2.LINE_AA)

    for seg in proj(crt, refseg()):
        link(seg, step=10)
    for uv in proj(crt, CORNERS):
        cv2.circle(lay, xy(uv), 9, (245, 250, 255, 255), 4, cv2.LINE_AA)
        cv2.circle(lay, xy(uv), 9, (52, 39, 25, 255), 2, cv2.LINE_AA)
    for k, line in zip(NAMES, obs(data)):
        for uv in line[::2]:
            cv2.circle(lay, xy(uv), 2, (232, 130, 16, 255), -1, cv2.LINE_AA)
    link(proj(crt, NET), (52, 39, 25, 255), step=17)
    for pt in NET:
        link(proj(crt, [pt, pt - [0, 0, Z]]), (241, 247, 250, 255), step=9)
    for uv in good("net", data["net"])[::3, :2]:
        cv2.circle(lay, xy(uv), 3, (226, 246, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(D / "overlay.png"), lay)
    a = lay[..., 3:4].astype(float) / 255.0
    cv2.imwrite(
        str(D / "reprojection.png"),
        np.uint8(np.round((1 - a) * big + a * lay[..., :3])),
    )


def main():
    allpics = read(83, 130)
    pics = allpics[2:38]
    movement = estimate_drift(allpics, 83)
    np.savetxt(
        D / "drift.csv",
        movement,
        fmt=["%d", "%.7f", "%.5f", "%.5f"],
        delimiter=",",
        header="frame,ecc,dx,dy",
        comments="",
    )
    G = np.median(np.array(list(map(gray, pics))), axis=0)
    data = extract(G)
    np.savez_compressed(D / "stripes.npz", **data)
    uv = obs(data)
    crt, p, ee = solve(uv)
    K, R, t = crt
    assert abs(np.linalg.det(R) - 1) < 1e-10
    xyz = -R.T @ t
    report = checks(crt, G, data)
    overlay(pics[15], crt, data)
    meta = {k: v.tolist() for k, v in zip(("K", "R", "t"), crt)}
    meta.update(
        source="input.mp4",
        sha256=hashlib.sha256(V.read_bytes()).hexdigest(),
        frame_wh=[576, 1280],
        frames_inclusive=[85, 120],
        indexing="zero-based",
        convention="X to the right, Y near to far, Z up. Table centre (0,0,0) metres. Row vectors X_cam = X_world @ R.T + t. Pixel centre top left (0,0).",
        method="36-frame temporal median. Robust photometric strip centre estimation, Gaussian blur + asymmetric shoulder levels. Fit a shared pinhole projection by robust perpendicular point-to-line residuals.",
        assumptions="Rectangular 1.525 x 2.740 m tabletop. Edge stripes centred 10 mm inwards. Square pixels and zero skew. Adopted principal point (305,586) near image of table centreline and vertical centre of active video. No distortion correction.",
        caveats="A single stationary planar target cannot separate principal point, possible crop/resampling, distortion and pose. Consult bounds.json. Field ranges are scenarios, not confidence intervals.",
        camera_center_world_m=xyz.tolist(),
        distance_to_table_center_m=float(np.linalg.norm(xyz)),
        depression_to_origin_deg=float(
            np.rad2deg(np.arcsin(xyz[2] / np.linalg.norm(xyz)))
        ),
        optical_pitch_deg=float(np.rad2deg(np.arcsin(-R[2, 2]))),
        scale_at_center_px_m=float(K[0, 0] / t[2]),
        center_uv=proj(crt, np.zeros(3)).tolist(),
        corners_order=["near left", "near right", "far right", "far left"],
        corners_xyz_m=CORNERS.tolist(),
        corners_uv=proj(crt, CORNERS).tolist(),
        observed_frame_motion=dict(
            reference=100,
            peak_ecc_shift_xy_px=np.max(np.abs(movement[2:38, 2:]), 0).tolist(),
            min_ecc=float(movement[2:38, 1].min()),
            extended_frames_inclusive=[83, 130],
            extended_peak_shift_xy_px=np.max(np.abs(movement[:, 2:]), 0).tolist(),
        ),
        edge_fit={
            k: dict(
                n=len(e),
                median_abs_px=float(np.median(abs(e))),
                p95_abs_px=float(np.percentile(abs(e), 95)),
            )
            for k, e in zip(NAMES, ee)
        },
        line_rms_px=float(np.sqrt(np.mean(np.concatenate(ee) ** 2))),
        heldout=report,
    )
    old = D / "camera.json"
    old.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("rms", meta["line_rms_px"], "drift", meta["observed_frame_motion"])
    print("held-out", report)


if __name__ == "__main__":
    main()
