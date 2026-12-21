"""Structured sensitivity study. Ranges are conditional scenarios, not confidence intervals."""

from solver import *
import json
from scipy.stats import qmc


def vals(c):
    K, R, t = c
    ctr = -R.T @ t
    x = np.array([-0.30, -1.5, 0.67])
    J = (proj(c, x + np.eye(3) * 1e-6) - proj(c, x)) / 1e-6
    return np.r_[
        K[0, 0],
        *ctr,
        np.linalg.norm(ctr),
        np.rad2deg(np.arcsin(ctr[2] / np.linalg.norm(ctr))),
        np.rad2deg(np.arcsin(-R[2, 2])),
        K[0, 0] / t[2],
        *proj(c, x),
        J[0, 0],
        J[1, 1],
        J[2, 1],
        J[1, 1] / J[2, 1],
        *proj(c, np.zeros(3)),
    ]


FIELDS = [
    "fx_px",
    "Cx_m",
    "Cy_m",
    "Cz_m",
    "distance_m",
    "depression_to_origin_deg",
    "pitch_optical_deg",
    "scale_origin_px_m",
    "toss_u",
    "toss_v",
    "du_dx",
    "dv_dy",
    "dv_dz",
    "dy_dz_ratio",
    "origin_u",
    "origin_v",
]


def summary(samples):
    m = np.array([vals(c) for c in samples])
    return dict(zip(FIELDS, np.stack([m.min(0), m.max(0)], axis=1).tolist()))


def pack(filename, cams, **kw):
    k, r, t = zip(*cams)
    np.savez_compressed(D / filename, K=k, R=r, t=t, **kw)


def main():
    data = dict(np.load(D / "stripes.npz"))
    uv = obs(data)
    base, p0, _ = solve(uv)
    results = {
        "baseline": dict(zip(FIELDS, vals(base))),
        "definition": "Min–max among specified scenarios. Not probabilistic bounds. Scale and pitch assume a regulation table. J evaluated at X=-0.30, Y=-1.50, Z=0.67 m. Ratio = (dv/dY)/(dv/dZ).",
        "units": "Pixel centres and metres",
    }
    # Delete spatial intervals to check the effect of correlated HEVC blocks.
    blocks = []
    for i in range(5):
        for region in np.array_split(np.arange(len(uv[i])), 6):
            points = uv.copy()
            points[i] = np.delete(uv[i], region, axis=0)
            blocks.append(solve(points, p0=p0)[0])
    blocks.append(solve(uv, include_center=0, p0=p0)[0])
    results["delete_one_of_six_spatial_blocks_per_line_or_remove_centreline"] = summary(
        blocks
    )
    ppcams = []
    for x in (-95, 0, 288, 305, 575, 670):
        for y in (436, 586, 736):
            ppcams.append(solve(uv, (x, y), p0=p0)[0])
    results["principal_only_cx_minus95_to670_cy436_to736"] = summary(ppcams)
    # Stratified stress test for correlated strip-location shifts and tilt, possible
    # anisotropic screen resampling, uncertain crop origin. No random image jitter.
    design = qmc.Sobol(d=13, seed=25).random_base2(9) * 2 - 1
    cameras = []
    for js in design:
        pp = (287.5 + 382.5 * js[0], 586 + 150 * js[1])
        aspect = 1 + 0.010 * js[2]
        imp = []
        for i, line in enumerate(uv):
            axis = int(i >= 3)
            u = line.copy()
            t = (u[:, 1 - axis] - [570, 305][axis]) / [130, 199][axis]
            u[:, axis] += 0.25 * js[i + 3] + 0.18 * js[i + 8] * t
            imp.append(u)
        cameras.append(solve(imp, pp, aspect, p0=p0)[0])
    pack("sensitivity.npz", cameras, design=design)
    results["combined_inputs"] = {
        "method": "512 deterministic Sobol scenarios.",
        "principal_box_px": [[-95, 670], [436, 736]],
        "fy_fx": [0.99, 1.01],
        "assumed_line_offset_px": [-0.25, 0.25],
        "assumed_line_tilt_at_each_end_px": [-0.18, 0.18],
        "table": "Fixed 1.525 x 2.740 m. Painted stripe nominal width 0.020 m.",
        "limitations": "A digital crop or resampling is possible. Distortion, nonrigidity and unknown absolute dimensions are not identifiable from one planar view.",
    }
    results["combined_range"] = summary(cameras)
    # Individual display-warp stress test, separate from the pinhole ensemble.
    warp = {}
    for scale in [-0.003, 0.003]:
        cp = np.array([305.0, 586.0])

        def distort(x):
            return (
                x
                + (x - cp)
                * np.sum(((x - cp) / 300.0) ** 2, axis=-1, keepdims=True)
                * scale
            )

        undist = []
        for line in uv:
            u = line.copy()
            for _ in range(5):
                u += line - distort(u)
            undist.append(u)
        c, p, e = solve(undist, p0=p0)
        test = [[-0.30, -1.5, 0.67], [0.15, -1.5, 0.4], [0, -1.37, 1.1]]
        warp[str(scale)] = {
            "line_med_abs_px": [float(np.median(abs(a))) for a in e],
            "projection_difference_px": (
                distort(proj(c, test)) - proj(base, test)
            ).tolist(),
        }
    results["radial_test"] = {
        "model": "uv = q + k (q-c) |q-c|²/300². c=(305,586). Evaluated separately, not applied in camera.py.",
        "probes_xyz_m": test,
        "results": warp,
    }
    (D / "bounds.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("baseline", results["baseline"])
    print("combined", results["combined_range"])


if __name__ == "__main__":
    main()
