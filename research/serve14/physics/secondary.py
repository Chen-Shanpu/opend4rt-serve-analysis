"""Check if the observed ball width or temporal re-queries can rescue radial depth.
This script is diagnostic only and does not change the pre-registered tests.
"""

import json
from pathlib import Path

import check_depth as c
import cv2
import numpy as np


def widths():
    uv = np.load(c.D4 / "motion_e.npz")["uv"]
    geom, _ = c.geometry(uv)
    V = np.polyfit(c.N[c.A], uv[c.A], 2)
    R = np.loadtxt(c.BASE / "raw.txt")[2:-1]
    assert np.array_equal(R[:, 0], c.FR)
    assert np.max(np.abs(uv[c.A] - R[c.A, 3:5])) < 0.01

    def diameter(i):
        # Diameter normal to the motion. The input ellipse uses
        # [(dx/sx)^2 + 2rho dx dy/(sx sy) + (dy/sy)^2] = 1.
        n = c.N[i]
        v = V[1] + 2 * n * V[0]
        v = v / np.linalg.norm(v)
        norm = np.array([-v[1], v[0]])
        sx, sy, rho = R[i, 5:8]
        S = np.array([[1 / sx**2, rho / sx / sy], [rho / sx / sy, 1 / sy**2]])
        diam = 2 * np.sqrt(norm @ np.linalg.inv(S) @ norm)
        a = np.linspace(-8, 8, 321, dtype=np.float32)
        U = R[i, 3:5] + norm * a[:, None]
        snap = cv2.imread(str(c.BASE / f"frames/{c.FR[i]:03d}.png"), 0)
        I = cv2.remap(
            snap.astype("float32"),
            U[:, 0].astype("float32"),
            U[:, 1].astype("float32"),
            cv2.INTER_CUBIC,
        ).ravel()

        def cross(y, threshold=0.5):
            vmax = np.median(y[:16])
            vmin = np.median(y[-45:])
            target = vmin + (vmax - vmin) * threshold
            p = np.where(y <= target)[0][0]
            return 0.05 * (p + (y[p] - target) / (y[p - 1] - y[p]))

        return np.r_[
            diam,
            2 * sx,
            2 * sy,
            *[cross(I[160::-1], t) + cross(I[160:], t) for t in [0.4, 0.5, 0.6]],
        ]

    ds = np.stack([diameter(i) for i in c.A])
    n = c.N[c.A]
    coef = np.polyfit(n, ds, 1)
    noise = np.std(ds - (n[:, None] * coef[0] + coef[1]), axis=0)
    D = geom["central_range_m"]
    expect = c.K[0, 0] * 0.04 / D
    diff = expect - c.K[0, 0] * 0.04 / (D + 0.04)
    return {
        "frames": c.FR[c.A],
        "descriptions": [
            "normal width of fitted ellipse",
            "2*sx",
            "2*sy",
            "perpendicular contrast at 40%",
            "perpendicular contrast at 50%",
            "perpendicular contrast at 60%",
        ],
        "measured_widths_px": ds,
        "median_px": np.median(ds, 0),
        "linear_slope_px_per_step": coef[0],
        "detrended_rms_px": noise,
        "approximate_range_m": D,
        "projected_diameter_px": expect,
        "change_for_40mm_range_px": diff,
        "scatter_to_signal_ratio": noise / diff,
    }


def secondary(tag):
    data = c.load(tag)
    geom, rays = c.geometry(data["observed_uv"])
    f = c.metric_fit(data["xyz_F17"], rays, geom, c.A)
    n = c.N[c.A]
    geom["apparent_peak_n"] - c.RELEASE
    y = f["radial_m"][c.A]
    v = np.polyfit(n, y, 2)
    # Test how much the linear term changes on allowing a quadratic term.
    # Gravity has no horizontal component. Do not use a free quadratic to
    # correct the metric output: this test only detects sign instability.
    rate = v[1] + 2 * v[0] * geom["apparent_peak_n"]
    d = np.load(c.D4 / "model" / f"{tag}_temporal.npz")
    ids = data["query_index"]
    count = len(ids)
    xyz = d["track_xyz_3d"][ids, :count].astype(float)
    err = c.norm(
        c.native(d["track_uv_2d"][ids, :count], d["box"])
        - data["observed_uv"][:, None, :],
        axis=-1,
    )
    vis = d["track_visibility"][ids, :count] > 0
    accepted = vis & (err <= c.RADIUS_PX) & c.CLEAR[None, :]
    counts = accepted[c.A].sum(axis=1)
    aggregate = None
    if np.min(counts) > 0:
        med = data["xyz_F17"].copy()
        for i in c.A:
            med[i] = np.median(xyz[i, accepted[i]], axis=0)
        u = c.metric_fit(med, rays, geom, c.A)
        aggregate = {
            "xyz": med[c.A],
            "reproj_px": u["raw_reprojection_rmse_px"],
            "radial_rms_m": u["radial_rmse_m"],
            "radial_disp_m": u["radial_displacement_m"],
            "acc_error_mps2": u["acc_error_mps2"],
        }
    return {
        "expected_gravitational_depth_acceleration_mps2": geom["gravity_cam"][2],
        "actual_depth_acceleration_mps2": f["accel_cam_mps2"][2],
        "observed_radial_m": y,
        "apparent_radial_slope_m_per_s": f["radial_mps"],
        "slope_m_per_s_with_quadratic_term": rate / geom["step_s"],
        "symmetric_slope_m_per_s": {
            k: (y[n == k][0] - y[n == -k][0]) / (2 * k * geom["step_s"])
            for k in [2, 3, 4]
        },
        "count_visible_and_within_radius": counts,
        "median_visible_within_radius": aggregate,
    }


if __name__ == "__main__":
    output = {
        "diameter": widths(),
        "crops": {tag: secondary(tag) for tag in c.CROPS},
        "limits": "The width estimate is only diagnostic. The fitted bright contour depends on blur, camera processing and background contrast. Median temporal aggregation is omitted if a target has no visible prediction within one measured radius.",
    }
    (Path(__file__).parent / "secondary.json").write_text(
        json.dumps(output, indent=2, default=c.serial, allow_nan=False),
        encoding="utf-8",
    )
    stats = output["diameter"]
    print(
        "normal width median and scatter",
        stats["median_px"][0],
        stats["detrended_rms_px"][0],
        "expected diameter difference",
        stats["change_for_40mm_range_px"],
    )
    for k, v in output["crops"].items():
        print(
            k,
            "a_Z",
            v["actual_depth_acceleration_mps2"],
            "radial slope with quadratic adjustment",
            v["slope_m_per_s_with_quadratic_term"],
        )
