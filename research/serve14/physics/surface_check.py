"""Measure contrast of the small-crop surface and angle in the calibrated image."""

import json

import check_depth as c
import numpy as np


def projection(uv):
    geom, rays = c.geometry(uv)

    def measure(q, release):
        peak = -q[1, 1] / (2 * q[0, 1])
        lo = c.project_cam(c.at(q, release))
        hi = c.project_cam(c.at(q, peak))
        w = c.K @ (c.R @ c.Z)

        def projected_vertical(at):
            return w[:2] - w[2] * at

        delta = hi - lo

        def angle(axis):
            return float(
                np.degrees(
                    np.arctan2(
                        abs(np.linalg.det(np.stack([axis, delta]))), np.dot(axis, delta)
                    )
                )
            )

        axis = projected_vertical(lo)
        return {
            "release": release,
            "apparent_peak_n": peak,
            "release_uv_F17": lo,
            "peak_uv_F17": hi,
            "projected_vertical_unit": axis / np.linalg.norm(axis),
            "chord_delta_px": delta,
            "screen_up_angle_deg": angle(np.array([0.0, -1.0])),
            "angle_deg": angle(axis),
            "using_peak_vertical_deg": angle(projected_vertical(hi)),
            "using_midpoint_vertical_deg": angle(projected_vertical((lo + hi) / 2)),
        }

    loo = []
    for i in c.A:
        a = c.A[c.A != i]
        loo.append(
            dict(frame=c.FR[i], **measure(np.polyfit(c.N[a], rays[a], 2), c.RELEASE))
        )
    return {
        "nominal": measure(geom["q"], c.RELEASE),
        "timing": [measure(geom["q"], r) for r in (-9, -8.5, -8, -7.5, -7)],
        "loo": loo,
    }


def surface():
    d = np.load(c.D4 / "model" / "s_surface.npz")
    data = c.load("s")
    uv = data["observed_uv"]
    box = d["box"]
    xyz = d["xyz"][data["query_index"]].astype(float)
    d["vis"][data["query_index"]].astype(float)
    assert np.array_equal(d["frames"][data["query_index"]], c.FR)
    assert int(d["frames"][int(d["cam"])]) == 17
    grid = c.native(
        np.stack(
            np.meshgrid(np.linspace(0.0, 1.0, 192), np.linspace(0.0, 1.0, 192)), axis=-1
        ),
        box,
    )
    geom, rays = c.geometry(uv)
    r0 = c.RADIUS_PX
    dist = grid[None, :, :, :] - uv[:, None, None, :]
    rho = np.linalg.norm(dist, axis=3)
    phi = np.arctan2(dist[..., 1], dist[..., 0])
    groups = np.floor((phi + np.pi) * 8 / (2 * np.pi)).astype(int) % 8
    z = xyz[..., 2]
    inner = rho <= 0.5 * r0
    ann = (rho >= 1.5 * r0) & (rho < 2 * r0)

    def med(mask):
        return np.array([np.median(d[m], axis=0) for d, m in zip(xyz, mask)])

    central = med(inner)
    shade = med(ann)
    sectors = np.stack([med(ann & (groups == k))[:, 2] for k in range(8)], axis=1)
    metrics = c.metric_fit(central, rays, geom, c.A)

    def calc_mad(mask):
        return np.array(
            [np.median(abs(d[m] - np.median(d[m]))) for d, m in zip(z, mask)]
        )

    mr = calc_mad(ann)
    mc = calc_mad(inner)
    div = shade[:, 2] - central[:, 2]
    result = {
        "frames": c.FR,
        "observed_uv": uv,
        "inside_radius_px": 0.5 * r0,
        "annulus_px": [1.5 * r0, 2 * r0],
        "core": central,
        "ring": shade,
        "core_mad_z": mc,
        "ring_mad_z": mr,
        "contrast_model": div,
        "sectors_z": sectors,
        "back_count": np.sum(sectors > central[:, 2, None], axis=1),
        "separation": div / np.maximum(1.4826 * (mr + mc), 1e-9),
        "inner_count": inner.sum((1, 2)),
        "ring_count": ann.sum((1, 2)),
        "metric": metrics,
    }

    # Core-radius and ring-width sensitivity using the same source queries.
    result["sensitivity"] = []
    for radius in (0.35, 0.5, 0.65, 0.8):
        core = med(rho <= radius * r0)
        m = c.metric_fit(core, rays, geom, c.A)
        for a, b in [(1.25, 1.75), (1.5, 2), (2, 2.5)]:
            background = med((rho >= a * r0) & (rho < b * r0))
            ahead = background[:, 2] - core[:, 2]
            result["sensitivity"].append(
                {
                    "core_radius_px": radius * r0,
                    "ring_px": [a * r0, b * r0],
                    "fore_count": int((ahead[c.A] > 0).sum()),
                    "contrast": ahead[c.A],
                    "radial_rmse_m": m["radial_rmse_m"],
                    "radial_disp_m": m["radial_displacement_m"],
                    "z_accel_mps2": m["accel_cam_mps2"][2],
                }
            )
    return result


def main():
    uv = np.load(c.D4 / "motion_s.npz")["uv"]
    p = projection(uv)
    r = surface()
    result = {
        "methods": [
            "The projected vertical at pixel p is the normalized direction of (K R Z)[:2] - p*(K R Z)[2].",
            "Fit each F17 ray coordinate as a quadratic of the exposure step, using F14 to F23 without repeats. The tip is the minimum image v. The source-frame and true 3D maxima need not coincide.",
            "The ellipse-shaped bright spot is sampled as a 1.6 px inner disc and a 4.8 to 6.4 px annulus. Positive ring minus core optical depth means the core appears closer than the surrounding annulus. The eight sectors are compared separately. These are correlated model samples, not independent depth sensors.",
        ],
        "clear_frames": c.FR[c.A],
        "projection": p,
        "alternative_projection": projection(c.RAW),
        "surface": r,
    }
    (c.HERE / "surface_check.json").write_text(
        json.dumps(
            result, ensure_ascii=False, indent=2, allow_nan=False, default=c.serial
        ),
        encoding="utf-8",
    )
    print("Projection", p["nominal"])
    print("Sensitivity", [(v["release"], v["angle_deg"]) for v in p["timing"]])
    print("Ring minus core Z", np.round(r["contrast_model"][c.A], 3))
    print("Sectors farther", r["back_count"][c.A])
    print(
        "Sensitivity of raw camera Z acceleration",
        np.round([v["z_accel_mps2"] for v in r["sensitivity"][::3]], 3),
    )


if __name__ == "__main__":
    main()
