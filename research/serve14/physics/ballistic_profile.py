"""Conditional ballistic scale-free lower-angle profile for calibrated single-camera observations.
The coordinate origin is the optical centre. All lengths are divided by the
optical depth at F17. This eliminates the arbitrary overall metric scale.
No output should be interpreted as a uniquely measured true 3D angle.
"""

import json
from pathlib import Path

import check_depth as cd
import numpy as np
from scipy.optimize import least_squares, minimize_scalar


def condition(uv, mask, release):
    geom, rays = cd.geometry(uv)
    r = cd.project_cam(rays)
    lateral = cd.R @ geom["lateral_direction"]
    radial = cd.R @ geom["view_direction"]
    vertical = cd.R @ cd.Z
    # Work in focal-plane pixels, but retain exact projective division.
    f = cd.K[0, 0]

    def path(a, steps):
        x, y, side, slope, zspeed, gravity = a
        n = np.asarray(steps).reshape(-1, 1)
        origin = np.array([x, y, f])
        return (
            origin
            + n * (side * lateral + slope * radial + zspeed * vertical)
            - 0.5 * n * n * gravity * vertical
        )

    def lift(p, slope):
        return np.insert(p, 3, slope)

    def err(x):
        return (cd.project_cam(path(x, cd.N)) - r)[mask].ravel()

    guess = np.r_[f * rays[cd.F17, :2], 2.45, 0.0, -0.16, 1.65]
    best = least_squares(err, guess, x_scale="jac", jac="cs", ftol=1.e-13, xtol=1.e-13, gtol=1.e-12)

    def out(slope):
        a = least_squares(
            lambda z: err(lift(z, slope)), np.delete(guess, 3), x_scale="jac", jac="cs", ftol=1.e-13, xtol=1.e-13, gtol=1.e-12
        )
        x = lift(a.x, slope)
        peak = x[4] / x[5]
        p0, pa = path(x, [release, peak])
        disp = (pa - p0) @ cd.R
        angle = np.degrees(np.arctan2(np.linalg.norm(disp[:2]), disp[2]))
        E = np.linalg.norm(cd.project_cam(path(x, cd.N)) - r, axis=1)
        return {
            "normalized_camera_parameters": x / f,
            "trajectory_xyz_over_F17_depth": path(x, cd.N) @ cd.R / f,
            "radial_over_lateral": slope / x[2],
            "peak_n": peak,
            "angle_deg": angle,
            "errors_px": E,
            "rms_px": cd.rms(E[mask]),
            "clear_rms_px": cd.rms(E[cd.A]),
            "outer_rms_px": cd.rms(E[np.logical_not(cd.CLEAR)]),
        }

    # A search width much larger than the observed sideways motion.
    edge = 10 * abs(best.x[2])
    low = minimize_scalar(
        lambda z: out(z)["angle_deg"], bounds=(-edge, edge), method="bounded"
    )
    minimum = out(low.x)
    return {
        "frames": cd.FR[mask],
        "release_n": release,
        "minimum_profile": minimum,
        "best_residual": out(best.x[3]),
        "radial_perturbations": [
            out(ratio * minimum["normalized_camera_parameters"][2] * f)
            for ratio in [-1.0, 1.0]
        ],
    }


def main():
    uv = np.load(cd.D4 / "motion_e.npz")["uv"][: len(cd.FR)]
    roots = {
        "note": "Angles profiled only on the least-squares ballistic family. Vary normalized horizontal radial velocity and refit all other unknowns. Scale cancels. This diagnostic assumes gravity-only flight; it is neither a distribution nor a formal confidence bound.",
        "model": "p_camera(n)=(x0,y0,1) + n(v_lat L+v_rad D+v_z H) - 0.5 n^2 a H, with L,D,H unit directions expressed in F17 camera coordinates.",
        "nominal": condition(uv, cd.CLEAR, cd.RELEASE),
        "threshold_centroid": condition(cd.RAW, cd.CLEAR, cd.RELEASE),
        "timing": [condition(uv, cd.CLEAR, n) for n in (-9, -7)],
        "all_obs": condition(uv, np.ones(len(uv), bool), cd.RELEASE),
        "late_points": condition(uv, cd.FR >= 14, cd.RELEASE),
    }
    for name in ["nominal", "threshold_centroid", "late_points", "all_obs"]:
        v = roots[name]
        print(name, "minimum and best, then two radial perturbations")
        for r in [v["minimum_profile"], v["best_residual"]] + v["radial_perturbations"]:
            print(
                np.round(
                    [
                        r["angle_deg"],
                        r["rms_px"],
                        r["radial_over_lateral"],
                        r["peak_n"],
                    ],
                    4,
                )
            )
    (Path(__file__).resolve().parent / "profile.json").write_text(
        json.dumps(roots, default=cd.serial, indent=2, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
