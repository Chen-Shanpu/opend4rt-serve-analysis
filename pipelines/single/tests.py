import numpy as np, json, csv
from pathlib import Path
from scipy.optimize import least_squares

D = Path(__file__).resolve().parent
sol = json.loads((D / "solution.json").read_text(encoding="utf8"))
hm = json.loads((D / "hand/hand.json").read_text(encoding="utf8"))
cal = D / "calib"
camera = json.loads((cal / "camera.json").read_text(encoding="utf8"))
ca = [np.array(camera[k]) for k in ("K", "R", "t")]
t = np.array(sol["ticks"])
mask = ~np.array(sol["held"])
x = np.array(sol["uv"])


def fit(camera=ca, rt=sol["release_tick"], slope=0.0, keep=mask):
    K, R, b = camera

    def pos(p, n):
        z, x0, vx, vz, ax, az = p
        return np.stack(
            [
                z + n * (vx + 0.5 * ax * n),
                -1.37 + slope * n,
                x0 + n * (vz + 0.5 * az * n),
            ],
            -1,
        )

    def residual(p):
        q = (pos(p, t) @ R.T + b) @ K.T
        return q[:, :2] / q[:, 2:3] - x

    p = least_squares(
        lambda p: residual(p)[keep].ravel(),
        sol["parameters"],
        loss="soft_l1",
        f_scale=0.45,
    ).x
    peak = -p[3] / p[-1]
    dx, dy, dz = pos(p, peak) - pos(p, rt)
    return [
        float(np.degrees(np.arctan2(np.hypot(dx, dy), dz))),
        float(np.sqrt(np.mean(np.sum(residual(p)[~mask] ** 2, 1)))),
        100 * float(dy),
    ]


def run():
    report = []

    def save(name, rows):
        res = np.array(rows)
        print(
            name,
            "N=",
            len(rows),
            "angle min, 5%, med, 95%, max",
            np.percentile(res[:, 0], [0, 5, 50, 95, 100]).round(4),
        )
        for j, row in enumerate(rows):
            report.append([name, j, *row])

    print("original", fit())
    save(
        "leave_one_training_point_out",
        [fit(keep=mask & (np.arange(len(t)) != j)) for j in np.nonzero(mask)[0]],
    )
    v = np.load(cal / "sensitivity.npz")
    save(
        "camera_perturbation",
        [fit([k, r, b]) for k, r, b in zip(v["K"], v["R"], v["t"])],
    )
    save("palm_fit_no_drift", [fit(rt=hm["fit"]["tR"] + 2)])
    save(
        "palm_edge_sweep",
        [fit(rt=u["tR_drift"][2] + 2) for u in hm["threshold_summary"]],
    )
    save(
        "different_depth_scenarios",
        [fit(slope=s) for s in [-0.01, -0.005, 0, 0.005, 0.01]],
    )
    out = D / "sensitivity.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as file:
        wr = csv.writer(file)
        wr.writerow(
            ["scenario", "index", "angle_deg", "held_rms_px", "depth_change_cm"]
        )
        wr.writerows(report)
    print(report[-5:])


if __name__ == "__main__":
    run()
