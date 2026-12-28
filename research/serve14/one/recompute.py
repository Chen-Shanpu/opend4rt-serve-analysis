"""单机位 14 点轨迹复算。安装 numpy、scipy 后运行 python recompute.py。
同目录 input.json 是唯一输入。每次运行更新 result.json、trajectory.csv、flight.csv。
像素原点位于左上角，帧号从 0 起，时间用相对 F17 的动作步表示。
拟合假定相机光心固定，球在竖直重力下自由飞行，忽略空气阻力。
输出以离手为原点、上升高度为 1，坐标和模型点云单位相互独立。
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent


def project(p, K):
    a = np.asarray(p) @ K.T
    return a[..., :2] / a[..., 2:]


def write_csv(name, header, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    src = json.loads((ROOT / "input.json").read_text(encoding="utf-8"))
    rows = src["observations"]
    fr = np.array([row["frame"] for row in rows])
    n = np.array([row["step"] for row in rows], dtype=float)
    uv = np.array([row["uv_px"] for row in rows], dtype=float)
    H = np.array([row["to_reference"] for row in rows])
    K = np.array(src["reference_K"])
    R = np.array(src["world_to_reference_R"])
    release = float(src["release_step"])
    assert len(fr) == 14 and len(np.unique(fr)) == 14 and np.all(np.diff(n) > 0)
    assert fr[n == 0].item() == src["reference_frame"]

    def warp(points, matrices):
        h = np.einsum("nij,nj->ni", matrices, np.c_[points, np.ones(len(points))])
        return h[:, :2] / h[:, 2:]

    target = warp(uv, H)
    up = R[:, 2]

    # 光心为原点。以 F17 球心光轴深度为 1 消去单机位绝对尺度。
    # 未知量为起始横纵坐标、三个自由速度分量和竖直加速度大小。
    def camera(x, t):
        t = np.asarray(t)[..., None]
        return np.r_[x[:2], 1.0] + t * x[2:5] - 0.5 * t * t * x[5] * up

    def residual(x):
        return (project(camera(x, n), K) - target).ravel()

    # 全部 14 点共同生成初始值，拟合对所有像素赋相同权重。
    rays = np.c_[target, np.ones(len(fr))] @ np.linalg.inv(K).T
    a, b, c = np.polyfit(n, rays, 2)
    sol = least_squares(
        residual,
        np.r_[c[:2], b, -2 * a @ up],
        jac="cs",
        x_scale="jac",
        ftol=1e-13,
        xtol=1e-13,
        gtol=1e-12,
    )
    x = sol.x
    if not sol.success or x[5] <= 0 or np.min(camera(x, n)[:, 2]) <= 0:
        raise ValueError("轨迹求解失败，请核对输入和相机标定")
    peak = float(x[2:5] @ up / x[5])
    start = camera(x, release)
    delta = (camera(x, peak) - start) @ R
    angle = float(np.degrees(np.arctan2(np.linalg.norm(delta[:2]), delta[2])))
    assert release < peak < n[-1] and delta[2] > 0

    # 水平基底仅用于转换输出坐标，不参与拟合和角度计算。
    forward = np.asarray(src["output_forward_world"])
    basis = np.column_stack((np.cross(forward, [0, 0, 1]), forward, [0, 0, 1]))
    assert np.allclose(basis.T @ basis, np.eye(3))

    def xyz(t):
        return (camera(x, t) - start) @ R @ basis / delta[2]

    pred = project(camera(x, n), K)
    source = warp(pred, np.linalg.inv(H))
    err = np.linalg.norm(pred - target, axis=1)
    source_err = np.linalg.norm(source - uv, axis=1)
    result = {
        "observations": len(fr),
        "angle_deg": angle,
        "angle_definition": "离手至最高点的三维连线与世界竖直向上的夹角。单机位纵深分量约束较弱，该角度取决于球心定位、离手时刻和自由飞行模型。",
        "coordinates": "离手为原点，上升高度为 1。X 横向，Y 沿水平视线远离相机，Z 竖直向上。坐标无量纲，与 OpenD4RT 点云单位独立。",
        "release_step": release,
        "apex_step": peak,
        "release_xyz": xyz(release).tolist(),
        "apex_xyz": xyz(peak).tolist(),
        "release_uv_F17_px": project(start, K).tolist(),
        "apex_uv_F17_px": project(camera(x, peak), K).tolist(),
        "reprojection_rmse_F17_px": float(np.sqrt(np.mean(err**2))),
        "camera_parameters_F17_depth_units": {
            "position_at_zero": [*x[:2], 1.0],
            "velocity_per_step": x[2:5].tolist(),
            "downward_acceleration_per_step2": float(x[5]),
        },
    }
    write_csv(
        "trajectory.csv",
        [
            "frame",
            "step",
            "u_raw_px",
            "v_raw_px",
            "u_registered_F17_px",
            "v_registered_F17_px",
            "u_fit_F17_px",
            "v_fit_F17_px",
            "error_F17_px",
            "u_fit_raw_px",
            "v_fit_raw_px",
            "error_raw_px",
            "X",
            "Y",
            "Z",
        ],
        (
            [
                int(fr[i]),
                n[i],
                *uv[i],
                *target[i],
                *pred[i],
                err[i],
                *source[i],
                source_err[i],
                *xyz(n[i]),
            ]
            for i in range(len(fr))
        ),
    )
    t = np.unique(np.r_[np.linspace(release, n[-1], 321), n, peak])
    write_csv(
        "flight.csv",
        ["step", "X", "Y", "Z", "u_fit_F17_px", "v_fit_F17_px"],
        np.c_[t, xyz(t), project(camera(x, t), K)],
    )
    (ROOT / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"14 点拟合角 {angle:.2f}°，F17 重投影均方根误差 {result['reprojection_rmse_F17_px']:.3f} 像素"
    )
    return result


if __name__ == "__main__":
    main()
