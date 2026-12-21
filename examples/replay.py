"""用小型观测表复算两次抛球。长度用米，时间用独立动作步，图像坐标用像素。"""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

GRAVITY = np.array([0.0, 0.0, -9.80665])


def load_case(name):
    path = Path(__file__).with_name(name + ".json")
    return json.loads(path.read_text(encoding="utf-8"))


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def chord(start, apex):
    """离手球心至最高点连线与向上竖直线的夹角。"""
    delta = np.asarray(apex) - np.asarray(start)
    if not np.all(np.isfinite(delta)) or delta[2] <= 0:
        raise ValueError("最高点应高于离手点")
    horizontal = np.linalg.norm(delta[:2])
    return dict(
        horizontal_m=horizontal,
        rise_m=delta[2],
        angle_deg=np.degrees(np.arctan2(horizontal, delta[2])),
    )


class Camera:
    def __init__(self, spec):
        self.K, self.R, self.t = (np.asarray(spec[k]) for k in ("K", "R", "t"))
        self.center = -self.R.T @ self.t

    def project(self, xyz):
        p = (xyz @ self.R.T + self.t) @ self.K.T
        return p[:, :2] / p[:, 2:]

    def rays(self, uv):
        return np.linalg.solve(self.K, np.c_[uv, np.ones(len(uv))].T).T


def release_step(data, time):
    # 掌缘与球心的距离先随手姿线性变化，分离后增加一个二次项。
    frames = sorted(data["palm_v"], key=int)
    distance = [np.median(data["palm_v"][f]) - data["ball_uv"][f][1] for f in frames]
    steps = np.array(
        [
            data["palm_step_at_frame_93"] if f == "93" else time[f] - time["99"]
            for f in frames
        ]
    )

    def residual(split):
        design = np.column_stack(
            (np.ones(len(steps)), steps, np.maximum(steps - split, 0) ** 2)
        )
        fit = np.linalg.lstsq(design, distance, rcond=None)[0]
        return np.mean(np.square(design @ fit - distance))

    fit = minimize_scalar(
        residual, bounds=(min(steps), 0), method="bounded", options={"xatol": 1e-8}
    )
    if not fit.success:
        raise ValueError("无法求取球掌分离时刻")
    return fit.x + time["99"]


def single(data):
    """单机位。从掌缘推断离手时刻，沿台面端线所在竖直平面拟合。"""
    cam = Camera(data["camera"])
    y = data["plane_y_m"]
    # 第 93 帧只提供接触基线。按球心横向步长识别录屏跳帧。
    frames = sorted((f for f in data["ball_uv"] if int(f) >= 96), key=int)
    uv = np.array([data["ball_uv"][f] for f in frames])
    dx = np.diff(uv[:, 0])
    if np.any(dx <= 0):
        raise ValueError("本例要求球心横坐标逐步增大")
    steps = np.r_[0, np.cumsum(np.rint(dx / np.median(dx)))]
    start = release_step(data, dict(zip(frames, steps)))
    train = ~np.isin(np.array(frames, dtype=int), data["holdout_frames"])

    def basis(s):
        return np.column_stack((np.ones_like(s), s, 0.5 * s**2))

    def path(s, coefficients):
        x, z = (basis(s) @ coefficients.reshape(3, 2)).T
        return np.column_stack((x, np.full_like(x, y), z))

    # 射线与竖直平面的交点只用于初始化，最终优化以像素为单位。
    rays = cam.rays(uv[train]) @ cam.R
    points = cam.center + rays * ((y - cam.center[1]) / rays[:, 1:2])
    initial = np.linalg.lstsq(basis(steps[train]), points[:, [0, 2]], rcond=None)[0]

    def pixels(beta):
        return (cam.project(path(steps[train], beta)) - uv[train]).ravel()

    fit = least_squares(pixels, initial.ravel(), loss="soft_l1", f_scale=0.45)
    if not fit.success or fit.x[5] >= 0:
        raise ValueError("拟合未得到开口向下的轨迹")
    peak = -fit.x[3] / fit.x[5]
    endpoints = path(np.array([start, peak]), fit.x)
    error = np.linalg.norm(cam.project(path(steps, fit.x)) - uv, axis=1)
    return dict(
        **chord(*endpoints),
        release_step=start,
        peak_step=peak,
        train_px=rms(error[train]),
        holdout_px=rms(error[~train]),
    )


def choose_crop(routes, steps, gravity_z):
    """按前 11 个球心判断相机深度轴的重力方向能否给出正尺度。"""
    accepted = []
    for name, raw in routes.items():
        acceleration = 2 * np.polyfit(steps[:11], np.asarray(raw)[:11, 2], 2)[0]
        if acceleration * gravity_z > 0:
            accepted.append(name)
    if len(accepted) != 1:
        raise ValueError("无法按深度曲率唯一选择裁剪")
    return accepted[0]


def dual(data):
    """双机位。近景提供离手约束，全景提供原始网络轨迹和球心射线。"""
    cam = Camera(data["camera"])
    near = data["near"]
    axes = np.asarray(near["r_world_to_camera"])[:2]
    scale = np.median(near["scale_reference_radii_px"]) / 0.020
    offset = (np.asarray(near["ball_uv"]) - near["corner_uv"]) / scale
    cue = axes @ near["origin_xyz_m"] + offset
    gap_mean, gap_sd = data["gap_prior_steps"]
    y_mean, y_sd = data["release_y_prior_m"]

    uv = np.asarray(data["ball_uv"])
    rays = cam.rays(uv)[:, :2]
    # 全景以第 6 个独立曝光为时间原点，最后两个球心只用于回投检查。
    steps = np.arange(len(uv)) - 5
    train = np.arange(11)
    gravity_cam = cam.R @ GRAVITY
    crop = choose_crop(data["raw_xyz"], steps, gravity_cam[2])
    raw = np.asarray(data["raw_xyz"][crop])

    def solve(idx):
        # 水平图像轴和竖直图像轴共享一个尺度，光轴单独校正。
        coeff = np.polyfit(steps[idx], raw[idx], 2)
        acc = 2 * coeff[0]
        xy = (gravity_cam[:2] @ acc[:2]) / (acc[:2] @ acc[:2])
        factors = np.array([xy, xy, gravity_cam[2] / acc[2]])
        if not np.all(np.isfinite(factors)) or np.any(factors <= 0):
            raise ValueError("运动尺度须为正")
        delta = (raw - coeff[2]) * factors

        # 设单位深度下的轨迹为 [ox, oy, 1] + h * delta，其中 h = dt² / 深度。
        # 每条球心射线给出 x、y 两个线性方程。
        design = np.empty((len(steps), 2, 3))
        design[:, :, 0] = delta[:, :2] - rays * delta[:, 2:]
        design[:, :, 1:] = np.eye(2)
        h, ox, oy = np.linalg.lstsq(
            design[idx].reshape(-1, 3), rays[idx].ravel(), rcond=None
        )[0]
        if h <= 0:
            raise ValueError("时间尺度须为正")
        origin = np.array([ox, oy, 1.0]) @ cam.R
        linear = delta[idx] @ cam.R - 0.5 * steps[idx, None] ** 2 * GRAVITY
        velocity, intercept = np.polyfit(steps[idx], linear, 1)

        def world(s, depth):
            s = np.asarray(s)[..., None]
            curve = intercept + velocity * s + 0.5 * GRAVITY * s**2
            return cam.center + depth * (origin + h * curve)

        def residual(params):
            depth, gap = params
            release = world(steps[0] - gap, depth)
            return np.r_[
                (axes @ release - cue) / near["sigma_m"],
                (gap - gap_mean) / gap_sd,
                (release[1] - y_mean) / y_sd,
            ]

        optimum = least_squares(
            residual, [33.0, 4.0], bounds=([30.0, 1.0], [37.0, 7.0])
        )
        if not optimum.success:
            raise ValueError("无法确定两镜头的时间间隔与深度")
        depth, gap = optimum.x
        start = world(steps[0] - gap, depth)
        apex = world(-velocity[2] / GRAVITY[2], depth)
        error = np.linalg.norm(cam.project(world(steps, depth)) - uv, axis=1)
        return start, apex, error, gap, np.sqrt(depth * h)

    start, apex, errors, gap, dt = solve(train)
    # 固定输入和裁剪选择，逐次留出一帧，重算尺度、轨迹和跨镜头约束。
    held = [solve(train[train != i])[2][i] for i in train]
    return dict(
        **chord(start, apex),
        crop=crop,
        gap_steps=gap,
        interval_s=dt,
        train_px=rms(errors[train]),
        holdout_px=rms(errors[11:]),
        loo_px=rms(held),
        near_error_px=scale * np.linalg.norm(axes @ start - cue),
    )


def main():
    for label, name, compute in [
        ("单机位", "single", single),
        ("双机位", "dual", dual),
    ]:
        result = compute(load_case(name))
        print(
            f"{label}  {result['angle_deg']:.2f}°  "
            f"水平 {100 * result['horizontal_m']:.2f} cm  上升 {100 * result['rise_m']:.2f} cm"
        )
        print(
            f"  回投 RMS  拟合 {result['train_px']:.3f} px  留出 {result['holdout_px']:.3f} px"
        )
        if name == "dual":
            print(
                f"  裁剪 {result['crop']}  逐一留出 {result['loo_px']:.3f} px  "
                f"近景离手偏差 {result['near_error_px']:.2f} px"
            )


if __name__ == "__main__":
    main()
