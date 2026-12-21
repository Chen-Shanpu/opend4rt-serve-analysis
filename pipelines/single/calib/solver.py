from profiles import *
from scipy.spatial.transform import Rotation as Rot

X = 0.7625
Y = 1.37
Z = 0.1525
CORNERS = np.array([[-X, -Y, 0], [X, -Y, 0], [X, Y, 0], [-X, Y, 0]])
NET = np.array([[-X - Z, 0, Z], [X + Z, 0, Z]])
NAMES = ("left", "right", "centre", "far", "near")


def calib(p, cp=(305, 586), aspect=1):
    u0, v0, s, rho, theta, roll, yaw = p
    f = s / rho
    # Rotate about world Z, then pitch camera looking down from near side, then roll.
    R = (
        Rot.from_euler("z", roll).as_matrix()
        @ Rot.from_euler("x", np.pi / 2 + theta).as_matrix()
        @ Rot.from_euler("z", yaw).as_matrix()
    )
    K = np.array([[f, 0, cp[0]], [0, f * aspect, cp[1]], [0, 0, 1]])
    t = np.array([(u0 - cp[0]) / s, (v0 - cp[1]) / (s * aspect), 1 / rho])
    return K, R, t


def proj(crt, points):
    K, R, t = crt
    h = (points @ R.T + t) @ K.T
    return h[..., :2] / h[..., 2, None]


def obs(data):
    out = []
    for key in NAMES:
        a = good(key, data[key])[:, :2]
        out.append(a if key in ("near", "far") else a[:, ::-1])
    return out


def refseg(j=0.010, h=0.010):
    x = X - j
    y = Y - h
    return np.array(
        [
            [[-x, -Y, 0], [-x, Y, 0]],
            [[x, -Y, 0], [x, Y, 0]],
            [[0, -Y, 0], [0, Y, 0]],
            [[-X, y, 0], [X, y, 0]],
            [[-X, -y, 0], [X, -y, 0]],
        ]
    )


def errors(uv, S):
    points, ends = S.transpose(1, 0, 2)
    d = ends - points
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    a = d[:, ::-1] * [-1.0, 1.0]
    return [(p - pt) @ n for p, pt, n in zip(uv, points, a)]


def solve(
    uv, cp=(305.0, 586.0), aspect=1.0, jw=0.010, hw=0.010, include_center=1, p0=None
):
    if p0 is None:
        p0 = [305, 565, 266, 0.019, 0.365, 0.005, 0.0]
    seg = refseg(jw, hw)
    weight = [1.0, 1.0, 0.55 * include_center, 1.0, 1.0]
    factors = [w * np.sqrt(65 / len(p)) for w, p in zip(weight, uv)]

    def res(p):
        ee = errors(uv, proj(calib(p, cp, aspect), seg))
        return np.concatenate([a * e for a, e in zip(factors, ee)])

    fit = least_squares(res, p0, x_scale="jac", loss="soft_l1", f_scale=0.10)
    C = calib(fit.x, cp, aspect)
    ee = errors(uv, proj(C, seg))
    return C, fit.x, ee


if __name__ == "__main__":
    data = dict(np.load(D / "stripes.npz"))
    inputs = obs(data)
    for cp in [
        (305.0, 586.0),
        (305.0, 560.0),
        (288.0, 640.0),
        (0.0, 586.0),
        (576.0, 586.0),
        (305.0, 440.0),
        (305.0, 720.0),
    ]:
        C, p, ee = solve(inputs, cp)
        K, R, t = C
        center = -R.T @ t
        print(
            cp,
            "u,v,s,dist,pitch,roll,yaw",
            np.round(np.r_[p[:3], 1 / p[3], np.rad2deg(p[4:])], 5),
            "f",
            round(K[0, 0], 1),
            "center",
            center.round(3),
            "mean abs",
            np.round([np.abs(e).mean() for e in ee], 3),
        )
        if cp == (305.0, 586.0):
            print("K,R,t", K, R, t)
            print("corners net", proj(C, np.vstack((CORNERS, NET))))
            print("px/m", proj(C, np.eye(3)) - proj(C, np.zeros(3)))
