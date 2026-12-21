from scene import *
from scipy.ndimage import map_coordinates
from calib.profiles import good


def samples_on_table():
    arr = []
    with np.load(E / "calib/stripes.npz") as inp:
        for key in ("left", "right", "centre", "far", "near"):
            x = good(key, inp[key])[:, :2]
            if key in ("left", "right", "centre"):
                x = x[:, ::-1]
            # Show sampled visible markings, excluding regions hidden in the displayed frame.
            rgb = raw(105)[tuple(np.rint(x).astype("i")[:, ::-1].T)]
            keep = (rgb[:, 0] > 80) & (rgb[:, 2] > 132)
            arr.append(x[keep][::6])
    return np.vstack(arr)


marks2 = samples_on_table()
calibration = json.loads((E / "calib/camera.json").read_text(encoding="utf8"))
stripe_count = sum(row["n"] for row in calibration["edge_fit"].values())
stripe_rms = calibration["line_rms_px"]
sol = json.loads((E / "solution.json").read_text(encoding="utf8"))
hand = json.loads((E / "hand/hand.json").read_text(encoding="utf8"))
Obs = A(sol["uv"])
XYZ = A(sol["xyz"])
F = A(sol["frames"])
ticks = A(sol["ticks"])
held = A(sol["held"])
peak = A(sol["peak"])
p0 = A(sol["release"])
ap = sol["peak_tick"]
tr = sol["release_tick"]


def arc(t):
    t = np.asarray(t)
    x, z, vx, vz, ax, az = sol["parameters"]
    return np.stack(
        [
            x + t * (vx + 0.5 * ax * t),
            np.full(t.shape, sol["depth_Y"]),
            z + t * (vz + 0.5 * az * t),
        ],
        axis=-1,
    )


def plotpoint(im, p, r=11):
    f.dot(im, p, r + 2, white, INK, 2)
    f.dot(im, p, r - 2, BLUE, white, 2)


def marker(im, p, r=17):
    rim(im, p, r)
    f.dot(im, p, 4, white, INK, 1)


def qinit():
    return quad(960, 540, 847)


@cache(None)
def mcloud(j):
    c = colorframe(j).astype("f") / 255
    return point3(M["xyz"][j]).reshape(-1, 3), c.reshape(-1, 3)


def toplane(px, cam, tgt, distance):
    zz = np.concatenate(
        [(px - cam.center) * distance / cam.focal, -np.ones((len(px), 1)) * distance],
        axis=1,
    )
    return zz @ cam.R + cam.eye


def netcloud(im, t, j, cam, fade):
    B = sm(t, 25.18, 27.88)
    p, color0 = mcloud(j)
    if B < 1:
        from3 = toplane(mapuv(uv.reshape(-1, 2), qinit()), cam, None, cam.dist)
        p = mix(from3, p, B)
    s.begin(cam)
    scatter(p, color0, cam, mix(3.31, 2.68, sm(t, 26.6, 29.3)))
    cloud = s.finish()
    if B < 1:
        pre = page()
        show(pre, qinit(), 14)
        cloud = f.fade(pre, cloud, sm(t, 25.14, 26.13))
    im.paste(cloud)


def raw_camera(t):
    a, e, d0, f0, cx, cy = easing(
        t,
        [
            [25, -90, 0, 7, 1445, 960, 530],
            [27.7, -114, 7, 7.6, 1570, 1120, 555],
            [29.27, -117, 9, 7.25, 1540, 1200, 586],
            [31.86, -76, 0, 6.82, 1420, 1225, 557],
            [33.65, -89, -2, 7.0, 1355, 1298, 555],
        ],
    )
    return s.Cam(a, e, d0, [0, 0.2, 0.29], f0, cx, cy)


def rawstage(t):
    im = page()
    cam = raw_camera(t)
    j = round(np.interp(t, [25, 27.61, 28.72, 31.78, 32.83], [14, 14, 3, 21, 14]))
    netcloud(im, t, j, cam, 1)
    a = on(t, 25.51, 29.02, 0.58)
    title(im, [915, 64], "逐点解码与四维重建", a)
    alpha = sm(t, 26.16, 28.53)
    q = quad(364, 511, 583, -15 * alpha)
    if alpha:
        show(im, q, j, alpha)
        tag(im, 369, 884, "第 %03d 帧" % ids[j], alpha)
        u0 = on(t, 27.2, 29.07, 0.48)
        label(im, [363, 951], f"每帧 {w:,} × {h:,} 个查询点", u0, 26, SL)
        if 10 <= j <= 20:
            src = mapuv([d["uv"][j - 10]], q)[0]
            dst = cam(mpoint(T["track_xyz_3d"][j, j - 10]))

            def raymark(tmp):
                marker(tmp, src, 14)
                marker(tmp, dst, 14)
                if t < 28.6:
                    stroke(tmp, [src + [16, 0], dst - [16, 0]], INK, 2, 10)

            layer(im, alpha, raymark)
    title(im, [960, 64], "同一参考相机下的动态点云", on(t, 29.03, 32.62, 0.38))
    b = on(t, 29.03, 32.53, 0.43)
    label(im, [368, 946], "原片与动态点云同步回放", b, 25, SL)
    return im


def samplepts(j, pt):
    grid = (
        ((np.asarray(pt) + 0.5 - box[:2]) * 256 / (box[2:] - box[:2]) - 0.5)
        / 255
        * [w - 1, h - 1]
    )
    v0 = point3(M["xyz"][j])
    return np.stack(
        [map_coordinates(x, grid[:, ::-1].T, order=1) for x in v0.transpose(2, 0, 1)], 1
    )


def rigcam(t):
    a, e, d0, xx, yy, zz, f0, cx, cy = easing(
        t,
        [
            [32.8, -87, 24, 6.8, 0, 0, 0, 2150, 1260, 539],
            [34.5, -107, 29, 6.65, 0, 0, 0, 2070, 1235, 536],
            [36.76, -119, 31, 6.82, 0.03, -0.07, -0.01, 2010, 1224, 526],
            [38.17, -125, 26, 6.6, 0.07, -0.25, 0.03, 2030, 1184, 502],
            [39.56, -118, 20, 5.55, 0.035, -0.63, 0.16, 2070, 1220, 522],
            [40.43, -107, 16, 4.53, 0.025, -0.98, 0.23, 2140, 1255, 536],
            [41.3, -78, 12, 3.87, -0.03, -1.3, 0.315, 2220, 1187, 546],
        ],
    )
    return s.Cam(a, e, d0, [xx, yy, zz], f0, cx, cy)


def inset(t):
    q = quad(364, 511, 583, -15)
    r = sm(t, 33.33, 35.49)
    return mix(q, quad(351, 516, 677, 0), r)


def yregion(t):
    k = sm(t, 38.3, 41.15)
    return mix(box, [130, 486, 373, 729], k), mix(
        inset(t), plane([364, 527], 577, 577), k
    )


def quadline(im, X, Y, t, st=33):
    pts = X
    for k in range(4):
        a = sm(t, st + k * 0.18, st + 0.61 + k * 0.18)
        if a <= 0:
            continue
        b = (k + 1) % 4
        stroke(im, [pts[k], mix(pts[k], pts[b], a)], BLUE, 3)
        dot(im, pts[k], False, 7)


def rigstage(t):
    cam = rigcam(t)
    a = sm(t, 33.4, 35.87)
    b = sm(t, 35.9, 37.34)
    d0 = sm(t, 37.26, 38.21)
    j = (
        14
        if t < 37.28
        else round(np.interp(t, [37.28, 39.03, 40.16, 41.3], [14, 5, 7, 8]))
    )
    if a < 1:
        left = raw_camera(32.83)
        s.begin(cam)
        pts, c = mcloud(14)
        scr = left(pts)
        dist = left.dist - (pts - left.target) @ left.R[2]
        vec = np.c_[(scr - cam.center) * dist[:, None] / cam.focal, -dist]
        loc = vec @ cam.R + cam.eye
        # Move sampled tabletop positions to their calibrated ray-plane intersections.
        gu = uv.reshape(-1, 2)
        o = (gu[:, 1] > 445) & (gu[:, 1] < 697) & (gu[:, 0] > 110) & (gu[:, 0] < 500)
        o &= ~masks(14)[0].ravel()
        from calib.camera import unproject

        loc[o] = mix(loc[o], unproject(gu[o]), a)
        for i in [0, 1]:
            p, C1, m = actor(14, i)
            loc[m.ravel()] = mix(loc[m.ravel()], p, a)
        # Scene background dissolves continuously while the measured tabletop is locked in place.
        scatter(loc, c, cam, mix(2.68, 3.2, a), 1)
        cloud = s.finish()
        s.begin(cam)
        table()
        for i in [0, 1]:
            p, C1, m = actor(14, i)
            scatter(loc[m.ravel()], C1, cam, mix(3.3, 6.91, a))
        im = f.fade(cloud, s.finish(), sm(t, 33.75, 35.68))
    else:
        im = subscene(
            cam, np.interp(t, [37.28, 39.03, 40.16, 41.3], [14, 5, 7, 8]), 4.8
        )
    w0 = 1 - sm(t, 37.48, 38.25)
    r, q = yregion(t)
    img = frame(j) if t < 38.3 else zoom(ids[j], r, 647)
    tile(im, img, q, 1, 0.52)
    tag(
        im,
        360,
        884 + 46 * sm(t, 33.32, 35.35) - 54 * sm(t, 38.3, 40.9),
        "第 %03d 帧" % ids[j],
    )
    head = on(t, 32.84, 38.08, 0.5)
    title(im, [960, 70], "由边线和中线标定相机", head)
    p = mapuv(cp, q)
    target = cam(corn)
    source = raw_camera(32.83)(samplepts(14, cp))
    moving = mix(source, target, a)

    def marks(tmp):
        quadline(tmp, p, p, t, 32.9)
        dots = mapuv(marks2, q)
        for pt in dots[: round(len(dots) * sm(t, 32.9, 33.92))]:
            dot(tmp, pt, False, 3)
        quadline(tmp, moving, moving, t, 33.2)
        for k in range(4):
            turn = on(t, 33.11 + k * 0.3, 35.52 + k * 0.21, 0.39)
            if turn:

                def one(tmp1):
                    stroke(tmp1, [p[k], moving[k]], SL, 2, 10)
                    for z in (p[k], moving[k]):
                        marker(tmp1, z, 13)

                layer(tmp, turn, one)

    layer(im, w0, marks)
    if t < 38.22:

        def dims(tmp):
            for k1, k2, shift, txt in [
                (0, 1, [0, 49], "1.525 m"),
                (0, 3, [-118, 3], "2.740 m"),
            ]:
                p1, p2 = target[[k1, k2]]
                textpoint = (p1 + p2) * 0.5 + shift
                x, y = xy(textpoint)
                g = ImageDraw.Draw(tmp)
                g.rounded_rectangle([x - 77, y - 22, x + 77, y + 22], 4, fill=white)
                label(tmp, textpoint, txt, 1, 28)

        layer(im, on(t, 36.05, 38.02), dims)
        label(
            im,
            [363, 991],
            f"{stripe_count} 个白线截面    拟合误差 {stripe_rms:.2f} 像素",
            on(t, 34.36, 37.86),
            26,
            SL,
        )
    if 37.31 < t < 39.97:
        alpha = on(t, 37.31, 39.97, 0.51)

        def triad(tmp):
            origin = cam([0.0, 0.0, 0.0])
            for i, (unit, colour, letter) in enumerate(
                zip([s.X, s.Y, s.Z], [INK, SL, BLUE], "XYZ")
            ):
                amp = sm(t, 37.32 + 0.08 * i, 38.05 + 0.08 * i)
                if amp < 0.025:
                    continue
                tip = cam(unit * 0.585 * amp)
                dr = tip - origin
                length = np.linalg.norm(dr)
                if length < 6:
                    continue
                v = dr / length
                n = A([-v[1], v[0]])
                end = tip - 16 * v
                shape = [tip, end + n * 6.5, end - n * 6.5]
                stroke(tmp, [origin, tip - v * 10], colour, 3, 0, white)
                from PIL import ImageDraw

                f.poly(tmp, shape, colour)
                pathdraw(tmp, [*shape, shape[0]], white, 2)
                if amp > 0.66:
                    centre = tip + v * 26

                    def cap(target):
                        f.dot(target, centre, 20, white)
                        mathlab(target, centre, letter, 1, 28, colour)

                    layer(tmp, sm(amp, 0.66, 1), cap)
            dot(tmp, origin, False, 7)

        layer(im, alpha, triad)
    return im


def world(t):
    if t < 32.83:
        return rawstage(t)
    return rigstage(t)


if __name__ == "__main__":
    if "--render" in sys.argv:
        write(world, 25, 41.3, "world9")
    else:
        check(
            world,
            [
                25,
                26.84,
                27.45,
                29.56,
                31.56,
                32.81,
                33.02,
                34.4,
                35.72,
                36.85,
                38.96,
                41.27,
            ],
            "worldpre",
            603,
        )
