from quiet7 import *
import end6 as prev
from end6 import overlay, cam_params

apply7(prev)
for module in (tk, cc, mo, prev):
    module.label = plotlabel
    module.stamp = stamp7
label = plotlabel
stamp = stamp7
INK = TEXT


def head(im, x, txt, a=1, y=75):
    label(im, [x, y], txt, a, 34, INK, "mm", True)


def dot7(im, p, hollow=False, r=9):
    if hollow:
        f.dot(im, p, r + 2, white)
        f.dot(im, p, r, white, INK, 3)
    else:
        f.dot(im, p, r + 1, INK, white, 2)


def cursor(im, p, r=18):
    f.dot(im, p, r + 2, None, white, 5)
    f.dot(im, p, r + 1, None, BLUE, 3)


def lens(cam, focus, mag, center):
    p = cam_params(cam)
    p[6] *= mag
    p[7:] = np.array(center) - mag * (cam(focus) - cam.center)
    return s.Cam(*p[:3], p[3:6], *p[6:])


def fitcam(t):
    # Track the same world coordinate during the tighter view. The curve and point samples retain identical projections.
    c = pick(t)
    focus = (xyzb[0] + xyzb[12] + 2 * peak) / 4
    z = sm(t, 60.63, 63.26)
    un = sm(t, 63.68, 65.08)
    out = sm(t, 66.03, 66.80)
    m = 1 + (1.82 * z - 1.19 * un) * (1 - out)
    pt = mix(c(focus), [1224, 458], z * (1 - out))
    pt = mix(pt, mix([1172, 436], c(focus), out), un)
    return lens(c, focus, m, pt)


def labels3(im, i, a=1):
    label(
        im, [300, 804], "球心坐标（米）" if i < 11 else "留出球心（米）", a, 28, SECOND
    )
    x, y, z = xyzb[i]
    label(im, [300, 865], f"({x:.3f},  {y:.3f},  {z:.3f})", a, 29, INK)


def bview(im, t, i, shade, rev):
    if shade <= 0:
        return

    def paint(layer):
        idx = int(f.ids[i])
        box = [620, 211, 812, 403]
        q = plane([298, 491], 456, 456, -5 + 8 * sm(t, 58, 63.3))
        matpic(layer, idx, box, q, 1, 0.61)
        u = rmap(f.obs, box, q)
        if rev > 0:
            t0 = mix(btime[-1], btime[0], rev)
            z = np.linspace(t0, btime[-1], 80)
            ray = (ballpath(z) - vC) @ vR.T @ vK.T
            xy = ray[:, :2] / ray[:, 2:3]
            coated(layer, rmap(xy, box, q), BLUE, 3, 0, white)
        for j in range(13 if t >= 62.5 else i + 1):
            dot7(layer, u[j], j >= 11, 6)
        circle(layer, u[i], 15)
        stamp(layer, 184, 181, 1, str(idx))
        labels3(layer, i)

    overlay(im, shade, paint)


def legend(im, a):
    def draw(layer):
        dot7(layer, [865, 1008], False, 9)
        tx(layer, 887, 1006, "11 个拟合点", 28, INK)
        dot7(layer, [1119, 1008], True, 9)
        tx(layer, 1141, 1006, "2 个留出点", 28, INK)
        pathdraw(layer, [[1356, 1008], [1417, 1008]], BLUE, 5)
        tx(layer, 1436, 1006, "拟合轨迹", 28, INK)

    overlay(im, a, draw)


def measuretime(t):
    p = sm(t, 63.08, 64.40)
    if t < 62.5:
        i = round(np.interp(t, [58.51, 60.23, 62.50], [0, 5, 12]))
    else:
        i = int(np.argmin(abs(btime - mix(btime[-1], btime[0], p))))
    return i, p


def bstage(im, t, cam, i, rev):
    op = sm(t, 57.95, 58.48)
    if t < 58.44:
        labels3(im, 0, sm(t, 58.07, 58.44))
    else:
        bview(im, t, i, 1 - sm(t, 63.87, 64.115), rev)
    head(im, 1167, "OpenD4RT 三维球心", on(t, 58.04, 61.96, 0.4))
    head(im, 1175, "三维轨迹拟合", on(t, 61.96, 64.43, 0.36))
    legend(im, on(t, 58.23, 63.10, 0.47))
    e = on(t, 62.99, 64.68, 0.36)
    if e:
        label(
            im,
            [1196, 1006],
            f"B 第 507、508 帧的回投均方根误差为 {sol['later_two_rms_px']:.2f} 像素",
            e,
            28,
            INK,
        )
    if rev > 0:
        z = np.linspace(btime[-1], mix(btime[-1], btime[0], rev), 123)
        coated(im, cam(ballpath(z)), BLUE, 6, 0, white)
    n = 13 if t >= 62.5 else i + 1

    def measurement(tmp):
        pts = cam(xyzb[:n])
        for j, p in enumerate(pts):
            dot7(tmp, p, j >= 11, 8 + int(2 * sm(t, 60.53, 63.01)))
        if t < 64.42:
            cursor(tmp, pts[i], 17 + int(3 * sm(t, 61, 63)))

    overlay(im, op * (1 - sm(t, 66.14, 67.16)), measurement)
    if t < 64.11:
        return
    # Reverse the B fit through the cut and intersect the A488 viewing direction.
    a = on(t, 64.12, 67.35, 0.46)
    overlay(im, sm(t, 64.11, 64.49), lambda layer: prev.near_projection(layer, t, cam))
    head(im, 1020, "沿 B 的轨迹回推至 A 第 488 帧", on(t, 64.37, 67.17, 0.47))
    u = sm(t, 64.4, 66.02)
    if u > 0:
        h = cam(ballpath(np.linspace(btime[0], btime[0] * (1 - u), 108)))
        coated(im, h, BLUE, 5, 11)
        dot7(im, h[-1], False, 10)
        if t > 65.56:

            def mark(layer):
                p = cam(p0)
                tip = p + [-226, 82]
                pathdraw(layer, [p + [-12, 5], tip], white, 6)
                pathdraw(layer, [p + [-12, 5], tip], INK, 2)
                tx(layer, *(tip - [18, 0]), "离手点", 29, INK, False, "rm")

            overlay(im, sm(t, 65.56, 66.04), mark)
    eq = on(t, 64.63, 67.13, 0.45)
    formula(
        im,
        [883, 165],
        r"\mathbf{p}(t)=\mathbf{p}_0+\mathbf{v}_0 t-\frac{1}{2}g t^2 \mathbf{e}_Z",
        eq,
        37,
        INK,
    )
    formula(im, [1344, 165], r"\Delta t=%.3f\,\mathrm{s}" % btime[0], eq, 35, INK)


# The old camera, with a single tangent-limited return to the following flight shot.
def handcamera(t):
    q = sm(t, 66.80, 67.84) * (1 - sm(t, 69.17, 70.32))
    start = cam_params(pick(66.8))
    legacy = mix(
        start,
        [
            -99 + 22 * sm(t, 67.32, 69.85),
            9.1,
            1.73,
            -0.258,
            -1.468,
            0.272,
            2350,
            1357,
            565,
        ],
        q,
    )
    p = mix(legacy, cam_params(pick(67.32)), sm(t, 69.65, 70.32))
    return s.Cam(*p[:3], p[3:6], *p[6:])


def ball7(im, cam, xyz, rv=1):
    if rv < 0.02:
        return
    pt = cam(xyz)
    r = 0.02 * rv
    nr = max(1.0, np.linalg.norm(cam(xyz + r * s.X) - pt))
    h = round(nr * 2.55 + 7)
    f.dot(im, pt, nr + 2, INK)
    s.begin(cam)
    s.ball(xyz, r, [236, 243, 249])
    temp = s.finish()
    x, y = xy(pt)
    area = (x - h, y - h, x + h, y + h)
    # Anti-aliased sphere silhouette for a white ball on a white background.
    from PIL import Image, ImageDraw

    mask = Image.new("L", (8 * h, 8 * h))
    u = 4 * nr
    ImageDraw.Draw(mask).ellipse([4 * h - u, 4 * h - u, 4 * h + u, 4 * h + u], fill=255)
    im.paste(
        temp.crop(area), area, mask.resize((2 * h, 2 * h), Image.Resampling.LANCZOS)
    )


def handstage(t):
    # Same discrete sample index for the palm cloud, inset, trail and ball.
    j = round(
        np.interp(t, [66.8, 67.35, 68.16, 68.72, 69.02, 69.35], [0, 3, 9, 11, 12, 13])
    )
    cam = handcamera(t)
    s.begin(cam)
    s.draw_table()
    palm_cloud(cam, j, sm(t, 66.87, 67.63) * (1 - sm(t, 69.76, 70.31)))
    im = s.finish()
    if t < 67.37:
        im = f.fade(bstage_wrap(im.copy(), t, cam), im, sm(t, 66.80, 67.37))

    def source(tmp):
        qx = plane(
            [292, 506],
            435,
            435,
            -6 + 5 * sm(t, 66.80, 67.84) * (1 - sm(t, 69.17, 70.32)),
            0,
        )
        idx = int(ev["shot_a"]["frame_ids"][j])
        box = [971, 115, 1440, 584]
        assert idx == views["a"]["frames"][j + 15]
        origplane(tmp, idx, box, qx, ev["shot_a"]["observed_uv"][j], 35, True)
        stamp(tmp, 182, 205, 0, str(idx))
        label(tmp, [293, 805], "近景球心与手部点云", 1, 28, INK)
        head(tmp, 1020, "以 A 第 488 帧衔接离手点")

    overlay(im, on(t, 67.14, 70.18, 0.45), source)

    def trail(tmp):
        pts = cam(arm_xyz[: j + 1])
        coated(tmp, pts, BLUE, 4)
        for p in pts[:-1]:
            dot7(tmp, p, False, 5)
        circle(tmp, pts[-1], 19)

    overlay(im, on(t, 66.95, 70.32, 0.43), trail)
    ball7(im, cam, arm_xyz[j], sm(t, 66.99, 67.38))
    return im


def bstage_wrap(im, t, cam):
    bstage(im, t, cam, 0, 1.0)
    return im


def preflight(t):
    if t < 58.44:
        cam = prev.bridge_camera(t - 53.1)
        im = prev.exposure_pair(t, cam)
        if t >= 57.95:
            bstage(im, t, cam, 0, 0)
        return im
    if t < 66.80:
        cam = fitcam(t)
        i, rev = measuretime(t)
        im = render_court(t, i, cam)
        # Ease the live scene into the background without occluding the samples.
        a = sm(t, 60.88, 62.65) * (1 - sm(t, 64.55, 65.51))
        if a:
            s.begin(cam)
            s.draw_table()
            table = f.fade(s.finish(), page(), 0.59)
            im = f.fade(im, table, 0.89 * a)
        if t < 65.15:
            opacity = 1 - sm(t, 64.33, 65.15)
            g = 1 - np.clip((np.arange(1080) - 888) / 91, 0, 1)
            x = np.clip((np.arange(1920) - 406) / 345, 0, 1)
            tgrad = sm(t, 60.72, 61.9) * (1 - sm(t, 64.33, 65.15))
            a = np.uint8(
                255 * opacity * (1 - g[:, None] * (1 - tgrad + tgrad * x[None, :]))
            )
            im.paste(white, (0, 0, 1920, 1080), Image.fromarray(a))
        bstage(im, t, cam, i, rev)
        return im
    return handstage(t)


def view7(t):
    if t < 70.32:
        return preflight(t)
    return calibrated(t - 3)


def finish7(im, cam, t, p, h):
    k = sm(t, 36.6, 37.67)
    q = sm(t, 37.2, 38.5)
    u = sm(t, 38.35, 39.2)
    b = sm(t, 38.73, 39.71)
    v = cam([p0[0], p0[1], peak[2]])
    if k:
        pathdraw(im, [p, mix(p, v, k)], SECOND, 3, 10)
    if q:
        pathdraw(im, [p, mix(p, h, q)], INK, 4)
        pathdraw(im, [v, mix(v, h, q)], SECOND, 3, 10)
        dot7(im, p, False, 10)
        dot7(im, h, False, 10)
    if u:
        ang = np.linspace(0, tk.theta * u, 61)
        pts = p - 215 * A([np.sin(ang), np.cos(ang)]).T
        pathdraw(im, pts, INK, 4)
        pathdraw(im, [pts[-1], pts[-1] - [34, 31]], INK, 2)
        formula(im, pts[-1] - [55, 43], r"\theta", u, 40, INK)
    label(im, p + [0, 58], "离手点", k, 30, INK)
    label(im, h + [-40, 0], "最高点", k, 30, INK, "rm")
    label(im, v + [25, 0], "竖直方向", q, 27, SECOND, "lm")
    label(im, (h + v) / 2 + [0, -46], f"{sol['horizontal_m'] * 100:.2f} cm", u, 30, INK)
    label(im, (p + v) / 2 + [32, 0], f"{sol['rise_m'] * 100:.2f} cm", u, 30, INK, "lm")
    label(
        im, [1162, 384], "离手点至最高点的连线与竖直方向的夹角", q, 32, INK, "lm", False
    )
    label(im, [1156, 535], f"{sol['apex_chord_deg']:.2f}°", b, 94, INK, "lm", False)
    formula(
        im,
        [1162, 699],
        r"\theta=\arctan\left(\frac{\sqrt{\Delta X^2+\Delta Y^2}}{\Delta Z}\right)",
        u,
        41,
        SECOND,
        "lm",
    )


def flight7(t, cam, im, flight_t):
    t0 = flight_t
    for a, b, dash in [(0, btime[0], 11), (btime[0], tmax, 0), (tmax, btime[-1], 0)]:
        if a > t0:
            continue
        layer = im.copy()
        z = np.linspace(a, min(t0, b), 110)
        coated(layer, cam(ballpath(z)), BLUE, 6, dash)
        for j, (pt, tp) in enumerate(zip(xyzb, btime)):
            if a <= tp <= min(t0, b):
                dot7(layer, cam(pt), j >= 11, 6)
        im = f.fade(im, layer, 1 - sm(t, 71.28, 72.96) if a == tmax else 1)
    p = cam(p0)
    h = cam(peak)
    dot7(im, p, False, 9)
    if t0 >= tmax:
        dot7(im, h, False, 10)
    if t < 71.81:
        ball7(im, cam, ballpath(t0), 1 - sm(t, 71.16, 71.81))
        u = on(t, 67.39, 70.96, 0.65)
        if u:
            for j, (text, dash) in enumerate(
                [("离手至首个全景球心", 10), ("全景拟合轨迹", 0)]
            ):
                label(im, [273, 92 + 54 * j], text, u, 26, SECOND, "lm")
                pathdraw(
                    im,
                    [[159, 94 + 54 * j], [245, 94 + 54 * j]],
                    col(white, BLUE, u),
                    4,
                    dash,
                )
    if t >= 72.3:
        finish7(im, cam, 36.6 + t - 72.3, p, h)
    return im


mo.stage_two = flight7


# Keep the original flight playback. Allocate more screen time only to the measured fit.
def elapsed7(t):
    u = t + 53.10
    if u < 61.42:
        return u
    if u >= 66.8 + 2.2:
        return u - 2.2
    return float(
        np.interp(
            u,
            [61.42, 62.9, 64, 66.14, 67.98, 69.0],
            [61.42, 62.5, 63.08, 64.40, 66.0, 66.8],
        )
    )


def finalpart(t):
    return view7(elapsed7(t))


if __name__ == "__main__":
    assert np.allclose(arm_xyz[-1], p0) and np.isfinite(sol["apex_chord_deg"])
    tk.frame = finalpart
    tk.encode(0, 29.7, "end7.mp4")
