from world9 import *

# Palm motion on a common frame axis. Zero in the plot is source frame 96.
ns = A(hand["t_steps"]) + 2
ds = A(hand["d_px"])
samples = hand["samples"]
H = hand["fit_drift"]
closebox = A([130, 486, 373, 729])


def chartxy(x, y):
    return np.stack([1312 + 129 * np.asarray(x), 856 - np.asarray(y) * 8.82], axis=-1)


def dcurve(n):
    return H["d0"] + H["slope"] * (n - 2) + H["a"] * np.maximum(n - tr, 0.0) ** 2


def info(im, p, txt, a=1):
    label(im, p, txt, a, 28, SL)


def drawgraph(im, t, ix):
    e = sm(t, 42.81, 44.16)
    pathdraw(im, [[1017, 856], [1870, 856]], SL, 2)
    pathdraw(im, [[1017, 227], [1017, 856]], SL, 2)
    label(im, [1016, 181], "球心至掌下缘的距离（像素）", 1, 28, SL, "lm")
    for h in [0, 20, 40, 60]:
        y0 = chartxy(0, h)[1]
        pathdraw(im, [[1009, y0], [1017, y0]], SL, 2)
        if h:
            pathdraw(im, [[1018, y0], [1870, y0]], SOFT, 1)
        label(im, [988, y0], str(h), 1, 25, SL, "rm")
    for k, n in enumerate(ns):
        x = chartxy(n, 1)[0]
        pathdraw(im, [[x, 856], [x, 864]], SL, 2)
        label(im, [x, 899], str(samples[k]["frame"]), 1, 26, SL)
    info(im, [1440, 963], "原片帧号按实际球位间隔排列")
    frac = sm(t, 46.55, 48.31)
    if frac:
        u = np.linspace(-2.12, -2.12 + 6.17 * frac, 180)
        pathdraw(im, chartxy(u, dcurve(u)), BLUE, 5)
    if t > 47.4:
        pt = chartxy(tr, dcurve(tr))
        a = sm(t, 47.67, 48.59)
        pathdraw(im, [pt, mix(pt, [pt[0], 271], a)], col(white, SL, a), 3, 9)
        label(im, [pt[0] - 22, 312], "离手", a, 31, INK, "rm", True)
        a1 = sm(t, 48.2, 49.07)
        mathlab(im, [1553, 245], r"d(n)=b+cn+a\,(n-n_R)_{+}^{2}", a1, 34, INK)
    for k, p in enumerate(chartxy(ns, ds)):
        if k > ix and t < 46.56:
            break
        dot(im, p, False, 8)
        if ix == k:
            f.dot(im, p, 17, None, BLUE, 3)
            label(
                im,
                p + ([-49, -46] if k == 1 else [0, -50]),
                f"{ds[k]:.1f}",
                1,
                28,
                BLUE,
            )


def handshot(t):
    a = sm(t, 41.3, 42.86)
    out = sm(t, 50.05, 52.35)
    view = 1 - a + out
    if t < 43.15:
        ix = 1 if t < 42.83 else 0
    else:
        ix = int(np.clip(np.floor((t - 43.15) / 0.78), 0, 4))
    if t > 48.35:
        ix = round(4 - 3 * sm(t, 48.35, 49.26))
    j = 7 + ix
    cam = rigcam(41.3) if t < 45 else fitcam(52.35)
    if view > 0.001:
        im = f.fade(page(), scenerender(cam, j, 4.8), view)
    else:
        im = page()
    q = mix(plane([364, 527], 577, 577), plane([486, 518], 740, 740), a - out)
    item = samples[ix]
    src = A(item["ball_uv"])
    bottom = A(item["lower_edge_uv"])
    focal = src + [15, 22]
    rng = np.r_[focal - [74, 74], focal + [74, 74]]
    r = mix(closebox, rng, a - out)
    tile(im, zoom(item["frame"], r), q, 1, 0.52)
    tag(im, q.mean(0)[0], q[2, 1] + 60, "第 %03d 帧" % item["frame"])
    title(im, [960, 69], "从球心与手掌的相对运动定位离手点", on(t, 41.32, 50.42, 0.49))
    u = on(t, 41.86, 51.67, 0.52)

    def draw(tmp):
        p, b = mapuv([src, bottom], q, r)
        b[0] = p[0]
        off = 82
        for v in (p, b):
            stroke(tmp, [v, v - [off + 10, 0]], SL, 2, 0, white)
        stroke(tmp, [p - [off, 0], b - [off, 0]], INK, 3)
        dot(tmp, b, True, 7)
        rim(tmp, p, (q[1, 0] - q[0, 0]) / (r[2] - r[0]) * 6.36)
        f.dot(tmp, p, 4, white, INK, 1)
        if ix == 4:
            v0 = hand["separation_102"]
            y1, y2 = mapuv([v0["ball_edge_uv"], v0["finger_uv"]], q, r)
            stroke(tmp, [y1, y2], INK, 2, 7)
            dot(tmp, y1, False, 5)
            dot(tmp, y2, False, 5)

    layer(im, u, draw)
    v = on(t, 42.71, 50.41, 0.46)
    layer(im, v, lambda tmp: drawgraph(tmp, t, ix))
    info(im, [486, 1017], "在球心下方取 7 列像素的掌缘中位数", on(t, 42.68, 46.04, 0.4))
    label(
        im,
        [486, 1017],
        "球与手的轮廓间隔为 %.2f 像素" % hand["separation_102"]["distance_px"],
        on(t, 46.3, 48.34, 0.42),
        27,
        SL,
    )
    label(
        im,
        [486, 1017],
        f"间距开始加速增大，离手落在第 {samples[np.argmin(abs(ns - tr))]['frame']} 帧附近",
        on(t, 48.99, 50.27, 0.32),
        27,
        INK,
    )
    if t > 50.23:
        x = cam(p0)
        p = mapuv([src], q, r)[0]

        def connect(tmp):
            stroke(tmp, [p + [20, 0], x - [20, 0]], SL, 2, 10)
            marker(tmp, p, 20)
            marker(tmp, x, 19)

        layer(im, on(t, 50.66, 52.32, 0.52), connect)
        if t > 51.29:
            sphere(im, cam, p0, 0.02 * sm(t, 51.29, 52.32))
    return im


def fitcam(t):
    a, b, d, x, y, z, f0, cx, cy = easing(
        t,
        [
            [52.35, -87, 16, 3.44, -0.213, -1.26, 0.425, 2470, 1200, 537],
            [54.68, -75, 12, 3.17, -0.206, -1.27, 0.47, 2700, 1214, 514],
            [56.86, -66, 9, 2.89, -0.16, -1.37, 0.485, 2920, 1253, 489],
            [58.7, -74, 6, 2.30, -0.16, -1.37, 0.47, 2890, 1265, 478],
            [60.26, -87, 2, 2.09, -0.16, -1.37, 0.466, 2810, 1272, 503],
            [62, -90, 0, 2.07, -0.158, -1.37, 0.47, 2850, 1244, 525],
            [63.99, -104, 7, 2.86, -0.172, -1.31, 0.44, 2580, 1201, 503],
            [65.3, -117, 16, 5.42, -0.056, -0.50, 0.15, 2210, 978, 521],
            [66.6, -108, 22, 6.13, 0.08, -0.353, 0.10, 2180, 970, 487],
            [68, -81, 19, 4.82, 0.061, -0.814, 0.115, 2210, 950, 518],
            [69.13, -67, 12, 3.78, -0.179, -1.2, 0.35, 2410, 898, 495],
            [70.85, -90, 0, 1.795, -0.28, -1.37, 0.52, 2830, 612, 559],
            [73.85, -90, 0, 1.76, -0.28, -1.37, 0.52, 2960, 625, 552],
            [77.4, -90, 0, 1.755, -0.28, -1.37, 0.52, 3002, 635, 551],
        ],
    )
    return s.Cam(a, b, d, [x, y, z], f0, cx, cy)


def fitting(t):
    cam = fitcam(t)
    # The 13 original exposures remain separate. Skipped steps are not drawn as observations.
    reveal = sm(t, 57.52, 59.88)
    at = np.interp(
        t,
        [52.35, 53.15, 57.41, 58, 59.92, 60.1, 60.72, 61.58, 61.96, 62.91, 63.86],
        [0, 0, 15, 15, 0, 0, 7, 7, 12, 12, 0],
    )
    i = np.argmin(abs(ticks - at))
    j = 8 + i
    grown = sm(t, 56.91, 58.94) * (1 - sm(t, 62.05, 64.51))
    if grown >= 1:
        im = page()
    else:
        im = subscene(cam, np.interp(at, ticks, np.arange(8, 21)), 5.0)
        im = f.fade(im, page(), grown)
    # Source stays clear of projected geometry during the camera push.
    l0 = np.clip((np.arange(1920) - 647) / 169, 0, 1)
    l1 = np.clip((np.arange(1080) - 838) / 94, 0, 1)
    ltop = np.clip((157 - np.arange(1080)) / 56, 0, 1)
    opacity = np.maximum(np.maximum((1 - l0)[None, :], l1[:, None]), ltop[:, None])
    im.paste(
        white,
        (0, 0, 1920, 1080),
        Image.fromarray(np.uint8(255 * opacity * on(t, 52.35, 64.65, 0.42))),
    )

    def right(tmp):
        q = plane([364, 527], 577, 577)
        tile(tmp, zoom(ids[j], closebox), q, 1, 0.52)
        tag(tmp, 364, 876, "第 %03d 帧" % ids[j])
        pts = mapuv(Obs, q, closebox)
        if reveal:
            trk = arc(np.linspace(15, 15 - (15 - tr) * reveal, 178))
            stroke(tmp, mapuv(project(trk), q, closebox), BLUE, 4)
        n = 13 if t > 57.35 else i + 1
        for k, p in enumerate(pts[:n]):
            dot(tmp, p, held[k], 5)
        marker(tmp, pts[i], 18)
        if t < 60:
            info(
                tmp,
                [364, 949],
                f"球心   ({Obs[i, 0]:.2f},  {Obs[i, 1]:.2f})  像素",
                on(t, 52.54, 60, 0.41),
            )
        else:
            label(
                tmp,
                [364, 954],
                "第 105 帧和第 112 帧留出核验",
                on(t, 60.12, 63.58, 0.51),
                28,
                SL,
            )

    layer(im, 1 - sm(t, 63.47, 64.84), right)

    title(im, [1178, 67], "逐帧提取球心", on(t, 53.32, 57.7, 0.41))
    title(im, [1210, 65], "抛球轨迹拟合", on(t, 57.7, 60.83, 0.44))
    title(im, [1210, 65], "将拟合轨迹投回原片", on(t, 60.84, 63.34, 0.51))
    if t < 57.9:
        a = on(t, 53.14, 57.94)
        layer(im, a, lambda tmp: ruler(tmp, 888, 1631, 949, 16, ticks[i]))
        label(im, [1256, 1010], "按球心位移补回跳过的时间间隔", a, 26, SL)
    else:
        a = on(t, 57.91, 60.95, 0.39)
        mathlab(
            im,
            [1230, 990],
            r"\mathbf{p}(n)=\mathbf{p}_0+\mathbf{v}\, n+\frac{1}{2}\,\mathbf{a}\,n^2",
            a,
            38,
        )
        label(
            im,
            [1194, 1001],
            f"两帧回投均方根误差    {sol['test_rms']:.2f} 像素",
            on(t, 60.94, 63.46, 0.42),
            31,
        )

    def key(tmp):
        for x, k, txt in [
            (902, 0, "11 个拟合点"),
            (1180, 1, "2 个留出点"),
            (1453, 2, "拟合轨迹"),
        ]:
            if k < 2:
                dot(tmp, [x, 156], bool(k), 8)
            else:
                pathdraw(tmp, [[x - 19, 156], [x + 23, 156]], BLUE, 5)
            label(tmp, [x + 29 if k < 2 else x + 41, 154], txt, 1, 26, SL, "lm")

    layer(im, on(t, 57.3, 63.23, 0.42), key)
    p = cam(XYZ)

    def draw(tmp):
        if reveal:
            stroke(
                tmp, cam(arc(np.linspace(15, 15 - (15 - tr) * reveal, 160))), BLUE, 5
            )
        for k, y in enumerate(p[: (13 if t > 57.35 else i + 1)]):
            dot(tmp, y, held[k], 9)
        if t < 63.36:
            rim(tmp, p[i], 21)

    layer(im, on(t, 52.44, 64.96, 0.59), draw)
    if t < 53.21:
        sphere(im, cam, p0, 0.02 * (1 - sm(t, 52.48, 53.21)))
    if t > 63.26:
        sphere(im, cam, p0, 0.02 * sm(t, 63.26, 64.49))
    return im


def flight(t):
    cam = fitcam(t)
    n = np.interp(t, [65, 65.55, 68.68, 69.17, 70.97], [tr, tr, 15, 15, ap])
    i = np.argmin(abs(ticks - n))
    j = i + 8
    fade = sm(t, 69.19, 70.86)
    if fade < 1:
        im = f.fade(
            subscene(cam, np.interp(n, ticks, np.arange(8, 21)), 4.8), page(), fade
        )
    else:
        im = page()
    title(im, [960, 65], "离手、上升与回落", on(t, 65.06, 68.97, 0.48))
    a = on(t, 65.51, 68.96, 0.46)

    def heading(tmp):
        tag(tmp, 250, 981, "动态点云插值回放")

    layer(im, a, heading)
    stroke(im, cam(arc(np.linspace(tr, n, 164))), BLUE, 5)
    dot(im, cam(p0), False, 8)
    for k, p in enumerate(cam(XYZ)):
        if ticks[k] <= n:
            layer(im, 1 - fade, lambda tmp: dot(tmp, p, held[k], 6))
    sphere(im, cam, arc(n), 0.02 * (1 - sm(t, 69.07, 70.65)))
    if t > 69.62:
        finish(im, cam, t)
    return im


def finish(im, cam, t):
    p = cam(p0)
    h = cam(peak)
    c = cam([p0[0], p0[1], peak[2]])
    rise = sm(t, 70.47, 71.45)
    line = sm(t, 71.05, 72.44)
    a = sm(t, 71.95, 72.93)
    b = sm(t, 72.52, 73.79)
    if rise:
        pathdraw(im, [p, mix(p, c, rise)], SL, 3, 10)
    if line:
        pathdraw(im, [c, mix(c, h, line)], SL, 3, 10)
        pathdraw(im, [p, mix(p, h, line)], INK, 4)
    if a:
        theta = np.linspace(0, np.radians(sol["angle_deg"]) * a, 67)
        pts = p + A([np.sin(theta), -np.cos(theta)]).T * 201
        pathdraw(im, pts, INK, 4)
        mathlab(im, p + [37, -256], r"\theta", a, 34)
    dot(im, p, False, 10)
    dot(im, h, False, 10)
    label(im, p + [0, 58], "离手点", rise, 30)
    label(im, h + [36, -3], "最高点", rise, 30, INK, "lm")
    label(im, c + [-27, 0], "竖直方向", line, 28, SL, "rm")
    label(im, (p + c) * 0.5 - [34, 0], f"{sol['rise_cm']:.2f} cm", a, 31, INK, "rm")
    label(im, (c + h) * 0.5 + [0, -53], f"{sol['dx_cm']:.2f} cm", a, 30)
    label(im, [1130, 300], "正视投影", line, 29, SL, "lm")
    label(im, [1130, 381], "离手点与最高点的连线偏离竖直方向", a, 34, INK, "lm")
    label(im, [1124, 542], f"{sol['angle_deg']:.2f}°", b, 110, INK, "lm")
    mathlab(
        im,
        [1130, 730],
        r"\theta=\arctan\!\left(\frac{|\Delta X|}{\Delta Z}\right)",
        b,
        47,
        SL,
        "lm",
    )


def ending(t):
    if t < 52.35:
        return handshot(t)
    if t < 65:
        return fitting(t)
    return flight(t)


if __name__ == "__main__":
    if "--render" in sys.argv:
        write(ending, 41.3, 77.4, "end9")
    else:
        check(
            ending,
            [
                41.3,
                42,
                43.39,
                45.65,
                47.97,
                49.74,
                51.55,
                52.42,
                55,
                56.74,
                58.4,
                61.78,
            ],
            "epre",
            598,
        )
        check(
            ending,
            [63.12, 64.4, 65.15, 66.99, 68.08, 69.59, 70.81, 72.51, 75.56],
            "epre2",
            598,
        )
