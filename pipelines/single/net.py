from studio import *

Z = dict(np.load(MODEL / "e_probe.npz"))
assert Z["frame_id"] == 105 and Z["index"] == 14


@cache(None)
def feat(name, l=0):
    a = Z[name]
    if name in ("K", "V"):
        a = a[l]
    return amplify(pc(a))


@cache(None)
def vec(name, l=0):
    a = Z[name]
    if name == "Q" or name == "weighted":
        a = a[l, 0].reshape(8, 10)
    else:
        a = a.reshape(16, 80)
    med = np.median(a)
    return amplify(color(0.5 + 0.48 * np.tanh((a - med) / max(1e-6, np.std(a)))))


@cache(None)
def heat(l):
    vals = Z["cross_attention"][l, 0, 1792:2048].reshape(16, 16)
    ii = cv2.resize(frame(14), (768, 992), interpolation=cv2.INTER_CUBIC)
    scale = np.log10(np.maximum(vals, 1.0e-10))
    x = np.clip((scale + 8) / 7, 0, 1)
    v = cv2.resize(x, (768, 992), interpolation=cv2.INTER_NEAREST)
    b = color(v)
    return np.uint8(
        ii * (0.62 - 0.34 * v[:, :, None]) + b * (0.38 + 0.34 * v[:, :, None])
    )


def sides(im, c, w, h, dat, alpha=1, yaw=0):
    q = plane(c, w, h, yaw)
    tile(im, dat, q, alpha, 0.28)
    return q


def opening(im, t):
    i = (
        int(np.clip((t - 0.16) * 7.5, 0, 31))
        if t < 4.63
        else round(31 - 17 * sm(t, 4.63, 6.19))
    )
    r = sm(t, 4.55, 6.62)
    a = 1 - sm(t, 4.36, 5.25)
    b = sm(t, 5.16, 6.97)
    c = sm(t, 10.1, 11.8)
    u = sm(t, 9.6, 11.9)
    x, y, h, yaw = easing(
        t,
        [
            (0, 523, 531, 844, 0),
            (4.51, 505, 531, 864, 0),
            (6.7, 435, 517, 682, -21),
            (9.7, 424, 520, 660, -16),
            (12.1, 440, 532, 784, 0),
            (15.65, 440, 532, 784, 0),
            (17.86, 1407, 530, 778, 0),
        ],
    )
    q = quad(x, y, h, yaw)
    if b > 0 and u < 1:
        for j in range(5, 0, -1):
            z = b * (1 - u) * j
            show(
                im,
                quad(x + z * 32, y - z * 8, h - z * 13, yaw),
                14 - j * 2,
                b * (1 - u),
            )
    show(im, q, i)
    if a > 0:
        region = A([142, 472, 396, 726])
        if i > 20:
            lift = sm(i, 20, 26)
            region = region + A([44, -110, 44, -110]) * lift
        qa = frombox(region, q)
        qb = mix(
            qa,
            plane([1334, 532], 708 + 21 * sm(t, 0, 4.3), 708 + 21 * sm(t, 0, 4.3)),
            1 - sm(t, 4.38, 5.43),
        )

        def glass(tmp):
            links(tmp, qa, qb)
            tracebox(tmp, qa)
            tile(tmp, zoom(ids[i], region), qb, 1, 0.53)

        layer(im, a, glass)
        tag(im, x, 61, "原片第 %03d 帧" % ids[i], a)
        title(im, [1334, 100], "抛球与击球", a)
        label(im, [1334, 947], "局部放大", a, 28, SL)
        ruler(im, 238, 784, 1000, 32, i, a)
        label(im, [518, 1040], "模型输入     %02d / 32" % (i + 1), a, 25, SL)
    if t < 11.86:
        v = on(t, 5.48, 10.91, 0.56)
        title(im, [960, 76], "OpenD4RT 时空编码", v)
        tag(im, 484, 948, "单机位输入    32 帧", v)
        e = sm(t, 5.94, 7.82)
        p = sm(t, 6.92, 10.25) * 4
        n = min(int(p), 4)
        lv = [2, 10, 20, 30, 40]
        for j in range(4, -1, -1):
            jf = sm(t, 6.12 + j * 0.12, 7.24 + j * 0.10) * (1 - sm(t, 10.10, 11.1))
            if jf:
                zz = 4 - j
                xx, yy = mix([633, 499], [1476 - zz * 42, 465 + zz * 17], jf)
                wid = mix(350, 462 + zz * 10, jf)
                px = feat("block%02d" % lv[j])
                if j == 0:
                    px = cv2.addWeighted(
                        feat("block%02d" % lv[n]),
                        1 - sm(p, n + 0.32, n + 1),
                        feat("block%02d" % lv[min(4, n + 1)]),
                        sm(p, n + 0.32, n + 1),
                        0,
                    )
                sides(im, [xx, yy], wid, wid, px, jf, 21 * jf)
        if e and t > 7.56 and t < 10.13:
            alpha = on(t, 7.56, 10.13)
            arrow(im, [853, 514], [1002, 514], alpha)
            mathlab(im, [925, 460], r"E_\phi", alpha, 43)
            label(im, [1386, 893], f"编码器第 {lv[n]} 层", alpha, 31, INK)
            label(im, [1386, 948], "第 8 个时间片的第一主成分", alpha, 27, SL)
    if t > 10.33:
        st = on(t, 10.95, 16.12, 0.58)
        title(im, [960, 70], "以球心构造查询", st)
        tag(im, x, 986, "第 105 帧", st)
        pt = mapuv([Z["pixel"]], q)[0]

        def patch(tmp):
            rect = Z["pixel"] + 0.0
            a = Z["pixel"] - 4.5 * A([576, 744]) / 256 + 0.5
            qr = frombox([*a, *(a + 9 * A([576, 744]) / 256)], q)
            p = mix(qr, plane([980, 432], 280, 280), sm(t, 11.36, 12.87))
            if t > 11.36:
                rgb = np.clip(
                    Z["patch_input"].reshape(3, 9, 9).transpose(1, 2, 0) * 255, 0, 255
                ).astype("uint8")
                links(tmp, qr, p)
                tile(tmp, amplify(rgb), p, 1, 0.4)
            tracebox(tmp, qr)
            rim(tmp, pt, 16)

        layer(im, on(t, 11.02, 15.94, 0.57), patch)
        alpha = on(t, 12.16, 15.99, 0.44)
        label(im, [980, 229], "9 × 9 像素", alpha, 28)
        mathlab(im, [980, 644], r"(u,v)=(%.4f,\,%.4f)" % tuple(Z["uv"]), alpha, 31)
        for j, (name, tex) in enumerate(
            zip(
                ["patch_proj", "uv_proj", "t_src_embed", "t_tgt_embed", "t_cam_embed"],
                ["I_{9\\times9}", "(u,v)", "t_s=14", "t_t=14", "t_c=14"],
            )
        ):
            y0 = 232 + j * 112
            va = on(t, 12.41 + 0.22 * j, 15.98, 0.43)
            mathlab(im, [1370, y0], tex, va, 32)
            sides(im, [1622, y0], 287, 59, vec(name), va)
        label(
            im,
            [1390, 813],
            "源帧、目标帧与参考相机均取第 105 帧",
            on(t, 13.52, 16, 0.42),
            26,
            SL,
        )
        if t > 13:
            a = on(t, 13.83, 16.18, 0.42)
            mathlab(im, [1244, 916], r"q_0", a, 40)
            sides(im, [1510, 916], 400, 74, vec("out_norm"), a)
    return q


def net(t):
    im = page()
    if t < 17.86:
        q = opening(im, t)
    else:
        r = sm(t, 23.16, 24.8)
        q = quad(mix(1407, 960, r), mix(530, 540, r), mix(778, 847, r))
        show(im, q, 14)
    if t >= 16.26:
        a = on(t, 17.48, 23.14, 0.52)
        b = on(t, 17.68, 23.08, 0.57)
        title(im, [960, 70], "交叉注意力", on(t, 16.43, 23.46, 0.51))
        if t < 17.91:
            alpha = on(t, 16.25, 17.88, 0.34)
            x, y, ww, hh = easing(
                t,
                [
                    (16.26, 1510, 916, 400, 74),
                    (16.68, 988, 973, 323, 72),
                    (16.94, 401, 951, 268, 80),
                    (17.32, 256, 701, 234, 116),
                    (17.8, 225, 462, 217, 209),
                ],
            )
            sides(im, [x, y], ww, hh, vec("out_norm"), alpha, -9)
            mathlab(im, [x, min(1045, y + hh * 0.5 + 48)], r"q_0", alpha, 34)
        l = min(7, max(0, int((t - 17.72) / 0.66)))
        qv = Z["cross_attention"][l, 0, 1792:2048]
        if b:
            heatpic = heat(l)
            if l > 0:
                heatpic = cv2.addWeighted(
                    heat(l - 1),
                    1 - sm(t, 17.72 + l * 0.66, 17.83 + l * 0.66),
                    heatpic,
                    sm(t, 17.72 + l * 0.66, 17.83 + l * 0.66),
                    0,
                )
            tile(im, heatpic, q, 0.96 * b)
            i = np.argmax(qv)
            xx, yy = i % 16, i // 16
            hl = screen(
                A([[xx, yy], [xx + 1, yy], [xx + 1, yy + 1], [xx, yy + 1]]) / 16, q
            )

            def hi(tmp):
                tracebox(tmp, hl)
                rim(tmp, mapuv([Z["pixel"]], q)[0], 14)

            layer(im, b, hi)
        tag(im, 1407, 977, "第 105 帧    第 1 个注意力头", a)
        title(im, [524, 183], "第 %d 层" % (l + 1), a)
        if a > 0.01:
            ruler(im, 301, 751, 245, 8, l, a)
        for k, loc in zip(("Q", "K", "V"), ([225, 462], [530, 462], [833, 462])):
            mathlab(im, A(loc) - [0, 161], k, a, 41)
            sides(im, loc, 217, 209, vec("Q", l) if k == "Q" else feat(k, l), a, -9)
        mathlab(
            im,
            [526, 686],
            r"A=\mathrm{softmax}\!\left(\frac{QK^\mathsf{T}}{\sqrt{80}}\right),\qquad h=AV",
            a,
            43,
        )
        if a > 0.001:
            arrow(im, [968, 460], [1053, 460], a)
            label(im, [527, 831], "当前时间片的权重总和", a, 29, SL)
            label(
                im,
                [527, 902],
                ("%.2f%%" % (float(qv.sum()) * 100))
                if qv.sum() >= 0.0001
                else ("%.4f%%" % (float(qv.sum()) * 100)),
                a,
                44,
            )
            label(im, [527, 988], "方框标出权重最高的网格，圆圈标出球心", a, 26, SL)
    return im


if __name__ == "__main__":
    if "--render" in sys.argv:
        write(net, 0, 25, "net32")
    else:
        check(
            net,
            [1.5, 2.12, 4.8, 6.91, 8.4, 11.31, 12.7, 14.71, 16.7, 17.9, 19.25, 24.5],
            "netpre",
            594,
        )
