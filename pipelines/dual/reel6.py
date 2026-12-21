from narrative import *
from scipy.interpolate import PchipInterpolator
from PIL import ImageChops
import cv2
import numpy as np

tc = (16, 52, 83)
sep = (148, 170, 186)
spec = [(60, 135, 1800, 810), (404, 108, 1112, 864)]


def fr(t, lo, hi, fl=0.5):
    return on(t, lo, hi, fl)


def script(im, txt, x, y, a=1, size=32, clr=navy, anchor="mm", bold=True):
    label(im, [x, y], txt, a, size, clr, anchor, bold)


@lru_cache(68)
def native6(k, j):
    box = inp[k]["crop_xyxy"]
    return f.native(int(inp[k]["frame_ids"][j]))[
        box[1] : box[3], box[0] : box[2]
    ].copy()


def clipident(im, i, x, y, alpha, fid=None, size=30):
    if alpha <= 0.003:
        return

    def action(v):
        c0 = pal[i]
        icon(v, x, y, i, 0.7)
        tx(v, x + 92, y - 2, "AB"[i], size + 3, c0, True)
        tx(v, x + 139, y - 1, ["近景", "全景"][i], size, c0, True)
        if fid is not None:
            pathdraw(v, [[x + 232, y - 15], [x + 232, y + 16]], sep, 2)
            tx(v, x + 263, y - 1, str(fid), size, tc, True)

    if alpha < 0.996:
        tmp = im.copy()
        action(tmp)
        im.paste(Image.blend(im, tmp, alpha))
    else:
        action(im)


def timescale(im, j, a):
    if a < 0.001:
        return
    x0 = 546
    span = 392
    for i in range(2):
        xx = x0 + i * 435
        cc = pal[i]
        yu = 1024
        r = col(white, cc, a)
        pathdraw(im, [(xx, yu), (xx + span, yu)], col(white, sep, a * 0.9), 2)
        frac = clip((j - 32 * i) / 31)
        if frac > 0:
            pathdraw(im, [(xx, yu), (xx + span * frac, yu)], r, 4)
        for xu in [xx, xx + span]:
            pathdraw(im, [(xu, yu - 7), (xu, yu + 7)], r, 2)
        if int(j // 32) == i:
            f.dot(im, (xx + span * frac, yu), 9, r, white, 2)
    script(im, "A", 507, 1022, a, 26, ca)
    script(im, "B", 1407, 1022, a, 26, cb)


def opener(im, i, j, a=1):
    script(im, "OpenD4RT", 99, 57, a, 32, tc, "lm")
    clipident(im, i, 1440, 59, a, int(inp["ab"[i]]["frame_ids"][j]), 29)
    timescale(im, i * 32 + j, a)


def first6(t):
    im = page()
    n = min(63, int(round(t * 30)) // 3)
    i, j = divmod(n, 32)
    x, y, w, h = spec[i]
    f.paste(im, native6("ab"[i], j), [x, y, x + w, y + h], 1, cv2.INTER_LANCZOS4)
    opener(im, i, j)
    return im


# Orthographic palette for encoder features, derived by PCA within the time slice of this query.
@lru_cache(None)
def pca6(k, lvl):
    x = (
        zdata[k][["block02", "block10", "block20", "block30", "block40", "memory"][lvl]]
        .reshape(256, -1)
        .astype("f8")
    )
    x /= np.maximum(np.linalg.norm(x, axis=1)[:, None], 1e-8)
    x -= x.mean(0)
    w, p = np.linalg.eigh(x @ x.T)
    pc = p[:, ::-1][:, :3] * np.sqrt(w[::-1][:3])
    # Maintain the same orientation of the principal components across adjacent layers.
    if lvl > 0:
        pr = pca6(k, lvl - 1)[1]
        u, _, v = np.linalg.svd(pc.T @ pr, full_matrices=False)
        pc = pc @ (u @ v)
    else:
        rgb = (
            cv2.resize(
                inp[k]["video_rgb"][int(zdata[k]["index"])],
                (16, 16),
                interpolation=cv2.INTER_AREA,
            )
            .reshape(256, 3)
            .astype("f8")
        )
        u, _, v = np.linalg.svd(pc.T @ (rgb - rgb.mean(0)), full_matrices=False)
        pc = pc @ (u @ v)
    a, b = np.percentile(pc, [2, 98], axis=0)
    img = np.clip((pc - a) / (b - a), 0, 1)
    hue = img @ np.array(
        [[0.82, 0.12, 0.00], [0.04, 0.67, 0.06], [0.01, 0.07, 0.68]]
    ) + [0.045, 0.105, 0.175]
    return cv2.resize(
        np.uint8(hue.reshape(16, 16, 3) * 255),
        (512, 512),
        interpolation=cv2.INTER_NEAREST,
    ), pc


def head6(im, txt, a=1, x=960, y=74):
    script(im, txt, x, y, a, 36, navy)


def focus(im, q, d=0):
    edge(im, q, sun, 3)


def shotpose(t, i):
    un = sm(t, 6.4, 8.74)
    drift = sm(t, 8, 13.99)
    leave = sm(t, 13.02, 15.54)
    # One camera move from the wide input to the corresponding feature plane.
    if not i:
        x = mix(-580, 380, un) - 48 * drift - 1275 * leave
        y = 588 - 5 * drift
        w = 716
        h = w * 0.45
        yaw = -26 - 13 * drift
    else:
        x = mix(960, 1318, un)
        x = mix(x, 1199, leave)
        y = mix(540, 588, un)
        y = mix(y, 535, leave)
        w = mix(1112, 610, un)
        w = mix(w, 922, leave)
        h = mix(864, 610 * 488 / 628, un)
        h = mix(h, 922 * 488 / 628, leave)
        yaw = mix(0, -30, un)
        yaw = mix(yaw, -7, leave)
    a = -3.7 * un * (1 - leave)
    delta = mix(0, 36, sm(t, 6.75, 9.3)) + 13 * drift
    return A([x, y]), w, h, yaw, a, delta, un, drift, leave


def framequad(t, i, n=0):
    p, w, h, ang, a, g, u, v, s0 = shotpose(t, i)
    dep = n * g
    scale = 1 - n * 0.045 * sm(t, 6.75, 9.3)
    p = p + [dep, -dep * 0.44]
    return plane(p, w * scale, h * scale, ang, a, a * 0.77)


def stamp6(im, x, y, i, fid, a):
    if a <= 0.001:
        return
    writecam(im, [x - 100, y], i, str(fid), a, 28)


def stack6(im, t, i):
    k = "ab"[i]
    p, w, h, yaw, ang, g, u, v, s0 = shotpose(t, i)
    bright = sm(t, 7.25, 8.96)
    sep0 = sm(t, 6.65, 8.84)
    d = zdata[k]
    ix = int(d["index"])
    idx = int(round(mix(0 if not i else 31, ix, sm(t, 6.92, 9.21))))
    if i == 0 and p[0] < -420:
        return
    for n in range(6, -1, -1):
        vis = (1 - sm(t, 13.02, 14.7)) if n else 1
        if n:
            vis *= sm(t, 6.62 + 0.073 * n, 7.72 + 0.073 * n)
        if vis < 0.001:
            continue
        q = framequad(t, i, n)
        if q[:, 0].max() < 0 or q[:, 0].min() > 1920:
            continue
        frame = [idx, 5, 11, 17, 22, 26, 31][n]
        # The first feature plane is a temporal slice of M at A482/B499.
        if n:
            frame = (ix + n * 4) % 32
        col0 = native6(k, frame)
        if n:
            col0 = cv2.resize(col0, (464, 255))
        mix0 = sm(t, 9.18 + 0.28 * n, 10.56 + 0.28 * n)
        flatten = sm(t, 13.21, 15.18)
        if mix0 and flatten < 1:
            feat = pca6(k, 5 - min(n, 5))[0]
            # Front surface scans through the real intermediate activations on its way to the memory.
            if not n:
                zt = 5 * sm(t, 9.84, 13.18)
                low = int(zt)
                high = min(low + 1, 5)
                blend = zt - low
                feat = cv2.addWeighted(
                    pca6(k, low)[0], 1 - blend, pca6(k, high)[0], blend, 0
                )
            width = 768
            hh = round(width * col0.shape[0] / col0.shape[1])
            src = cv2.resize(col0, (width, hh), interpolation=cv2.INTER_CUBIC)
            dst = cv2.resize(feat, (width, hh), interpolation=cv2.INTER_NEAREST)
            gx = np.linspace(0, 1, width, dtype="f4")[None, :]
            gy = np.linspace(0, 1, hh, dtype="f4")[:, None]
            a = np.clip((mix0 * 1.27 - gx - 0.15 * gy) * 8, 0, 1)
            a *= 1 - np.clip((flatten * 1.27 - gx - 0.15 * gy) * 8, 0, 1)
            col0 = np.uint8(src * (1 - a[:, :, None]) + dst * a[:, :, None])
        a = 1 if not n else 1 - n * 0.065
        tile(im, col0, q, a * vis, (0.49 * u * (1 - 0.4 * s0)) if not n else 0)
        if n:
            edge(im, q, col(white, (229, 236, 241), vis), 3)
        if not n and t > 8.1 and t < 14.75:
            aa = sm(t, 8.1, 8.88) * (1 - sm(t, 13.6, 14.62))
            tmp = im.copy()
            flowgrid(tmp, q, sm(t, 8.12, 9.44), white, 1)
            im.paste(Image.blend(im, tmp, 0.47 * aa))
            if mix0 > 0.026 and mix0 < 0.94:
                pos = mix0 * 1.27 - 0.06
                uu = screen(np.clip([[pos, 0], [pos - 0.15, 1]], 0, 1), q)
                pathdraw(im, uu, white, 3)
    if t < 13.91:
        x = p[0] + 75
        clipident(im, i, x - 136, 880, fr(t, 7.87, 13.85, 0.68), None)
        formula(im, [x + 117, 879], ["M_A", "M_B"][i], fr(t, 11.77, 13.9), 39, pal[i])


def stackshot(t):
    im = page()
    for i in range(2):
        stack6(im, t, i)
    opener(im, 1, 31, 1 - sm(t, 6.4, 7.09))
    head6(im, "双机位输入", fr(t, 7.08, 9.76, 0.58))
    head6(im, "OpenD4RT    /    时空编码", fr(t, 9.72, 14.12, 0.57))
    script(
        im, "每个机位 32 帧", 960, 982, fr(t, 7.38, 9.21, 0.44), 31, slate, "mm", False
    )
    script(
        im,
        "每块 2 帧 × 16 × 16 像素       /       每路 4096 个时空块",
        960,
        982,
        fr(t, 9.14, 11.46, 0.49),
        30,
        slate,
        "mm",
        False,
    )
    script(
        im,
        "40 层 ViT-g     ·     4096 个时空块 + 1 个宽高比标记",
        960,
        982,
        fr(t, 11.45, 14.18, 0.48),
        30,
        slate,
        "mm",
        False,
    )
    return im


def front6(t):
    # The B image is the same object from video memory through the XYZ query.
    if t < 15.54:
        return framequad(t, 1)
    a = sm(t, 15.54, 21.7)
    b = sm(t, 21.7, 26.67)
    c1 = sm(t, 26.38, 29)
    x = 1199 + 84 * a - 39 * b - 49 * c1
    w = 922 + 38 * a - 14 * b + 17 * c1
    return plane(
        [x, 535 - 13 * a + 6 * b + 3 * c1],
        w,
        w * 488 / 628,
        -7 + 15 * a - 14 * b - 4 * c1,
        3 * math.sin((a + b) * pi / 2),
        -2.6 * math.sin(pi * b),
    )


def bcenter(q):
    return screen((zdata["b"]["uv"] * 255 + 0.5) / 256, q)[0]


def marker6(im, p, r, col0=sun):
    f.dot(im, p, r + 1, None, navy, 5)
    f.dot(im, p, r, None, col0, 3)


def lightstroke(im, p, c=sun, width=2):
    pathdraw(im, p, navy, width + 3)
    pathdraw(im, p, c, width)


def query_patch6(im, t, q):
    d = zdata["b"]
    u = d["uv"]
    p = bcenter(q)
    a = sm(t, 14.56, 15.59)
    ex = sm(t, 15.36, 16.94)
    shrink = sm(t, 18.64, 20.18)
    op = 1 - sm(t, 18.48, 19.46)
    head6(im, "球心查询    /    Query", fr(t, 14.53, 19.86, 0.62))
    if a > 0.001:
        marker6(im, p, round(13 + (1 - a) * 42))
    delta = 4.5 / 256
    orig = screen((d["uv"] * 255 + 0.5) / 256 + (A(Q0) * 2 - 1) * delta, q)
    mid = mix([354, 391], [175, 303], shrink)
    patch = mix(
        orig,
        plane(mid, 291 - shrink * 125, 291 - shrink * 174, -9 * ex + 9 * shrink, 1),
        ex,
    )
    if ex > 0:
        alpha = sm(ex, 0, 0.22) * op
        overlay = im.copy()
        for j, ii in [(1, 0), (2, 3)]:
            b0 = orig[ii]
            b1 = patch[j]
            lightstroke(overlay, [b0, b1], sun, 2)
        im.paste(Image.blend(im, overlay, alpha))
        px = np.uint8(255 * d["patch_input"].reshape(3, 9, 9).transpose(1, 2, 0))
        tile(
            im,
            cv2.resize(px, (414, 414), interpolation=cv2.INTER_NEAREST),
            patch,
            sm(ex, 0, 0.22),
            0.32 * ex,
        )
        edge(im, patch, col(white, tc, sm(ex, 0, 1)), 2)
    script(im, "球心邻域    ·    9 × 9", 354, 184, fr(t, 15.94, 19.16, 0.54), 28, tc)
    formula(
        im, [356, 638], r"(u,v)=(%.4f,\ %.4f)" % tuple(u), fr(t, 16.42, 19.27), 37, navy
    )
    script(
        im, "源帧     499         目标帧     499", 354, 742, fr(t, 16.88, 19.29), 28, tc
    )
    script(im, "参考相机     B 493", 354, 802, fr(t, 17.14, 19.37), 28, cb)
    script(
        im,
        "位置编码、时间嵌入和局部特征相加，得到球心查询",
        960,
        989,
        fr(t, 16.75, 19.44),
        31,
        slate,
        "mm",
        False,
    )
    stamp6(im, 1293, 980, 1, 499, fr(t, 14.65, 16.69, 0.45))


def matrix6(im, center, ar, w, h, a=1):
    if a <= 0.001:
        return
    x, y = center
    f.paste(im, ar, [x - w / 2, y - h / 2, x + w / 2, y + h / 2], a, cv2.INTER_NEAREST)


def response6(t):
    return min(7, max(0, int((t - 23.92) / 0.392)))


@lru_cache(None)
def heat6(l):
    z = zdata["b"]["cross_attention"][l, 0, 512:768].reshape(16, 16)
    tone = np.clip((np.log10(np.maximum(z, 1.0e-10)) + 8) / 7.2, 0, 1)
    rgba = colormaps["inferno"](tone)[:, :, :3]
    rgb = cv2.resize(native6("b", 5), (992, 768), interpolation=cv2.INTER_CUBIC)
    iv = cv2.INTER_NEAREST
    val = cv2.resize(tone, (992, 768), interpolation=iv)[:, :, None]
    color = cv2.resize(rgba * 255, (992, 768), interpolation=iv)
    a = 0.19 + 0.66 * val
    return np.uint8((1 - a) * rgb + a * color)


def stencil6(im, t, q):
    l = response6(t)
    strength = fr(t, 21.03, 27.57, 0.74)
    if strength > 0.001:
        hh = heat6(l)
        if 0 < l:
            spec = sm(t, 23.92 + l * 0.392, 24.08 + l * 0.392)
            if spec < 1:
                hh = cv2.addWeighted(heat6(l - 1), 1 - spec, hh, spec, 0)
        tile(im, hh, q, strength)
        grid = im.copy()
        flowgrid(grid, q, 1, white, 1)
        im.paste(Image.blend(im, grid, 0.27 * strength))
        z = zdata["b"]["cross_attention"][l, 0, 512:768]
        v, u = divmod(z.argmax(), 16)
        vv = screen((A(Q0) + [u, v]) / 16, q)
        if l == 0 and t > 21.58:
            tmp = im.copy()
            edge(tmp, vv, navy, 6)
            edge(tmp, vv, sun, 3)
            point = np.array([q[0, 0] + 121, q[0, 1] + 110])
            lightstroke(tmp, [vv[0], point + [104, 0]], sun, 2)
            ImageDraw.Draw(tmp).text(
                xy(point + [65, -8]),
                "9.38%",
                font=font(47, True),
                anchor="rm",
                stroke_width=3,
                stroke_fill=navy,
                fill=sun,
            )
            im.paste(Image.blend(im, tmp, fr(t, 21.58, 24.18, 0.42)))
        if t > 24.35:
            # Keep the searched location fixed while the surrounding context changes.
            marker6(im, bcenter(q), 13)


def links6(im, t, q):
    l = response6(t)
    mixout = sm(t, 26.47, 27.94)
    # q and memory are held next to the image. Data follow the camera plane, not free points.
    head6(im, "交叉注意力    /    Cross-Attention", fr(t, 19.72, 27.47, 0.55))
    if t < 20.18:
        ex = sm(t, 18.64, 20.18)
        x, y = mix([354, 391], [175, 303], ex)
    else:
        x, y = 175, 303
    uv = sm(t, 19.47, 20.24)
    if uv > 0:
        img = vector_img("b", "out_norm") if l == 0 else vector_img("b", "token", l - 1)
        matrix6(im, [x, y], img, 166, 117, uv * (1 - mixout))
        formula(im, [x, y - 114], f"q_{{{l}}}", uv * (1 - mixout), 46, lagoon)
    m = sm(t, 19, 20.28)
    pm = plane(mix([1037, 632], [180, 685], m), 186, 153, 12)
    if m > 0:
        tile(im, pca6("b", 5)[0], pm, m * (1 - mixout), 0.28)
        formula(im, [180, 550], "M_B", m * (1 - mixout), 42, cb)
    if t < 19.78:
        return
    for j, (nm, yy) in enumerate([("Q", 303), ("K", 543), ("V", 789)]):
        a = sm(t, 19.78 + 0.19 * j, 20.72 + 0.19 * j) * (1 - mixout)
        if a < 0.01:
            continue
        clr = cb if j else lagoon
        p = [[277, 303], [287, 657], [289, 715]][j]
        flow(im, p, [418, yy], t, a, clr, 2)
        if j != 0:
            tile(
                im,
                np.uint8(feature("b", nm, l) * [0.76, 0.81, 0.74] + [15, 21, 42]),
                plane([521, yy], 146, 113, 7),
                a,
                0.24,
            )
        else:
            matrix6(im, [521, yy], vector_img("b", "Q", l, 0, 10), 144, 99, a)
        formula(im, [521, yy - 97], nm, a, 41, clr)
        if j <= 1:
            ep = screen([0, 0.375], q)[0] - [15, 0]
            flow(im, [614, yy], ep, t, sm(t, 20.53, 21.42) * (1 - mixout), clr, 2)
        else:
            ep = screen([0, 0.74], q)[0] - [12, 0]
            join = A([688, yy])
            amp = sm(t, 22.54, 23.36) * (1 - mixout)
            flow(im, ep, join + [14, -22], t, amp, slate, 2)
            flow(im, [610, yy], join - [23, 0], t, amp, cb, 2)
            if amp > 0.01:
                f.dot(im, join, 19, white, col(white, tc, amp), 2)
                formula(im, join, r"\times", amp, 25)
                formula(im, join + [0, 64], "AV", amp, 31, tc)
    a = fr(t, 21.09, 27.26, 0.42)
    if a > 0.001:
        script(im, f"第 {l + 1} 层  /  8", 186, 845, a, 27, navy)
        for j in range(8):
            x = 83 + j * 26
            pathdraw(
                im,
                [(x, 884), (x + 20, 884)],
                col(white, lagoon if j <= l else sep, a),
                6,
            )
    formula(
        im,
        [960, 995],
        r"A=\mathrm{softmax}\!\left(QK^{\mathsf{T}}/\sqrt{80}\right)",
        fr(t, 19.91, 22.58, 0.43),
        43,
    )
    script(
        im,
        "第 1 层，第 1 头    ·    球心所在时空块的权重为 9.38%",
        960,
        985,
        fr(t, 22.52, 24.43, 0.36),
        31,
        tc,
    )
    formula(
        im,
        [960, 992],
        r"\mathrm{MultiHead}(q,M)=\mathrm{Concat}(A_1V_1,\ldots,A_{16}V_{16})\,W_O",
        fr(t, 24.43, 27.54, 0.45),
        39,
    )


def query6(t):
    im = stackshot(t) if t < 15.54 else page()
    q = front6(t)
    if t >= 15.54:
        tile(im, native6("b", 5), q, 1, 0.295)
    if t < 20.18:
        query_patch6(im, t, q)
    if 19 <= t < 27.54:
        start = im.copy() if t >= 27 else None
        links6(im, t, q)
        if start:
            im = f.fade(im, start, sm(t, 27, 27.54))
    if t >= 21:
        stencil6(im, t, q)
    if t > 27.07:
        im = xyz6(im, q, t)
    return im


@lru_cache(None)
def unit6(k):
    h, w = views[k]["xyz"].shape[1:3]
    return np.stack(
        np.meshgrid(
            np.linspace(0.5 / 256, 1 - 0.5 / 256, w),
            np.linspace(0.5 / 256, 1 - 0.5 / 256, h),
        ),
        2,
    ).astype("f4")


def pin6(pts, cam, uv, q, amount):
    # Lift all source samples from the video plane along the measured depth field.
    depth = (pts - cam.eye) @ cam.R.T
    orig = screen(uv, q)
    depth[:, :2] = mix(
        (orig - cam.center) * (-depth[:, 2:]) / cam.focal, depth[:, :2], amount
    )
    return depth @ cam.R + cam.eye


def markball(k, i, cam):
    return cam(native_pts(roll[k]["track_xyz_3d"][i, int(zdata[k]["qi"])]))


def opener_xyz(t):
    p = sm(t, 28.39, 31.04)
    split = sm(t, 30.27, 32.39)
    pos = mix([1195, 534], [1154, 541], p)
    pos = mix(pos, [1453, 519], split)
    sz = mix(0.755, 0.882, p)
    sz = mix(sz, 0.604, split)
    return nat_rig("b", -9 + 20 * p - 17.5 * split, -2 + 6 * p - 5 * split, sz, pos), sz


def xyz6(im, q, t):
    p = sm(t, 28.38, 31.12)
    split = sm(t, 30.27, 32.39)
    a = fr(t, 27.48, 30.77, 0.49)
    cam, mag = opener_xyz(t)
    z = zdata["b"]
    if t >= 28.37:
        pts = native_pts(views["b"]["xyz"][5])
        rgb = truecolors("b", 5)
        uv = unit6("b")
        rr = np.linalg.norm((uv - z["uv"]) * [1, 0.82], axis=2)
        # The spreading front visualizes dense decoding. Location and color always come from the same source pixel.
        stage = np.clip((t - 28.42) / 1.46 - rr * 0.88, 0, 1)
        stage = np.clip(stage * 1.54, 0, 1)
        stage = stage**2 * (3 - 2 * stage)
        keep = views["b"]["vis"][5] > 0
        xyz = pin6(pts[keep], cam, uv[keep], q, stage[keep, None])
        s.begin(cam)
        starmap(xyz, rgb[keep], cam, 1, 4.6 + mag)
        raw = s.finish()
        im = f.fade(im, raw, sm(t, 28.38, 29.32))
        p = clip((t - 28.42) / 1.46) * 1.54
        p = p**2 * (3 - 2 * p)
    else:
        p = 0
    pt = mix(bcenter(q), markball("b", 5, cam), p)
    head6(im, "球心的三维位置", fr(t, 27.48, 29.83, 0.51))
    head6(im, "逐点查询    /    四维重建", fr(t, 29.79, 32.86, 0.6))
    if a > 0:
        x0 = 334 - 230 * sm(t, 30.14, 31.38)
        vec(im, [x0, 294], [181, 116], ("b", "token", 7), a, t)
        formula(im, [x0, 183], r"q_8", a, 44, ca)
        flow(
            im,
            [x0, 372],
            [x0, 480],
            t,
            sm(t, 27.53, 28.13) * (1 - split),
            col(white, navy, a),
        )
        script(im, "三维坐标回归", x0, 533, a, 31, tc)
        formula(
            im,
            [x0, 627],
            r"(%.3f,\ %.3f,\ %.3f)" % tuple(z["xyz_3d"].ravel()),
            a,
            41,
            tc,
        )
        script(im, "参考相机    B 493", x0, 737, a, 27, cb)
        q0 = [x0 + 258, 627]
        if a > 0.49 and t > 28.1:
            side = im.copy()
            ab = mix(q0, pt, sm(t, 28.02, 28.94))
            lightstroke(side, [q0, ab], sun, 2)
            im.paste(Image.blend(im, side, fr(t, 28.09, 30.61, 0.49)))
    if t <= 30.95:
        strength = 1 - sm(t, 30.24, 30.95)
        side = im.copy()
        marker6(side, pt, 15 + int(3 * math.sin((t - 27) * pi)))
        im.paste(Image.blend(im, side, strength))
    script(
        im,
        "B 机位每帧查询 320 × 248 个三维点",
        960,
        992,
        fr(t, 29.46, 31.89, 0.56),
        29,
        slate,
        "mm",
        False,
    )
    if t >= 30.32:
        a1 = sm(t, 30.32, 32.39)
        c0 = nat_rig("a", -12 + 6 * a1, -0.5 + 0.9 * a1, 0.567, [-486 + 951 * a1, 538])
        other = raw_cloud("a", 0, c0, 4.04)
        im = ImageChops.darker(im, other)
        for j, x in enumerate([465, 1453]):
            stamp6(im, x, 884, j, [451, 499][j], sm(t, 31.38, 32.39))
    return im


def wideviews(t):
    # Both point sets follow a single dolly move. RGB frames switch only along the input time axis.
    focusa = sm(t, 32.39, 34.38)
    sweep = sm(t, 38.39, 40.38)
    reset = sm(t, 44.76, 46.66)
    im = page()
    seqA = np.interp(
        t,
        [32.39, 32.92, 33.92, 34.93, 35.95, 36.64, 37.35, 37.88, 38.38, 39.14, 40.18],
        [0, 0, 8, 15, 22, 24, 26, 27, 28, 31, 31],
    )
    seqB = np.interp(
        t,
        [32.39, 33.82, 39.81, 40.39, 41.76, 43.24, 44.06, 45.3],
        [5, 0, 0, 1, 5, 12, 16, 31],
    )
    seqA = mix(seqA, 28, sm(t, 39.34, 40.16))
    seqA = mix(seqA, 24, sm(t, 44.79, 46.48))
    seqB = mix(seqB, 9, sm(t, 45.31, 46.59))
    for i, k in enumerate("ab"):

        def move(a, b, c0, d):
            return mix(mix(mix(a, b, focusa), c0, sweep), d, reset)

        x = move(*([[465, 739, 250, 474], [1453, 1697, 1162, 1435]][i]))
        y = move(*([[538, 546, 505, 529], [519, 510, 535, 523]][i]))
        mag = move(*([[0.567, 0.868, 0.237, 0.575], [0.604, 0.241, 0.845, 0.589]][i]))
        j = int(round([seqA, seqB][i]))
        yaw = move(*([[-6, -13, 6, -9], [-6.5, 6, -9, 9]][i]))
        yaw += (
            (sm(t, 33.67, 38.51) * 21 * (1 - sweep))
            if not i
            else (sm(t, 39.81, 45.51) * 21 * (1 - reset))
        )
        pitch = move(*([[0.4, 3.5, 1, -1], [-1, 1, 2.2, 1]][i]))
        cam = nat_rig(k, yaw, pitch, mag, [x, y])
        proxy = focusa * (1 - sweep) if i else sweep * (1 - reset)
        if proxy > 0.002:
            w = [387, 341][i]
            q = plane(
                [x, y],
                w,
                w / float(inp[k]["native_aspect_ratio"]),
                (-1 if i else 1) * 11,
            )
            m = views[k]["vis"][j] > 0
            partial = pin6(
                native_pts(views[k]["xyz"][j][m]), cam, unit6(k)[m], q, 1 - proxy
            )
            s.begin(cam)
            starmap(partial, truecolors(k, j)[m], cam, 1, 2.06 + 4.46 * mag)
            raw = s.finish()
            tile(raw, native6(k, j), q, sm(proxy, 0.48, 0.97), 0.37 * proxy)
            if proxy > 0.94 and j in inp[k]["qi"]:
                xy6 = inp[k]["quv"][list(inp[k]["qi"]).index(j)]
                marker6(raw, screen((xy6 * 255 + 0.5) / 256, q)[0], 10)
        else:
            raw = raw_cloud(k, j, cam, 2.06 + 4.46 * mag)
        im = ImageChops.darker(im, raw)
        # Camera IDs are attached to each drifting reconstruction.
        stamp6(
            im,
            x,
            move(884, [975, 720][i], [672, 956][i], 879),
            i,
            views[k]["frames"][j],
            1,
        )
        u = inp[k]
        a = (1 - sweep if not i else sweep) * (1 - reset)
        if j in u["qi"] and a > 0.002:
            n = list(u["qi"]).index(j) + 1
            pts = cam(native_pts(roll[k]["track_xyz_3d"][u["qi"][:n], np.arange(n)]))
            tmp = im.copy()
            draw_ribbons(tmp, pts, n, pal[i])
            im.paste(Image.blend(im, tmp, a))
    head6(im, "逐点查询    /    四维重建", fr(t, 29.79, 32.86, 0.6))
    head6(im, "近景    /    掌上球心与抬手", fr(t, 32.94, 38.98, 0.63))
    head6(im, "全景    /    抛球与击球", fr(t, 39.19, 45.39, 0.63))
    head6(im, "跨机位配准", sm(t, 45.42, 46.32))
    script(
        im,
        "以同一处台角为基准，回看近景第 388 帧",
        960,
        994,
        sm(t, 45.45, 46.26),
        30,
        slate,
        "mm",
        False,
    )
    return im


def todepth6(t):
    page0 = page()
    flat = sm(t, 46.7, 48.4)
    dep = sm(t, 47.61, 48.95)
    cut = sm(t, 48.14, 49.67)
    for i, k in enumerate("ab"):
        j = [24, 9][i]
        cam = nat_rig(
            k, [-9, 9][i], [-1, 1][i], [0.575, 0.589][i], [[474, 529], [1435, 523]][i]
        )
        q = [plane([476, 525], 842, 842 / 2.22222, -9), match_quad(17.65, 1)][i]
        half = plane([1434, 525], 800, 800 * 488 / 628, 9) if i else q
        qa = mix(half, q, cut)
        b0 = inp[k]["crop_xyxy"]
        b1 = f.src[k]["crop_xyxy"]
        if flat < 1:
            pts = native_pts(views[k]["xyz"][j])
            rgb = truecolors(k, j)
            uv = unit6(k)
            keep = views[k]["vis"][j] > 0
            xyz = pin6(pts[keep], cam, uv[keep], half, 1 - flat)
            s.begin(cam)
            starmap(xyz, rgb[keep], cam, 1, 4.6 if i == 0 else 4.7)
            page0 = ImageChops.darker(page0, s.finish())
        if t > 47.56:
            box = mix(b0, b1, cut)
            pic = f.crop(
                f.native([482, 504][i]),
                box,
                860,
                round(860 * (box[3] - box[1]) / (box[2] - box[0])),
            )
            tile(page0, pic, qa, sm(t, 47.56, 48.39), 0.57)
            # Keep the B crop consistent with its own dedicated high-resolution registration run.
            if not i:
                tile(page0, f.magma("a", 24), q, dep, 0.61 * dep)
            else:
                m = sm(t, 48.83, 49.89)
                q1 = screen(
                    (A(Q0) * (b1[2:] - b1[:2]) + b1[:2] - box[:2])
                    / (box[2:] - box[:2]),
                    qa,
                )
                if 0.03 < cut < 0.97:
                    tmp = page0.copy()
                    edge(tmp, q1, sun, 3)
                    page0 = f.fade(page0, tmp, fr(t, 48.18, 49.67, 0.41))
                tile(page0, f.magma("b", 9), q1, m, 0.61 * m)
        fadeid = 1 - sm(t, 47.81, 48.41)
        stamp6(page0, [474, 1435][i], 879, i, [482, 504][i], fadeid)
        label(
            page0,
            q.mean(0) + [0, -(255 if not i else 395)],
            ["A    /    482", "B    /    504"][i],
            sm(t, 48.45, 49.38),
            30,
            pal[i],
            "mm",
            True,
        )
    head6(page0, "跨机位配准", 1 - sm(t, 48.11, 48.78))
    script(
        page0,
        "以同一处台角为基准，回看近景第 388 帧",
        960,
        994,
        1 - sm(t, 47.68, 48.26),
        30,
        slate,
        "mm",
        False,
    )
    if t >= 48.18:
        page0 = f.fade(page0, prior(), sm(t, 48.93, 50))
    return page0


def reel(t):
    if t < 6.4:
        return first6(t)
    if t < 14.5:
        return stackshot(t)
    if t < 32.39:
        return query6(t)
    if t < 46.7:
        return wideviews(t)
    return todepth6(t)
