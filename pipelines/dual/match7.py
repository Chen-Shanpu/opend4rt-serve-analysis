"""Local render of the measured correspondences, cloud fusion and table.
Run with python -B match7.py. Input geometry and shared modules are read-only.
"""

from reel6 import *
from typography import font
import time

# motion.py loads the geometry-only solution into continuous. Keep those actual
# arrays, the measured landmarks and the existing camera path throughout.
data, meta, phot = c.data, c.meta, c.phot
navy, blue = (34, 44, 54), (40, 94, 132)
slate, pale = (94, 109, 121), (129, 153, 170)
ca, cb = navy, blue
pal = [ca, cb]
cloud_cols = [navy, pale]
stops = A([(24, 40, 60), (46, 90, 125), (112, 156, 183), (224, 235, 239)])
lut7 = np.stack(
    [
        np.interp(np.linspace(0, 1, 256), (0, 0.33, 0.65, 1), channel)
        for channel in stops.T
    ],
    axis=1,
).astype("uint8")


@lru_cache(2)
def depth7(k, j):
    return lut7[f.depth(k)[j]]


def label(im, p, txt, fade=1, size=30, c=navy, anchor="mm", bold=False):
    if fade <= 0.001:
        return
    if bold:
        # True titles share one size, even when projected points pass behind them.
        d = ImageDraw.Draw(im)
        d.text(
            xy(p),
            str(txt),
            font=font(34, True),
            fill=col(white, navy, fade),
            anchor=anchor,
            stroke_width=3,
            stroke_fill=white,
        )
    else:
        tx(im, *p, txt, size, col(white, c, fade), False, anchor)


def formula(im, p, txt, fade=1, size=34, c=navy, anchor="mm"):
    if fade > 0.001:
        mt(im, *p, txt, size, col(white, c, fade), anchor)


def icon(im, x, y, k, sc=1, dirn=1):
    a = dirn * sc
    v = A([x, y]) + A(
        [[47 * a, -34 * sc], [91 * a, -23 * sc], [91 * a, 31 * sc], [47 * a, 18 * sc]]
    )
    axis_icon(im, [x, y], v, pal[k], ext=1.69, thick=3)


def stamp(im, x, y, k, t2, sz=29):
    icon(im, x, y, k, 0.72)
    tx(im, x + 94, y - 2, "AB"[k] + "   " + t2, sz, pal[k], False)


def leadline(im, a, b):
    pathdraw(im, [a, b], navy, 4)
    pathdraw(im, [a, b], white, 1)


def mark(im, p, j, r=12, filled=False):
    # Same symbols in both exposures. Leave each measured centre exposed.
    x, y = xy(p)
    if j == 0:
        if filled:
            f.dot(im, p, r, navy, white, 2)
        else:
            f.dot(im, p, r + 2, None, navy, 6)
            f.dot(im, p, r, None, white, 2)
        return
    shape = (
        A([[0, -1], [1, 0], [0, 1], [-1, 0]])
        if j == 1
        else A([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    )
    pts = shape * r + p
    if filled:
        f.poly(im, pts, navy, white, 2)
    else:
        pts = np.vstack([pts, pts[0]])
        pathdraw(im, pts, navy, 5)
        pathdraw(im, pts, white, 2)


def detail(im, pt, j):
    offset = A([[159, 63], [105, -39], [133, -44]])[j]
    word = geom["links"][j]["label"]
    end = pt + offset
    leadline(im, pt + offset / np.linalg.norm(offset) * [12, 12, 11][j], end)
    x, y = xy(end)
    face = font(28)
    dr = ImageDraw.Draw(im)
    dr.rectangle((x, y - 22, x + 134, y + 22), fill=navy, outline=white, width=1)
    dr.text((x + 67, y - 2), word, font=face, fill=white, anchor="mm")


def qmark(im, p, color=blue, r=10):
    f.dot(im, p, r + 2, None, navy, 5)
    f.dot(im, p, r, None, white, 2)
    f.dot(im, p, 3, color, white, 1)


def rim(im, p, r, col0=blue):
    f.dot(im, p, r + 2, None, navy, 5)
    f.dot(im, p, r, None, white, 2)


def edges_only(t):
    im = page()
    fadein = sm(t, 17.65, 19.15)
    zoom = sm(t, 19.77, 21.72) * (1 - sm(t, 24, 25.68))
    prev = [depth7("a", 24), depth7("b", 9)]
    pp = []
    lines = geom["links"]
    for i, kk in enumerate("ab"):
        pic = [view_a, f.native(504)][i]
        box0 = A([fulla, fullb][i])
        box1 = A([[515, 532, 762, 711], [672.65, 428.65, 699.6, 448.22]][i])
        q0 = match_quad(min(t, 26), i)
        if not i:
            q0 = screen([[0, 0], [1, 0], [1, 492 / 606], [0, 492 / 606]], q0)
        if fadein < 1 and i == 0:
            q0 = mix(plane([476, 525], 842, 842 / 2.22222, -9), q0, fadein)
        cx = 463 + i * 994
        qa = mix(q0, plane([cx, 526], 754, 546, 0, 0), zoom)
        box = mix(box0, box1, zoom)
        if i == 0:
            box[[0, 2]] = mix(box0[[0, 2]], box1[[0, 2]], 1 - (1 - zoom) ** 2.25)
            box[1] = mix(box0[1], box1[1], 1 - (1 - zoom) ** 1.55)
            box[3] = mix(box0[3], box1[3], sm(zoom, 0.75, 1))
        if fadein < 1:
            im0 = prev[i]
            tile(im, im0, qa, 1, 0.61)
        if not i and fadein < 0.74:
            tile(im, f.rgb("a", 24), qa, sm(t, 17.65, 18.26), 0.55)
        a = sm(t, 18.17, 18.96) if not i else sm(t, 17.7, 18.6)
        if a:
            tile(
                im,
                f.crop(
                    pic, box, 910, round(910 * (box[3] - box[1]) / (box[2] - box[0]))
                ),
                qa,
                a,
                0.61,
            )
        if t < 18.42:
            label(
                im,
                qa.mean(0) + [0, -(255 if not i else 395)],
                ["A    /    482", "B    /    504"][i],
                1 - sm(t, 17.65, 18.42),
                30,
                pal[i],
                "mm",
                False,
            )
        if t > 18.38:
            v = im.copy()
            stamp(v, cx - 102, 90, i, "388" if not i else "504", 30)
            im = f.fade(im, v, sm(t, 18.38, 18.85))
        uv = A([l[kk + "_uv"] for l in lines])
        pp.append(rmap(uv, box, qa))
        if t > 18.74:
            v = im.copy()
            q = sm(t, 18.74, 19.84)
            if i:
                ep = [f.corn[2], f.corn[0]]
            else:
                ep = [[1190, 599], [631, 386]]
            for pt in ep:
                tgt = A(pt) - uv[0]
                slope = (np.where(tgt < 0, box[:2], box[2:]) - uv[0]) / tgt
                pp2 = rmap([uv[0] + tgt * min(1.0, slope.min() * 0.96)], box, qa)[0]
                p1 = pp[-1][0]
                end = mix(p1, pp2, q)
                leadline(v, p1, end)
            im = f.fade(im, v, q * (1 - 0.88 * zoom))

    if t < 18.64:
        y = 1 - sm(t, 17.65, 18.64)
        formula(im, [948, 964], r"\rho=1/Z_{\rm cam}", y, 35)
        f.paste(im, lut7[None], (805, 1010, 1091, 1023), y)
        label(im, [770, 1015], "远", y, 24)
        label(im, [1126, 1015], "近", y, 24)
    label(im, [960, 88], "几何特征匹配", on(t, 18.28, 26.17, 0.59), bold=True)
    label(
        im, [960, 973], "两条白线交于球台近端左角", on(t, 18.9, 21.23, 0.44), 31, navy
    )
    label(im, [960, 973], "同一台角的三处细节", on(t, 21.26, 24.52, 0.42), 31, navy)
    label(
        im, [960, 973], "用同一台角和两条台边做局部配准", sm(t, 24.52, 25.16), 30, navy
    )
    for j in range(3):
        if j == 0:
            show = sm(t, 19.26, 19.86)
        else:
            show = on(t, 21.0 + j * 0.73, 24.26, 0.35)
        if show <= 0:
            continue
        v = im.copy()
        l, r = [pt[j] for pt in pp]
        # One connection at a time. Color and shape of the endpoints are shared by the two views.
        q = 1 - zoom if not j else 0
        st = [20.85, 21.89, 22.94][j]
        rise = on(t, st, st + 1.03, 0.14)
        if q > 0.001:
            a = v.copy()
            lead(a, [l, l + [185, 308], r + [-65, 302], r], 1, t * 0.82, blue, 3)
            v = f.fade(v, a, q)
        if rise:
            ly = 419 if j == 0 else 334 if j == 1 else 845
            mid = np.array([960, ly])
            for p in (l, r):
                vec = mid - p
                leadline(v, p + vec / np.linalg.norm(vec) * [12, 13, 11][j], mid)
            mark(v, mid, j, [23, 29, 21][j], True)
            tx(v, *mid, "CIF"[j], 26, white, False, "mm")
        for pt in [l, r]:
            h = zoom * sm(t, 20.62, 21.2)
            if (h > 0.4 and j == 0) or j:
                detail(v, pt, j)
            mark(v, pt, j, [12, 14, 10][j])
        im = f.fade(im, v, show)
    return im


@lru_cache(1)
def lastpair7():
    return edges_only(26.0)


def wirecam(im, cam, i, fn, t, alpha):
    if alpha < 0.005:
        return
    k = "ab"[i]
    c = pal[i]
    # Draw a reduced glyph along the inferred optical axis, projecting the actual frustum orientation.
    fr = data[k + "_frustum"]
    frfar = data[k + "_frustum_far"]
    middle = frfar[1:].mean(0)
    origin = fr[0]
    ax = s.unit(origin - middle)
    q = sm(t, 28.25, 30.3)
    target = mix(middle, pivot, q * 0.79)
    ll = mix([0.95, 1.77][i], [0.704, 0.504][i], q)
    if i:
        ll += 0.132 * on(t, 30.89, 32.3, 0.47)
    o = target + ax * ll
    r = mix([1.39, 0.46][i], [0.713, 0.162][i], q)
    pp = fr[1:] - origin
    pp = pp.mean(0) * 0.78 + (pp - pp.mean(0)) * 1.25
    verts = cam(fn(o + r * pp))
    eye = cam(fn(o))
    cc = cam(fn(target))
    # optical axis, true orientation and thumbnail in the image plane
    temp = im.copy()
    pathdraw(temp, [eye, cc], white, 5, 9)
    pathdraw(temp, [eye, cc], c, 2, 9)
    axis_icon(temp, eye, verts, c, None, phot[i][:208] if not i else phot[i], 1, 3)
    h = eye + [(-21 if not i else 34), (-37 if not i else -22)]
    f.dot(temp, h, 22, c, white, 2)
    tx(temp, *h, "AB"[i], 27, white, False, "mm")
    im.paste(f.fade(im, temp, alpha))


def align3(t):
    cam = regcam(t)
    u = sm(t, 26, 28.46)
    v = sm(t, 28.04, 29.89)
    done = sm(t, 30.24, 32.57)
    rf = sm(t, 32.54, 33.86)
    fuse = sm(t, 33.99, 34.86)
    pull = sm(t, 35.84, 37.4)
    gold = sm(t, 36.45, 37.91)
    s.begin(cam)
    if fuse < 1:
        for i, k in enumerate("ab"):
            cv = frm_loc(i, t, cam)
            uv, init, end, ids, pic = cloud_layer(i)
            pts = cv(mix(init, end, rf))
            if u < 1:
                z = (pts - cam.eye) @ cam.R.T
                mapped = screen(uv, match_quad(26, i))
                z[:, :2] = mix(
                    (mapped - cam.center) * (-z[:, 2:]) / cam.focal, z[:, :2], u
                )
                pts = z @ cam.R + cam.eye
            yes = ids >= 0
            col0 = A(cloud_cols[i]) / 255
            rgb = mix(
                pic[yes],
                col0[None] + 0.115 * (pic[yes].mean(1, keepdims=True) - 0.4),
                v,
            )
            if fuse:
                pts[yes] = mix(pts[yes], data["fused_xyz"][ids[yes]], fuse)
            starmap(pts[yes], rgb, cam, 1, 5 + v * (1 + i * 2))
            if v < 1:
                starmap(pts[~yes], pic[~yes], cam, 1 - v, 4.8 - 1.1 * u)
    im = s.finish()
    if fuse > 0 and gold < 1:
        s.begin(cam)
        rgb = A([white, navy, pale, blue])[data["fused_source"]] / 255
        starmap(data["fused_xyz"], rgb, cam, 1, 9)
        # Hollow centres identify genuinely shared voxels, projected at the same XYZ.
        both = data["fused_source"] == 3
        starmap(data["fused_xyz"][both], np.ones((both.sum(), 3)), cam, 1, 3.75)
        im = f.fade(im, s.finish(), fuse)
    if u < 0.23:
        im = f.fade(lastpair7(), im, sm(u, 0, 0.23))
    if pull > 0:
        s.begin(cam)
        s.cloud().render(2, 1, 1, 28)
        bb = s.finish()
        im = f.fade(im, bb, pull)
        if gold:
            s.begin(cam)
            s.draw_table()
            im = f.fade(im, s.finish(), gold)
        bb4 = cam(A(f.align()["b_similarity"]["aligned_xyz_m"]))
        rr = cam(f.tab)
        hh = im.copy()
        if gold < 0.92:
            for a, b in zip(bb4, rr):
                qmark(hh, a, blue, 8)
                pathdraw(hh, [a, mix(a, b, sm(t, 36.37, 37.34))], navy, 2, 8)
        if gold:
            for b in rr:
                rim(hh, b, round(1 + 10 * gold))
        im = f.fade(im, hh, sm(t, 36.04, 36.66))
    if t < 33.28:
        # guide lines identify homologous boundary directions
        line = on(t, 28.65, 33.39, 0.7)
        anchors = []
        for i in range(2):
            fn = frm_loc(i, t, cam)
            if line:
                a, b, c = cam(fn([C, C + [0.565, 0, 0], C + [0, 0.404, 0]]))
                base = im.copy()
                for end in (b, c):
                    pp = mix(a, end, sm(t, 28.7, 29.98))
                    pathdraw(base, [a, pp], white, 6)
                    pathdraw(base, [a, pp], pal[i], 3)
                qmark(base, a, blue, 10)
                anchors.append(a)
                im = f.fade(im, base, line)
        if anchors and done < 0.93:
            l = on(t, 29.47, 32.32, 0.52)
            if l:
                for di in [[0, 0, 0], [0.55, 0, 0], [0, 0.40, 0]]:
                    a, b = [cam(frm_loc(i, t, cam)(C + di)) for i in range(2)]
                    pp = mix(a, b, sm(t, 29.48, 30.37))
                    pathdraw(im, [a, pp], col(white, slate, l), 2, 8)
                    f.dot(im, mix(a, pp, t * 1.21 % 1), 4, navy)
        for i in range(2):
            wirecam(im, cam, i, frm_loc(i, t, cam), t, on(t, 29.32, 33.11, 0.55))
    label(
        im,
        [960, 79],
        "双视角点云反投影",
        on(t, 26.55, 28.68, 0.47),
        36,
        navy,
        "mm",
        True,
    )
    for i, x in enumerate([450, 1430]):
        h = on(t, 26.4, 29.51, 0.54)
        if h:
            box = im.copy()
            stamp(box, x - 127, 994, i, ["388", "504"][i], 29)
            im = f.fade(im, box, h)
    label(
        im,
        [960, 78],
        "近端左角的局部点云配准",
        on(t, 28.75, 32.36, 0.53),
        36,
        navy,
        "mm",
        True,
    )
    k = on(t, 29.47, 32.51, 0.43)
    if k:
        for x, c, title in [
            (524, navy, "A    23 216 点"),
            (1212, pale, "B    1 704 点"),
        ]:
            f.dot(im, [x, 996], 8, col(white, c, k))
            label(im, [x + 26, 996], title, k, 29, navy, "lm", False)
        formula(im, [960, 996], r"\mathbf{X}=sR\hat{\mathbf{x}}+\mathbf{t}", k, 33)
    tt = on(t, 32.47, 34.52, 0.37)
    if tt:
        n = min(5, int(clip((t - 32.54) / 1.43) * 6))
        label(im, [960, 77], f"点到面 ICP　 第 {n + 1} 轮", tt, 34, navy, "mm", True)
        label(im, [928, 983], "近邻距离中位数", tt, 30, slate, "rm")
        formula(
            im,
            [967, 983],
            r"%.2f\ \mathrm{mm}" % (meta["iterations"][n]["median_nn_m"] * 1000),
            tt,
            41,
            ca,
            "lm",
        )
    a = on(t, 34.45, 36.42, 0.46)
    if a:
        label(im, [960, 77], "12 mm 体素融合", a, 36, navy, "mm", True)
        for x, c, title in [
            (
                454,
                navy,
                "仅 A    " + format(meta["fusion"]["a_only"], ",").replace(",", " "),
            ),
            (841, blue, "共同观测    " + str(meta["fusion"]["both_views"])),
            (1312, pale, "仅 B    " + str(meta["fusion"]["b_only"])),
        ]:
            f.dot(im, [x, 991], 9, col(white, c, a))
            if c == blue:
                f.dot(im, [x, 991], 4, white)
            label(im, [x + 26, 991], title, a, 30, navy, "lm", False)
    # Keep clear of the far corner that passes across the upper centre.
    label(
        im,
        [90, 84],
        "B 机位与标准球台的四角配准",
        on(t, 36.33, 37.96, 0.45),
        34,
        navy,
        "lm",
        True,
    )
    return im


def meter(im, cam, i, j, offset, sgn, txt, u):
    p0, p1 = cam([f.tab[i], f.tab[j]])
    p, q = cam([f.tab[i] + offset, f.tab[j] + offset])
    c = col(white, slate, u)
    a = mix(p, q, 0.63 if i == 1 else 0.47)
    v = s.unit(p - q)
    d = A([-v[1], v[0]])
    if np.dot(d, p - p0) < 0:
        d = -d
    for base, pnt in [(p0, p), (p1, q)]:
        pathdraw(im, [base + d * 7, pnt + d * 12], c, 1)
        pathdraw(im, [pnt - d * 8, pnt + d * 8], c, 3)
    pathdraw(im, [p, mix(p, q, u)], c, 2)
    ang = -math.degrees(math.atan2((q - p)[1], (q - p)[0]))
    if ang > 90:
        ang -= 180
    if ang < -90:
        ang += 180
    from typography import math_sprite

    sprite = math_sprite(txt, 38, navy)
    sprite = sprite.rotate(ang, Image.Resampling.BICUBIC, expand=True)
    if u < 1:
        sprite.putalpha(sprite.getchannel("A").point(lambda x: int(x * u)))
    im.paste(sprite, xy(a + d * 40 - A(sprite.size) / 2), sprite)


def worldaxes(im, cam, u):
    origin = cam([0, 0, 0])
    for direction, color, txt in [
        (s.X, navy, "X"),
        (s.Y, slate, "Y"),
        (s.Z, blue, "Z"),
    ]:
        v = cam(direction * 0.57)
        q = mix(origin, v, u)
        b = q - origin
        if np.linalg.norm(b) < 4:
            continue
        v = s.unit(b)
        n = A([-v[1], v[0]])
        pathdraw(im, [origin, q - v * 8], white, 6)
        pathdraw(im, [origin, q - v * 8], color, 3)
        f.poly(im, [q, q - v * 17 + n * 7, q - v * 17 - n * 7], color, white)
        if u > 0.72:
            p = q + v * 21
            f.dot(im, p, 18, white)
            formula(im, p, txt, 1, 28, color)
    f.dot(im, origin, 6, navy, white, 2)


def orbit(t):
    cam = cam_path(t)
    s.begin(cam)
    fade = 1 - sm(t, 35.55, 37.6)
    if fade:
        s.draw_table()
    im = s.finish()
    if fade < 1:
        im = f.fade(page(), im, fade)
    if t < 29.7:
        a = on(t, 26.98, 28.96, 0.44)
        if a:
            meter(im, cam, 3, 2, A([0, -0.235, 0]), 1, r"1.525\,\mathrm{m}", a)
            meter(im, cam, 1, 2, A([0.255, 0, 0]), 1, r"2.740\,\mathrm{m}", a)
        for p in cam(f.tab):
            q = 1 - sm(t, 26.4, 27.65)
            if q > 0.12:
                rim(im, p, max(2, round(11 * q)), blue)
        formula(
            im,
            (960, 99),
            r"\min_{s,R,\mathbf{t}}\,\sum_{i=1}^4 \|sR\hat{\mathbf{p}}_i+\mathbf{t}-\mathbf{p}_i\|^2",
            on(t, 26.00, 29.45, 0.6),
            40,
            navy,
        )
    if 29.1 < t < 33.9:
        q = on(t, 29.1, 33.9, 0.82)
        if q > 0.01:
            overlay = im.copy()
            worldaxes(overlay, cam, q)
            im = f.fade(im, overlay, min(1, q * 2))
    return im


def matching(t):
    if t < 26:
        return edges_only(t)
    if t < 38:
        return align3(t)
    return orbit(26.23 + (t - 38) * 0.98)


def render():
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-framerate",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-preset",
        "fast",
        "-threads",
        "7",
        "-movflags",
        "+faststart",
        str(D / "match7.mp4"),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    start = time.perf_counter()
    try:
        for i in range(530, 1245):
            pic = matching(i / 30)
            proc.stdin.write(pic.tobytes())
            if i % 60 == 0:
                print(
                    i - 529,
                    "/715",
                    round(time.perf_counter() - start, 1),
                    "s",
                    flush=True,
                )
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encoder")


if __name__ == "__main__":
    render()
