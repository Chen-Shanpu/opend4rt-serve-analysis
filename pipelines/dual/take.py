import numpy as np, cv2, math, sys, subprocess
from PIL import Image, ImageDraw, ImageFilter
from functools import lru_cache
import film as f
from film import (
    sm,
    mix,
    clip,
    col,
    pathdraw,
    tx,
    mt,
    white,
    ink,
    page,
    grey,
    xy,
    grid_map,
    trace,
)
import space as s
from space import A, W, H

D = f.D
cv2.setNumThreads(3)
pi = math.pi
FPS = 30
END = 42
navy = (16, 44, 79)
slate = (71, 93, 113)
coral = (218, 80, 34)
teal = (0, 119, 127)
lemon = (255, 197, 52)


def on(t, a, b, r=0.52):
    return sm(t, a, a + r) * (1 - sm(t, b - r, b))


def label(im, p, txt, fade=1, size=31, c=navy, anchor="mm", bold=False):
    if fade > 0.001:
        tx(im, *p, txt, size, col(white, c, fade), bold, anchor)


def formula(im, p, txt, fade=1, size=34, c=navy, anchor="mm"):
    if fade > 0.001:
        mt(im, *p, txt, size, col(white, c, fade), anchor)


def plane(center, w, h, yaw=0, pitch=0, rz=0):
    # A rectangle in camera space rotated about its own horizontal and vertical axes.
    y, p, a = np.deg2rad([yaw, pitch, rz])
    u = A([math.cos(y), 0, math.sin(y)])
    v = A([-math.sin(p) * math.sin(y), math.cos(p), math.sin(p) * math.cos(y)])
    q = A([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ A([u * w * 0.5, v * h * 0.5])
    q = q[:, :2] * 2300 / (2300 + q[:, 2:])
    return center + q @ A([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])


def screen(uv, quad):
    Q = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(quad)
    )
    return cv2.perspectiveTransform(np.float32(uv).reshape(1, -1, 2), Q)[0]


def tile(im, px, Q, a=1, shade=0):
    if a <= 0:
        return
    x, y = np.maximum(np.floor(Q.min(0)).astype(int) - 2, 0)
    r, b = np.minimum(np.ceil(Q.max(0)).astype(int) + 3, [W, H])
    if x >= r or y >= b:
        return
    if shade > 0:
        sh = Image.new("L", (W // 4, H // 4), 0)
        ImageDraw.Draw(sh).polygon(
            [xy(t) for t in (Q + [0, 17]) / 4], round(shade * 71 * a)
        )
        sh = sh.filter(ImageFilter.GaussianBlur(6)).resize(
            (W, H), Image.Resampling.BILINEAR
        )
        im.paste((28, 46, 65), (0, 0, W, H), sh)
    h, w = px.shape[:2]
    M = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(Q - [x, y])
    )
    arr = cv2.warpPerspective(
        px, M, (r - x, b - y), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_LINEAR
    )
    mask = np.zeros((b - y, r - x), np.uint8)
    cv2.fillConvexPoly(
        mask, np.int32((Q - [x, y]) * 16), round(255 * a), cv2.LINE_AA, 4
    )
    im.paste(Image.fromarray(arr), (x, y), Image.fromarray(mask))


def rim(im, p, r, col0=lemon):
    x, y = xy(p)
    z = int(r)
    f.dot(im, p, z + 2, None, navy, 5)
    f.dot(im, p, z, None, col0, 3)


def arc(im, points, c, w=2):
    pathdraw(im, points, c, w)


def source(t):
    if t < 2.46:
        j = min(31, int(32 * t / 2.46))
        idx = f.aq["frame_ids"][j]
        center = mix([927, 357], [1132, 432], sm(t, 0, 1.94))
        width = 864 - 305 * sm(t, 0, 1.94)
        center = mix(center, [1099, 336], sm(t, 1.94, 2.35))
        width = width + 120 * sm(t, 1.94, 2.35)
        v = A([width / 2, width * 9 / 32])
        rect = np.r_[center - v, center + v]
        pic = f.crop(f.native(idx), rect, W, H)
        if 469 <= idx <= 482:
            p = grid_map(f.obs_a[f.ids_a <= idx][-1], rect, [0, 0, W, H])
            r = int(42 * W / width)
            for a in range(4):
                st = 90 * a - 14 + int(t * 24)
                cv2.ellipse(pic, xy(p), (r, r), 0, st, st + 39, lemon, 4, cv2.LINE_AA)
        return Image.fromarray(pic)
    u = clip((t - 2.46) / 2.7) * 12
    i = int(u)
    idx = f.ids[i]
    box = mix([468, 168, 1122, 535.875], [565, 231, 877, 406.5], sm(t, 2.46, 4.92))
    pic = f.crop(f.native(idx), box, W, H)
    uv = grid_map(f.obs[: i + 1], box, [0, 0, W, H])
    trace(pic, uv, u % 1)
    return Image.fromarray(pic)


def lead(im, points, alpha, clock, c, w=2):
    if alpha <= 0:
        return
    pts = np.asarray(points)
    a = np.linspace(0, 1, 66)[:, None]
    u = 1 - a
    cur = u**3 * pts[0] + 3 * u**2 * a * pts[1] + 3 * a**2 * u * pts[2] + a**3 * pts[3]
    arc(im, cur[: max(2, int(alpha * 66))], col(white, c, 0.37 * alpha), w)
    if alpha > 0.9:
        for t in [clock % 1, (clock + 0.5) % 1]:
            p = cur[min(65, int(t * 66))]
            f.dot(im, p, 4, c)


def envelope(t):
    # A single moving viewpoint over two clip sequences and the decoder's output planes.
    im = page()
    u = sm(t, 5.32, 8.25)
    v = sm(t, 10, 14.45)
    e = sm(t, 12.28, 15.15)
    key = sm(t, 15.1, 16.4)
    solo = sm(t, 18.55, 21.1)
    px = 1 - sm(t, 11.45, 13.2)
    pca0 = sm(t, 7.0, 8.65) * (1 - sm(t, 11.65, 13.7))
    links = on(t, 8.05, 12.7, 0.8)
    # perspective chase from the video plane down the shared network
    for z, (k, cy, c) in enumerate([("a", 318, teal), ("b", 740, f.blue)]):
        if t < 5.9 and not z:
            continue
        y = cy - 50 * (1 - u) + 25 * math.sin(t * 0.8 + 0.6 * z)
        ax = 511 - 244 * u - 512 * v
        cx = 1110 - 135 * u - 680 * v
        ex = 1840 - 164 * u - 680 * v
        i = (
            max(0, min(31, int((t - 5.65) * 4.05)))
            if k == "a"
            else min(31, 12 + int((t - 5.32) * 2.6))
        )
        if z == 0:
            idx = round(mix(i, 0, key))
        else:
            idx = round(mix(i, 9, key))
        if links:
            for j in range(6):
                yy = y + (j - 2.5) * 28
                ey = y + (j - 2.5) * 42
                lead(
                    im,
                    [[ax + 116, yy], [ax + 270, yy], [cx - 252, ey], [cx - 125, ey]],
                    links,
                    (t - 7) * 0.65 + j / 8,
                    c,
                    1,
                )
                lead(
                    im,
                    [[cx + 100, ey], [cx + 335, ey], [ex - 268, yy], [ex - 162, yy]],
                    links,
                    (t - 8) * 0.78 + j / 7,
                    c,
                    1,
                )
        if pca0:
            for j in reversed(range(6)):
                cen = [cx + 86 - j * 35, y + j * 6 - 25]
                Q = plane(cen, 213, 217, 47 - 21 * v, 5, -3)
                tile(
                    im,
                    cv2.resize(
                        f.pca(k)[max(0, i // 2 - j)],
                        (208, 208),
                        interpolation=cv2.INTER_NEAREST,
                    ),
                    Q,
                    pca0 * (1 - 0.095 * j),
                    0.22,
                )
                if pca0 > 0.95:
                    pathdraw(im, np.vstack([Q, Q[0]]), white, 1)
        if px:
            ar = 2.222 if k == "a" else 410 / 350
            w = 365 if k == "a" else 306
            h = w / ar
            for j in reversed(range(5)):
                a = (
                    px
                    if (j == 0 and z == 1)
                    else px * sm(t, 5.65 + 0.12 * j, 6.69 + 0.14 * j)
                )
                if a < 0.01:
                    continue
                cc = [ax + 27 * j - 44, y - 18 * j + 42]
                Q = plane(cc, w, h, -33 + 8 * u, 6, 3)
                raw = f.rgb(k, max(0, i - 3 * j))
                if j == 0 and z:
                    Q = mix([[0, 0], [W, 0], [W, H], [0, H]], Q, u)
                    if u < 0.999:
                        rect = mix([565, 231, 877, 406.5], f.bq["crop_xyxy"], u)
                        raw = f.crop(
                            f.native(508),
                            rect,
                            int(1900 - 1400 * u),
                            int(1069 - 642 * u),
                        )
                        if u < 0.63:
                            tmp = raw.copy()
                            trace(
                                tmp,
                                grid_map(
                                    f.obs, rect, [0, 0, raw.shape[1], raw.shape[0]]
                                ),
                            )
                            b = sm(t, 5.4, 6.46)
                            raw = cv2.addWeighted(tmp, 1 - b, raw, b, 0)
                tile(im, raw, Q, a * (1 - 0.12 * j), 0.65 * u)
        if t < 8.7:
            continue
        o = sm(t, 8.7 + z * 0.21, 10.6 + z * 0.21)
        if o:
            ar = 2.222 if k == "a" else 410 / 350
            end = ([460 - 1250 * solo, 519], [1410 - 450 * solo, 524 + 16 * solo])[z]
            size = (
                [804, 804 / 2.222],
                [735 + 515 * solo, (735 + 515 * solo) * 350 / 410],
            )[z]
            w, h = mix(
                [360 if k == "a" else 308, (360 if k == "a" else 308) / ar],
                size,
                sm(t, 13.12, 15.24),
            )
            cc = mix([ex, y], end, e)
            yaw = mix(22 + 3 * math.sin(t), 13 * (-1 if z == 0 else 1) * (1 - solo), e)
            Q = plane(cc, w, h, yaw, 4 * (1 - e), -2 * (1 - e))
            j0 = idx
            if k == "a" and key > 0.01:
                a0 = f.magma("a", j0)
                xyz = f.key("ref")["xyz"]
                inv = 1 / xyz[..., 2]
                lo, hi = np.percentile(inv, [2, 98])
                a1 = f.lut[np.uint8(255 * np.clip((inv - lo) / (hi - lo), 0, 1))]
                dep = cv2.addWeighted(a0, 1 - key, a1, key, 0)
                raw = f.src["ref"]["video_rgb"][0]
                dep = dep[: int(256 - 49 * key)]
                raw = raw[: len(dep)]
                Q = plane(cc, w, mix(h, w * 490 / 1080, key), yaw, 0, 0)
            else:
                dep = f.magma(k, j0)
                raw = cv2.resize(f.rgb(k, j0), (256, 256), interpolation=cv2.INTER_AREA)
            if key > 0.05:
                q = sm(t, 15.65 + z * 0.2, 17.15 + z * 0.2)
                uv = np.linspace(0, 1, 256)[None, :, None]
                wgt = np.clip((q * 1.14 - uv) / 0.14, 0, 1)
                dep = np.uint8(dep * (1 - wgt) + raw * wgt)
            tile(
                im,
                cv2.resize(dep, (512, 512), interpolation=cv2.INTER_CUBIC),
                Q,
                o,
                1 - solo,
            )
            if k == "b":
                QB = Q
            else:
                QA = Q
    if links:
        label(im, (960, 65), "OpenD4RT", links, 45, navy, bold=True)
        for x, txt in [
            (ax, "RGB  ×  32"),
            (cx, "ViT-g    ×  40"),
            (ex, "Depth  /  XYZ"),
        ]:
            if 70 < x < 1820:
                label(im, (x, 985), txt, links, 29, navy)
        label(im, ((ax + cx) / 2, 517), "Video Encoder", links, 28, slate)
        label(im, ((cx + ex) / 2, 517), "Query Decoder  ×  8", links, 28, slate)
    if t > 12.95:
        fade = on(t, 12.95, 16.15, 0.78)
        if fade:
            formula(im, (972, 945), r"\rho=Z_{\mathrm{cam}}^{-1}", fade, 42)
            bar = f.lut[None]
            f.paste(im, bar, (778, 1008, 1142, 1021), fade)
            label(im, (747, 1012), "远", fade, 25, slate)
            label(im, (1173, 1012), "近", fade, 25, slate)
        if t > 15.7:
            a = on(t, 15.7, 19.75, 0.75)
            ra = [360, 114, 1440, 604]
            rb = f.src["b"]["crop_xyxy"]
            pa, pb = [
                screen(grid_map(pt, bb, [0, 0, 1, 1]), Q)[0]
                for Q, pt, bb in [(QA, f.ortho_corner(), ra), (QB, f.corn[3], rb)]
            ]
            if a:
                pa1 = pa + [100, 220]
                pb1 = pb + [-145, 195]
                lead(im, [pa, pa1, pb1, pb], a, 1.4 * t, teal, 3)
                for p in [pa, pb]:
                    rim(im, p, round(10 + 6 * a))
                    f.dot(im, p, 5, lemon)
                if 16.9 < t < 19.15:
                    formula(
                        im,
                        (920, 969),
                        rf"\cos(\mathbf{{f}}_A,\mathbf{{f}}_B)={f.align()['feature_check']['correct_corner_cosine']:.3f}",
                        on(t, 16.9, 19.15, 0.38),
                        38,
                    )
            if t >= 18.4:
                b = sm(t, 18.4, 20.85)
                ps = screen(grid_map(f.corn, rb, [0, 0, 1, 1]), QB)
                for n in range(4):
                    p = ps[n]
                    p1 = ps[(n + 1) % 4]
                    if b > 0.04:
                        arc(im, [p, mix(p, p1, b)], lemon, 3)
                        rim(im, p, 11)
    return im


def frame(t):
    return source(t) if t < 5.32 else envelope(t) if t < 21.1 else orbit(t)


def encode(start, end, filename):
    import time

    st = time.perf_counter()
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
        str(FPS),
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
        str(D / filename),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(round(start * FPS), round(end * FPS)):
            im = frame(i / FPS)
            if i % 60 == 0:
                print(i / FPS, round(time.perf_counter() - st, 1), flush=True)
            proc.stdin.write(im.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encoder")


M = f.fit()["nominal"]
P = A(M["p0_m"])
AP = A(M["apex_xyz_m"])
MID = (P + AP) / 2
T = A(M["trajectory_t_s"])
XYZ = A(M["trajectory_xyz_m"])
ta = M["time_to_apex_s"]
theta = np.deg2rad(M["apex_chord_deg"])
obs_t = A(M["observations_t_s"])
obs_xyz = A(M["observations_xyz_m"])


def pos(ts):
    return np.stack([np.interp(ts, T, y) for y in XYZ.T], axis=-1)


cam_path = s.camera(
    [
        [21.1, -89, 40.5, 7.5, 0, -0.05, -0.22, 2240, 960, 540],
        [22.55, -99, 37, 6.67, 0, -0.08, -0.23, 2160, 960, 540],
        [24.15, -132, 29, 5.83, 0, -0.06, -0.22, 2050, 960, 522],
        [25.8, -162, 21, 5.05, 0, 0, -0.24, 2140, 960, 525],
        [27.3, -145, 16, 4.76, 0, 0, -0.24, 2110, 960, 532],
        [29.5, -106, 21, 5.55, 0, -0.10, -0.18, 2100, 970, 503],
        [30.9, -82, 18, 5.45, -0.11, -0.45, 0.11, 2130, 1010, 531],
        [32.65, -52, 12.5, 4.7, -0.17, -0.54, 0.14, 2100, 989, 539],
        [34.7, -43, 12, 3.98, -0.29, -1.12, 0.37, 2100, 901, 544],
        [36.5, -77, 5, 2.45, *MID, 2140, 707, 537],
        [38.15, -90, 0, 2.05, *MID, 2220, 694, 539],
        [42, -90, 0, 1.99, *MID, 2230, 673, 539],
    ]
)


@lru_cache(None)
def still():
    return envelope(21.1)


def matchline(im, pts, q, a, c=lemon):
    if a <= 0:
        return
    for i in range(4):
        p = pts[i]
        b = pts[(i + 1) % 4]
        pathdraw(im, [p, mix(p, b, q)], c, 3)
        rim(im, p, 10, c)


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
        (s.X, coral, "X"),
        (s.Y, teal, "Y"),
        (s.Z, f.blue, "Z"),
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
    flat = [335, 540 - 625 * 350 / 410, 1585, 540 + 625 * 350 / 410]
    lift = sm(t, 21.1, 22.95)
    reg = sm(t, 24.55, 26.23)
    if t < 26.23:
        s.begin(cam)
        if lift < 1:
            s.cloud_in(cam, flat, lift, 1)
        else:
            s.cloud().render(2, 1, 1, 29)
        im = s.finish()
        if lift < 0.08:
            im = f.fade(still(), im, sm(lift, 0, 0.08))
        if reg > 0:
            s.begin(cam)
            s.draw_table()
            im = f.fade(im, s.finish(), reg)
        measured = cam(A(f.align()["b_similarity"]["aligned_xyz_m"]))
        original = grid_map(f.corn, f.bq["crop_xyxy"], flat)
        pts = mix(original, measured, lift)
        if t < 25.8:
            layer = im.copy()
            matchline(layer, pts, 1, 1)
            im = f.fade(im, layer, 1 - sm(t, 24.6, 25.8))
        if 22.6 < t < 25.4:
            label(
                im,
                (68, 65),
                "OpenD4RT    /    XYZ",
                on(t, 22.6, 25.4, 0.45),
                29,
                navy,
                "lm",
                True,
            )
        if reg:
            q = sm(t, 24.85, 26.23)
            quad = cam(f.tab)
            for pp, pq in zip(pts, quad):
                if q < 0.97:
                    pathdraw(im, [pp, pq], navy, 2, 8)
                rim(im, pq, round(10 * q + 1), lemon)
        return im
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
                rim(im, p, max(2, round(11 * q)), lemon)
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
    if t >= 29.95:
        q = clip((t - 30.27) / 3.36)
        tail = 1 - sm(t, 34.87, 36.72)
        if q:
            current = T[-1] * q
            for aa, bb, dashed in [
                (0, obs_t[0], True),
                (obs_t[0], ta, False),
                (ta, T[-1], False),
            ]:
                if current < aa:
                    continue
                ts = np.linspace(aa, min(bb, current), 124)
                pts = cam(pos(ts))
                k = tail if aa == ta else 1
                if k <= 0:
                    continue
                layer = im.copy() if k < 1 else im
                pathdraw(layer, pts, white, 9, 13 if dashed else 0)
                pathdraw(layer, pts, (22, 90, 148), 5, 13 if dashed else 0)
                for tt, pt in zip(obs_t, obs_xyz):
                    if aa <= tt <= min(bb, current):
                        f.dot(layer, cam(pt), 6, (19, 79, 134), white, 2)
                if k < 1:
                    im = f.fade(im, layer, k)
        p = cam(P)
        ap = cam(AP)
        if t > 30.05:
            f.dot(im, p, 9, coral, white, 3)
            if T[-1] * q >= ta:
                f.dot(im, ap, 10, coral, white, 3)
        if t < 34.7:
            t0 = q * T[-1]
            curr = pos(t0)
            r = 0.02 * (1 - sm(t, 33.8, 34.7)) * sm(t, 29.95, 30.3)
            if r > 0.0003:
                pt = cam(curr)
                size = np.linalg.norm(cam(curr + s.Z * r) - pt)
                f.dot(im, pt, max(1, int(size + 2)), white)
                s.begin(cam)
                s.ball(curr, r, [255, 157, 37])
                render = s.finish()
                x, y = xy(pt)
                h = int(size * 1.8 + 4)
                bx = x - h, y - h, x + h, y + h
                sp = render.crop(bx)
                im.paste(
                    sp,
                    (x - h, y - h),
                    sp.getchannel("B").point(lambda x: max(0, min(255, (255 - x) * 3))),
                )
        if t >= 36.6:
            finish(im, cam, t, p, ap)
    return im


def finish(im, cam, t, p, a):
    k = sm(t, 36.6, 37.67)
    q = sm(t, 37.2, 38.5)
    u = sm(t, 38.35, 39.2)
    b = sm(t, 38.73, 39.71)
    v = cam([P[0], P[1], AP[2]])
    if k:
        pathdraw(im, [p, mix(p, v, k)], slate, 2, 11)
    if q:
        pathdraw(im, [p, mix(p, a, q)], coral, 4)
        pathdraw(im, [v, mix(v, a, q)], slate, 2, 11)
        f.dot(im, p, 10, coral, white, 3)
        f.dot(im, a, 10, coral, white, 3)
    if u:
        ang = np.linspace(0, theta * u, 60)
        pts = p - 208 * A([np.sin(ang), np.cos(ang)]).T
        pathdraw(im, pts, coral, 5)
        pathdraw(im, [pts[-1], pts[-1] - [34, 31]], coral, 2)
        formula(im, pts[-1] - [54, 42], r"\theta", u, 46, coral)
    label(im, p + [0, 55], "离手点", k, 31, navy)
    label(im, a + [-43, 0], "最高点", k, 31, navy, "rm")
    label(im, v + [24, 0], "竖直方向", q, 27, slate, "lm")
    formula(
        im,
        (a + v) / 2 + [0, -43],
        rf"{M['horizontal_m'] * 100:.2f}\,\mathrm{{cm}}",
        u,
        35,
    )
    formula(
        im,
        (p + v) / 2 + [32, 0],
        rf"{M['rise_m'] * 100:.2f}\,\mathrm{{cm}}",
        u,
        35,
        navy,
        "lm",
    )
    label(
        im,
        (1175, 383 + 10 * (1 - q)),
        "离手点至最高点连线与竖直方向的夹角",
        q,
        34,
        navy,
        "lm",
        True,
    )
    formula(
        im,
        (1169, 540 + 18 * (1 - b)),
        rf"\theta = {M['apex_chord_deg']:.2f}^\circ",
        b,
        115,
        coral,
        "lm",
    )
    formula(
        im,
        (1174, 708),
        r"\theta=\arctan\left(\frac{\sqrt{\Delta X^2+\Delta Y^2}}{\Delta Z}\right)",
        u,
        44,
        navy,
        "lm",
    )
