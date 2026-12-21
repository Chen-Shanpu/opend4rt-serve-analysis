"""Reconstruct the demonstration from the original exposures, inference receipts and measured landmarks."""

from pathlib import Path
from functools import lru_cache
import math, sys, subprocess, json, csv
import numpy as np, cv2
from PIL import Image, ImageDraw
from matplotlib import colormaps
from typography import text, math_label, font

D = Path(__file__).resolve().parent
P = D / "measurements"
I = P / "inference/input"
R = D / "model"
W, H, FPS, END = 1920, 1080, 30, 65
cv2.setNumThreads(2)
white = (255, 255, 255)
ink = (24, 39, 55)
grey = (77, 96, 112)
light = (205, 216, 222)
blue = (24, 85, 140)
teal = (0, 112, 109)
rust = (182, 73, 28)
gold = (255, 201, 72)
plum = (115, 65, 125)
navy = (13, 42, 64)
A = np.array
pi = math.pi


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def clip(x):
    return max(0, min(1, x))


def sm(x, a, b):
    q = clip((x - a) / (b - a))
    return q * q * (3 - 2 * q)


def mix(a, b, f):
    return np.asarray(a) * (1 - f) + np.asarray(b) * f


def xy(p):
    return tuple(np.rint(p).astype(int).tolist())


def col(a, b, f):
    return xy(mix(a, b, clip(f)))


def page():
    return Image.new("RGB", (W, H), white)


def tx(im, x, y, s, size=28, c=ink, b=False, anc="lm"):
    text(ImageDraw.Draw(im), (round(float(x)), round(float(y))), s, size, c, b, anc)


def mt(im, x, y, s, size=34, c=ink, anc="lm"):
    math_label(im, (x, y), s, size, c, anc)


def line(im, p, c=ink, w=2, dash=0):
    if len(p) < 2:
        return
    dr = ImageDraw.Draw(im)
    pts = [xy(v) for v in p]
    if not dash:
        dr.line(pts, fill=c, width=w, joint="curve")
        return
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(0.01, math.dist(a, b))
        for t in np.arange(0, n, dash * 1.8):
            dr.line(
                [xy(mix(a, b, t / n)), xy(mix(a, b, min(1, (t + dash) / n)))],
                fill=c,
                width=w,
            )


def poly(im, p, c, edge=None, w=1):
    ImageDraw.Draw(im).polygon([xy(v) for v in p], fill=c, outline=edge, width=w)


def dot(im, p, r, c=ink, ed=None, w=1):
    x, y = xy(p)
    r = int(r)
    ImageDraw.Draw(im).ellipse(
        (x - r, y - r, x + r, y + r), fill=c, outline=ed, width=w
    )


def arr(im, a, b, c=grey, w=3, f=1, size=12):
    if f <= 0:
        return
    p = mix(a, b, f)
    v = p - a
    l = np.linalg.norm(v)
    if l < 1:
        return
    v = v / l * min(size, l * 0.6)
    q = A([-v[1], v[0]]) * 0.47
    line(im, [a, p - v * 0.5], c, w)
    poly(im, [p, p - v + q, p - v - q], c)


def paste(im, pic, box, opacity=1, quality=cv2.INTER_LINEAR):
    if opacity <= 0:
        return
    x, y, r, b = xy(box)
    w, h = r - x, b - y
    if min(w, h) <= 0:
        return
    if not isinstance(pic, Image.Image):
        pic = Image.fromarray(cv2.resize(pic, (w, h), interpolation=quality))
    elif pic.size != (w, h):
        pic = pic.resize((w, h), Image.Resampling.BILINEAR)
    if opacity < 1:
        pic = Image.blend(im.crop((x, y, r, b)), pic, opacity)
    im.paste(pic, (x, y))


def fade(im, other, q):
    if q <= 0:
        return im
    if q >= 1:
        return other
    return Image.blend(im, other, q)


def blend(a, b, t, st, en):
    if t <= st:
        return a()
    if t >= en:
        return b()
    return fade(a(), b(), sm(t, st, en))


def grid_map(uv, rect, dest):
    return (np.asarray(uv) - np.asarray(rect[:2])) / (
        np.subtract(rect[2:], rect[:2])
    ) * np.subtract(dest[2:], dest[:2]) + dest[:2]


def crop(pic, rect, w, h):
    x, y, r, b = rect
    sx = (r - x) / w
    sy = (b - y) / h
    return cv2.warpAffine(
        pic,
        np.float32([[sx, 0, x + 0.5 * sx - 0.5], [0, sy, y + 0.5 * sy - 0.5]]),
        (w, h),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def inner(im, box, color=light, width=1):
    x, y, r, b = xy(box)
    ImageDraw.Draw(im).rectangle((x, y, r - 1, b - 1), outline=color, width=width)


def legend(im, x, y, items):
    for s, c, m in items:
        if m == "dot":
            dot(im, (x + 15, y), 7, c)
        elif m == "hollow":
            dot(im, (x + 15, y), 7, white, c, 3)
        else:
            line(im, [(x, y), (x + 35, y)], c, 4, 7 if m == "dash" else 0)
        tx(im, x + 49, y - 1, s, 25, grey)
        x += round(font(25).getlength(s)) + 96


def name(im, x, y, txt, c=blue):
    line(im, [(x, y - 15), (x, y + 17)], c, 5)
    tx(im, x + 18, y - 2, txt, 30, ink, True)


src = {k: dict(np.load(I / f"shot_{k}.npz")) for k in "ab"}
src["ref"] = dict(np.load(D / "shot_ref.npz"))
cal = read(P / "calibration/camera_b.json")
tab = A(cal["table_world_m"])
corn = A(cal["table_corners_uv"])
bq = src["b"]
bm = bq["query_types"] == "ball_airborne"
obs = bq["query_uv_native"][bm]
ids = bq["query_original_frame_ids"][bm]
aq = src["a"]
am = aq["query_types"] == "ball_on_palm"
obs_a = aq["query_uv_native"][am]
ids_a = aq["query_original_frame_ids"][am]


@lru_cache(maxsize=44)
def native(i):
    return cv2.imread(str(D / "source" / f"{i}.png"))[:, :, ::-1].copy()


def rgb(k, j):
    d = src[k]
    x, y, r, b = d["crop_xyxy"]
    if k == "ref":
        return d["video_rgb"][j]
    return native(int(d["frame_ids"][j]))[y:b, x:r]


@lru_cache(None)
def key(k):
    return dict(np.load(R / f"shot_{k}_key.npz"))


@lru_cache(None)
def depth(k):
    with np.load(R / f"shot_{k}_dense.npz") as d:
        z = d["xyz"][..., 2]
        inv = 1 / np.maximum(1.0e-6, z)
        a, b = np.percentile(inv[z > 0], [2, 98])
        return (np.clip((inv - a) / (b - a), 0, 1) * 255).astype("uint8")


lut = (colormaps["magma"](np.linspace(0, 1, 256))[:, :3] * 255).astype("uint8")


def magma(k, j):
    return lut[depth(k)[j]]


@lru_cache(None)
def pca(k):
    a = key(k)["features"].astype(np.float32)
    x = a.reshape(-1, a.shape[-1])
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    # sample equally spaced patches for PCA, then project all true encoder tokens
    mu, evec = cv2.PCACompute(x[::5], mean=None, maxComponents=3)
    y = (x - mu) @ evec.T
    lo, hi = np.percentile(y, [2, 98], axis=0)
    return (
        (np.clip((y - lo) / (hi - lo), 0, 1) * 255)
        .astype("uint8")
        .reshape(16, 16, 16, 3)
    )


def trace(pic, uv, frac=1):
    if not len(uv):
        return
    uv = np.asarray(uv)
    pp = np.int32(np.rint(uv * 16))
    if len(pp) > 1:
        cv2.polylines(pic, [pp], False, navy, 7, cv2.LINE_AA, shift=4)
        cv2.polylines(pic, [pp], False, gold, 4, cv2.LINE_AA, shift=4)
    for p in uv[:-1]:
        cv2.circle(pic, xy(p), 7, navy, -1, cv2.LINE_AA)
        cv2.circle(pic, xy(p), 5, gold, -1, cv2.LINE_AA)
    p = xy(uv[-1])
    rad = round(21 + 5 * (1 - frac))
    cv2.circle(pic, p, rad, navy, 5, cv2.LINE_AA)
    cv2.circle(pic, p, rad, gold, 3, cv2.LINE_AA)
    cv2.circle(pic, p, 4, navy, -1, cv2.LINE_AA)
    cv2.circle(pic, p, 3, gold, -1, cv2.LINE_AA)


@lru_cache(None)
def align():
    return read(D / "align.json")


def look(az, el):
    z, e = np.deg2rad([az, el])
    s, c = np.sin(z), np.cos(z)
    return A(
        [
            [-s, c, 0],
            [np.sin(e) * c, np.sin(e) * s, -np.cos(e)],
            [np.cos(e) * c, np.cos(e) * s, np.sin(e)],
        ]
    )


def pr(az, el, center, scale, target):
    m = look(az, el)

    def proj(p):
        return ((np.asarray(p) - target) @ m[:2].T) * scale + center

    return proj


def pathdraw(im, pts, c, w=3, dash=0):
    # Supersample strokes on their tight local bounds, especially the measurement arc.
    pp = np.asarray(pts, dtype=float)
    if len(pp) < 2:
        return
    l, t = np.maximum([0, 0], np.floor(pp.min(0)).astype(int) - w - 3)
    r, b = np.minimum([W, H], np.ceil(pp.max(0)).astype(int) + w + 4)
    if l >= r or t >= b:
        return
    pic = np.array(im.crop((l, t, r, b)))
    p = np.int32(np.rint((pp - [l, t]) * 16))
    if not dash:
        cv2.polylines(pic, [p], False, c, w, cv2.LINE_AA, 4)
    else:
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pp, axis=0), axis=1))]
        for s0 in np.arange(0, d[-1], dash * 1.72):
            tt = np.linspace(s0, min(d[-1], s0 + dash), 5)
            uv = np.column_stack([np.interp(tt, d, p[:, i]) for i in range(2)])
            cv2.polylines(pic, [np.int32(uv)], False, c, w, cv2.LINE_AA, 4)
    im.paste(Image.fromarray(pic), (l, t))


def table(im, proj, f, axes=0, env=1):
    if f <= 0:
        return
    shade = lambda c: col(white, c, env * f)
    edge = shade((100, 130, 145))
    pale = shade((215, 225, 230))
    # Narrow side faces, white court marking, and the central net.
    for i in [0, 1, 2, 3]:
        a = tab[i]
        b = tab[(i + 1) % 4]
        poly(
            im,
            proj([a, b, b - [0, 0, 0.045], a - [0, 0, 0.045]]),
            shade((185, 202, 209)),
            edge,
        )
    poly(im, proj(tab), shade((227, 239, 244)), edge, 2)
    for x in np.arange(-0.6, 0.61, 0.2):
        line(im, proj([[x, -1.37, 0], [x, 1.37, 0]]), pale, 1)
    for y in np.arange(-1.2, 1.21, 0.2):
        line(im, proj([[-0.7625, y, 0], [0.7625, y, 0]]), pale, 1)
    line(im, proj([[0, -1.37, 0], [0, 1.37, 0]]), white, 3)
    for i in range(4):
        pathdraw(im, proj([tab[i], tab[(i + 1) % 4]]), edge, 2)
    for x in np.linspace(-0.885, 0.885, 36):
        line(im, proj([[x, 0, 0], [x, 0, 0.1525]]), shade((166, 184, 194)), 1)
    for z in [0, 0.05, 0.10, 0.1525]:
        line(im, proj([[-0.885, 0, z], [0.885, 0, z]]), edge, 2 if z > 0.15 else 1)
    for x in [-0.885, 0.885]:
        line(im, proj([[x, 0, 0], [x, 0, 0.1525]]), edge, 5)
    if axes > 0:
        O = proj([0, 0, 0])
        dot(im, O, 6, shade(ink))
        for vec, c, k in [
            ([1.03, 0, 0], rust, "X"),
            ([0, 1.55, 0], teal, "Y"),
            ([0, 0, 1.12], blue, "Z"),
        ]:
            end = proj(vec)
            arr(im, O, end, shade(c), 4, axes, 17)
            if axes > 0.92:
                tx0, ty0 = end + (end - O) * 29 / max(np.linalg.norm(end - O), 1)
                mt(im, tx0, ty0, k, 33, shade(c), "mm")


@lru_cache(None)
def cloud():
    fit = align()["b_similarity"]
    k = key("b")
    z = k["xyz_ref0"].reshape(-1, 3)
    co = src["b"]["video_rgb"][9].reshape(-1, 3)
    yy, xx = np.mgrid[0:256, 0:256]
    uv = A([xx.ravel(), yy.ravel()]).T
    good = np.isfinite(z).all(1) & (z[:, 2] > 0)
    z = z[good] @ A(fit["R"]).T * fit["s"] + fit["t"]
    return z, co[good], uv[good]


@lru_cache(None)
def fit():
    return read(D / "fit.json")
