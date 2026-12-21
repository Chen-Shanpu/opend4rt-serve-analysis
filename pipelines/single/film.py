"""Image primitives. Importing this module opens no experiment data."""

from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw
from typography import text, math_label, font

D = Path(__file__).resolve().parent
W, H, FPS = 1920, 1080, 30
white = (255, 255, 255)
ink = (24, 39, 55)
grey = (77, 96, 112)
A = np.array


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


def poly(im, p, c, edge=None, w=1):
    ImageDraw.Draw(im).polygon([xy(v) for v in p], fill=c, outline=edge, width=w)


def dot(im, p, r, c=ink, ed=None, w=1):
    x, y = xy(p)
    r = int(r)
    ImageDraw.Draw(im).ellipse(
        (x - r, y - r, x + r, y + r), fill=c, outline=ed, width=w
    )


def fade(im, other, q):
    if q <= 0:
        return im
    if q >= 1:
        return other
    return Image.blend(im, other, q)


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
