import os, sys, json, math
from pathlib import Path

E = Path(__file__).resolve().parent
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np, cv2
from functools import lru_cache as cache
from PIL import Image, ImageDraw
import take as tk, film as f, space as s
from take import (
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
    on,
    plane,
    screen,
    tile,
)
from scipy.interpolate import PchipInterpolator

A = np.array
INK = (30, 43, 55)
BLUE = (38, 90, 130)
LIGHT = (172, 191, 202)
SOFT = (219, 228, 234)
SL = (85, 106, 121)
box = A([0, 214, 576, 958])
d = dict(np.load(E / "motion_e.npz"))
ids = d["frame_ids"]
MODEL = E / "model"


def label(im, p, txt, a=1, size=30, c=INK, anch="mm", b=False):
    if a > 0.001:
        tx(im, *p, txt, size, col(white, c, a), b, anch)


def title(im, p, txt, a=1):
    label(im, p, txt, a, 36, INK, "mm", True)


def mathlab(im, p, txt, a=1, size=37, c=INK, anch="mm"):
    if a > 0.001:
        mt(im, *p, txt, size, col(white, c, a), anch)


def stroke(im, pts, c=BLUE, w=4, dash=0, edge=white):
    pathdraw(im, pts, edge, w + 4, dash)
    pathdraw(im, pts, c, w, dash)


def rim(im, p, r=16):
    f.dot(im, p, r + 2, None, INK, 6)
    f.dot(im, p, r, None, white, 3)


def dot(im, p, hollow=False, r=8):
    if hollow:
        f.dot(im, p, r + 2, white)
        f.dot(im, p, r, white, INK, 3)
    else:
        f.dot(im, p, r + 1, INK, white, 2)


def layer(im, alpha, draw):
    if alpha <= 0.001:
        return
    if alpha >= 0.999:
        draw(im)
        return
    tmp = im.copy()
    draw(tmp)
    im.paste(Image.blend(im, tmp, alpha))


def icon(im, x, y, a=1, scale=0.70):
    if a <= 0.001:
        return
    p = A([x, y])
    v = A([[46, -32], [90, -22], [90, 34], [46, 20]]) * scale + p
    u = p + (v - p) * 0.54
    c = col(white, INK, a)
    f.poly(im, u, col(white, SOFT, a))
    for j in (v, u):
        pathdraw(im, np.vstack([j, j[0]]), c, 2)
    for t in v:
        pathdraw(im, [p, t], c, 2)
    f.dot(im, p, 4, c)


def tag(im, cx, y, txt, a=1):
    width = tk.f.font(28).getlength(txt) + 92
    icon(im, cx - width / 2, y, a)
    label(im, [cx - width / 2 + 90, y - 1], txt, a, 28, INK, "lm")


@cache(None)
def raw(fid):
    im = cv2.imread(str(E / f"f{int(fid):03}.png"))[:, :, ::-1].copy()
    return im


@cache(None)
def frame(i):
    return raw(ids[i])[214:958].copy()


def quad(x, y, h, rot=0):
    return plane([x, y], h * 576 / 744, h, rot)


def mapuv(uv, q, region=box):
    return screen(grid_map(A(uv) + 0.5, region, [0, 0, 1, 1]), q)


def frombox(r, q, region=box):
    l, t, u, b = r
    return mapuv(A([[l, t], [u, t], [u, b], [l, b]]) - 0.5, q, region)


def zoom(fid, r, w=900):
    x, y, x1, y1 = r
    return f.crop(raw(fid), r, w, round(w * (y1 - y) / (x1 - x)))


def tracebox(im, q):
    stroke(im, np.vstack([q, q[0]]), white, 2, 0, INK)


def links(im, q, q2):
    for j, k in ((1, 0), (2, 3)):
        stroke(im, [q[j], q2[k]], SL, 2)


def points(im, q, diam=5, hollow=()):
    for j, p in enumerate(q):
        dot(im, p, j in hollow, diam)


def write(clip, start, end, name):
    tk.frame = clip
    tk.encode(start, end, str(E / (name + ".mp4")))


def check(clip, times, name="look", width=640, cols=3):
    a = []
    for t in times:
        im = clip(t)
        im.thumbnail((width, int(width * 9 / 16)), Image.Resampling.LANCZOS)
        a.append(np.array(im))
    while len(a) % cols:
        a.append(np.full_like(a[0], 255))
    h, w = a[0].shape[:2]
    b = np.vstack([np.hstack(a[j : j + cols]) for j in range(0, len(a), cols)])
    Image.fromarray(b).save(E / (name + ".jpg"), quality=95)


def easing(t, keys):
    return np.array(
        PchipInterpolator([k[0] for k in keys], [k[1:] for k in keys], axis=0)(
            np.clip(t, keys[0][0], keys[-1][0])
        )
    )


def show(im, q, idx, a=1):
    tile(im, frame(idx), q, a, 0.52)


def arrow(im, p1, p2, a=1, c=INK, w=3, sz=12):
    if a <= 0:
        return
    p1, p2 = A(p1), A(p2)
    v = (p2 - p1) / max(0.01, np.linalg.norm(p2 - p1)) * sz
    u = A([-v[1], v[0]]) * 0.45
    clr = col(white, c, a)
    pathdraw(im, [p1, p2 - v * 0.8], clr, w)
    f.poly(im, [p2, p2 - v + u, p2 - v - u], clr)


def ruler(im, x1, x2, y, n, k, a=1):
    if a <= 0.001:
        return
    pathdraw(im, [[x1, y], [x2, y]], col(white, SOFT, a), 3)
    for j, x in enumerate(np.linspace(x1, x2, n)):
        f.dot(im, [x, y], 6 if j == k else 3, col(white, INK if j <= k else LIGHT, a))


def color(q):
    keys = A(
        [[19, 42, 68], [42, 80, 113], [91, 139, 171], [162, 194, 212], [232, 242, 248]]
    )
    return np.uint8(
        np.stack([np.interp(q, np.linspace(0, 1, len(keys)), v) for v in keys.T], -1)
    )


def pc(x):
    a = x.reshape(256, -1)
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = a - a.mean(0)
    u = np.linalg.eigh(b @ b.T)[1][:, -1]
    if u[np.argmax(abs(u))] < 0:
        u = -u
    lo, hi = np.percentile(u, [2, 98])
    return color(((u - lo) / (hi - lo + 1.0e-9)).reshape(16, 16))


def amplify(pic):
    return cv2.resize(pic, (512, 512), interpolation=cv2.INTER_NEAREST)
