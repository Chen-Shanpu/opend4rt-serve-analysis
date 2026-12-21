"""Neutral graphics for the video and projected camera paths. Keep the original images and point colors."""

import numpy as np, cv2
from functools import lru_cache
import motion as mo, continuous as cc, take as tk, film as fm
from motion import *

TEXT = (34, 44, 54)
BLUE = (40, 94, 132)
SECOND = (94, 109, 121)
LIGHT = (129, 153, 170)
FROST = (231, 240, 246)
GRAY = (176, 194, 206)
LUT = np.array(
    [
        np.interp(np.arange(256) / 255, [0, 0.33, 0.65, 1], c)
        for c in zip((24, 40, 60), (46, 90, 125), (112, 156, 183), (224, 235, 239))
    ]
).T.astype("uint8")


def tint(z):
    return LUT[np.uint8(np.clip(z, 0, 1) * 255)]


def circle(im, p, r, c=white):
    f.dot(im, p, r + 1, None, TEXT, 5)
    f.dot(im, p, r - 1, None, white, 2)


def boundary(im, pts, color=white, closed=True):
    if closed:
        pts = np.vstack([pts, pts[0]])
    pathdraw(im, pts, TEXT, 5)
    pathdraw(im, pts, white, 2, 0 if closed else 6)


def shorttitle(im, x, y, tag, alp):
    label(im, [x, y], tag, alp, 34, TEXT, "mm", True)


def apply7(*other):
    for mod in (fm, tk, cc, mo, *other):
        for key, val in dict(
            navy=TEXT,
            tc=TEXT,
            ink=TEXT,
            slate=SECOND,
            ca=TEXT,
            cb=BLUE,
            pal=[TEXT, BLUE],
            deep=TEXT,
            teal=TEXT,
            coral=BLUE,
            lagoon=BLUE,
            extra=SECOND,
            coal=TEXT,
            sun=white,
            lemon=white,
            sep=GRAY,
            halo=circle,
            contour=boundary,
            showtitle=shorttitle,
            circlet=circle,
        ).items():
            if hasattr(mod, key):
                setattr(mod, key, val)
    fm.lut = LUT


def plotlabel(im, p, txt, fade=1, size=31, c=TEXT, anchor="mm", bold=False):
    if fade <= 0.001:
        return
    if c in ((16, 44, 79), (26, 59, 91), (16, 52, 83)):
        c = TEXT
    if c == (71, 93, 113):
        c = SECOND
    if c == (196, 68, 32):
        c = BLUE
    if c == (0, 117, 132):
        c = TEXT
    tx(im, *p, txt, size, col(white, c, fade), bold and size >= 32, anchor)


def stamp7(im, x, y, k, t2, sz=27):
    c = [TEXT, BLUE][k]
    cc.icon(im, x, y, k, 0.70)
    tx(im, x + 92, y - 1, "AB"[k] + "   " + t2, 29, c, False)


apply7()
