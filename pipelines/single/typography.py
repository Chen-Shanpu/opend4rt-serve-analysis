"""Shared Noto Sans CJK / STIX typography for the motion-video renderers.

All sizes are output pixels, independent of rendering DPI. Formulas are
supersampled internally and cached. Use anchor='ls' to align text and math
on one baseline; 'mm' centers the formula's visible bounding box. The default
'la' uses the mathematical font's ascender line, like Pillow's text anchor.

Notation: \\mathbf{p}, \\mathbf{p}_{\\mathrm{R}},
\\mathbf{p}_{\\mathrm{A}}, \\mathbf{e}_Z, \\alpha, D,
\\rho=D^{-1}, s^\\star. Units/descriptive subscripts use \\mathrm{...}.
"""

from functools import lru_cache
from pathlib import Path
import math
import re
from threading import RLock

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from matplotlib import rc_context
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser

INK = (32, 39, 48)
import os


def _font_file(bold):
    key = "CJK_FONT_BOLD" if bold else "CJK_FONT"
    style = "Bold" if bold else "Regular"
    win = "Noto Sans SC Bold (TrueType).otf" if bold else "Noto Sans SC (TrueType).otf"
    paths = [
        os.getenv(key),
        Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / win,
        "/usr/share/fonts/opentype/noto/NotoSansCJK-" + style + ".ttc",
        os.getenv("CJK_FONT"),
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in paths:
        if path and Path(path).is_file():
            return str(path)
    raise FileNotFoundError(f"Set {key} to a readable CJK .ttf, .ttc or .otf font.")


_SS = 3
_PARSER = MathTextParser("agg")
_PARSER_LOCK = RLock()
_STIX_ASCENDER = 1.055
_STIX_DESCENDER = 0.455


@lru_cache(maxsize=96)
def font(px, bold=False):
    """Noto Sans CJK SC; Chinese and Latin text share one type family."""
    face = _font_file(bold)
    index = int(
        os.getenv(
            "CJK_FONT_INDEX",
            "2" if "NotoSansCJK-" in face and face.endswith(".ttc") else "0",
        )
    )
    return ImageFont.truetype(face, size=int(round(px)), index=index)


def text(draw, xy, string, px=28, color=INK, bold=False, anchor=None):
    """Draw body text using Pillow anchor semantics (ls = left baseline)."""
    draw.text(xy, str(string), font=font(px, bold), fill=color, anchor=anchor)


def _rgba(color):
    if isinstance(color, str):
        return ImageColor.getcolor(color, "RGBA")
    color = tuple(color)
    return color + (255,) if len(color) == 3 else color


def _expression(expr):
    expr = str(expr).strip()
    if expr.startswith("$") and expr.endswith("$"):
        expr = expr[1:-1]
    # Mathtext requires braces for a TeX-style single-letter font command.
    expr = re.sub(
        r"\\(mathrm|mathbf|mathit|mathsf|mathbb)\s+([A-Za-z])",
        lambda m: "\\" + m.group(1) + "{" + m.group(2) + "}",
        expr,
    )
    return "$" + expr + "$"


@lru_cache(maxsize=512)
def _math_cached(expr, px, rgba):
    # At 72 dpi, one point is one output pixel. Supersampling changes only
    # raster quality: it is divided out before the sprite is returned.
    prop = FontProperties(family="STIXGeneral", size=px, math_fontfamily="stix")
    with (
        _PARSER_LOCK,
        rc_context({"mathtext.fontset": "stix", "mathtext.default": "it"}),
    ):
        parsed = _PARSER.parse(expr, dpi=72 * _SS, prop=prop)
    mask = np.asarray(parsed.image, dtype=np.uint8)
    alpha = Image.fromarray(mask)
    out_size = (
        max(1, math.ceil(mask.shape[1] / _SS)),
        max(1, math.ceil(mask.shape[0] / _SS)),
    )
    alpha = alpha.resize(out_size, Image.Resampling.LANCZOS)
    baseline = (mask.shape[0] - float(parsed.depth)) / _SS
    # Remove the renderer's transparent border while retaining the baseline.
    bounds = alpha.getbbox()
    if bounds:
        alpha = alpha.crop(bounds)
        baseline -= bounds[1]
    if rgba[3] != 255:
        alpha = alpha.point(lambda a: a * rgba[3] / 255)
    sprite = Image.new("RGBA", alpha.size, rgba[:3] + (0,))
    sprite.putalpha(alpha)
    sprite.info.update(
        baseline=float(baseline),
        ascent=float(px * _STIX_ASCENDER),
        descent=float(px * _STIX_DESCENDER),
        font_size_px=float(px),
    )
    return sprite


def math_sprite(expr, px=32, color=INK):
    """Return a transparent STIX formula. Metadata includes its baseline.

    Input may omit dollar delimiters. The cached master is copied so callers
    can alter opacity/size without changing subsequent labels.
    """
    return _math_cached(_expression(expr), float(px), _rgba(color)).copy()


def math_label(image, xy, expr, px=32, color=INK, anchor="la"):
    """Composite a formula and return its visible (width, height).

    Horizontal anchors: l/m/r. Vertical: t/m/b for ink bounds, s for baseline,
    a for font ascender, d for font descender. For inline math, both text(...)
    and math_label(...) should use anchor='ls' at the same baseline y.
    """
    sprite = _math_cached(_expression(expr), float(px), _rgba(color))
    w, h = sprite.size
    x, y = map(float, xy)
    horizontal, vertical = anchor or "la"
    x -= {"l": 0, "m": w / 2, "r": w}[horizontal]
    baseline = sprite.info["baseline"]
    y += {
        "t": 0,
        "m": -h / 2,
        "b": -h,
        "s": -baseline,
        "a": sprite.info["ascent"] - baseline,
        "d": -sprite.info["descent"] - baseline,
    }[vertical]
    position = (round(x), round(y))
    if image.mode == "RGBA":
        image.alpha_composite(sprite, dest=position)
    else:
        image.paste(sprite, position, sprite)
    return w, h
