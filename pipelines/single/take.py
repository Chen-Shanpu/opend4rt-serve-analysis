"""Quad projection and FFmpeg streaming for the single-camera sequence."""

import numpy as np
import cv2, math, subprocess
from PIL import Image, ImageDraw, ImageFilter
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
    A,
    W,
    H,
    FPS,
    D,
)

cv2.setNumThreads(3)
frame = None


def on(t, a, b, r=0.52):
    return sm(t, a, a + r) * (1 - sm(t, b - r, b))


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
