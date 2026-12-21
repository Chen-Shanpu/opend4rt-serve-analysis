from motion import *
import motion as motion4
from PIL import ImageChops
import math
import numpy as np
from pathlib import Path

# Follow a fixed pixel and its camera inside a pair of real clips.
coal = (32, 57, 85)
extra = (83, 105, 124)
fog = (169, 187, 200)
lagoon = (3, 115, 130)
purple = (86, 76, 155)
zdata = {k: dict(np.load(D / f"q5out/{k}_probe.npz")) for k in "ab"}
for k, z in zdata.items():
    assert np.allclose(
        roll[k]["track_xyz_3d"][int(z["index"]), int(z["qi"])],
        z["xyz_3d"].ravel(),
        atol=2e-6,
    )
from scipy.special import softmax


# Ordered chapters. End each move at the next camera's exact first pose.
def writecam(im, p, i, txt, a=1, sz=29):
    if a <= 0.001:
        return
    tmp = im.copy() if a < 0.999 else im
    stamp(tmp, *p, i, txt, sz)
    if a < 0.999:
        im.paste(Image.blend(im, tmp, a))


@lru_cache(1)
def prior():
    return edges_only(17.65)


@lru_cache(None)
def feature(k, n, layer=None):
    a = zdata[k][n]
    if layer is not None:
        a = a[layer]
    x = a.reshape(256, -1)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-7)
    x = x - x.mean(0)
    eig, vec = np.linalg.eigh(x @ x.T)
    p = vec[:, -3:] * np.sqrt(eig[-3:])
    for j in range(3):
        if p[np.argmax(abs(p[:, j])), j] < 0:
            p[:, j] *= -1
    low, high = np.percentile(p, [2, 98], axis=0)
    out = np.uint8(255 * np.clip((p - low) / (high - low), 0, 1)).reshape(16, 16, 3)
    return cv2.resize(out, (320, 320), interpolation=cv2.INTER_NEAREST)


def flow(im, p, q, t, prog, c=lagoon, w=3):
    if prog <= 0.002:
        return
    p = A(p)
    q = A(q)
    if np.linalg.norm(q - p) < 2:
        return
    d = (q - p) / np.linalg.norm(q - p)
    normal = A([d[1], -d[0]])
    end = mix(p, q, prog)
    cc = col(white, c, sm(prog, 0, 0.25))
    pathdraw(im, [p, end - d * 6], col(cc, white, 0.23), w)
    f.poly(im, [end, end - d * 15 + 7 * normal, end - d * 15 - 7 * normal], cc)
    if prog > 0.33:
        dot = p + (end - d * 16 - p) * ((0.72 * t) % 1)
        f.dot(im, dot, 5, cc, white, 1)


@lru_cache(512)
def vector_img(k, name, l=-1, head=-1, n=40):
    d = zdata[k][name]
    if l >= 0:
        d = d[l]
    if head >= 0:
        d = d[head]
    x = d.ravel().reshape(-1, n)
    u = np.tanh(
        (x - np.median(x)) / (2.15 * np.percentile(abs(x - np.median(x)), 57) + 1.0e-7)
    )
    v = ((u + 1) / 2)[..., None]
    ramp = np.array(
        [
            [15, 37, 70],
            [28, 95, 135],
            [63, 152, 161],
            [161, 211, 208],
            [245, 230, 176],
            [248, 174, 73],
            [204, 83, 39],
        ],
        float,
    )
    return np.uint8(
        np.concatenate(
            [np.interp(v, np.linspace(0, 1, 7), ramp[:, i]) for i in range(3)], axis=2
        )
    )


def vec(im, center, wh, key, a, t, show=True):
    if a <= 0.001:
        return
    ar = vector_img(*key)
    x, y = center
    w, h = wh
    f.paste(im, ar, (x - w / 2, y - h / 2, x + w / 2, y + h / 2), a, cv2.INTER_NEAREST)
    if show and a > 0.97:
        X = x - w / 2 + w * (t * 0.52 % 1)
        pathdraw(im, [(X, y - h / 2 - 2), (X, y + h / 2 + 2)], (245, 195, 66), 2)
