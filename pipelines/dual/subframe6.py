from reel6 import *
import reel6 as main6
from pathlib import Path
from functools import lru_cache
from scipy.interpolate import PchipInterpolator

flows = {k: dict(np.load(D / f"{k}_flows.npz")) for k in "ab"}
for k in "ab":
    assert np.array_equal(views[k]["frames"], flows[k]["frames"])
    assert (
        np.isfinite(flows[k]["fxyz_3d"]).all()
        and np.isfinite(flows[k]["bxyz_3d"]).all()
    )
    assert np.array_equal(flows[k]["ref"], views[k]["cam"])
# Each exposure appears at a distinct output frame. Intermediate poses are display-only.
clocka = np.array([32.92, 33.92, 34.93, 36.13, 36.96, 37.77, 38.08, 38.38, 39.14])
clockb = np.array([39.81, 40.39, 41.76, 43.24, 44.06, 45.3])
times = {
    "a": np.round(
        PchipInterpolator([0, 8, 15, 22, 24, 26, 27, 28, 31], clocka)(np.arange(32))
        * 30
    ),
    "b": np.round(np.interp(np.arange(32), [0, 1, 5, 12, 16, 31], clockb) * 30),
}
for k in "ab":
    assert np.diff(times[k]).min() >= 1


def clockpos(t, k, pos):
    if times[k][0] <= round(t * 30) <= times[k][-1]:
        return float(np.interp(round(t * 30), times[k], np.arange(32)))
    return float(pos)


@lru_cache(10)
def delta(k, j, di):
    d = flows[k]
    idx = j + (di == "b")
    srf = views[k]["xyz"][idx]
    a = d[di + "xyz_3d"][j] - srf[::2, ::2]
    h, w = srf.shape[:2]
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), 2).astype("f4") * 0.5
    field = cv2.remap(a, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return field


def piece(k, j, frac, cam, mag, di):
    idx = j + (di == "b")
    a = frac if di == "f" else 1 - frac
    pts = views[k]["xyz"][idx]
    ok = views[k]["vis"][idx] > 0
    end = pts + np.float32(a) * delta(k, j, di)
    s.begin(cam)
    starmap(native_pts(end[ok]), truecolors(k, idx)[ok], cam, 1, mag + min(0.6, a * 2))
    return s.finish()


def inter(k, pos, cam, mag):
    j = int(pos)
    frac = pos - j
    if frac < 0.002 or j >= 31:
        return raw_cloud(k, j, cam, mag)
    a = piece(k, j, frac, cam, mag, "f")
    b = piece(k, j, frac, cam, mag, "b")
    return f.fade(a, b, sm(frac, 0.04, 0.96))


def curve(im, k, pos, cam, a):
    ar = inp[k]["qi"]
    if pos < ar[0] or pos > ar[-1] + 0.5:
        return
    sub = clip(1 - (pos - ar[-1]) * 2) if pos > ar[-1] else 1
    points = native_pts(roll[k]["track_xyz_3d"][ar, np.arange(len(ar))])
    j = int(np.searchsorted(ar, pos, "right"))
    if j <= 0:
        return
    partial = points[:j]
    if j < len(ar) and pos > ar[j - 1]:
        partial = np.concatenate(
            (partial, [mix(points[j - 1], points[j], pos - ar[j - 1])])
        )
    pts = cam(partial)
    tmp = im.copy()
    draw_ribbons(tmp, pts, len(pts), pal["ab".index(k)])
    im.paste(Image.blend(im, tmp, a * sub))


render_both = inter


@lru_cache(8)
def flowxy(k, j):
    d = flows[k]
    h, w = views[k]["xyz"].shape[1:3]
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), 2).astype("f4")

    def up(x):
        return cv2.remap(
            x, grid * 0.5, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    F = up((d["fuv_2d"][j] - d["uv"]) * np.array([w - 1, h - 1], dtype="f4"))
    B = up((d["buv_2d"][j] - d["uv"]) * np.array([w - 1, h - 1], dtype="f4"))
    return grid, F, B


def inter(k, pos, cam, mag):
    j = int(pos)
    f0 = pos - j
    if f0 < 0.002 or j >= 31:
        return raw_cloud(k, j, cam, mag)
    if k == "a" and j >= 26:
        a = piece(k, j, f0, cam, mag, "f")
        b = piece(k, j, f0, cam, mag, "b")
        return f.fade(a, b, sm(f0, 0.34, 0.66))
    grid, ff, bb = flowxy(k, j)
    v = views[k]

    def sample(x, y):
        return cv2.remap(x, y, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def locate(ff, bb, u):
        shift = u * ((1 - u) * ff - u * bb)
        for h in range(3):
            shift = shift * 0.33 + u * 0.67 * (
                (1 - u) * sample(ff, grid - shift)
                - u * sample(bb, grid + shift * ((1 - u) / u))
            )
        return cv2.GaussianBlur(shift, (7, 7), 1.25)

    motion = locate(ff, bb, f0) - locate(bb, ff, 1 - f0)
    p = grid - f0 * motion
    q = grid + (1 - f0) * motion
    b = sample(v["xyz"][j + 1], q)
    a = sample(v["xyz"][j], p)
    field = a * (1 - f0) + b * f0
    fg = sample(truecolors(k, j), p)
    bg = sample(truecolors(k, j + 1), q)
    col = fg * (1 - f0) + bg * f0
    mask = (
        sample(v["vis"][j].astype("f4"), p) * (1 - f0)
        + sample(v["vis"][j + 1].astype("f4"), q) * f0
    ) > 0
    s.begin(cam)
    starmap(native_pts(field[mask]), col[mask], cam, 1, mag)
    return s.finish()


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
        pos = clockpos(t, k, [seqA, seqB][i])
        j = int(round(pos))
        yaw = move(*([[-6, -13, 6, -9], [-6.5, 6, -9, 9]][i]))
        yaw += (
            (sm(t, 33.67, 38.51) * 21 * (1 - sweep))
            if not i
            else (sm(t, 39.81, 45.51) * 21 * (1 - reset))
        )
        pitch = move(*([[0.4, 3.5, 1, -1], [-1, 1, 2.2, 1]][i]))
        cam = nat_rig(k, yaw, pitch, mag, [x, y])
        proxy = (
            (focusa * (1 - sm(t, 38.38, 39.81)))
            if i
            else sm(t, 39.15, 40.35) * (1 - reset)
        )
        if proxy > 0.002 and not (times[k][0] <= round(t * 30) <= times[k][-1]):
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
            raw = inter(k, pos, cam, 2.06 + 4.46 * mag)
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
        if a > 0.002:
            curve(im, k, pos, cam, a)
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


def reelSmooth(t):
    if 32.39 <= t < 46.7:
        return wideviews(t)
    return main6.reel(t)
