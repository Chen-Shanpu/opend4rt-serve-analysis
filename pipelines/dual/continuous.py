"""Continuous two-view registration and release reconstruction demo."""

from take import *
from scipy.spatial.transform import Rotation
from matplotlib import colormaps
from PIL import ImageFont
from typography import font
from pathlib import Path
import csv
import time
import json

ca = (0, 117, 132)
cb = (196, 68, 32)
deep = (26, 59, 91)
sun = (255, 206, 67)
pal = [ca, cb]
data = dict(np.load(D / "geomfusion.npz"))
meta = f.read(D / "geomfusion.json")
FC = f.align()["feature_check"]
Q0 = [[0, 0], [1, 0], [1, 1], [0, 1]]


# Color-coded frustra, with optical axis and image plane.
def edge(im, pp, c, w=2):
    pathdraw(im, np.vstack([pp, pp[0]]), c, w)


def axis_icon(im, o, verts, c, txt=None, img=None, ext=1.4, thick=3):
    o = A(o)
    p = A(verts)
    mid = p.mean(0)
    color = col(c, white, 0.22)
    line_ext = o + (mid - o) * ext
    pathdraw(im, [o, line_ext], color, 2, 7)
    for i, q in enumerate(p):
        pathdraw(im, [o, q], c, thick if i != 3 else 2, 0 if i != 3 else 6)
    if img is not None:
        tile(im, img, p, 0.79, 0)
    else:
        tt = im.copy()
        f.poly(tt, p, c)
        im.paste(Image.blend(im, tt, 0.15))
    edge(im, p, c, thick)
    a, b = mix(p[0], p[1], 0.26), mix(p[0], p[1], 0.74)
    tip = 2 * (a + b) * 0.5 - mix((a + b) * 0.5, mid, 0.47)
    f.poly(im, [a, b, tip], c)
    f.dot(im, o, 5, c, white, 1)
    if txt:
        tx(im, *txt[0], txt[1], 26, c, True, "mm")


def icon(im, x, y, k, sc=1, dirn=1):
    a = dirn * sc
    p = A([x, y]) + A(
        [[47 * a, -34 * sc], [91 * a, -23 * sc], [91 * a, 31 * sc], [47 * a, 18 * sc]]
    )
    axis_icon(im, [x, y], p, [ca, cb][k], ext=1.69, thick=3)


def qmark(im, p, c=sun, r=10):
    f.dot(im, p, r + 2, None, navy, 4)
    f.dot(im, p, r, None, c, 3)
    f.dot(im, p, 3, c)


def stamp(im, x, y, k, t2, sz=27):
    c = pal[k]
    icon(im, x, y, k, 0.72)
    tx(im, x + 94, y - 2, "AB"[k] + "   " + t2, sz, c, True)


def ray(im, a, b, c, prog, t, w=2):
    if prog < 0.001:
        return
    a, b = A(a), A(b)
    pathdraw(im, [a, mix(a, b, prog)], col(c, white, 0.45), w)
    for j in [0, 0.47]:
        p = mix(a, b, ((t + j) % 1) * prog)
        f.dot(im, p, 4, c)


def flowgrid(im, q, progress, c, th):
    if progress <= 0.01:
        return
    for i in range(1, 16):
        a = i / 16
        for pp in [[[a, 0], [a, progress]], [[0, a], [progress, a]]]:
            pathdraw(im, screen(pp, q), c, th)


# The earlier A exposure preserves the table intersection. B remains on frame 504.
def match_quad(t, k):
    q = sm(t, 17.65, 19.5)
    p = sm(t, 19.4, 24.95)
    tilt = sm(t, 24.85, 27.15)
    w = mix(842 if not k else 781, 795 + 68 * p if not k else 741 + 12 * p, q)
    h = w / mix(2.22222 if not k else 410 / 350, 1080 / 606 if not k else 410 / 350, q)
    cen = mix(
        [476 if not k else 1434, 525],
        [463 + 14 * p if not k else 1457 - 14 * p, 523 - 26 * p if k else 523 + 20 * p],
        q,
    )
    return plane(
        cen, w, h, (1 if k else -1) * (9 + 10 * q - 16 * p + 12 * tilt), tilt * 24, 0
    )


phot = [data[k + "_rgb"] for k in "ab"]
bfull = f.rgb("b", 9)

C = A(meta["fusion"]["origin"])
pivot = C + [0.35, 0.266, 0]
regcam = s.camera(
    [
        [26, -82, 39, 4.78, *pivot, 2190, 960, 525],
        [28.5, -104, 33, 3.96, *pivot, 2175, 960, 530],
        [30.5, -134, 27, 2.42, *pivot, 2220, 960, 646],
        [32.5, -154, 25, 2.22, *pivot, 2160, 960, 658],
        [33.7, -148, 18, 1.49, -0.433, -1.192, 0, 2260, 900, 568],
        [35.15, -117, 40, 1.76, -0.43, -1.112, 0, 2150, 941, 537],
        [36.09, -121, 42, 2.76, -0.37, -0.99, -0.01, 2140, 960, 532],
        [37.3, -152, 26, 5.38, 0, 0, -0.197, 2133, 960, 524],
        [38, -159.808, 19.141, 4.9325, 0, 0, -0.24, 2134.7, 960, 527],
    ]
)


@lru_cache(None)
def cloud_layer(i):
    k = "ab"[i]
    v = data[k + "_valid"].copy()
    if i == 0:
        v[208:] = False
    r, j = np.nonzero(v)
    uv = np.stack([j + 0.5, r + 0.5], 1) / 256
    init = data[k + "_init"][v]
    end = data[k + "_world"][v]
    ids = data[k + "_voxel_id"][v]
    pic = phot[i][v] / 255.0
    return uv, init, end, ids, pic


def starmap(points, rgb, cam, a=1, diam=4):
    if a > 0.001 and len(points):
        b = s.Geo(points, s.Z, rgb)
        b.render(2, a, 1, diam * cam.dist)
        b.release()


def frm_loc(i, t, cam):
    # Similarity for moving each camera reconstruction out from a separate viewport.
    e = sm(t, 28.32, 30.51)
    j = sm(t, 30.24, 32.57)
    size = mix([1.092, 0.445][i], 1.0, e)
    r = Rotation.from_euler(
        "xyz", A([[0, 6, 15], [-6, -5, -19]][i]) * (1 - j), degrees=True
    ).as_matrix()
    old = [[-0.54, -1.16, -0.04], [0.016, -1.008, -0.38]][i]
    off = cam.R.T @ A([[-486, 0, 0], [486, 0, 0]][i]) * cam.dist / cam.focal * (1 - j)
    center = mix(old, pivot, e)
    return lambda p: (np.asarray(p) - center) @ (r.T * size) + pivot + off


J = f.read(D / "release.json")
frames = J["frames"]
R0 = J["nominal"]
prior = J["independent_B_reprojection"]["candidates"]["488"]
calB = f.fit()["calibration"]


def projectb(points):
    v = np.asarray(points) @ A(calB["R"]).T + A(calB["t"])
    q = v @ A(calB["K"]).T
    return q[..., :2] / q[..., 2:]


def rmap(pts, box, quad):
    return screen(grid_map(pts, box, [0, 0, 1, 1]), quad)


def matpic(im, idx, box, quad, op=1, shad=0.85):
    if not op:
        return
    x, y, r, b = box
    tile(
        im,
        f.crop(f.native(idx), box, 824, round(824 * (b - y) / (r - x))),
        quad,
        op,
        shad,
    )


def contour(im, pts, c=lemon, closed=True):
    if closed:
        pts = np.vstack([pts, pts[0]])
    pathdraw(im, pts, navy, 6)
    pathdraw(im, pts, c, 3)


def sym(im, u, c, sz=8):
    f.dot(im, u, sz, c, white, 2)


def halo(im, pt, rad, c=lemon):
    for j in range(4):
        a = np.deg2rad(np.linspace(7, 78, 30) + j * 90)
        q = pt + np.stack([np.sin(a) * rad, np.cos(a) * rad], 1)
        pathdraw(im, q, navy, 7)
        pathdraw(im, q, c, 4)


ac0 = [971, 115, 1440, 584]
bc0 = [632, 238, 800, 406]
ac1 = [1266, 116, 1438, 288]
bc1 = [659, 260, 797, 398]


def panel_geom(t, i):
    q = sm(t, 46.56, 47.96)
    x = 960 + (0 if i else -3) * 705
    qa = plane([x, 508], 652, 652, 0, 0)
    track = sm(t, 48.15, 54.99)
    center = [482 + track * 16 if not i else 1438 - 15 * track, 510]
    side = 705 + track * 45
    qb = plane(center, side, side, (-1 if not i else 1) * (9 - 7 * track), 0, 0)
    return mix(qa, qb, q)


def drawB(im, t, box, qb, idx):
    mp = lambda p: rmap(p, box, qb)
    Hn = frames["493"]["hand"]
    tb = sm(t, 47.96, 49.06)
    u = on(t, 47.75, 50.52, 0.5)
    s0 = mp(Hn["ball_uv"])[0]
    if t < 50.5:
        layer = im.copy()
        halo(layer, s0, 24)
        contour(layer, mp(Hn["contour_uv"]), (87, 255, 208))
        x, y = mp([Hn["ball_edge_uv"], Hn["hand_uv"]])
        pathdraw(layer, [x, mix(x, y, tb)], navy, 7)
        pathdraw(layer, [x, mix(x, y, tb)], sun, 4)
        if tb > 0.65:
            sym(layer, x, sun, 5)
            sym(layer, y, sun, 5)
            pt = (x + y) * 0.5
            p = pt + [-103, 19]
            pathdraw(layer, [pt, p + [19, 0]], white, 2)
            tx(layer, *p, "30.65 px", 29, white, True, "rm")
        im.paste(f.fade(im, layer, u))
    prog = sm(t, 50.2, 52.46)
    if t <= 50.2:
        return
    nu = 1 + int(prog * 12)
    uv = mp(f.obs[:nu])
    if nu > 1:
        pathdraw(im, uv, navy, 9)
        pathdraw(im, uv, sun, 4)
    for i, p in enumerate(uv):
        sym(im, p, sun, 8)
        if idx == f.ids[i] and prog < 0.999:
            halo(im, p, 24)
    if prog > 0.99:
        # curve from the camera-B flight fit; observations are distinct from the predicted samples.
        k = sm(t, 52.41, 53.92)
        a = mp(projectb(pos(np.linspace(obs_t[0], (1 - k) * obs_t[0], 128))))
        pathdraw(im, a, navy, 9, 14)
        pathdraw(im, a, sun, 5, 14)
        halo(im, a[-1], 15, sun)
        if k > 0.31:
            p = a[-1]
            pathdraw(im, [p - [14, 0], p - [112, 0]], white, 2)
            tx(im, p[0] - 125, p[1], "回推", 27, white, True, "rm")


def drawA(im, t, box, qa):
    mp = lambda p: rmap(p, box, qa)
    rr = frames["488"]
    p = mp(rr["uv"])[0]
    contour(im, mp(rr["core"]["contour_uv"]))
    contour(im, mp(rr["finger_side"]["ridge_uv"]), (87, 255, 208), False)
    u = on(t, 48.46, 52.7, 0.55)
    if u:
        layer = im.copy()
        a = p + [-148, 29]
        b = mp(rr["finger_side"]["ridge_uv"][-1])[0]
        pathdraw(layer, [p, a], white, 2)
        tx(layer, *(a - [16, 0]), "亮斑中心", 28, white, True, "rm")
        pathdraw(layer, [b, b + [-45, 134], b + [-98, 134]], white, 2)
        tx(layer, *(b + [-111, 134]), "指侧轮廓", 28, white, True, "rm")
        im.paste(f.fade(im, layer, u))
    if t > 52.92:
        k = sm(t, 52.92, 54.22)
        v = A(prior["search_uv"])
        v = v[(v[:, 1] > box[1] + 3) & (v[:, 1] < box[3] - 4)]
        if k > 0.18:
            v = mp(v[: max(2, int(len(v) * k))])
            pathdraw(im, v, navy, 8, 12)
            pathdraw(im, v, (66, 252, 238), 4, 12)
        if k > 0.65:
            h = sm(t, 54.95, 55.7)
            x = mp(mix(prior["closest_uv"], R0["reprojected_uv"], h))[0]
            pathdraw(im, [p, x], white, 3)
            f.dot(im, x, 11, ca, white, 3)
            b = x + [-126, 74]
            pathdraw(im, [x + [-10, 6], b], white, 2)
            tx(
                im,
                *(b - [14, 0]),
                "B 回投位置" if h < 0.3 else "联合拟合",
                27,
                white,
                True,
                "rm",
            )
    sym(im, p, cb, 9)


def panels(t):
    im = page()
    qa, qb = [panel_geom(t, i) for i in [0, 1]]
    k = sm(t, 47.96, 49.32)
    ab = mix(ac0, ac1, k)
    bb = mix(bc0, bc1, k)
    a = sm(t, 50.2, 52.46)
    j = int(a * 12)
    idx = f.ids[j]
    matpic(im, 488, ab, qa)
    matpic(im, idx, bb, qb)
    drawA(im, t, ab, qa)
    drawB(im, t, bb, qb, idx)
    for i, q in enumerate([qa, qb]):
        x = q.mean(0)[0]
        title = (
            "A    /    488"
            if not i
            else f"B    /    {idx}"
            if a < 1
            else "B    /    493 – 508"
        )
        label(im, [x, 78], title, 1, 31, pal[i], "mm", True)
        icon(im, x - (201 if i and a >= 1 else 164), 78, i, 0.66)
    for x, txt, st, en, c in [
        (485, "最后一帧完整亮斑", 47.95, 52.87, ca),
        (1430, "球缘与手部已分开", 47.95, 50.43, cb),
        (1430, "追踪 13 个空中球心", 50.44, 52.92, cb),
    ]:
        label(im, [x, 974], txt, on(t, st, en, 0.46), 33, c, "mm", True)
    u = on(t, 52.84, 55.11, 0.35)
    label(im, [960, 965], "将 B 的飞行轨迹回投至 A 第 488 帧", u, 34, navy, "mm", True)
    if u:
        f.arr(im, [1036, 496], [893, 496], col(white, ca, u), 4, u, 17)
    v = sm(t, 55.1, 55.5)
    if v:
        label(
            im,
            [960, 945],
            "A 第 488 帧作为离手候选，联合拟合 B 的 13 个球心",
            v,
            32,
            navy,
            "mm",
            True,
        )
        formula(
            im,
            [960, 1018],
            r"v_Y=0\qquad \Delta t=0.166\,\mathrm{s}\qquad \mathrm{RMS}_B=0.44\,\mathrm{px}",
            v,
            34,
            slate,
        )
    return im


fitcam = s.camera(
    [
        [56.55, -31.0, 16, 3.9, *MID, 2110, 978, 486],
        [57.82, -39.0, 16.5, 3.35, *MID, 2180, 975, 486],
        [59.47, -63, 13.0, 3.16, -0.35, -1.47, 0.669, 2200, 945, 488],
        [60.37, -92, 19, 4.71, -0.18, -0.63, 0.138, 2115, 972, 526],
        [
            61,
            -101.669,
            20.841,
            5.54595,
            -0.007494,
            -0.139967,
            -0.148139,
            2102.53,
            974.77,
            505.08,
        ],
    ]
)
