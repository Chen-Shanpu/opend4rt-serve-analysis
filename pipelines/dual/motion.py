"""Dynamic replay of actual time-indexed predictions. All transforms are per-shot."""

from continuous import *
import continuous as c, take
from pathlib import Path
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
import json

F = D / "motion"
geom = f.read(D / "geomlink.json")

views = {k: dict(np.load(F / f"{k}_surface.npz")) for k in "ab"}
roll = {k: dict(np.load(F / f"{k}_temporal.npz")) for k in "ab"}
inp = {k: dict(np.load(D / f"motion_{k}.npz")) for k in "ab"}
for k in "ab":
    assert np.array_equal(views[k]["frames"], inp[k]["frame_ids"])
vC = A(calB["camera_center_world_m"])
vR = A(calB["R"])
vK = A(calB["K"])


def unitgrid(k):
    h, w = views[k]["xyz"].shape[1:3]
    uv = np.stack(np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h)), axis=2)
    box = views[k]["box"]
    return ((uv * 255 + 0.5) * (box[2:] - box[:2]) / 256 + box[:2] - 0.5).astype("f4")


grids = {k: unitgrid(k) for k in "ab"}


@lru_cache(32)
def truecolors(k, i):
    img = f.native(views[k]["frames"][i])
    uv = grids[k]
    return cv2.remap(img, uv, None, cv2.INTER_CUBIC).astype("f4") / 255.0


def native_pts(x):
    return np.stack([x[..., 0], x[..., 2], -x[..., 1]], axis=-1)


def nat_rig(k, a=0, el=0, mag=1, cp=(960, 537)):
    focal = 1940 if k == "a" else 1600
    d = A([0.0, 0.0, 0.0])
    r = f.look(-90 + a, el)
    off = A([0.02, 2.49, 0.0]) if k == "a" else A([0.0, 4.25, 0.0])
    return s.Cam(-90 + a, el, off[1], off, focal * mag, *cp)


def raw_cloud(k, i, cam, radius=4.6):
    xyz = native_pts(views[k]["xyz"][i])
    col0 = truecolors(k, i)
    m = views[k]["vis"][i] > 0
    u = xyz[m]
    s.begin(cam)
    starmap(u, col0[m], cam, 1, radius)
    return s.finish()


def calib_ray(uv):
    uv = np.asarray(uv)
    return (
        np.concatenate([uv, np.ones((*uv.shape[:-1], 1))], axis=-1)
        @ np.linalg.inv(vK.T)
    ) @ vR


brays = calib_ray(grids["b"])
camleft = np.array([0.1, 0.2, 0.3])


@lru_cache(2)
def metric_cal():
    uv = grids["b"]
    us, vs = uv.transpose(2, 0, 1)
    x = views["b"]["xyz"][:, :, :, 2]
    z = np.median(x, axis=0)
    floor = ((us < 519) | (us > 1080)) & (vs > 180) & (vs < 589)
    flat = (us >= 786) & (us < 889) & (vs > 282) & (vs < 426) & (np.abs(vs - 341) > 12)
    depthTable = -vC[2] / brays[:, :, 2]
    depthFloor = -(vC[2] + 0.76) / brays[:, :, 2]

    def solve(keep, z0, zworld):
        X = z0[keep].astype(float)
        Y = zworld[keep]
        coeff = least_squares(
            lambda ca: ca[0] * X + ca[1] - Y, [3, 20], loss="soft_l1", f_scale=0.05
        ).x
        return coeff

    tz = solve(flat, z, depthTable)
    fz = solve(floor, z, depthFloor)
    return tz, fz, depthTable, depthFloor


@lru_cache(34)
def surface_b(i):
    # Keep the original lines of sight. Fit metric Z to the two visible reference planes.
    # Nonplanar depths share the floor-based affine scale. The table gets its own constrained depth.
    tz, fz, zt, zf = metric_cal()
    uv = grids["b"]
    us, vs = uv.transpose(2, 0, 1)
    xyz = views["b"]["xyz"][i]
    x = xyz[..., 2]
    col0 = truecolors("b", i)
    r, g, b = col0.transpose(2, 0, 1)
    floor = (b - r > 0.24) & (g - r > 0.225) & (g > 0.426)
    ms = np.zeros(x.shape, "uint8")
    local = lambda uv: (
        (uv - grids["b"][0, 0])
        / (grids["b"][-1, -1] - grids["b"][0, 0])
        * (np.array(x.shape)[::-1] - 1)
    )
    cv2.fillConvexPoly(ms, np.int32(np.round(local(f.corn))), 1)
    inner = ms > 0
    fg = ((r > b * 0.81) & (r > g * 0.87)) | ((r < 0.21) & (b < 0.31))
    near = fg & (us < 781) & (vs > 290) & ((vs < 452) | (us < 697)) & (x < 4.09)
    near &= ~((b > 0.39) & (r < 0.29) & (g < 0.5) & inner)
    far = fg & (us > 824) & (vs < 401) & (x < 5.22) & ((vs < 278) | (us > 919))
    near |= (
        (us > 582)
        & (us < 697)
        & (vs > 455)
        & (vs < 555)
        & (b - r < 0.222)
        & (g - r < 0.136)
        & (x < 4.145)
        & (r > 0.08)
    )
    near |= (
        (us < 705) & (us > 527) & (vs > 509) & (vs < 580) & (x < 4.034) & (b - r < 0.29)
    )

    def cleanup(m):
        field0 = cv2.morphologyEx(
            m.astype("uint8"), cv2.MORPH_CLOSE, np.ones((4, 3), "uint8"), anchor=(1, 2)
        )
        field0 = np.roll(field0, -1, axis=0)
        n, ids, st, cent = cv2.connectedComponentsWithStats(field0)
        return (ids > 0) & (st[ids, cv2.CC_STAT_AREA] > 34)

    near = cleanup(near)
    far = cleanup(far)
    body = near | far
    field = ~inner & ~body
    dep = x * fz[0] + fz[1]
    # Portion in front of the table lies along the same camera rays as the model's player points.
    # Use model depth for nonplanar surfaces.
    dep = np.where(field, dep * 0.07 + zf * 0.93, dep)
    dep = np.where(inner & ~body, zt * 0.962 + (x * tz[0] + tz[1]) * 0.038, dep)
    # Tie player depth offsets to visible sole-floor contacts in B493.
    # Scale residual relief with the near-edge ratio in network units.
    nz = views["b"]["xyz"][0]
    scale = 1.525 / (nz[159, 219, 0] - nz[159, 100, 0])

    def sole(x0, y0):
        ui, vj = np.rint(local([x0, y0])).astype(int)
        mask = (near if x0 < 800 else far).astype("f4")
        smx = cv2.GaussianBlur(x * mask, (11, 11), 2.42) / np.maximum(
            0.001, cv2.GaussianBlur(mask, (11, 11), 2.42)
        )
        return -(vC[2] + 0.76) / calib_ray([x0, y0])[2] + (smx - nz[vj, ui, 2]) * scale

    dep = np.where(near, sole(555, 568), dep)
    dep = np.where(far, sole(976, 380), dep)
    dep = np.minimum(dep, zf - 0.016)
    # Meshless splats are masked at large depth discontinuities.
    p = vC + brays * dep[..., None]
    good = (
        (views["b"]["vis"][i] > 0)
        & (p[:, :, 1] < 3.45)
        & (p[:, :, 1] > -3.45)
        & (p[:, :, 2] < 1.52)
    )
    good &= ~((us >= 673) & (us < 927) & (vs > 433) & (vs < 537) & ~body)
    if i < 13:
        good &= np.linalg.norm(uv - f.obs[i], axis=2) > 4.4
    return p, col0, good, body


# Published solution for this edit is recomputed from three-dimensional queries.
ev = f.read(D / "dyncheck.json")
sol = ev["nominal"]
p0 = A(sol["p0_m"])
peak = A(sol["apex_xyz_m"])
vel = A(sol["velocity_mps"])
omega = A([0.0, 0.0, -9.80665])
btime = A(sol["observations_t_s"])
xyzb = A(sol["calibrated_xyz_m"])
tmax = sol["time_to_apex_s"]


def ballpath(t):
    a = np.asarray(t)[..., None]
    return p0 + vel * a + 0.5 * omega * a * a


assert np.linalg.norm(ballpath(tmax) - peak) < 1e-6
width = 0.0
for module in [take]:
    module.M = sol
    module.P = p0
    module.AP = peak
    module.MID = (p0 + peak) / 2
    module.theta = math.radians(sol["apex_chord_deg"])
for kk in ["a", "b"]:
    assert np.isfinite(views[kk]["xyz"]).all()


def rgbmarker(im, pt, color, r=12):
    f.dot(im, pt, r + 1, None, navy, 6)
    f.dot(im, pt, r, None, color, 3)
    f.dot(im, pt, 3, color)


def showtitle(im, x, y, tag, alp):
    label(im, [x, y], tag, alp, 32, navy, "mm", True)


fulla = [360, 114, 1440, 606]
fullb = [600, 220, 1010, 570]
view_a = np.load(D / "align_388.npy")[:, :, ::-1].copy()


def edges_only(t):
    im = page()
    fadein = sm(t, 17.65, 19.15)
    zoom = sm(t, 19.77, 21.72) * (1 - sm(t, 24, 25.68))
    prev = [f.magma("a", 24), f.magma("b", 9)]
    pp = []
    lines = geom["links"]
    for i, kk in enumerate("ab"):
        pic = [view_a, f.native(504)][i]
        box0 = A([fulla, fullb][i])
        box1 = A([[448, 537, 762, 711], [661, 428, 697, 448]][i])
        q0 = match_quad(min(t, 26), i)
        if not i:
            q0 = screen([[0, 0], [1, 0], [1, 492 / 606], [0, 492 / 606]], q0)
        if fadein < 1 and i == 0:
            q0 = mix(plane([476, 525], 842, 842 / 2.22222, -9), q0, fadein)
        cx = 463 + i * 994
        qa = mix(q0, plane([cx, 526], 832, 461, 0, 0), zoom)
        box = mix(box0, box1, zoom)
        if fadein < 1:
            im0 = prev[i]
            tile(im, im0, qa, 1, 0.61)
        if not i and fadein < 0.74:
            tile(im, f.rgb("a", 24), qa, sm(t, 17.65, 18.26), 0.55)
        a = sm(t, 18.17, 18.96) if not i else sm(t, 17.7, 18.6)
        if a:
            tile(
                im,
                f.crop(
                    pic, box, 910, round(910 * (box[3] - box[1]) / (box[2] - box[0]))
                ),
                qa,
                a,
                0.61,
            )
        if t < 18.42:
            label(
                im,
                qa.mean(0) + [0, -(255 if not i else 395)],
                ["A    /    482", "B    /    504"][i],
                1 - sm(t, 17.65, 18.42),
                30,
                pal[i],
                "mm",
                True,
            )
        if t > 18.38:
            v = im.copy()
            stamp(v, cx - 102, 90, i, "388" if not i else "504", 30)
            im = f.fade(im, v, sm(t, 18.38, 18.85))
        uv = A([l[kk + "_uv"] for l in lines])
        pp.append(rmap(uv, box, qa))
        if t > 18.74:
            v = im.copy()
            q = sm(t, 18.74, 19.84)
            if i:
                ep = [f.corn[2], f.corn[0]]
            else:
                ep = [[1190, 599], [631, 386]]
            for pt in ep:
                tgt = A(pt) - uv[0]
                slope = (np.where(tgt < 0, box[:2], box[2:]) - uv[0]) / tgt
                pp2 = rmap([uv[0] + tgt * min(1.0, slope.min() * 0.96)], box, qa)[0]
                p1 = pp[-1][0]
                end = mix(p1, pp2, q)
                pathdraw(v, [p1, end], navy, 7)
                pathdraw(v, [p1, end], sun, 3)
            im = f.fade(im, v, q * (1 - 0.88 * zoom))
    pal3 = [sun, (59, 239, 222), (255, 117, 69)]
    if t < 18.64:
        y = 1 - sm(t, 17.65, 18.64)
        formula(im, [948, 964], r"\rho=1/Z_{\rm cam}", y, 35)
        f.paste(im, f.lut[None], (805, 1010, 1091, 1023), y)
        label(im, [770, 1015], "远", y, 24)
        label(im, [1126, 1015], "近", y, 24)
    showtitle(im, 960, 88, "几何特征匹配", on(t, 18.28, 26.17, 0.59))
    label(
        im,
        [960, 973],
        "两条白线的交点    /    近端左角",
        on(t, 18.9, 21.23, 0.44),
        31,
        navy,
    )
    label(im, [960, 973], "同一台角的三处细节", on(t, 21.26, 24.52, 0.42), 31, navy)
    label(
        im,
        [960, 973],
        "共同台角与两条台边    ·    局部配准",
        sm(t, 24.52, 25.16),
        30,
        navy,
    )
    for j in range(3):
        if j == 0:
            show = sm(t, 19.26, 19.86)
        else:
            show = on(t, 21.0 + j * 0.73, 24.67, 0.42)
        if show <= 0:
            continue
        v = im.copy()
        l, r = [pt[j] for pt in pp]
        # One connection at a time. Color and shape of the endpoints are shared by the two views.
        q = 1 - zoom if not j else 0
        st = [20.85, 21.89, 22.94][j]
        rise = on(t, st, st + 1.03, 0.14)
        if q > 0.001:
            a = v.copy()
            lead(a, [l, l + [185, 308], r + [-65, 302], r], 1, t * 0.82, ca, 3)
            v = f.fade(v, a, q)
        if rise:
            ly = 468 if j == 0 else 273 if j == 1 else 804
            mid = np.array([960, ly])
            col3 = [(226, 155, 6), ca, cb][j]
            for a, b in [(l, mid), (mid, r)]:
                pathdraw(v, [a, b], navy, 6)
                pathdraw(v, [a, b], pal3[j], 3)
            f.dot(v, mid, 23, col3, white, 2)
            tx(v, *mid, "CIF"[j], 26, white, True, "mm")
        for k, pt in enumerate([l, r]):
            rgbmarker(v, pt, pal3[j], 12 if j == 0 else 10)
            h = zoom * sm(t, 20.62, 21.2)
            if h > 0.4 and j == 0 or j:
                rot = A([[-64, 57], [103, -46], [92, -32]])[j]
                word = ["台面外角", "白边内角", "台沿下角"][j]
                end = pt + rot
                pathdraw(v, [pt + 0.19 * rot, end], navy, 6)
                pathdraw(v, [pt + 0.19 * rot, end], pal3[j], 3)
                pt2 = end + [12 if j else -12, 0]
                ImageDraw.Draw(v).text(
                    xy(pt2),
                    word,
                    font=font(28, True),
                    fill=pal3[j],
                    anchor="lm" if j else "rm",
                    stroke_width=3,
                    stroke_fill=navy,
                )
        im = f.fade(im, v, show)
    return im


def coated(im, ps, c, width=4, dash=0, outline=white):
    if len(ps) > 1:
        pathdraw(im, ps, outline, width + 4, dash)
        pathdraw(im, ps, c, width, dash)


def circlet(im, p, r=16, clr=sun):
    f.dot(im, p, r + 1, None, navy, 6)
    f.dot(im, p, r, None, clr, 3)


def origplane(im, idx, box, q, uv=None, radius=14, cont=False):
    matpic(im, idx, box, q, 1, 0.55)
    if uv is not None:
        pos = rmap(uv, box, q)[0]
        if cont and idx in (483, 484, 487, 488):
            rr = frames[str(idx)]
            contour(im, rmap(rr["core"]["contour_uv"], box, q))
            if idx in [487, 488]:
                contour(
                    im,
                    rmap(rr["finger_side"]["ridge_uv"], box, q),
                    (78, 243, 220),
                    False,
                )
        else:
            halo(im, pos, radius)
        return pos


def draw_ribbons(im, ps, n, tone=ca):
    if len(ps) == 0:
        return
    coated(im, ps, tone, 4, 0, white)
    for i, point in enumerate(ps[:-1]):
        f.dot(im, point, 5, tone, white, 1)
    circlet(im, ps[-1], 17, sun)
    sym(im, ps[-1], tone, 5)


def dynpair(t):
    # Re-examine the cut between cameras. No synchronized-stereo assumption.
    a = t - 54.38
    film = panels(47.96 + min(1.81, a))
    # panels() before 50.2 uses only measured contours and gap.
    if t < 54.88:
        film = f.fade(take.orbit(29.66), film, sm(t, 54.38, 54.88))
    return film


# The final sightline is normal to the vertical plane containing the measured 3D chord.
front = -90.0 + math.degrees(math.atan2(p0[1] - peak[1], p0[0] - peak[0]))
central = 0.5 * (p0 + peak)
pick = s.camera(
    [
        [57.4, -89, 18.6, 7.1, -0.25, -0.6, 0.08, 2280, 1245, 541],
        [58.4, -87, 18.0, 6.75, -0.32, -0.67, 0.115, 2240, 1235, 561],
        [60.1, -78, 17.2, 6.83, -0.32, -0.63, 0.105, 2310, 1195, 569],
        [62.7, -84, 18.3, 6.22, -0.28, -0.68, 0.138, 2160, 1190, 565],
        [63.6, -90, 21.0, 6.46, -0.29, -0.73, 0.106, 2220, 1204, 565],
        [65.5, -79, 14, 5.2, -0.34, -1.21, 0.302, 2010, 1245, 630],
        [66.7, -82, 14.2, 5.09, -0.28, -1.23, 0.298, 2045, 1241, 629],
        [67.8, -91, 16, 5.87, -0.313, -0.83, 0.191, 2090, 1006, 589],
        [69.1, -87, 13, 6.51, -0.33, -0.73, 0.126, 2160, 938, 577],
        [70.3, -75, 16, 5.69, -0.358, -0.948, 0.257, 2200, 890, 592],
        [71.6, -63.0, 15, 3.81, -0.34, -1.29, 0.503, 2150, 896, 585],
        [72.74, -84, 6, 2.68, *central, 2130, 726, 543],
        [73.83, front, 0, 2.018, *central, 2210, 695, 539],
        [77.4, front, 0, 1.963, *central, 2240, 667, 539],
    ]
)


def true_ball(im, cam, xyz, rv=1):
    if rv < 0.03:
        return
    px = cam(xyz)
    r = 0.02 * rv
    u = cam(xyz + r * s.X)
    nr = max(1.0, np.linalg.norm(px - u))
    h = round(nr * 2.55 + 7)
    f.dot(im, px, nr + 2, white)
    s.begin(cam)
    s.ball(xyz, r, [255, 168, 29])
    temp = s.finish()
    x, y = xy(px)
    area = (x - h, y - h, x + h, y + h)
    sprite = temp.crop(area)
    im.paste(
        sprite,
        area,
        sprite.getchannel("B").point(lambda x: max(0, min(255, (255 - x) * 3))),
    )


def render_court(t, i, cam):
    pts, rgb, m, actor = surface_b(i)
    a = 1 - sm(t, 70.84, 72.81)
    if t < 68.62:
        a *= 1 - on(t, 64.33, 68.62, 0.72)
    st = 1 - sm(t, 71.46, 73.55)
    s.begin(cam)
    if st > 0.001:
        s.draw_table()
    if a > 0.001:
        sel = m & actor
        starmap(pts[sel], rgb[sel], cam, a, 9.75)
    im = s.finish()
    return f.fade(page(), im, st)


def rawpos_panel(t, im, i, cam):
    idx = int(f.ids[i])
    box = [620, 211, 812, 403]
    sel = t - 57.4
    v = sm(t, 57.4, 58.44)
    z = sm(t, 63.2, 63.83)
    if z > 0.998:
        return
    layer = im.copy()
    cg = A([298, 491])
    q0 = panel_geom(49.77, 1)
    q = mix(q0, plane(cg, 456, 456, -5 + 8 * sm(t, 58, 63.3), 0), v)
    box = mix(bc1, box, v)
    matpic(layer, idx, box, q, 1, 0.61)
    p = rmap(f.obs[: i + 1], box, q)
    for k, pt in enumerate(p):
        if k < i:
            f.dot(layer, pt, 6, sun if k < 11 else white, navy, 2)
    halo(layer, p[-1], 14)
    a = sm(t, 58.15, 58.74)
    if a:
        stamp(layer, 184, 181, 1, str(idx), 30)
        label(layer, [300, 793], "球区    192 × 192 px", a, 26, slate)
        label(
            layer,
            [300, 857],
            "三维球心    /    m" if i < 11 else "留出核对    /    m",
            a,
            27,
            cb,
            "mm",
            True,
        )
        formula(
            layer, [300, 913], r"(%.3f,\,%.3f,\,%.3f)" % tuple(xyzb[i]), a, 31, navy
        )
    if i >= 11:
        pred = rmap(sol["reprojected_uv"][i], box, q)[0]
        f.dot(layer, pred, 5, cb, white, 2)
    im.paste(f.fade(im, layer, 1 - z))


def introA(t, im):
    u = sm(t, 57.4, 58.41)
    if u < 1:
        qa = panel_geom(49.77, 0)
        rect = mix(qa, plane([-199, 543], 276, 276, 15, 7), u)
        matpic(im, 488, ac1, rect, 1 - u, 0.51)
        if u < 0.46:
            layer = im.copy()
            drawA(layer, 49.77, ac1, rect)
            im.paste(f.fade(im, layer, 1 - u / 0.46))


def projA(t, im, cam):
    sh = on(t, 63.64, 67.74, 0.57)
    if not sh:
        return
    tmp = im.copy()
    u = sm(t, 63.64, 64.52)
    v = sm(t, 66.84, 67.76)
    q = plane([308 - 611 * v, 502], 465, 465, -7 + 12 * u, 0)
    matpic(tmp, 488, ac1, q, 1, 0.61)
    rr = frames["488"]
    p = rmap(rr["uv"], ac1, q)[0]
    contour(tmp, rmap(rr["core"]["contour_uv"], ac1, q))
    contour(tmp, rmap(rr["finger_side"]["ridge_uv"], ac1, q), (88, 248, 212), False)
    sym(tmp, p, cb, 7)
    stamp(tmp, 197 - 611 * v, 183, 0, "488", 30)
    g = sm(t, 64.49, 65.79)
    if g:
        dest = cam(p0)
        ray0 = cam(A(R0["ray_examples_xyz_m"]))
        # Represent the measured line of sight, then the actual least-squares point.
        l = ray0[0]
        r = ray0[-1]
        coated(tmp, [p, mix(p, l, g)], ca, 3, 9)
        if g > 0.49:
            coated(tmp, [l, mix(l, r, (g - 0.49) / 0.51)], ca, 4)
        if g > 0.65:
            x = rmap(sol["a_reprojected_uv"], ac1, q)[0]
            sym(tmp, x, ca, 9)
            pathdraw(tmp, [x, p], white, 2)
            pathdraw(tmp, [x, x + [-103, 63]], white, 2)
            tx(tmp, *(x + [-118, 63]), "回投", 26, white, True, "rm")
    label(tmp, [305 - 611 * v, 812], "最后一帧完整亮斑", 1, 27, navy, "mm", True)
    if t > 65.34:
        label(
            tmp,
            [305 - 611 * v, 881],
            "A 回投偏差    21.08 px",
            sm(t, 65.34, 65.84),
            26,
            slate,
        )
    im.paste(f.fade(im, tmp, sh))


def pointset(im, cam, n, alpha=1):
    if alpha < 0.01:
        return
    tt = im.copy()
    for j, p in enumerate(cam(xyzb[:n])):
        if j < 11:
            f.dot(tt, p, 8, cb, white, 2)
        else:
            f.dot(tt, p, 9, white, navy, 3)
            f.dot(tt, p, 3, navy)
    im.paste(f.fade(im, tt, alpha))


def stage_one(t, cam, im, i):
    u = sm(t, 57.4, 58.44)
    if u < 1:
        im = f.fade(page(), im, u)
    if t < 58.49:
        introA(t, im)
    rawpos_panel(t, im, i, cam)
    showtitle(
        im,
        1160,
        67,
        "OpenD4RT 三维球心    /    重力分轴标定",
        on(t, 58.03, 61.99, 0.46),
    )
    if t < 63.95:
        a = on(t, 58.27, 62.00, 0.42)
        label(
            im,
            [1192, 1016],
            "11 个球心参与拟合     ·     最后 2 个点留作核对",
            a,
            27,
            navy,
        )
        label(
            im,
            [1192, 1016],
            "B 第 507、508 帧    ·    留出回投 RMS    0.93 px",
            on(t, 61.98, 63.94, 0.32),
            28,
            navy,
            "mm",
            True,
        )
        showtitle(im, 1159, 66, "三维轨迹拟合", on(t, 62, 64.3, 0.35))
    uv = cam(xyzb)
    if t < 62.96:
        pointset(im, cam, i + 1, sm(t, 57.96, 58.56))
        if 58.62 < t < 62.66:
            circlet(im, uv[i], 17)
            f.dot(im, uv[i], 4, white)
    else:
        q = sm(t, 62.63, 63.86)
        zz = np.linspace(btime[-1], mix(btime[-1], btime[0], q), 105)
        coated(im, cam(ballpath(zz)), (16, 91, 143), 6)
        pointset(im, cam, 13, 1 - sm(t, 65.86, 67.16))
    if t > 63.66:
        projA(t, im, cam)
        label(
            im,
            [1011, 79],
            "从 B 的飞行轨迹回推至 A 第 488 帧",
            on(t, 64.15, 67.36, 0.51),
            34,
            navy,
            "mm",
            True,
        )
        u = sm(t, 64.17, 65.99)
        if u > 0:
            h = cam(ballpath(np.linspace(btime[0], btime[0] * (1 - u), 78)))
            coated(im, h, (16, 91, 143), 5, 11)
            sym(im, h[-1], cb, 10)
            if u > 0.88:
                p = cam(p0)
                tip = p + [-151, 135]
                pathdraw(im, [p + [-9, 8], tip], navy, 2)
                tx(im, *(tip - [13, 0]), "离手候选", 29, navy, True, "rm")
        a = on(t, 64.44, 67.24, 0.48)
        formula(
            im,
            [742, 160],
            r"\mathbf{p}(t)=\mathbf{p}_0+\mathbf{v}_0 t-\frac{1}{2}g t^2 \mathbf{e}_Z",
            a,
            36,
        )
        formula(im, [1227, 160], r"\Delta t=%.3f\,\mathrm{s}" % btime[0], a, 34)
    if t < 57.92:
        im = f.fade(dynpair(57.39), im, sm(t, 57.4, 57.92))
    return im


def stage_two(t, cam, im, flight_t):
    t0 = flight_t
    # All solid samples are from B. The section across the camera cut is dashed.
    for a, b, da in [(0, btime[0], 11), (btime[0], tmax, 0), (tmax, btime[-1], 0)]:
        if a > t0:
            continue
        layer = im.copy()
        z = np.linspace(a, min(t0, b), 96)
        track = cam(ballpath(z))
        coated(layer, track, (20, 85, 142), 6, da)
        for j, (pt, tp) in enumerate(zip(xyzb, btime)):
            if a <= tp <= min(t0, b):
                f.dot(layer, cam(pt), 6, cb if j < 11 else navy, white, 2)
        im = f.fade(im, layer, 1 - sm(t, 71.28, 72.96) if a == tmax else 1)
    p = cam(p0)
    h = cam(peak)
    sym(im, p, cb, 9)
    if t0 >= tmax:
        sym(im, h, cb, 10)
    if t < 71.81:
        true_ball(im, cam, ballpath(t0), 1 - sm(t, 71.16, 71.81))
        u = on(t, 67.39, 70.96, 0.65)
        if u:
            label(im, [327, 92], "离手至首个全景球心", u, 26, slate, "lm")
            pathdraw(im, [[210, 94], [303, 94]], col(white, (20, 85, 142), u), 4, 10)
            label(im, [327, 146], "空中轨迹", u, 26, slate, "lm")
            pathdraw(im, [[210, 148], [303, 148]], col(white, (20, 85, 142), u), 4)
    if t >= 72.3:
        take.finish(im, cam, 36.6 + t - 72.3, p, h)
    return im


def calibrated(t):
    cam = pick(t)
    # Revisit B, first in observed order and then in reverse for the shot transition.
    if t < 67.32:
        i = round(
            np.interp(t, [57.4, 58.51, 60.23, 62.5, 63.25, 64.35], [0, 0, 5, 12, 12, 0])
        )
        im = render_court(t, i, cam)
        if t < 66.81:
            return stage_one(t, cam, im, i)
        temp = stage_one(t, cam, im.copy(), i)
        second = stage_two(t, cam, im, 0.0)
        return f.fade(temp, second, sm(t, 66.81, 67.32))
    tm = min(btime[-1], max(0, (t - 67.32) / 3.86 * btime[-1]))
    i = int(np.argmin(abs(btime - tm)))
    im = render_court(t, i, cam)
    return stage_two(t, cam, im, tm)


arm_xyz = A(ev["shot_a"]["attached_xyz_m"])
RotA = A(f.align()["a_camera"]["r_world_to_camera"])


def palm_cloud(cam, j, alpha):
    k = j + 15
    raw = views["a"]["xyz"][k]
    rgb = truecolors("a", k)
    origin = A(ev["shot_a"]["raw_xyz"][-1])
    xyz = (raw - origin) @ RotA * ev["shot_a"]["local_scale_m_per_unit"] + p0
    rr, gg, bb = rgb.transpose(2, 0, 1)
    mask = (
        (views["a"]["vis"][k] > 0)
        & ((rr + 0.07 > bb) | (bb < 0.26))
        & (xyz[..., 2] > 0.036)
        & (np.linalg.norm(xyz - arm_xyz[j], axis=2) < 0.81)
    )
    a = grids["a"][..., 0]
    alpha0 = np.clip((a - 633) / 319, 0, 1) * np.clip(
        (cam(xyz)[..., 0] - 534) / 145, 0, 1
    )
    alpha0 *= np.clip((0.405 - np.linalg.norm(xyz - arm_xyz[j], axis=2)) / 0.182, 0, 1)
    alpha0 *= np.clip((xyz[..., 2] - 0.025) / 0.057, 0, 1)
    if j <= 11:
        alpha0 *= np.clip((arm_xyz[j, 2] + 0.205 - xyz[..., 2]) / 0.055, 0, 1)
    for dd in range(5):
        take0 = mask & (alpha0 > (dd * 0.2)) & (alpha0 <= ((dd + 1) * 0.2))
        starmap(xyz[take0], rgb[take0], cam, alpha * (dd + 1) ** 2 / 25, 6)
