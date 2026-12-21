from studio import *
from calib.camera import C, ray, project, K, R, t
import table3d as tb

M = dict(np.load(MODEL / "e_surface.npz"))
T = dict(np.load(MODEL / "e_temporal.npz"))
Z = dict(np.load(MODEL / "e_probe.npz"))
jmeta = json.loads((MODEL / "e_info.json").read_text())
assert np.array_equal(M["frames"], ids)
assert np.allclose(T["track_xyz_3d"][14, 4], Z["xyz_3d"].ravel(), atol=0.003)
h, w = M["xyz"].shape[1:3]
uv = (
    (np.stack(np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h)), 2) * 255 + 0.5)
    * [576 / 256, 744 / 256]
    + [0, 214]
    - 0.5
)
u, v = uv.transpose(2, 0, 1)
corn = A(
    [[-0.7625, -1.37, 0], [0.7625, -1.37, 0], [0.7625, 1.37, 0], [-0.7625, 1.37, 0]]
)
cp = project(corn)
srcpt = project(
    A([[0, -1.37, 0], [0, 1.37, 0], [-0.915, 0, 0.1525], [0.915, 0, 0.1525]])
)
modelcenter = np.median(M["xyz"][14, 182:208, 135:185], axis=(0, 1))


def point3(x):
    x = x - modelcenter
    return x[..., [0, 2, 1]] * np.array([1, 1, -1], "f")


def mpoint(x):
    return point3(np.asarray(x))


@cache(None)
def colorframe(j):
    return cv2.remap(frame(j), u.astype("f"), (v - 214).astype("f"), cv2.INTER_LINEAR)


def rayy(p, Y):
    vec = ray(p)
    return C + vec * ((Y - C[1]) / vec[..., 1])[..., None]


def biggest(mask, area=52):
    n, l, stats, c = cv2.connectedComponentsWithStats(np.uint8(mask))
    keep = stats[:, -1] >= area
    keep[0] = False
    return keep[l]


@cache(None)
def masks(j):
    rgb = colorframe(j).astype(float)
    r, g, b = rgb.transpose(2, 0, 1)
    hsv = cv2.cvtColor(np.uint8(rgb), cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv.astype(float).transpose(2, 0, 1)
    blue = ((b > 1.35 * r + 11) & (b > 1.12 * g + 5) & (b > 95)) | (
        (b - g > 57) & (b - r > 52)
    )
    blue |= (b > 1.35 * r + 9) & (b > 1.45 * g + 8) & (u < 321) & (v < 590)
    blue |= (b > 110) & (g > 80) & (r < 75) & (b > g + 18)
    net = (abs(v - 530.5 - (u - 302) * 0.005) < 3.8) | (
        abs(v - 568 - (u - 302) * 0.005) < 5
    )
    lines = (abs(u - 305 - (v - 568) * 0.006) < 2.2) & (r < 150) & (b > g + 15)
    xbound = np.interp(
        v, [550, 670, 719, 757, 805, 854, 900], [240, 152, 212, 317, 305, 312, 301]
    )
    near = (
        (~blue)
        & (v > 535)
        & (u > xbound)
        & (u < 570)
        & ((v < 715) | (u > 307))
        & (~lines)
    )
    near &= ~((v < 563) & (u < 283))
    near &= ~(net & (r < 14) & (g < 18) & (b > 59))
    near &= ~((v > 690) & (v < 723) & (r < 18) & (g < 25) & (u < 310))
    near &= ~((v > 690) & (v < 724) & (u > 493) & (r < 96))
    near &= ~(
        (v > 690) & (abs(v - 700 - (u - 100) * 0.005) < 2.7) & (r > 110) & (b > r + 9)
    )
    near &= ~((v > 703) & (u < 452) & (r < 13) & (g < 11) & (b < 45))
    near &= ~((v > 698) & (v < 807) & (u < 360) & (r < 24))
    near &= ~((u > 480) & (v < 638))
    near &= ~((r < 14) & (g < 18) & (b > 70) & (u < 292))
    near &= ~((v > 781) & (v < 869) & (u > 404) & (u < 436) & (r < 28))
    near &= ~((v > 820) & (u < 480) & (r < 29) & (g < 38))
    near &= ~((u > 465) & (v > 716) & (g < 53) & (b > g * 1.25) & (r < 18) & (b > 66))
    near &= ~((v > 723) & (v < 846) & (u > 503))
    near &= ~((v > 730) & (v < 778) & (u < 349) & (g < 16))
    near |= (
        (v > 545)
        & (v < 695)
        & (u > 172)
        & (u < 499)
        & (b < 148)
        & (g > 15)
        & (~net)
        & (r > 23)
        & (b < g + 74)
    )
    near &= ~((u > 498) & (v < 727))
    near &= ~((u > 298) & (u < 311) & (b > 147) & (b > r + 58))
    near &= ~((v > 682) & (v < 708) & (u < 310) & (b > r + 42) & (b > 127))

    # Rotoscoped lower body silhouettes use the actual decoded colours.
    def poly(data):
        z = np.zeros(u.shape, "uint8")
        cv2.fillPoly(
            z,
            [
                np.int32(
                    np.rint((A(data).reshape(-1, 2) - [0, 214]) * [w / 576, h / 744])
                )
            ],
            1,
        )
        return z > 0

    leg0 = A(
        [
            380,
            748,
            343,
            781,
            360,
            867,
            315,
            899,
            321,
            909,
            386,
            909,
            375,
            864,
            379,
            794,
            426,
            768,
        ]
    )
    leg1 = A(
        [
            384,
            729,
            342,
            770,
            370,
            866,
            328,
            873,
            338,
            898,
            398,
            905,
            388,
            850,
            375,
            782,
            426,
            759,
        ]
    )
    leg2 = A(
        [
            380,
            729,
            336,
            762,
            387,
            850,
            351,
            866,
            366,
            887,
            423,
            885,
            406,
            843,
            373,
            773,
            427,
            756,
        ]
    )
    leg = mix(mix(leg0, leg1, sm(j, 14, 17)), leg2, sm(j, 17, 19.6))
    patch = poly(
        [
            368 if j <= 10 else 401,
            698,
            478,
            679,
            496,
            710,
            489,
            796,
            487,
            839,
            515,
            849,
            563,
            917,
            568,
            935,
            520,
            953,
            506,
            944,
            533,
            917,
            487,
            871,
            454,
            855,
            443,
            797,
            439,
            745,
            429,
            774,
            378,
            749,
        ]
    )
    near = (near & (v < 703)) | poly(leg) | patch
    near |= (
        (v >= 695)
        & (v < 747)
        & (u > 297)
        & (u < 475)
        & (r > 17)
        & (b > 20)
        & (g > 15)
        & (b < 155)
    )
    near |= (v >= 649) & (v < 704) & (u > 290) & (u < 487) & (b < 128) & (r > 24)
    near &= ~((u < 358) & (v > 696) & (v < 705) & (b > 164) & (r > 85))
    near &= ~((u < 328) & (v > 560) & (v < 620) & (b > 131) & (r < 53))
    near &= ~((v > 720) & (b > 165) & (r < 66))
    near &= ~((u > 488) & (v < 714))
    near |= (
        (b < 97)
        & (v > 538)
        & (v < 621)
        & (u > 290)
        & (u < 377)
        & ((abs(v - 568) > 4) | (r > 8) | (g > 19))
    )
    near |= (b < 127) & (v > 636) & (v < 704) & (u > 337) & (u < 484) & (r > 29)
    near &= ~((v > 680) & (v < 709) & (u > 410) & (b > 135) & (r < 32))
    near |= (u > 432) & (u < 504) & (v > 595) & (v < 682) & (r > 85) & (b < r + 73)
    near |= (
        (u > 373)
        & (u < 492)
        & (v > 608)
        & (v < 695)
        & (r > 38)
        & (r > g * 0.85)
        & (b < r + 69)
    )
    near |= (
        (u > 281)
        & (u < 397)
        & (v > 537)
        & (v < 612)
        & (b < 83)
        & ((abs(v - 568) > 4) | (r > 6))
    )
    near |= (u > 346) & (u < 479) & (v > 610) & (v < 702) & (b < 128) & (g < 24)
    near = biggest(
        cv2.morphologyEx(
            near.astype("uint8"), cv2.MORPH_CLOSE, np.ones((5, 5), "uint8")
        ),
        80,
    )
    near = near.astype("uint8")
    cv2.floodFill(near, None, (0, 0), 2)
    near = near != 2
    far = (
        ((v < 438) & (u > 221) | ((v < 591) & (u > 511)))
        & ~((b > 1.32 * r + 45) & (g > 90) & (r < 105))
        & ~((g > 125) & (b > r + 59))
    )
    far &= ~((v > 522) & (u < 544))
    far = biggest(far & (v < 439), 900)
    return near, far


@cache(None)
def actor(j, person):
    mask = masks(j)[person]

    def smooth(x):
        return cv2.GaussianBlur(x.astype("f"), (0, 0), 5)

    z = smooth(M["xyz"][j, :, :, 2] * mask) / (smooth(mask) + 1e-7)
    a = uv[mask]
    x, y = a.T
    dep = z[mask]
    if person == 0:
        # Relative network depth is scaled locally and pinned to the serving side.
        trunk = (y > 609) & (y < 715) & (x > 357)
        ctr = np.median(dep[trunk]) if trunk.any() else np.median(dep)
        Y = -1.69 + np.clip((dep - ctr) * 0.34, -0.13, 0.15)
        arm = 1 - np.clip((x - 225) / 151, 0, 1)
        Y = mix(
            Y,
            -1.37
            + np.clip(
                (dep - np.median(dep[x < 294]) if np.any(x < 294) else 0) * 0.18,
                -0.08,
                0.036,
            ),
            arm,
        )
        feet = np.clip((y - 779) / 125, 0, 1)
        ground = -1.47 - 0.49 * np.clip((x - 366) / 158, 0, 1)
        Y = mix(Y, ground, 0.84 * feet)
    else:
        Y = 1.90 + np.clip((dep - np.median(dep)) * 0.24, -0.22, 0.24)
    p = rayy(a, Y)
    return p, colorframe(j)[mask].astype("f") / 255.0, mask


@cache(None)
def court():
    # The visible table in this recording has straight dark legs and no gold arch.
    old = tb._badge
    try:
        tb._badge = lambda *args: None
        top, _, _, net = tb.meshes()
    finally:
        tb._badge = old
    body = tb._Mesh()
    for sy in (-1, 1):
        tb._slab(body, 0, sy * 0.965, 0.585, 0.026, -0.192, -0.077, "15233A", 0.008)
        for sx in (-1, 1):
            x = sx * 0.529
            y = sy * 0.986
            tb._slab(body, x, y, 0.028, 0.039, -0.728, -0.072, "1D2B45", 0.007)
            tb._slab(body, x, y, 0.031, 0.040, -0.754, -0.719, "0F1C2A", 0.006)
            tb._slab(body, x, y, 0.034, 0.043, -0.76, -0.746, "364657", 0.005)
            tb._slab(body, x, sy * 0.535, 0.023, 0.452, -0.37, -0.319, "172940", 0.005)
            tb._slab(body, x, sy * 0.238, 0.022, 0.031, -0.726, -0.089, "1D2B45", 0.005)
            tb._tube(
                body,
                [x, sy * 0.238, -0.728],
                [x, sy * 0.238, -0.752],
                0.035,
                "202733",
                14,
            )
            tb._slab(body, x, sy * 0.607, 0.037, 0.41, -0.145, -0.097, "152A3A", 0.004)
        tb._slab(body, 0, sy * 0.235, 0.544, 0.021, -0.37, -0.322, "192838", 0.005)
    arr = top["color"].copy()
    arr[(top["pos"][:, 2] < -0.001)] = np.array([0.093, 0.146, 0.224])
    arr[(arr[:, 2] > 0.49) & (arr[:, 0] < 0.45)] = [0.096, 0.188, 0.706]
    top["color"] = arr
    return [
        s.Geo(m["pos"], m["normal"], m["color"])
        for m in [body.output("body"), top, net]
    ]


def table(a=1):
    s.floor.render(1, a)
    for m in court():
        m.render(0, a)


def scatter(p, c, cam, diam, a=1):
    if a <= 0.002:
        return
    if len(p) < 56000:
        order = np.argsort((p - cam.eye) @ cam.R[2])
        p = p[order]
        c = c[order]
    g = s.Geo(p, s.Z, c)
    g.render(2, a, 1, diam * cam.dist)
    g.release()


def scenerender(cam, j, dia=5.0, a=1):
    s.begin(cam)
    table()
    for person in [1, 0]:
        p, c, m = actor(j, person)
        scatter(p, c, cam, dia * 1.44, a)
    return s.finish()


def sphere(im, cam, pt, r=0.02):
    if r < 0.0004:
        return
    pos = cam(pt)
    rad = cam.focal * r / np.linalg.norm(np.array(pt) - cam.eye)
    thick = round(rad * 1.7 + 3)
    x, y = xy(pos)
    area = (x - thick, y - thick, x + thick, y + thick)
    s.begin(cam)
    s.ball(pt, r, [234, 241, 247])
    ball = s.finish()
    mask = Image.new("L", (8 * thick, 8 * thick))
    a, b = 4 * (thick - rad), 4 * (thick + rad)
    ImageDraw.Draw(mask).ellipse([a, a, b, b], fill=255)
    f.dot(im, pos, rad + 1.4, INK)
    im.paste(
        ball.crop(area),
        area,
        mask.resize((2 * thick, 2 * thick), Image.Resampling.LANCZOS),
    )


if __name__ == "__main__":

    def test(t):
        j = int(t) % 100
        if t < 100:
            return scenerender(s.Cam(-112, 24, 5, [0, 0, -0.05], 1850, 960, 510), j, 5)
        return scenerender(s.Cam(-82, 10, 3, [-0.13, -1.4, 0.35], 2320, 960, 503), j, 7)

    check(test, [7, 8, 10, 14, 17, 20, 108, 114, 120], "scene", 600)


# Render a subframe by following corresponding surface samples between adjacent decoded frames.
# This affects the moving view only. Pixel observations and the fits use original exposures.
from scipy.ndimage import distance_transform_edt


@cache(None)
def motionmap(i, j):
    a, b = [cv2.cvtColor(colorframe(k), cv2.COLOR_RGB2GRAY) for k in (i, j)]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    dis.setVariationalRefinementIterations(8)
    return dis.calc(a, b, None)


@cache(None)
def flow3(i, j, person):
    pos, c, m = actor(i, person)
    q, col1, m1 = actor(j, person)
    uv0 = np.stack(np.nonzero(m)[::-1], 1)
    vec = motionmap(i, j)[m]
    yx = np.rint(uv0 + vec).astype(int).clip([0, 0], [w - 1, h - 1])[:, ::-1].T
    # Assign occluded samples to the nearest visible surface on this subject.
    lookup = np.zeros((h, w), "i")
    lookup[m1] = np.arange(len(q))
    other = distance_transform_edt(~m1, return_distances=False, return_indices=True)
    dest = lookup[tuple(other[:, yx[0], yx[1]])]
    vel = q[dest] - pos
    return pos, vel, c, col1[dest] - c


def subscene(cam, time, dia=5.0):
    if abs(time - round(time)) < 0.018:
        return scenerender(cam, round(time), dia)
    lo = int(np.floor(time))
    hi = lo + 1
    a = time - lo

    def render(i, j, b):
        s.begin(cam)
        table()
        for actorid in (1, 0):
            pos, vel, col0, dc = flow3(i, j, actorid)
            scatter(pos + vel * b, col0 + dc * b, cam, dia * 1.44)
        return s.finish()

    if a < 0.18:
        return render(lo, hi, a)
    if a > 0.82:
        return render(hi, lo, 1 - a)
    return f.fade(render(lo, hi, a), render(hi, lo, 1 - a), sm(a, 0.18, 0.82))
