"""DHS Gold Rainbow competition table for the serve demo, in metres. NumPy only.

The measured tabletop rectangle is centred at the origin. The rounded edge,
underframe, net weave and mounting hardware are illustrative geometry.
Coordinates are X across, Y along the table, Z up. No ground plane is added.
"""

from __future__ import annotations
import numpy as np

W, L = 0.7625, 1.37


def _rgb(hexstr):
    return np.frombuffer(bytes.fromhex(hexstr), dtype=np.uint8).astype(float) / 255.0


def _unit(n):
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1.0e-15)


class _Mesh:
    def __init__(self):
        self.parts = []

    def triangles(self, p, n, color):
        p = np.asarray(p, float).reshape(-1, 3, 3)
        n = _unit(np.broadcast_to(np.asarray(n, float), p.shape).copy())
        cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        good = np.linalg.norm(cross, axis=1) > 1.0e-14
        swap = np.sum(cross * n.mean(1), axis=1) < 0.0
        p[swap] = p[swap, ::-1]
        n[swap] = n[swap, ::-1]
        self.parts.append(
            (p[good], n[good], np.broadcast_to(_rgb(color), p[good].shape))
        )

    def strip(self, a, b, na, nb, color, closed=True):
        a, b = np.asarray(a), np.asarray(b)
        na = np.broadcast_to(na, a.shape)
        nb = np.broadcast_to(nb, b.shape)

        def tris(v, w):
            vv = np.roll(v, -1, axis=0)
            ww = np.roll(w, -1, axis=0)
            z = np.stack([v, vv, ww, v, ww, w], axis=1)
            return (z if closed else z[:-1]).reshape(-1, 3, 3)

        self.triangles(tris(a, b), tris(na, nb), color)

    def cap(self, ring, n, c):
        ctr = np.broadcast_to(ring.mean(axis=0), ring.shape)
        self.triangles(np.stack([ctr, ring, np.roll(ring, -1, axis=0)], 1), n, c)

    def output(self, group):
        arrays = [
            np.ascontiguousarray(np.concatenate(a).reshape(-1, 3), dtype="f4")
            for a in zip(*self.parts)
        ]
        return dict(group=group, pos=arrays[0], normal=arrays[1], color=arrays[2])


def _rect(w, l, r, steps):
    """Rounded-rectangle XY outline. Duplicate the tangent direction at flats."""
    angles = (np.arange(4)[:, None] + np.linspace(0, 1, steps + 1)) * np.pi / 2
    n = np.column_stack([np.cos(angles.ravel()), np.sin(angles.ravel())])
    signs = np.repeat([[1, 1], [-1, 1], [-1, -1], [1, -1]], steps + 1, axis=0)
    return signs * [w - r, l - r] + r * n, n, signs


def _slab(m, x, y, w, l, bottom, top, c, r=0.006, bevel=0.0015, steps=3, paint=False):
    # w, l are half-extents. Independent blends on both sides of the rim.
    r = min(r, w * 0.95, l * 0.95)
    a = min(bevel, r * 0.90, (top - bottom) * 0.48)
    bands = []
    for level, lo, hi in ((bottom + a, -np.pi / 2, 0), (top - a, 0, np.pi / 2)):
        for angle in np.linspace(lo, hi, 4 if steps >= 6 else 3):
            offset = a * (1 - np.cos(angle))
            q, nn, signs = _rect(w - offset, l - offset, r - offset, steps)
            p = np.c_[q + [x, y], np.full(len(q), level + a * np.sin(angle))]
            n = np.c_[nn * np.cos(angle), np.full(len(q), np.sin(angle))]
            bands.append((p, n))
    for j, ((p, n), (q, k)) in enumerate(zip(bands, bands[1:])):
        cc = "EAF4F8" if paint and j >= len(bands) // 2 else c
        m.strip(p, q, n, k, cc)
    m.cap(bands[0][0], [0, 0, -1], c)
    if not paint:
        m.cap(bands[-1][0], [0, 0, 1], c)
        return
    # Coplanar, disjoint paint and playing surface. No depth bias is needed.
    up = [0, 0, 1]
    w0, l0 = w - 0.020, l - 0.020
    inner = np.c_[signs * [w0, l0], np.full(len(signs), top)]
    m.strip(bands[-1][0], inner, up, up, "EFF6FA")
    for x0, x1, tint in (
        (-w0, -0.0015, "294490"),
        (-0.0015, 0.0015, "DCEBF2"),
        (0.0015, w0, "294490"),
    ):
        m.strip(
            [[x0, -l0, top], [x0, l0, top]],
            [[x1, -l0, top], [x1, l0, top]],
            up,
            up,
            tint,
            False,
        )


def _arch(gold, base):
    """Single broad vaulted shell, not separate transverse trestles.

    B504 floor intersections imply foot centres near |x|=.59 and |y|=1.
    The end openings are cuts across the curved face, not secondary plates.
    """
    xx = np.r_[
        -0.609,
        -0.607,
        -0.602,
        -0.575,
        np.linspace(-0.548, 0.548, 39),
        0.575,
        0.602,
        0.607,
        0.609,
    ]
    x, t = np.meshgrid(xx, np.linspace(-1, 1, 89), indexing="ij")
    a = np.minimum(np.abs(x) / 0.548, 1.0)
    reach = 0.888 + 0.147 * a**2.20
    y = reach * t
    edge = np.maximum((abs(x) - 0.602) / 0.007, 0)

    def crown(y):
        return -0.092 - 0.640 * (0.75 * (y / 1.035) ** 2 + 0.25 * (y / 1.035) ** 4)

    z = crown(y) - 0.0045 * edge**2
    skin = np.stack([x, y, z], -1)
    yi = y - (0.009 + 0.057 * a**4) * t
    zi = z - (0.089 - 0.058 * t * t) * (1 - 0.97 * a**6 * abs(t) ** 8)
    back = np.stack([x, yi, zi + 0.003 * edge**2], -1)
    for p, sign, color in [(skin, 1, "E1AD4F"), (back, -1, "A97231")]:
        n = _unit(np.cross(*np.gradient(p, axis=(0, 1)))) * sign
        for i in range(len(p) - 1):
            gold.strip(p[i], p[i + 1], n[i], n[i + 1], color, False)
    for i, s in [(0, -1), (-1, 1)]:
        gold.strip(skin[i], back[i], [s, 0, 0], [s, 0, 0], "BE812D", False)
        u, v = skin[:, i], back[:, i]
        n = _unit(np.cross(np.gradient((u + v) / 2, axis=0), v - u)) * s
        gold.strip(u, v, n, n, "B47326", False)
    # Narrow seam between the two removable halves at the centreline.
    _slab(base, 0, 0, 0.6097, 0.001, -0.181, -0.0915, "54412C", 0.0008, 0.0005)
    for s in (-1, 1):
        for x0 in (-0.579, 0.579):
            _tube(
                gold,
                [x0, s * 0.999, -0.750],
                [x0, s * 0.999, -0.718],
                0.021,
                "CE943F",
                16,
            )
            _tube(
                base,
                [x0, s * 0.999, -0.760],
                [x0, s * 0.999, -0.748],
                0.025,
                "3D3730",
                16,
            )
        _slab(base, 0, s * 1.13, 0.472, 0.045, -0.104, -0.089, "4A3D30", 0.006, 0.003)
        # Upper wing terminating at the apron. Local +Z looks out and down.
        d = np.array([0.0, s * 0.403, 0.306])
        h = np.linalg.norm(d)
        e = d / h
        fn = np.array([0.0, s * e[2], -abs(e[1])])
        axes = np.array([[-s, 0, 0], e, fn])
        centre = np.array([0.0, s * 0.752, -0.395]) + d * 0.5

        def plate(group, x0, y0, w, l, z0, z1, c, r):
            first = len(group.parts)
            _slab(group, x0, y0, w, l, z0, z1, c, r, min(0.0025, r * 0.55))
            for j in range(first, len(group.parts)):
                p, n, col = group.parts[j]
                group.parts[j] = (p @ axes + centre, n @ axes, col)

        plate(gold, 0.0, 0.0, 0.466, h / 2, -0.030, 0.006, "CE9433", 0.014)
        plate(gold, 0.0, -0.215, 0.460, 0.008, 0.006, 0.008, "9F6224", 0.002)
        for x0 in (-0.25, 0.0, 0.25):
            plate(base, x0, -0.088, 0.057, 0.066, 0.006, 0.009, "664029", 0.006)
            plate(base, x0, -0.088, 0.047, 0.055, 0.009, 0.011, "FFB155", 0.004)
            plate(base, x0, -0.088, 0.042, 0.049, 0.011, 0.012, "FFD687", 0.003)
    _slab(base, 0, 0, 0.609, 0.060, -0.104, -0.089, "51422D")


def _badge(m, anchor, normal, scale=1.0):
    """Small enamel nameplate and vector DHS lettering on the apron."""
    normal = np.asarray(normal, float)
    right = np.array([-normal[1], normal[0], 0])
    up = np.array([0, 0, 1.0])

    def poly(points, c, height):
        x, y = np.asarray(points).T
        p = anchor + (x[:, None] * right + y[:, None] * up) * scale + normal * height
        m.triangles(
            np.array([[p[0], p[j - 1], p[j]] for j in range(2, len(p))]), normal, c
        )

    poly(
        [(-0.100, -0.027), (0.091, -0.027), (0.100, 0.027), (-0.091, 0.027)],
        "C8272B",
        0.0008,
    )

    def strokes(lines, x0, w, h, weight, layer):
        for line in lines:
            pts = np.array(line, dtype=float).reshape(-1, 2) / 10.0
            pts[:, 0] = x0 + w * pts[:, 0] + 0.009 * (pts[:, 1] - 0.5)
            pts[:, 1] = (pts[:, 1] - 0.5) * h
            for a, b in zip(pts, pts[1:]):
                d = (b - a) / np.linalg.norm(b - a) * weight / 2
                v = np.array([-d[1], d[0]])
                poly([a - d + v, a - d - v, b + d - v, b + d + v], "F6F7F5", layer)

    # Small italic simplified Chinese logotype, on the red enamel face.
    hz = [
        [
            [3, 10, 0, 6, 3, 6],
            [4, 8, 0, 3, 3, 4],
            [0, 0, 3, 1],
            [5, 8, 10, 8],
            [7.5, 8, 7.5, 1],
            [4, 1, 10, 1],
        ],
        [
            [0, 9, 4, 9, 3, 4, 0, 0],
            [0, 7, 4, 1],
            [6, 9, 10, 9, 9, 4, 6, 0],
            [6, 8, 7, 4, 10, 0],
        ],
        [
            [0, 9, 10, 9],
            [5, 10, 5, 8],
            [1, 7.5, 9, 7.5],
            [2, 6, 8, 6, 8, 4.5, 2, 4.5, 2, 6],
            [0, 3.3, 10, 3.3],
            [1, 2, 9, 2, 9, 0, 1, 0, 1, 2],
        ],
    ]
    for i, l in enumerate(hz):
        strokes(l, -0.077 + i * 0.055, 0.043, 0.036, 0.0038, 0.0014)
    letters = [
        [[0, 0, 0, 10, 7, 10, 10, 8, 10, 2, 7, 0, 0, 0]],
        [[0, 0, 0, 10], [10, 0, 10, 10], [0, 5, 10, 5]],
        [[10, 10, 1, 10, 0, 7, 10, 3, 9, 0, 0, 0]],
    ]
    for i, l in enumerate(letters):
        strokes(l, 0.122 + i * 0.051, 0.036, 0.033, 0.009, 0.001)


def _tube(m, starts, ends, r, c, segments=8):
    """A batch of parallel, capped rods with interpolated radial normals."""
    aa = np.asarray(starts, float).reshape(-1, 3)
    bb = np.asarray(ends, float).reshape(-1, 3)
    axis = _unit(bb[0] - aa[0])
    t = _unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
    u = np.cross(axis, t)
    ph = np.arange(segments)[:, None] * 2 * np.pi / segments
    rad = np.cos(ph) * t + np.sin(ph) * u
    p = aa[:, None] + r * rad
    q = bb[:, None] + r * rad
    p2 = np.roll(p, -1, axis=1)
    q2 = np.roll(q, -1, axis=1)
    ns = np.broadcast_to(rad, p.shape)
    n2 = np.roll(ns, -1, axis=1)
    faces = np.stack([p, p2, q2, p, q2, q], axis=2)
    norms = np.stack([ns, n2, n2, ns, n2, ns], axis=2)
    m.triangles(faces, norms.reshape(-1, 3, 3), c)
    for ring, nxt, origin, n in [(p, p2, aa, -axis), (q, q2, bb, axis)]:
        m.triangles(
            np.stack([ring, nxt, np.broadcast_to(origin[:, None], ring.shape)], 2), n, c
        )


def meshes():
    """Return four non-indexed, outward-wound triangle batches in linear metres.

    Each dict has group ('top', 'base', 'gold' or 'net'), pos, normal and color.
    Arrays are contiguous float32, shape (N, 3). Color is sRGB in [0, 1].
    """
    top, base, gold, net = _Mesh(), _Mesh(), _Mesh(), _Mesh()
    _slab(top, 0, 0, W, L, -0.025, 0, "85909A", 0.006, 0.0015, 8, True)
    _slab(top, 0, 0, W - 0.002, L - 0.002, -0.027, -0.025, "4B5660", 0.005, 0.0006, 5)
    _slab(top, 0, 0, W - 0.003, L - 0.003, -0.086, -0.027, "67717E", 0.006, 0.0016, 5)
    _slab(top, 0, 0, W - 0.005, L - 0.005, -0.089, -0.086, "384557", 0.005, 0.0013)
    for side in (-1, 1):
        _badge(top, [-0.232 * side, (L - 0.003) * side, -0.056], [0, side, 0], 0.87)
        for end in (-1, 1):
            _badge(top, [(W - 0.003) * side, end * 0.977, -0.056], [side, 0, 0], 0.94)
    _arch(gold, base)

    # The actual open weave permits direct viewing through the net.
    half = 0.915
    xs = np.linspace(-0.9, 0.9, 141)
    ys = np.zeros_like(xs)
    _tube(
        net, np.c_[xs, ys, ys + 0.003], np.c_[xs, ys, ys + 0.142], 0.00088, "1B3A52", 5
    )
    zs = np.linspace(0.013, 0.133, 11)
    zero = np.zeros_like(zs)
    _tube(
        net,
        np.c_[zero - half, zero + 0.00055, zs],
        np.c_[zero + half, zero + 0.00055, zs],
        0.00086,
        "1D3A51",
        5,
    )
    _slab(net, 0, 0, half, 0.00165, 0.001, 0.006, "17384F", 0.0012, 0.0005)
    _slab(net, 0, 0, half, 0.0022, 0.140, 0.1525, "F4F9FB", 0.0018, 0.0008, 4)
    for side in (-1, 1):
        x = side * half
        _slab(
            net, side * 0.836, 0, 0.096, 0.018, -0.029, -0.008, "254058", 0.008, 0.003
        )
        _slab(net, side * 0.767, 0, 0.015, 0.030, -0.045, 0.004, "294B63", 0.005, 0.002)
        _tube(net, [x, 0, -0.026], [x, 0, 0.1495], 0.0125, "1D405A", 20)
        _tube(net, [x, 0, -0.029], [x, 0, 0.004], 0.016, "294B60", 20)
        _tube(net, [x, 0, 0.143], [x, 0, 0.1525], 0.0133, "B1CBD6", 20)
    return [
        top.output("top"),
        base.output("base"),
        gold.output("gold"),
        net.output("net"),
    ]
