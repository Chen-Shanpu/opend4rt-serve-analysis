"""C1. An image-plane ambiguity illustrated in the registered scene.

Run this script from any directory. Dependencies are Pillow, NumPy, SciPy,
ReportLab and Matplotlib (font lookup). The optional argument is the V5 root.
All input photography, camera parameters, 3D samples and fitted flights belong
to one fixed-camera clip. Surface reconstruction is for visualization only.
"""

import io
import json
import zipfile
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import distance_transform_edt
from matplotlib.font_manager import FontProperties, findfont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


HERE = Path(__file__).resolve().parent
V = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "TTR_endline_v5"
OUT = HERE.parent / "paper" / "figures" / "teaser.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)
W, H = 504, 191
BLUE, OCHRE, INK, GRAY, WHITE = map(
    HexColor, ["#175582", "#B54D1C", "#202A32", "#52616B", "#FFFFFF"]
)
for name, bold in [("Sans", False), ("Bold", True)]:
    prop = FontProperties(
        family=["Arial", "Liberation Sans", "DejaVu Sans"],
        weight="bold" if bold else "normal",
    )
    pdfmetrics.registerFont(TTFont(name, findfont(prop)))


sys.dont_write_bytecode = True
sys.path.insert(0, str(V))
from reconstruct import load_case, read
from depth_profile import fixed_vy

CASE = "605123610"
C = np.load(V / f"clouds/{CASE}.npz")
meta = json.loads((V / f"cases/{CASE}.json").read_text("utf8"))
K, R, T = [np.array(meta[k]) for k in ("K", "R", "T")]
box = np.load(V / f"raw/{CASE}.npz")["crop"]


def photo(i):
    with zipfile.ZipFile(V / "viewer_textures.zip") as z:
        return Image.open(io.BytesIO(z.read(f"{CASE}/{i:02d}.webp"))).convert("RGB")


def dense(i):
    # Viewer-style inverse camera-depth interpolation, never mixing people.
    grid = C["scene"][i]
    colors = C["rgb"][i].astype(float)
    u, v = np.meshgrid((np.arange(512) + 0.5) / 512, (np.arange(256) + 0.5) / 256)
    uv = np.column_stack([u.ravel(), v.ravel()])
    coords = uv * [128, 64] - 0.5
    a, b = np.floor(coords).astype(int).T
    dx, dy = (coords - np.floor(coords)).T
    neighbors = np.stack(
        [
            np.clip(a + j, 0, 127) + 128 * np.clip(b + l, 0, 63)
            for j, l in [(0, 0), (1, 0), (0, 1), (1, 1)]
        ],
        1,
    )
    weights = np.stack([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy], 1)
    rgb = np.asarray(photo(i)).reshape((-1, 3)).astype(float)
    member = C["person_id"][i]
    label = np.select(
        [
            member > 0,
            C["floor_mask"][i],
            C["rear_mask"][i],
            C["surface_mask"][i] & (abs(grid[:, 1]) < 0.004),
            C["surface_mask"][i],
        ],
        [member.astype(int), 16, 17, 19, 18],
        20,
    )
    delta = np.abs(colors[neighbors] - rgb[:, None, :]).sum(2)
    best = np.argmin(np.minimum(delta, 300) - 340 * weights, axis=1)
    ids = label[neighbors]
    chosen = ids[np.arange(len(ids)), best]
    per_point = (grid @ R.T + T)[:, 2]
    depth_near = per_point[neighbors]
    leader = depth_near[np.arange(len(ids)), best]
    limit = np.where(chosen <= 4, 0.125, 0.31)
    weights *= (ids == chosen[:, None]) & (
        np.abs(depth_near - leader[:, None]) <= limit[:, None]
    )
    weights /= np.sum(weights, axis=1)[:, None]
    depth = 1 / (weights / ((grid @ R.T + T)[:, 2][neighbors])).sum(1)
    native = uv * (box[2:] - box[:2]) + box[:2] - 0.5
    rays = np.c_[native, np.ones(len(uv))] @ np.linalg.inv(K).T
    xyz = (rays * depth[:, None] - T) @ R
    np.testing.assert_allclose(project(xyz), native, atol=2e-5)
    return xyz, chosen, rgb


def camera(az, el):
    a, e = np.deg2rad([az, el])
    right = np.array([np.cos(a), np.sin(a), 0])
    up = np.array([-np.sin(a) * np.sin(e), np.cos(a) * np.sin(e), np.cos(e)])
    return np.stack([right, -up, np.cross(right, up)], axis=1)


def solutions():
    x, _, align, _, measured = load_case(CASE)
    flight = read("tracks/" + CASE + ".json")["flight"]
    s = [
        fixed_vy(x, measured, align, flight["release_step"], flight["velocity"][1] + dv)
        for dv in [-0.15, 0.15]
    ]
    uv = np.array(x["uv"])
    for case in s:
        np.testing.assert_allclose(project(case["fitted"]), case["uv_pred"], atol=1e-5)
        run = case["path"][50] - np.asarray(case["release"])
        angle = np.degrees(np.arctan2(np.linalg.norm(run[:2]), run[2]))
        np.testing.assert_allclose(angle, case["angle"], atol=1.0e-5)
        np.testing.assert_allclose(
            np.mean(np.sum((uv - case["uv_pred"]) ** 2, axis=1)) ** 0.5,
            case["uv_rms_px"],
            atol=1e-5,
        )
    rms = np.mean(np.sum((s[0]["uv_pred"] - s[1]["uv_pred"]) ** 2, axis=1)) ** 0.5
    print(
        "Conditional degrees and individual errors:",
        [(v["angle"], v["uv_rms_px"]) for v in s],
    )
    print("RMS distance between pixel predictions:", rms)
    return s, rms


def project(q):
    p = (np.asarray(q) @ R.T + T) @ K.T
    return p[..., :2] / p[..., 2:]


flights, rms = solutions()
uv = np.asarray(meta["uv"])
with zipfile.ZipFile(V / "native_crops.zip") as z:
    detail = json.loads(z.read("meta.json"))[CASE]
    images = {
        f: Image.open(
            io.BytesIO(z.read(f"{CASE}/{detail['frames'].index(f):02d}.png"))
        ).convert("RGB")
        for f in meta["frames"]
    }
origin = np.array(detail["xywh"][:2])
M = camera(2.15, 13.15)
D = 94


def scene(q):
    q = np.asarray(q)
    return q @ M[:, :2] * D / (1 - (q @ M[:, 2:]) / np.linalg.norm(T)) + [144, 118]


def cloud():
    """Depth-sorted surfels and the known 1.525 x 2.74 m table as reference."""
    i = int(np.flatnonzero(C["frames"] == 184).item())
    xyz, labels, rgb = dense(i)
    red, green, blue = rgb.T
    court = (green > red + 22) & (green > blue + 13)
    # Restrict the auxiliary court surface to pixels assigned to the floor.
    ss = 7
    shape = (322 * ss, 146 * ss)
    im = Image.new("RGB", shape, "white")
    g = ImageDraw.Draw(im)
    q = scene(xyz)
    depth = xyz @ M[:, 2]

    def splat(mask, radius, alpha=None):
        idx = np.flatnonzero(mask)
        xy = q * ss
        for j in idx[np.argsort(depth[idx])]:
            x, y = xy[j]
            r = radius * ss
            bg_rgb = floor[round(y / ss), round(x / ss)] if alpha is not None else 255
            color = (
                rgb[j] if alpha is None else rgb[j] * alpha[j] + bg_rgb * (1 - alpha[j])
            )
            g.ellipse((x - r, y - r, x + r, y + r), fill=tuple(color.astype(int)))

    # Feather distant samples to show the limits of the visible support.
    opacity = np.clip((7.7 - xyz[:, 1]) / 3, 0, 1) * np.clip(
        (2.4 - abs(xyz[:, 0])) / 0.5, 0, 1
    )
    # Low-frequency underlay is an indication of the court plane. It is
    # estimated only from observed floor colors, with soft spatial support.
    m = (labels == 16) & court & (opacity > 0.005)
    bg = Image.new("L", (322, 146), 0)
    brush = ImageDraw.Draw(bg)
    for x, y in q[m]:
        brush.ellipse((x - 5, y - 5, x + 5, y + 5), fill=178)
    alpha = np.array(bg.filter(ImageFilter.GaussianBlur(43))) / 255.0 * 0.20 + 0.40
    col = np.median(rgb[m], axis=0)
    alpha *= np.clip((316 - np.arange(322)) / 113, 0, 1)[None, :]
    floor = 255 + alpha[:, :, None] * (col - 255)
    im = Image.fromarray(floor.astype("uint8")).resize(shape, Image.Resampling.BICUBIC)
    g = ImageDraw.Draw(im)
    # Smoothly fade the court where players interrupt the support of the data.
    coverage = distance_transform_edt(m.reshape(256, 512)).ravel()
    weight = np.clip((300 - q[:, 0]) / 86, 0, 1) * np.clip((q[:, 1] - 38) / 39, 0, 1)
    weight *= np.clip(coverage / 20.0, 0, 1)
    splat(m & (weight > 0.025) & (q[:, 0] >= 0) & (q[:, 1] < 145), 0.29, weight * 0.52)
    # The faint registered samples added over the interpolated point field
    # are original cloud coordinates. No fitted ball or image coordinates
    # enter the reconstruction layer.
    samples = C["scene"][i]
    sample_xy = scene(samples)
    colors = C["rgb"][i].astype(float)
    use = C["floor_mask"][i] & (colors[:, 1] > colors[:, 0] + 22)
    for (x0, y0), color in zip(sample_xy[use], colors[use]):
        if not 0 <= y0 < 145 or not 0 <= x0 < 305:
            continue
        w = np.clip((299 - x0) / 89, 0, 1) * np.clip((y0 - 21) / 30, 0, 1)
        tint = w * 0.52 * color + (1 - w * 0.52) * floor[int(y0), int(x0)]
        x, y = x0 * ss, y0 * ss
        g.ellipse((x - 3.1, y - 3.1, x + 3.1, y + 3.1), fill=tuple(tint.astype(int)))
    splat((labels >= 3) & (labels <= 4) & ~court, 0.42)

    # Metric frame rendered behind the photographic point samples, not a
    # synthetic observation. Only the top, edge and net are visible.
    def polygon(coords, color):
        g.polygon([tuple(p) for p in scene(coords) * ss], fill=color)

    def segment(coords, color, width):
        g.line(
            [tuple(p) for p in scene(coords) * ss],
            fill=color,
            width=max(1, round(width * ss)),
        )

    x, y = 0.7625, 1.37
    corners = [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)]
    polygon([(-x, -y, 0), (x, -y, 0), (x, -y, -0.065), (-x, -y, -0.065)], "#383535")
    polygon([(x, -y, 0), (x, y, 0), (x, y, -0.065), (x, -y, -0.065)], "#5A4933")
    polygon(corners, "#3C4040")
    table = (
        (labels == 18) & ~court & (abs(xyz[:, 0]) <= 0.7625) & (abs(xyz[:, 1]) <= 1.37)
    )
    splat(table & (abs(green - blue) < 30) & (abs(red - blue) < 40), 0.43)
    segment(corners + [corners[0]], "#E3E7DF", 0.76)
    segment([(0, -y, 0), (0, y, 0)], "#C6CDC0", 0.29)
    # The static control coordinates are reference locations on the table.
    anchors = C["table_truth"][C["table_held"] == 0]
    for px, py in scene(anchors) * ss:
        rad = 0.61 * ss
        g.ellipse((px - rad, py - rad, px + rad, py + rad), fill="#B5CCD2")
    segment([(-x, -y, -0.05), (x, -y, -0.05)], "#BFA35C", 0.62)
    segment([(x, -y, -0.05), (x, y, -0.05)], "#A58A59", 0.6)
    for z in np.linspace(0.01, 0.1525, 10):
        segment([(-0.915, 0, z), (0.915, 0, z)], "#1D242B", 0.41)
    for x in np.linspace(-0.915, 0.915, 124):
        segment([(x, 0, 0), (x, 0, 0.1525)], "#1D242B", 0.39)
    for x in (-0.915, 0.915):
        segment([(x, 0, -0.005), (x, 0, 0.1525)], "#22272B", 1.55)
    splat((labels == 19) & ~court, 0.41)
    segment([(-0.915, 0, 0.1525), (0.915, 0, 0.1525)], "#DBE4DC", 0.97)
    splat((labels <= 2) & ~court, 0.43)
    return im


pdf = Canvas(
    str(OUT), pagesize=(W, H), pageCompression=1, invariant=True, initialFontName="Sans"
)
pdf.setTitle("One toss and two conditional flights")
pdf.setAuthor("Anonymous authors")
pdf.setLineJoin(1)
pdf.setLineCap(1)


def text(x, y, s, fs=8.5, color=INK, bold=False, align="center"):
    name = "Bold" if bold else "Sans"
    pdf.setFillColor(color)
    pdf.setFont(name, fs)
    tw = pdfmetrics.stringWidth(s, name, fs)
    pdf.drawString(x - {"center": 0.5, "left": 0, "right": 1}[align] * tw, H - y, s)


def stroke(points, color, width, dash=None, fill=None):
    line = pdf.beginPath()
    line.moveTo(points[0][0], H - points[0][1])
    for x, y in points[1:]:
        line.lineTo(x, H - y)
    pdf.setLineWidth(width)
    pdf.setStrokeColor(color)
    if dash:
        pdf.setDash(dash)
    if fill:
        pdf.setFillColor(fill)
    pdf.drawPath(line, fill=bool(fill))
    if dash:
        pdf.setDash()


def dot(p, r, color, edge=WHITE, width=0.5):
    if color:
        pdf.setFillColor(color)
    pdf.setStrokeColor(edge)
    pdf.setLineWidth(width)
    pdf.circle(p[0], H - p[1], r, stroke=1, fill=int(color is not None))


def image_at(im, x, y, w, h):
    pdf.drawImage(ImageReader(im), x, H - y - h, w, h)


def clip_circle(p, r):
    pdf.saveState()
    path = pdf.beginPath()
    path.circle(p[0], H - p[1], r)
    pdf.clipPath(path, stroke=0)


def overview():
    im = cloud()
    image_at(im, 0, 0, 322, 146)
    for j, f in enumerate([178, 181, 184, 187, 191]):
        x, y = j * 63.6, 147
        side = 62
        row = meta["frames"].index(f)
        loc = np.array([30, 13])
        image = images[f].crop((30, 13, 171, 111))
        image_at(image, x, y, side, side * 98 / 141)
        p = (uv[row] - origin - loc + 0.5) * side / 141 + [x, y]
        dot(p, 2.55, None, INK, 1.6)
        dot(p, 2.55, None, WHITE, 0.85)
        text(x + 3, y + 39, "F" + str(f), 7.9, WHITE, True, "left")
    for s, col, dash in zip(flights, (BLUE, OCHRE), (None, [1.5, 1.5])):
        p = scene(s["path"])
        if dash is None:
            stroke(p, WHITE, 2.2)
        stroke(p, col, 1.05, dash)
    bbox = scene(np.vstack([s["path"] for s in flights]))
    point = (bbox.min(axis=0) + bbox.max(axis=0)) / 2
    dot(point, 14.3, None, WHITE, 0.85)
    center = [217, 36]
    r = 31.0
    stroke([point + [3, -14], [center[0] - 2, center[1] - r]], WHITE, 0.78, [2.6, 2.3])
    clip_circle(center, r)
    crop = np.array([65, 20])
    width = 75
    image = images[184].crop((*crop, *(crop + width)))
    xy = np.array(center) - r
    image_at(image, *xy, 2 * r, 2 * r)

    def local(uv):
        return (uv - origin - crop + 0.5) * 2 * r / width + xy

    for s, col, dash in zip(flights, (BLUE, OCHRE), (None, [2.3, 2.6])):
        p = local(project(s["path"]))
        if dash is None:
            stroke(p, WHITE, 2.75)
        stroke(p, col, 1.5, dash)
    for q in local(uv):
        dot(q, 0.76, WHITE, INK, 0.3)
    pdf.restoreState()
    dot(center, r, None, WHITE, 2.6)
    dot(center, r, None, GRAY, 0.63)
    text(255, 31, f"{rms:.3f} px", 11.7, INK, True, "left")
    text(255, 43, "RMS between", 8.5, INK, False, "left")
    text(255, 53, "reprojections", 8.5, INK, False, "left")
    text(6, 13, "3D view", 8.9, INK, True, "left")
    text(6, 23, "F184", 8.3, INK, False, "left")


def cone():
    # Superimpose the starts by translation, preserving each 3D chord.
    m = camera(56, 9)
    anchor = np.array([410, 161])
    scale = 554

    def view(q):
        return np.asarray(q) @ m[:, :2] * scale + anchor

    h = 0.232
    r = h * np.tan(np.pi / 6)

    def ring(t):
        return view(np.c_[np.cos(t) * r, np.sin(t) * r, np.full_like(t, h)])

    circle = ring(np.linspace(0, 2 * np.pi, 221))
    left, right = circle[np.argmin(circle[:, 0])], circle[np.argmax(circle[:, 0])]
    back = ring(np.deg2rad(np.linspace(56, 236, 121)))
    front = ring(np.deg2rad(np.linspace(236, 416, 121)))
    tint = HexColor("#E7F1F6")
    edge = HexColor("#8DAAC1")
    stroke([anchor, *back, anchor], tint, 0.4, fill=tint)
    stroke(back, edge, 0.61, [2.5, 1.9])
    stroke(front, edge, 0.66)
    for ratio in (0.5, 0.75):
        points = (front - anchor) * ratio + anchor
        stroke(points, HexColor("#B3C8D9"), 0.47)
    arc = np.deg2rad(np.linspace(-30, 0, 48))
    arc3d = np.sin(arc[:, None]) * m[:, 0] + np.cos(arc[:, None]) * np.array([0, 0, 1])
    stroke(view(arc3d * 0.108), GRAY, 0.7)
    stroke([left, anchor, right], edge, 0.74)
    stroke([anchor, view([0, 0, h + 0.021])], GRAY, 0.68, [2.5, 2.5])
    for s, color, style in zip(flights, (BLUE, OCHRE), (None, [3, 2])):
        p = np.asarray(s["path"])[:51]
        q = view(p - p[0])
        stroke([anchor, q[-1]], color, 0.85, [2.9, 1.9])
        stroke(q, WHITE, 3.1)
        stroke(q, color, 1.72, style)
        dot(q[-1], 2.75, color)
    dot(anchor, 2.1, INK)
    text(410, 174, "Release", 9, INK)
    text(391, 93, "30°", 9.9, GRAY, True)
    text(445, 15, f"{flights[0]['angle']:.2f}°", 11.5, BLUE, True)
    text(478, 102, f"{flights[1]['angle']:.2f}°", 11.5, OCHRE, True)
    a, b = [view(np.array(s["apex"]) - s["release"]) for s in flights]
    stroke([a + [0, -4], [a[0], 24], [458, 18]], BLUE, 0.61)
    stroke([b + [1.3, 3.4], [494, 61], [494, 83], [490, 87]], OCHRE, 0.61)
    text(413, 187, "Two conditional flights", 9, INK, True)


if __name__ == "__main__":
    overview()
    cone()
    pdf.showPage()
    pdf.save()
    print(OUT)
