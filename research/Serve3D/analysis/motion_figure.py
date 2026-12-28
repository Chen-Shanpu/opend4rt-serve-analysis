"""Zoom replay and two projections of the V5 and V5.1 motion fits.

Run with Python, NumPy, Pillow, Matplotlib (font lookup) and ReportLab.
An optional argument specifies the archive's TTR_endline_v5/macao directory.
Both fits come directly from their archived JSONs. This script does no fitting.
"""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from matplotlib.font_manager import FontProperties, findfont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


HERE = Path(__file__).resolve().parent
V = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "TTR_endline_v5" / "macao"
OUT = HERE.parent / "paper" / "figures" / "motion.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)
W, H = 504, 151
BLUE, OCHRE, INK, GRAY, WHITE = map(
    HexColor, ["#175582", "#B35A21", "#202A32", "#52616B", "#FFFFFF"]
)
for name, bold in [("Sans", False), ("Bold", True)]:
    prop = FontProperties(
        family=["Arial", "Liberation Sans", "DejaVu Sans"],
        weight="bold" if bold else "normal",
    )
    pdfmetrics.registerFont(TTFont(name, findfont(prop)))

frozen, adjusted = [
    json.loads((V / file).read_text("utf8"))["flight"]
    for file in ("M01_prediction.json", "result.json")
]
g = np.load(V / "geometry.npz")
cloud = np.load(V / "cloud.npz")
K, R, T = [g[key] for key in ("K", "R", "T")]
records = np.genfromtxt(V / "trajectory.csv", names=True, delimiter=",", encoding="utf-8-sig")
native = np.genfromtxt(V / "native_projection.csv", names=True, delimiter=",", encoding="utf-8-sig")
observed_uv = np.c_[records["u"], records["v"]]
native_uv = np.c_[native["u"], native["v"]]
assert len(observed_uv) == 18
np.testing.assert_array_equal(records["frame"], native["frame"])
np.testing.assert_array_equal(records["frame"], cloud["point_frames"])
np.testing.assert_array_equal(records["step"], cloud["step_ids"])


def project(xyz, frame=20):
    """Read the stored stabilized calibration and undo the per-exposure warp."""
    i = np.flatnonzero(g["frame_ids"] == frame).item()
    hi = np.linalg.inv(g["homographies"][i])
    q = (np.asarray(xyz) @ R.T + T) @ K.T @ hi.T
    return q[..., :2] / q[..., 2:]


for fit in (frozen, adjusted):
    uv = project(fit["fitted"])
    np.testing.assert_allclose(uv, fit["uv_pred"], atol=1e-5)
    rmse = np.sqrt(np.mean(np.sum((uv - observed_uv) ** 2, axis=1)))
    np.testing.assert_allclose(rmse, fit["uv_rms_px"], atol=1e-5)
    np.testing.assert_allclose(fit["path"][0], fit["release"])
    np.testing.assert_allclose(fit["path"][50], fit["apex"])
native_check = [project(x, int(i)) for x, i in zip(adjusted["fitted"], records["frame"])]
np.testing.assert_allclose(native_check, np.c_[native["fit_u"], native["fit_v"]], atol=.00006)
np.testing.assert_allclose(cloud["path"], adjusted["path"], atol=1e-5)
separation = np.array(frozen["uv_pred"]) - np.array(adjusted["uv_pred"])
print("Fit-to-fit RMS distance in the stabilized camera:", np.mean(np.sum(separation**2, axis=1))**.5)

pdf = Canvas(str(OUT), pagesize=(W, H), pageCompression=1, invariant=True, initialFontName="Sans")
pdf.setTitle("Zoom replay in image and depth coordinates")
pdf.setAuthor("Anonymous authors")
pdf.setLineJoin(1)
pdf.setLineCap(1)


def text(x, y, s, fs=8.5, color=INK, bold=False, align="center"):
    name = "Bold" if bold else "Sans"
    pdf.setFillColor(color)
    pdf.setFont(name, fs)
    tw = pdfmetrics.stringWidth(s, name, fs)
    pdf.drawString(x - {"center": .5, "left": 0, "right": 1}[align] * tw, H - y, s)


def stroke(points, color, width, dash=None):
    line = pdf.beginPath()
    line.moveTo(points[0][0], H - points[0][1])
    for x, y in points[1:]:
        line.lineTo(x, H - y)
    pdf.setLineWidth(width)
    pdf.setStrokeColor(color)
    if dash:
        pdf.setDash(dash)
    pdf.drawPath(line)
    if dash:
        pdf.setDash()


def dot(p, r, color, edge=WHITE, width=.5):
    if color:
        pdf.setFillColor(color)
    pdf.setStrokeColor(edge)
    pdf.setLineWidth(width)
    pdf.circle(p[0], H - p[1], r, stroke=1, fill=int(color is not None))


def timeline():
    """Common crop, original exposures. Show only the fit up to each time."""
    w, gap, x0, y0 = 57.5, 2, 230, 0
    scale = w / 102
    h = scale * 169
    samples = [(6, "Near palm"), (15, "First gap"), (25, "Near apex"), (34, "Descent")]
    text(118, 9, "Zoom replay with reprojected fit", 9.8, INK, True)
    for n, (frame, label) in enumerate(samples):
        x, y = n * (w + gap), 18
        image = Image.open(V / "evidence" / f"{frame:03d}.png").convert("RGB")
        assert image.size == (640, 296)
        image = image.crop((x0, y0, x0 + 102, y0 + 169))
        pdf.drawImage(ImageReader(image), x, H - y - h, w, h)
        def local(uv):
            return (uv - [x0, y0] + .5) * scale + [x, y]
        pdf.saveState()
        clip = pdf.beginPath()
        clip.rect(x, H - y - h, w, h)
        pdf.clipPath(clip, stroke=0)
        if frame == 6:
            # No measured center exists at F06. Only show the inferred start
            # projected into the nearest exposure, which still overlaps the palm.
            start = local(project(adjusted["release"], frame))
            dot(start, 5.6, None, WHITE, 1.75)
            dot(start, 5.6, None, BLUE, .96)
        else:
            j = np.flatnonzero(records["frame"] == frame).item()
            prev = np.array(adjusted["path_step"]) < records["step"][j]
            segment = np.vstack([np.array(adjusted["path"])[prev], adjusted["fitted"][j]])
            path = local(project(segment, frame))
            center = local(native_uv[j])
            # Keep the center of the actual ball visible on the photographic layer.
            path = path[np.linalg.norm(path - center, axis=1) > 4.9]
            stroke(path, WHITE, 1.85)
            stroke(path, BLUE, 1)
            if frame == 15:
                # Leave the narrow fingertip gap visible, with no stroke over it.
                theta = np.deg2rad(np.linspace(201, 450, 80))
                arc = center + 5 * np.c_[np.cos(theta), np.sin(theta)]
                stroke(arc, WHITE, 1.85)
                stroke(arc, OCHRE, 1.08)
            else:
                dot(center, 5, None, WHITE, 1.85)
                dot(center, 5, None, OCHRE, 1.08)
        pdf.restoreState()
        text(x + w / 2, 128, f"F{frame:02d}", 9, INK, True)
        text(x + w / 2, 145, label)


def fit_line(xy, fit):
    if fit is frozen:
        pdf.setLineCap(0)
        stroke(xy, GRAY, 1.43, [3.4, 3.2])
        pdf.setLineCap(1)
    else:
        stroke(xy, BLUE, 1.77)


def ruler(x, y, length, label):
    stroke([[x, y], [x + length, y]], GRAY, .8)
    for u in [x, x + length]:
        stroke([[u, y - 1.4], [u, y + 1.4]], GRAY, .8)
    text(x + length / 2, y - 4.5, label, 8.2, GRAY)


def image_plane():
    # Stabilized frame F20. Both curves span precisely the measured time range.
    text(311, 9, "Stabilized view, F15–35", 9.8, INK, True)
    scale = 1.36
    def view(q):
        return (q - [234, 6]) * scale + [255, 29]
    for fit in (adjusted, frozen):
        sel = np.array(fit["path_step"]) > 0
        xyz = np.vstack([fit["fitted"][0], np.array(fit["path"])[sel]])
        curve = view(project(xyz))
        if fit is frozen:
            # A hairline gap at each dash cap makes coincident paths legible.
            pdf.setLineCap(0)
            stroke(curve, WHITE, 2.24, [3.65, 2.95])
            pdf.setLineCap(1)
        fit_line(curve, fit)
    for p in view(observed_uv):
        dot(p, 1.69, OCHRE, WHITE, .5)
    ruler(280, 89, 20 * scale, "20 px")


def side_view():
    # Genuine side elevation, with one common world origin and metric scale.
    text(445, 9, "Depth–height view", 9.8, INK, True)
    scale = 223
    def view(q):
        p = np.asarray(q)
        return [403, 100] + scale * np.stack([p[..., 1] + 1.62, .42 - p[..., 2]], axis=-1)
    for fit in (adjusted, frozen):
        p = view(fit["path"])
        fit_line(p, fit)
        dot(p[0], 2, BLUE if fit is adjusted else GRAY)
    ruler(463, 94, scale * .1, "10 cm")


def key():
    text(357, 113, "Fit RMSE", 8.5, GRAY, True)
    text(451, 113, "Initial depth velocity", 8.5, GRAY, True)
    for name, fit, y in [("Frozen", frozen, 128), ("Adjusted", adjusted, 145)]:
        fit_line([[251, y - 3], [267, y - 3]], fit)
        color = GRAY if fit is frozen else BLUE
        text(272, y, name, 8.7, color, True, "left")
        text(357, y, f"{fit['uv_rms_px']:.3f} px", 8.7, color)
        text(451, y, f"{fit['velocity'][1]:.3f} m/s", 8.7, color)


timeline()
image_plane()
side_view()
key()
pdf.showPage()
pdf.save()
print(OUT)
