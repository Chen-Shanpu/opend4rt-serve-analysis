"""Draw C4 separation evidence from the original native crops and fitted hinge.

Python dependencies: NumPy, Pillow, Matplotlib (font lookup), ReportLab.
Pass an optional path to the TTR_endline_v5 directory. No inputs are modified.
"""
import json
from io import BytesIO
from zipfile import ZipFile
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
V = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "TTR_endline_v5"
OUT = HERE.parent / "paper" / "figures" / "release.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)
W, H = 504, 133
BLUE, OCHRE, INK, GRAY, WHITE = map(
    HexColor, ["#175582", "#B35A21", "#202A32", "#52616B", "#FFFFFF"]
)
for name, bold in [("Sans", False), ("Bold", True)]:
    prop = FontProperties(
        family=["Arial", "Liberation Sans", "DejaVu Sans"],
        weight="bold" if bold else "normal",
    )
    pdfmetrics.registerFont(TTFont(name, findfont(prop)))


CASE = "603353676"


def read(name):
    return json.loads((V / name).read_text("utf-8"))


details = read("contour.json")[CASE]["detail"]
record = read(f"tracks/{CASE}.json")["observed_release"]
data = record["contour"]
hinge = data["fit"]
tau = hinge["step"]
frames = [p["frame"] for p in details]
steps = np.array(data["steps"])
gap = np.array(data["gap_m"])
points = np.array(data["points"])
assert data["source"] == "edge" and data["accepted"]
assert record["decision"]["mode"] == "cloud_transverse"
assert tau == record["decision"]["step"] == -2.21
assert frames == [22, 23, 24, 25, 27, 28, 29]
np.testing.assert_array_equal(steps, [p["step"] for p in details])
assert 26 in {p["frame"] for p in read("exposure.json")[CASE] if p["duplicate"]}

# Match the V5 transverse direction in flight4.release. The palm landmark is
# the edge at the archived subpixel height, not the center of the hand.
case = read(f"cases/{CASE}.json")
K, R, T = [np.asarray(case[k]) for k in ("K", "R", "T")]
eye = -T @ R
sight = points.mean(axis=1) - eye
sight /= np.linalg.norm(sight, axis=1, keepdims=True)
up = np.array([0., 0., 1.]) - sight * sight[:, 2:]
up /= np.linalg.norm(up, axis=1, keepdims=True)
np.testing.assert_allclose(np.sum((points[:, 0] - points[:, 1]) * up, axis=1), gap, atol=1e-7)
uv = np.array([[p["cap_uv"], [p["edge_anchor"][0], p["edge_y"]]] for p in details])
q = (points @ R.T + T) @ K.T
np.testing.assert_allclose(q[..., :2] / q[..., 2:], uv, atol=1e-4)


def fit(t):
    return hinge["base"][0] + hinge["slope"][0] * np.maximum(0., t - tau)


np.testing.assert_allclose(np.mean((fit(steps) - gap)**2)**.5, hinge["rms_m"])
with ZipFile(V / "native_crops.zip") as z:
    meta = json.loads(z.read("meta.json"))[CASE]
    origin = np.array(meta["xywh"][:2])
    crops = [Image.open(BytesIO(z.read(f"{CASE}/{meta['frames'].index(f):02}.png"))).convert("RGB")
             for f in frames]


pdf = Canvas(str(OUT), pagesize=(W, H), pageCompression=1, invariant=True, initialFontName="Sans")
pdf.setTitle("Palm and ball separation across consecutive exposures")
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



def ball(p):
    dot(p, 2.65, None, WHITE, 1.70)
    dot(p, 2.65, None, OCHRE, .94)


def palm(p):
    q = np.asarray(p) + np.array([[-3.2, 0], [3.2, 0]])
    stroke(q, WHITE, 2.14)
    stroke(q, BLUE, 1.2)


def sequence():
    text(0, 9, "Successive exposures", 9.8, INK, True, "left")
    ball([150, 6])
    text(157, 9, "Ball query", 8.5, INK, False, "left")
    palm([230, 6])
    text(237, 9, "Palm edge", 8.5, INK, False, "left")
    left, top = np.array([280, 471]) - origin
    for j, image in enumerate(crops):
        x, y = j * 43, 18
        crop = image.crop((left, top, left + 41, top + 84))
        pdf.drawImage(ImageReader(crop), x, H - y - 84, 41, 84)
        q = uv[j] - [280, 471] + [x + .5, y + .5]
        ball(q[0])
        palm(q[1])
        text(x + 20.5, 115, f"F{frames[j]:02d}", 8.8, INK, True)
        number = f"{steps[j]:+.0f}".replace("-", "−") if steps[j] else "0"
        text(x + 20.5, 129, "s = " + number, 8.35, GRAY)


def plot():
    x0, x1, top, bottom = 328, 501, 18, 102
    text((x0 + x1) / 2, 9, "Transverse gap (cm)", 9.8, INK, True)
    def view(t, y):
        return np.stack([x0 + (x1 - x0) * (np.asarray(t) + 5) / 6,
                         bottom - (bottom - top) * np.asarray(y) / .30], axis=-1)
    for value in (0, 10, 20, 30):
        y = view(-5, value / 100)[1]
        stroke([[x0 - 2.5, y], [x0, y]], GRAY, .7)
        text(x0 - 5, y + 2.9, str(value), 8.3, GRAY, False, "right")
    stroke([[x0, top], [x0, bottom], [x1, bottom]], GRAY, .75)
    for step in steps:
        x = view(step, 0)[0]
        stroke([[x, bottom], [x, bottom + 2.4]], GRAY, .7)
        text(x, 115, f"{step:.0f}".replace("-", "−"), 8.4, GRAY)
    text((x0 + x1) / 2, 129, "Action step s", 8.5)
    t = np.array([-5, tau, 1])
    line = view(t, fit(t))
    tx, ty = line[1]
    stroke([[tx, bottom], [tx, 52]], BLUE, .8, [2.6, 2.3])
    text(tx, 46, "τ = " + f"{tau:.2f}".replace("-", "−"), 9.35, BLUE, True)
    stroke(line, BLUE, 1.55)
    for p in view(steps, gap):
        dot(p, 2.24, OCHRE, WHITE, .55)


sequence()
plot()
pdf.showPage()
pdf.save()
print(OUT)
print("Gap (cm)", (100 * gap).round(3), "onset", tau, "RMSE (cm)", 100 * hinge["rms_m"])
