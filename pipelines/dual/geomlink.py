"""Audit native-image geometric features. No model tokens, depth or ruler interpolation."""

from pathlib import Path
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
from PIL import Image, ImageDraw, ImageFont

D = Path(__file__).resolve().parent
cal = json.loads(
    (D / "measurements/calibration/camera_b.json").read_text(encoding="utf8")
)
alignment = json.loads((D / "align.json").read_text(encoding="utf8"))
A = (388, 389)
B = (493, 498, 499, 503, 504, 506)


def grab():
    video = cv2.VideoCapture(str(D / "input.mp4"))
    video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    out = {}
    for i in range(max(B) + 1):
        assert video.grab()
        if i in A + B:
            ok, v = video.retrieve()
            assert ok and v.shape == (720, 1600, 3)
            out[i] = v
    video.release()
    return out


def fit(xs, ys, tol=1.0):
    x, y = np.array(xs), np.asarray(ys)
    m = np.isfinite(y)
    x = x[m]
    y = y[m]
    p = least_squares(
        lambda p: np.polyval(p, x) - y,
        np.polyfit(x, y, 1),
        loss="soft_l1",
        f_scale=tol / 3,
    )
    ok = np.abs(p.fun) < tol
    assert ok.sum() >= 5
    q = np.polyfit(x[ok], y[ok], 1)
    return dict(
        coeff=q,
        samples=int(ok.sum()),
        range=[x[ok].min(), x[ok].max()],
        rms_px=np.sqrt(np.mean((np.polyval(q, x[ok]) - y[ok]) ** 2)),
    )


def intersect(h, v):
    a, b = h["coeff"]
    c, d = v["coeff"]
    u = (c * b + d) / (1 - a * c)
    return np.array([u, a * u + b])


def stripe(vec, lo, hi, sgn, delta=6):
    vec = vec.astype(float)
    peak = lo + vec[lo:hi].argmax()
    outside = np.median(vec[peak + sgn * np.arange(delta, delta + 4)])
    if vec[peak] - outside < 40:
        return np.nan
    h = (vec[peak] + outside) / 2.0
    for k in range(delta + 2):
        a = peak + k * sgn
        b = a + sgn
        if vec[a] >= h >= vec[b] and vec[a] != vec[b]:
            return a + sgn * (vec[a] - h) / (vec[a] - vec[b])
    return np.nan


def step(vec, lo, hi):
    vec = vec.astype(float)
    a = np.median(vec[lo - 3 : lo])
    b = np.median(vec[hi : hi + 3])
    if abs(b - a) < 17:
        return np.nan
    ratio = (vec - a) / (b - a)
    for i in range(lo, hi):
        if ratio[i] <= 0.5 < ratio[i + 1]:
            return i + (0.5 - ratio[i]) / (ratio[i + 1] - ratio[i])
    return np.nan


def edges_a(im, i):
    r = im[:, :, 2]
    g = im[:, :, 1]
    x = np.arange(577, 889)
    y = np.r_[420:484, 521:555]
    center = 526 if i == 388 else 510
    rows = range(618, 682) if i == 388 else range(675, 687)
    rows = np.array(list(rows))
    raw = {}
    for k, sign in [("outside", 1), ("inside", -1)]:
        h = fit(x, [stripe(r[:, j], 555, 604, sign, 17) for j in x], 1.1)

        def left(j):
            start = int(center + 0.56 * (572 - j))
            return stripe(r[j], start + 6, start + 24, -sign, 38)

        v = fit(y, [left(j) for j in y], 2.3)
        raw[k] = dict(near=h, left=v, uv=intersect(h, v))
    u = np.arange(536, 700)
    h = fit(u, [step(g[:, j], 680, 704) for j in u], 1.25)
    v = fit(rows, [step(g[j], center - 6, center + 6) for j in rows], 1.3)
    raw["bottom"] = dict(near=h, left=v, uv=intersect(h, v))
    return raw


def edges_b(im):
    r = im[:, :, 2]
    g = im[:, :, 1]
    x = np.r_[700:785, 815:905]
    y = np.r_[285:315, 412:429]
    sy = np.r_[286:322, 363:425]
    near = fit(x, [stripe(r[:, j], 430, 435, 1, 5) for j in x])
    far = fit(x, [stripe(r[:, j], 275, 280, -1, 5) for j in x])
    left = fit(y, [stripe(r[j], 674, 688, -1, 6) for j in y])
    right = fit(sy, [stripe(r[j], 914, 926, 1, 6) for j in sy])

    def center(j):
        seg = np.maximum(r[j, 797:804].astype(float) - np.median(r[j, 790:795]), 0)
        return seg @ np.arange(797, 804) / seg.sum() if seg.sum() > 50 else np.nan

    centerline = fit(sy, [center(j) for j in sy])
    t = np.array(
        [
            intersect(h, v)
            for h, v in [
                (far, left),
                (far, right),
                (near, right),
                (near, left),
                (far, centerline),
                (near, centerline),
            ]
        ]
    )
    raw = dict(
        outside=dict(near=near, left=left, uv=t[3]),
        far=far,
        right=right,
        centerline=centerline,
    )
    x = np.r_[684:789]
    h = fit(x, [stripe(r[:, j], 430, 435, -1, 5) for j in x])
    v = fit(y, [stripe(r[j], 674, 688, 1, 6) for j in y])
    raw["inside"] = dict(near=h, left=v, uv=intersect(h, v))
    x = np.r_[677:699]
    ys = np.r_[437:445]
    h = fit(x, [step(g[:, j], 443, 448) for j in x])
    v = fit(ys, [step(g[j], 672, 676) for j in ys])
    raw["bottom"] = dict(near=h, left=v, uv=intersect(h, v))
    return raw, t


def main():
    ims = grab()
    a = {i: edges_a(ims[i], i) for i in A}
    b = {}
    tracks = {}
    for i in B:
        b[i], tracks[i] = edges_b(ims[i])
    links = []
    for id, name, k in [
        ("C", "台面外角", "outside"),
        ("I", "白边内角", "inside"),
        ("F", "台沿下角", "bottom"),
    ]:
        p = a[388][k]["uv"]
        q = b[504][k]["uv"]
        if k == "outside":
            # Preserve the originally surveyed outer corner. The separately
            # remeasured positions are available below as an audit.
            p = np.asarray(alignment["a_lines"]["388"]["corner_uv"])
            q = np.asarray(cal["table_corners_uv"][3])
        links.append(
            dict(
                id=id,
                label=name,
                a_uv=p,
                b_uv=q,
                detail_only=(k != "outside"),
                a_remeasured=a[388][k]["uv"],
                b_remeasured=b[504][k]["uv"],
                same_view_b_spread_px=np.ptp([b[j][k]["uv"] for j in B], axis=0),
            )
        )
    out = dict(
        frame_a=388,
        frame_b=504,
        links=links,
        coordinates="Original zero-based 1600x720 pixels [u,v], x right and y down.",
        shared_region_count=1,
        b_tracks=tracks,
        b_track_ids=[
            "far_left",
            "far_right",
            "near_right",
            "near_left",
            "far_center",
            "near_center",
        ],
        visibility="Only one common near-left corner region. C is the surveyed tabletop outer corner. I and F are local detail checks, not separate world anchors. The near stripe spans only about two B rows. F is an apparent silhouette corner and has no measured world height.",
        rejection="The surface is untextured. The A frame obscures or omits the far corners, center mark, and apron brand. Score, captions and watermark are screen overlays. No learned tokens, inferred landmarks or proportional subdivisions used.",
        measurement="Selected visible RGB edge strips, local half-height crossings, robust line fits and their intersections. B tracks are measured independently in each unoccluded frame.",
        a_line_fits=a,
        b_line_fits=b,
    )
    (D / "geomlink.json").write_text(
        json.dumps(
            out,
            default=lambda v: v.tolist(),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf8",
    )
    print(links)
    for i in A:
        print(i, [a[i][k]["uv"].round(2) for k in ("outside", "inside", "bottom")])
    for i in B:
        print(i, tracks[i].round(2).tolist())
    if "render" in globals():
        render(out, ims)


def render(out, ims):
    page = Image.new("RGB", (1640, 1654), "white")
    dr = ImageDraw.Draw(page)
    ink = "#142F49"
    grey = "#485F73"
    teal = "#007584"
    white = "#FFFFFF"
    colors = ["#FFD954", "#65FFD5", "#FF9169"]

    def label(x, y, s, size=24, col=ink, bold=False, anchor="lm", on=False):
        from typography import font

        f = font(size, bold)
        dr.text(
            (x, y),
            s,
            font=f,
            fill=col,
            anchor=anchor,
            stroke_width=(2 if on else 0),
            stroke_fill=ink,
        )

    def pic(frame, crop, size, origin, nearest=False):
        x, y, w, h = crop
        im = Image.fromarray(ims[frame][y : y + h, x : x + w, ::-1].copy())
        page.paste(
            im.resize(
                size, Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
            ),
            origin,
        )
        return lambda p: tuple(
            np.rint(
                (np.asarray(p) - [x, y] + 0.5) * size / [w, h] + origin - 0.5
            ).astype(int)
        )

    def ring(pt, r, col):
        x, y = pt
        for radius, c, b in [(r + 2, ink, 6), (r, col, 3)]:
            dr.ellipse(
                (x - radius, y - radius, x + radius, y + radius), outline=c, width=b
            )

    label(44, 47, "跨机位只确认一处共用台角", 39, ink, True)
    label(1596, 48, "原片坐标  ·  帧号从 0 起算", 22, grey, False, "rm")
    for i, (fid, k, title, rect, detail) in enumerate(
        [
            (
                388,
                "a_uv",
                "A  ·  近景  #388",
                (360, 114, 1080, 606),
                (430, 537, 315, 175),
            ),
            (504, "b_uv", "B  ·  全景  #504", (565, 213, 480, 270), (661, 428, 36, 20)),
        ]
    ):
        x = 44 + i * 796
        label(x, 109, title, 26, teal, True)
        fn = pic(fid, rect, (756, 425), (x, 137))
        pt = fn(out["links"][0][k])
        ring(pt, 13, colors[0])
        label(pt[0] - 22, pt[1] - 21, "C", 26, colors[0], True, "rm", True)
        label(x, 609, "近端左角局部", 26, ink, True)
        label(x + 756, 609, "原图 %d × %d 像素" % detail[2:], 22, grey, False, "rm")
        fn = pic(fid, detail, (756, 420), (x, 641), True)
        for j, (rec, col) in enumerate(zip(out["links"], colors)):
            p = fn(rec[k])
            r = 10
            dx, dy = [(-55, 54), (60, 46), (86, -35)][j]
            q = (p[0] + dx, p[1] + dy)
            a = np.array(p) + (np.array(q) - p) * 0.16
            for w, c in [(6, ink), (3, col)]:
                dr.line([tuple(a), q], fill=c, width=w)
            ring(p, r, col)
            sign = 1 if dx > 0 else -1
            label(
                q[0] + sign * 9,
                q[1],
                rec["id"] + "  " + rec["label"],
                23,
                col,
                True,
                "lm" if sign > 0 else "rm",
                True,
            )
    label(
        44,
        1107,
        "B 中白边内外角仅相隔约 3.9 像素。内角与台沿下角只用于局部核对，不增加独立的世界坐标控制点。",
        24,
        grey,
    )
    label(44, 1171, "同机位复核", 29, ink, True)
    label(245, 1171, "逐帧独立提取 B 的四个台角和两处中线交点。", 23, grey)
    for i, fid in enumerate([493, 506]):
        x = 44 + i * 796
        fn = pic(fid, (630, 266, 350, 176), (756, 380), (x, 1211))
        for j, p in enumerate(out["b_tracks"][fid]):
            ring(fn(p), 8, colors[0] if j == 3 else colors[1])
        label(x, 1621, "B  ·  #%d" % fid, 22, teal, True)
    page.save(D / "geomlink.png")


if __name__ == "__main__":
    main()
