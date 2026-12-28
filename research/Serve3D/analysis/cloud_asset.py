"""Render the C3 registration asset and export the three unwarped sources.

Usage: python -B cloud_asset.py [--video /path/to/602895134.mp4] [--v5 V5_ROOT]
Needs NumPy, Pillow and SciPy. OpenCV is required only to decode video.
If no video is available the three archived source PNGs can be reused.

The rendering uses only the far-side server and table at frame 184. The near
player is cropped by the actual model input and is deliberately omitted.
The projected illustration of the ball is at the observed image center and
the fitted depth, which is not an independent measurement. Filled surfaces
under the observed table texture and the net use calibrated table dimensions.
"""

import argparse, io, zipfile
from pathlib import Path
import json, numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
D = HERE / "assets"
D.mkdir(exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument(
    "--video",
    type=Path,
    default=HERE.parents[2] / "work" / "ttr" / "find_cn" / "602895134.mp4",
)
parser.add_argument("--v5", type=Path, default=HERE.parents[1] / "TTR_endline_v5")
opt = parser.parse_args()
V = opt.v5
SOURCES = (179, 184, 189)


def originals():
    """Keep absolute pixel coordinates. The stack renderer crops the frames."""
    if not opt.video.is_file():
        if all((D / f"C3_frame{f}.png").is_file() for f in SOURCES):
            return
        raise FileNotFoundError("Supply the C3 clip with --video")
    import cv2

    v = cv2.VideoCapture(str(opt.video))
    v.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    try:
        for frame in range(max(SOURCES) + 1):
            if frame not in SOURCES:
                assert v.grab()
                continue
            ok, im = v.read()
            if not ok or im.shape != (720, 1556, 3):
                raise ValueError("Expected C3 recording in native orientation.")
            cv2.imwrite(str(D / f"C3_frame{frame}.png"), im)
    finally:
        v.release()


CASE = "602895134"
C = np.load(V / f"clouds/{CASE}.npz")
case = json.loads((V / f"cases/{CASE}.json").read_text("utf8"))
K, R, T = [np.array(case[k]) for k in ("K", "R", "T")]
box = np.load(V / f"raw/{CASE}.npz")["crop"]


def photo(i):
    return Image.open(D / f"C3_frame{C['frames'][i]}.png").crop(tuple(box))


def project(x):
    p = (np.asarray(x) @ R.T + T) @ K.T
    return p[..., :2] / p[..., 2:]


def dense(i):
    # Viewer-style inverse camera-depth interpolation, never mixing people.
    grid = C["scene"][i]
    colors = C["rgb"][i].astype(float)
    u, v = np.meshgrid((np.arange(672) + 0.5) / 672, (np.arange(336) + 0.5) / 336)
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
    # Spatial display filter within the far player only. Its original
    # depth queries are never replaced in the archived cloud.

    active = (chosen == 2).reshape(336, 672)
    den = gaussian_filter(active.astype(float), 3.4)
    smoothed = (
        gaussian_filter(active * depth.reshape(336, 672), 3.4) / np.maximum(den, 1.0e-7)
    ).ravel()
    a = (den.ravel() > 0.155) & ((chosen == 2) | (chosen == 16))
    chosen[a] = 2
    depth[a] = smoothed[a]
    xyz = (rays * depth[:, None] - T) @ R
    np.testing.assert_allclose(project(xyz), native, atol=2e-5)
    return xyz, chosen, rgb


def camera(az, el):
    a, e = np.deg2rad([az, el])
    right = np.array([np.cos(a), np.sin(a), 0])
    up = np.array([-np.sin(a) * np.sin(e), np.cos(a) * np.sin(e), np.cos(e)])
    return np.stack([right, -up, np.cross(right, up)], axis=1)


def draw(points, labels, rgb, az, el, width):
    M = camera(az, el)
    red, green, blue = rgb.T
    green_court = (green > red + 39) & (green > blue + 9)
    net_color = (red < 100) & (green < 109) & (blue < 96)
    foreground = (labels == 2) & ~(green_court & (green < 183))
    image_uv = project(points)
    # Exclude visible net/near edge from the athlete layer.
    xr = project([[0.915, 0, 0.1525]])[0][0]
    foreground &= ~(
        (image_uv[:, 0] < xr + 1.5)
        & (image_uv[:, 1] > 307)
        & (image_uv[:, 1] < 351)
        & net_color
    )
    from scipy.ndimage import label, distance_transform_edt

    # Bright court lettering at the edge of a coarse mask does not belong
    # to the athlete. Ignore it only along the exterior of the silhouette.
    edge = distance_transform_edt(foreground.reshape(336, 672)).ravel() < 6
    foreground &= ~(edge & (red > 190) & (green > 197) & (blue > 190))
    group, num = label(foreground.reshape(336, 672))
    actor = foreground & (np.bincount(group.ravel())[group.ravel()] >= 18)
    table = (
        (labels == 18)
        & ~green_court
        & (np.abs(points[:, 0]) < 0.76)
        & (np.abs(points[:, 1]) < 1.37)
        & (np.abs(red - green) < 24)
    )

    corners = np.array(
        [[-0.7625, -1.37, 0], [0.7625, -1.37, 0], [0.7625, 1.37, 0], [-0.7625, 1.37, 0]]
    )

    def project_world(p):
        p = np.asarray(p)
        return (p @ M[:, :2]) / (1 - p @ M[:, 2:] / np.linalg.norm(T))

    xy = project_world(
        np.vstack([points[actor], corners, [[0.915, 0, 0.1525], [-0.915, 0, 0.1525]]])
    )
    height = round(width / 1.5)
    scale = min(
        (width * 0.974) / np.ptp(xy, axis=0)[0], height * 0.929 / np.ptp(xy, axis=0)[1]
    )
    cen = (xy.max(0) + xy.min(0)) / 2

    def view(p):
        return (project_world(p) - cen) * scale + [width / 2, 0.48 * height]

    p = view(points)
    z = points @ M[:, 2]
    im = Image.new("RGB", (width, height), "white")
    g = ImageDraw.Draw(im)

    def mark(mask, rad=0.0052):
        order = np.flatnonzero(mask)
        for j in order[np.argsort(z[order])]:
            u, v = p[j]
            r = scale * rad
            g.ellipse((u - r, v - r, u + r, v + r), fill=tuple(rgb[j].astype(int)))

    mark(actor, 0.0065)

    def polygon(coords, color):
        g.polygon([tuple(p) for p in view(coords)], fill=color)

    def line(coords, color, thickness):
        g.line(
            [tuple(p) for p in view(coords)],
            fill=color,
            width=max(1, round(scale * thickness)),
        )

    x, y = 0.7625, 1.37
    polygon([(-x, -y, 0), (x, -y, 0), (x, -y, -0.064), (-x, -y, -0.064)], "#36322E")
    sx = -x * np.sign(az)
    polygon([(sx, -y, 0), (sx, y, 0), (sx, y, -0.064), (sx, -y, -0.064)], "#514333")
    line([(-x, -y, -0.052), (x, -y, -0.052)], "#B5A05F", 0.009)
    line([(sx, -y, -0.052), (sx, y, -0.052)], "#BEA55C", 0.009)
    polygon(corners, tuple(np.median(rgb[table], axis=0).astype(int)))
    net_top = project([[0, 0, 0.1525]])[0, 1]
    net_bottom = project([[0, 0, 0]])[0, 1]
    clean = (image_uv[:, 1] < net_top - 8) | (image_uv[:, 1] > net_bottom + 7)
    mark(table & clean & (abs(points[:, 2]) < 0.02) & (abs(points[:, 0]) < 0.74), 0.006)
    line([*corners, corners[0]], "#D1C694", 0.014)
    line([(0, -y, 0), (0, y, 0)], "#C4BD8F", 0.006)
    for a in np.linspace(0.005, 0.1525, 10):
        line([(-0.915, 0, a), (0.915, 0, a)], "#23282A", 0.0052)
    for a in np.linspace(-0.915, 0.915, 110):
        line([(a, 0, 0), (a, 0, 0.1525)], "#23282A", 0.0052)
    for a in (-0.915, 0.915):
        line([(a, 0, -0.025), (a, 0, 0.1525)], "#303535", 0.023)
        line([(a, 0, -0.025), (np.sign(a) * x, 0, -0.035)], "#303535", 0.023)

    line([(-0.915, 0, 0.1525), (0.915, 0, 0.1525)], "#E2DCBD", 0.012)
    j = case["frames"].index(184)
    uv = case["uv"][j]
    assert C["point_frames"][j] == 184
    q = C["fitted"][j] @ R.T + T
    ball = (np.linalg.inv(K) @ np.array([*uv, 1]) * q[2] - T) @ R
    np.testing.assert_allclose(project(ball), uv, atol=1.0e-5)
    ctr = view(ball)
    rad = scale * 0.02 / (1 - (ball @ M[:, 2]) / np.linalg.norm(T))
    u, v = ctr
    g.ellipse(
        (u - rad, v - rad, u + rad, v + rad),
        fill="#ECF2DF",
        outline="#526268",
        width=max(1, int(rad * 0.25)),
    )
    return im


if __name__ == "__main__":
    originals()
    with zipfile.ZipFile(V / "native_crops.zip") as z:
        meta = json.loads(z.read("meta.json"))[CASE]
        x, y, w, h = meta["xywh"]
        for f in SOURCES:
            img = Image.open(D / f"C3_frame{f}.png").convert("RGB")
            frame_id = meta["frames"].index(f)
            check = Image.open(
                io.BytesIO(z.read(f"{CASE}/{frame_id:02d}.png"))
            ).convert("RGB")
            np.testing.assert_array_equal(
                np.array(img.crop((x, y, x + w, y + h))), np.array(check)
            )
    i = np.flatnonzero(C["frames"] == 184).item()
    result = draw(*dense(i), -18, 19.2, 2448)
    result.resize((864, 576), Image.Resampling.LANCZOS).save(D / "C3_cloud.png")
    print("Matched all three source exposures and rendered", D / "C3_cloud.png")
