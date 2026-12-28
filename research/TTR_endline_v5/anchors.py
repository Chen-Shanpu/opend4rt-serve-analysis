"""Generate static tabletop control points for the six endline TTR scenes.

Run with Python and NumPy. Local cases and inputs contain camera calibration
and the original RGB crops.
Use --inputs DIR and --cases DIR to override either location.

Each entry is [u, v, X, Y, Z, withheld] in the original image's zero-based
pixel-centre coordinates and metres. X increases to the right, Y to the far
end, Z upwards. The table centre is the origin. A value of 1 in the last column
reserves that point for evaluation. Values are calibrated plane intersections,
not depth measurements. Holdouts test spatial transfer of a fitted model on
this plane. They share the camera calibration and cannot certify that
calibration or extrapolation above the plane.
"""
from pathlib import Path
import argparse
import json

import numpy as np


HERE = Path(__file__).resolve().parent
CASES = ("605123610", "603250915", "602895134", "603353676", "I11", "I13")
HALF_WIDTH, HALF_LENGTH, NET_HEIGHT = 0.7625, 1.37, 0.1525
COUNT, HELD = 144, 32


def project(xyz, K, R, T):
    """Pinhole world to original pixel centres: X_cam = R @ X_world + T."""
    p = (xyz @ R.T + T) @ K.T
    if not (p[:, 2] > 0).all():
        raise ValueError("Table or net behind camera")
    return p[:, :2] / p[:, 2:]


def pixels256(uv, crop):
    """Same half-pixel convention as the stored query points. Divide by 255 for [0,1]."""
    return (uv + 0.5 - crop[:2]) * 256 / (crop[2:] - crop[:2]) - 0.5


def clearance(uv, crop):
    return min((uv - crop[:2]).min(), (crop[2:] - 1 - uv).min())


def grid(K, R, T):
    """Project a dense metric lattice, excluding painted lines and net silhouette."""
    x, y = np.meshgrid(np.arange(-70, 71) / 100, np.arange(-130, 131) / 100)
    xyz = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    xyz = xyz[(np.abs(xyz[:, 0]) >= 0.050) & (np.abs(xyz[:, 1]) >= 0.17)]
    uv = project(xyz, K, R, T)
    # Only points above the projected top edge are visible on the far half.
    # The lower edge projects to the net attachment at Z = 0.
    ends = np.array([[-0.915, 0.0, 0.0], [0.915, 0.0, 0.0]])
    safe = np.ones(len(xyz), dtype=bool)
    for height, side in ((NET_HEIGHT, 1), (0.0, -1)):
        ends[:, 2] = height
        a, b = project(ends, K, R, T)
        edge = a[1] + (uv[:, 0] - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
        safe &= (xyz[:, 1] * side <= 0) | ((edge - uv[:, 1]) * side >= 4.0)
    return xyz[safe], uv[safe]


def clear_surface(rgb, xy):
    """Require the complete bilinear sampling footprint to stay static.

    All six videos have dark low-chroma tables. Filtering the full 32 frames
    rejects moving arms, shirts, balls, bats and shadows. The RGB thresholds
    are for these original 8-bit images, not a generic table classifier.
    """
    if rgb.shape != (32, 256, 256, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected the original 32-frame 8-bit RGB scene crop")
    variation = np.ptp(rgb, axis=0).max(axis=-1)
    chroma = np.ptp(rgb, axis=-1).max(axis=0)
    stable = (
        (variation <= 20)
        & (chroma <= 25)
        & (rgb.min(axis=(0, 3)) >= 20)
        & (rgb.max(axis=(0, 3)) <= 105)
    )
    i, j = np.floor(xy).astype(int).T
    if min(i.min(), j.min()) < 0 or max(i.max(), j.max()) >= 255:
        raise ValueError("A sampling footprint extends outside the scene crop")
    return stable[j, i] & stable[j, i + 1] & stable[j + 1, i] & stable[j + 1, i + 1]


def spread(xyz, n):
    """Deterministic farthest-point sampling in metres over the retained table."""
    if len(xyz) < n:
        raise ValueError(f"Only {len(xyz)} eligible candidates for {n} anchors")
    xy = xyz[:, :2]
    idx = np.empty(n, dtype=int)
    k = int(np.argmin(np.sum((xy - xy.mean(axis=0)) ** 2, axis=1)))
    nearest = np.full(len(xy), np.inf)
    for j in range(n):
        idx[j] = k
        delta = xy - xy[k]
        nearest = np.minimum(nearest, np.einsum("ij,ij->i", delta, delta))
        k = int(np.argmax(nearest))
    return idx


def make(case, cases, inputs):
    d = json.loads((cases / f"{case}.json").read_text(encoding="utf-8-sig"))
    K, R, T = (np.asarray(d[name], dtype=float) for name in ("K", "R", "T"))
    with np.load(inputs / f"{case}.npz", allow_pickle=False) as data:
        crop = data["crop_xyxy"]
        ball = np.asarray(d["uv"])
        np.testing.assert_allclose(pixels256(ball, crop) / 255, data["quv"], atol=1e-6)
        corners = np.array([[x, y, 0] for x in (-HALF_WIDTH, HALF_WIDTH)
                            for y in (-HALF_LENGTH, HALF_LENGTH)])
        table_margin = clearance(project(corners, K, R, T), crop)
        ball_margin = clearance(ball, crop)
        if min(table_margin, ball_margin) < 0:
            raise ValueError(f"{case}: crop excludes corners or observed ball centres")
        xyz, uv = grid(K, R, T)
        eligible = clear_surface(data["video_rgb"], pixels256(uv, crop))
    xyz, uv = xyz[eligible], uv[eligible]
    # Take an evenly distributed sample. Reserve a spread-out subset before
    # fitting any registration and use the remainder for calibration.
    idx = spread(xyz, COUNT)
    xyz, uv = xyz[idx], uv[idx]
    hold = np.zeros(COUNT, dtype=np.uint8)
    hold[spread(xyz, HELD)] = 1
    for flag in (0, 1):
        block = xyz[hold == flag, :2]
        if not ((block.min(axis=0) < 0).all() and (block.max(axis=0) > 0).all()):
            raise ValueError(f"{case}: inadequate spatial coverage in subset {flag}")
    # Check the inverse construction independently of the sampling routine.
    H = K @ np.column_stack([R[:, :2], T])
    recovered = np.linalg.solve(H, np.column_stack([uv, np.ones(COUNT)]).T).T
    np.testing.assert_allclose(recovered[:, :2] / recovered[:, 2:], xyz[:, :2], atol=1e-10)
    print(f"{case}: crop margin table={table_margin:.1f}px ball={ball_margin:.1f}px, "
          f"{eligible.sum()} eligible, {COUNT-HELD} fit + {HELD} withheld, "
          f"X,Y spans {np.ptp(xyz[:, :2], axis=0).round(3)} m")
    return np.column_stack([uv, xyz, hold])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=Path, default=HERE / "cases")
    ap.add_argument("--inputs", type=Path, default=HERE / "inputs")
    ap.add_argument("--output", type=Path, default=HERE / "anchors.npz")
    args = ap.parse_args()
    arrays = {key: make(key, args.cases, args.inputs) for key in CASES}
    np.savez(args.output, **arrays)


if __name__ == "__main__":
    main()
