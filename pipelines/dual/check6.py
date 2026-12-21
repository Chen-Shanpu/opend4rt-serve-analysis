"""Check the 6.4 s model-input segment, using zero-based frame numbers.

python -B check6.py --source
python -B check6.py out.mp4 --a 60 135 1800 810 --b 404 108 1112 864

Requires Python, OpenCV and NumPy.  No files are written unless --json is used.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

D = Path(__file__).resolve().parent
WH = (1920, 1080)
FPS, HOLD, COUNT = 30, 3, 32
SHOTS = ("a", "b")
N = len(SHOTS) * COUNT * HOLD


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load_inputs(root):
    shots = []
    for name in SHOTS:
        with np.load(root / f"motion_{name}.npz", allow_pickle=False) as d:
            video, ids, pts = d["video_rgb"], d["frame_ids"], d["pts_s"]
            xyxy = d["crop_xyxy"].astype(int)
            ratio = float(d["native_aspect_ratio"].item())
        require(
            video.shape == (COUNT, 256, 256, 3) and video.dtype == np.uint8,
            f"{name} video_rgb must contain 32 RGB uint8 256 x 256 images",
        )
        require(
            ids.shape == pts.shape == (COUNT,)
            and np.all(np.diff(ids) > 0)
            and np.all(np.diff(pts) > 0),
            f"{name} expected increasing frame numbers and PTS",
        )
        x, y, r, b = xyxy
        require(
            0 <= x < r <= 1600
            and 0 <= y < b <= 720
            and abs(ratio - (r - x) / (b - y)) < 1e-6,
            f"{name} crop mismatch",
        )
        meta = dict(
            shot=name.upper(),
            frame_ids=ids.tolist(),
            pts_s=pts.tolist(),
            crop_xyxy=xyxy.tolist(),
            native_aspect_ratio=ratio,
        )
        shots.append((meta, video))
    require(shots[0][0]["pts_s"][-1] < shots[1][0]["pts_s"][0], "A/B PTS overlap")
    return shots


def verify_source(root, shots):
    """Check timestamps via the VFR video, exact RGB via its BT.709 PNG extracts."""
    cap = cv2.VideoCapture(str(root / "input.mp4"))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    require(cap.isOpened(), "Source video unavailable")
    i = -1
    result = []
    try:
        for meta, images in shots:
            x, y, r, b = meta["crop_xyxy"]
            for frame, pts, image in zip(meta["frame_ids"], meta["pts_s"], images):
                while i < frame:
                    require(cap.grab(), f"Source truncated before frame {frame}")
                    i += 1
                ok, decoded = cap.retrieve()
                require(ok, f"Cannot decode original frame {frame}")
                dt = abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 - pts)
                ref = cv2.imread(str(root / f"source/{frame}.png"))
                require(
                    ref is not None and ref.shape == decoded.shape == (720, 1600, 3),
                    f"Missing or incorrectly rotated source image {frame}",
                )
                rgb = cv2.resize(
                    ref[y:b, x:r], (256, 256), interpolation=cv2.INTER_AREA
                )[:, :, ::-1]
                # OpenCV may decode BT.709 movie samples with the BT.601 matrix.
                # Use luma to check PNG association and compare PNG crops bit for bit.
                yc = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
                yr = cv2.transform(
                    ref, np.array([[0.0722, 0.7152, 0.2126]], np.float32)
                )
                err = min(cv2.absdiff(yc, yr).mean(), cv2.absdiff(decoded, ref).mean())
                result.append(
                    dict(
                        frame=frame,
                        pts_error_s=dt,
                        rgb_max=int(cv2.absdiff(rgb, image).max()),
                        decode_mae=float(err),
                    )
                )
    finally:
        cap.release()
    return result


def score_mask():
    # Allow a camera tag in the upper left and a thin line near the border.
    mask = np.zeros((256, 256), np.uint8)
    mask[5:250, 3:253] = 255
    mask[:43, :65] = 0
    return mask


def local_contrast(gray):
    # The video and PNG decoders can differ by several luma levels in flat
    # areas. Remove that bias before testing frame identity. Three adjacent
    # pairs differ by less than one RGB level on average. Keep RGB metrics
    # and SSIM on unmodified data so a color or luminance change is visible.
    f = gray.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), 2.5)


def ssim(y, ref, mask):
    def blur(a):
        return cv2.GaussianBlur(a, (11, 11), 1.5)

    a, b = y.astype(np.float32), ref.astype(np.float32)
    u, v = blur(a), blur(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    luminance = (2 * u * v + c1) / (u * u + v * v + c1)
    structure = (2 * (blur(a * b) - u * v) + c2) / (
        blur(a * a + b * b) - u * u - v * v + c2
    )
    return cv2.mean(luminance * structure, mask=mask)[0]


def compare(stream, shots, boxes):
    """Compare every displayed repeat with all 64 templates, without timeline priors."""
    refs = np.concatenate([video for _, video in shots])
    labels = [(meta["shot"], i) for meta, _ in shots for i in meta["frame_ids"]]
    gray = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in refs]
    templates = [local_contrast(r) for r in gray]
    mask = score_mask()
    valid = cv2.countNonZero(mask)
    rows = []
    for t, (bgr, pts) in enumerate(stream):
        if t >= N:
            break
        require(bgr.shape[:2] == WH[::-1], f"Output frame {t} is not 1920 x 1080")
        idx = t // HOLD
        x, y, w, h = boxes[idx // COUNT]
        rgb = cv2.resize(
            bgr[y : y + h, x : x + w], (256, 256), interpolation=cv2.INTER_AREA
        )[:, :, ::-1]
        expected = refs[idx]
        lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        contrast = local_contrast(lum)
        distances = np.array(
            [cv2.norm(contrast, ref, cv2.NORM_L1, mask) / valid for ref in templates]
        )
        best, second = np.argsort(distances)[:2]
        diff = cv2.absdiff(rgb, expected)
        per_channel = cv2.mean(diff, mask=mask)[:3]
        mse = cv2.norm(rgb, expected, cv2.NORM_L2SQR, mask) / (3 * valid)
        row = dict(
            output=t,
            pts_s=pts,
            expected=labels[idx],
            nearest=labels[best],
            order_ok=bool(idx == best and distances[second] > distances[best]),
            best_gap=float(distances[second] - distances[best]),
            mae_full=float(diff.mean()),
            mae_rgb=per_channel,
            mae=float(np.mean(per_channel)),
            psnr_db=float(10 * np.log10(65025 / max(1.0e-12, mse))),
            ssim=ssim(lum, gray[idx], mask),
        )
        # These tolerances allow normal H.264 compression and a small overlay.
        # An ambiguous nearest frame is always flagged, even inside a 3-frame hold.
        row["ok"] = (
            row["order_ok"]
            and row["mae"] <= 9
            and row["mae_full"] <= 14
            and row["ssim"] >= 0.94
            and abs(pts - t / FPS) <= 0.001
        )
        rows.append(row)
    require(len(rows) == N, f"Expected {N} frames, got {len(rows)}")
    return rows


def frames(cap):
    for _ in range(N):
        ok, frame = cap.read()
        if not ok:
            return
        yield frame, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("video", nargs="?", type=Path)
    p.add_argument(
        "--root",
        type=Path,
        default=D,
        help="directory containing motion_a.npz and motion_b.npz",
    )
    for k in SHOTS:
        p.add_argument("--" + k, nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    p.add_argument(
        "--source",
        action="store_true",
        help="also check source PNGs and original MP4 timestamps",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="show all comparisons, including passing frames",
    )
    p.add_argument(
        "--json", type=Path, help="write machine-readable report at this path"
    )
    args = p.parse_args()
    if args.video and not (args.a and args.b):
        p.error("Supply both --a X Y W H and --b X Y W H")
    shots = load_inputs(args.root)
    result = dict(inputs=[meta for meta, _ in shots], ok=True)
    if args.source or not args.video:
        src = verify_source(args.root, shots)
        result["source"] = src
        result["ok"] = all(
            s["rgb_max"] == 0 and s["pts_error_s"] < 1e-5 and s["decode_mae"] < 3
            for s in src
        )
        print(
            f"Source {len(src)} frames, max PNG crop RGB error {max(s['rgb_max'] for s in src)}, "
            f"max PTS error {max(s['pts_error_s'] for s in src):.9f} s, "
            f"max decode MAE {max(s['decode_mae'] for s in src):.4f}"
        )
    if args.video:
        boxes = args.a, args.b
        for (x, y, w, h), (meta, _) in zip(boxes, shots):
            require(
                0 <= x <= WH[0] - w and 0 <= y <= WH[1] - h and min(w, h) >= 256,
                f"Invalid image region for {meta['shot']}",
            )
            require(
                abs(2 * x + w - WH[0]) <= 2 and abs(2 * y + h - WH[1]) <= 2,
                f"Image {meta['shot']} is not centered",
            )
            require(
                abs(w / h / meta["native_aspect_ratio"] - 1) < 0.002,
                f"Image {meta['shot']} has incorrect aspect ratio",
            )
        cap = cv2.VideoCapture(str(args.video))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        try:
            require(cap.isOpened(), f"Cannot open {args.video}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            require(abs(fps - FPS) < 0.01, f"Expected {FPS} fps, found {fps:.4f}")
            rows = compare(frames(cap), shots, boxes)
        finally:
            cap.release()
        result.update(
            video=args.video.name,
            boxes=boxes,
            fps=fps,
            frames=rows,
            ok=result["ok"] and all(row["ok"] for row in rows),
        )
        for row in rows:
            if args.verbose or not row["ok"]:
                print(
                    f"{row['output']:03d} {row['expected']} -> {row['nearest']} "
                    f"MAE {row['mae']:.3f} SSIM {row['ssim']:.5f} gap {row['best_gap']:.4f} "
                    f"PTS {row['pts_s']:.6f} s"
                )
        for k, (meta, _) in enumerate(shots):
            rr = rows[k * COUNT * HOLD : (k + 1) * COUNT * HOLD]
            print(
                f"{meta['shot']} order {sum(r['order_ok'] for r in rr)}/{len(rr)}, "
                f"mean RGB MAE {np.mean([r['mae'] for r in rr]):.3f}, "
                f"max full MAE {max(r['mae_full'] for r in rr):.3f}, "
                f"min SSIM {min(r['ssim'] for r in rr):.5f}, "
                f"min PSNR {min(r['psnr_db'] for r in rr):.2f} dB"
            )
    if args.json:
        args.json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print("PASS" if result["ok"] else "FAIL")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        raise SystemExit(str(exc))
