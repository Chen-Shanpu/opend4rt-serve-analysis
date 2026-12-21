"""Decode the case study and prepare the original 32-frame network input."""

import os
import numpy as np, cv2
from pathlib import Path

d = Path(__file__).resolve().parent
source = Path(os.environ.get("SERVE_VIDEO", d / "input.mp4")).expanduser().resolve()
if not source.is_file():
    raise FileNotFoundError("Provide input.mp4 or set SERVE_VIDEO.")
cap = cv2.VideoCapture(str(source))
if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 30) > 0.001:
    raise ValueError("A decodable 30 fps recording is required.")
try:
    for k in range(186):
        ok, image = cap.read()
        if not ok or image.shape[:2] != (1280, 576):
            raise ValueError(
                f"Expected a 576 x 1280 recording through frame 185, failed at {k}."
            )
        if 83 <= k <= 130 and not cv2.imwrite(str(d / f"f{k:03d}.png"), image):
            raise OSError(f"Could not cache frame {k}")
finally:
    cap.release()
# Exact zero-based input list. These eleven manually located query seeds
# are independent of the bright-core detector used by the trajectory solver.
ids = [
    83,
    84,
    86,
    88,
    89,
    90,
    92,
    93,
    96,
    98,
    99,
    102,
    103,
    104,
    105,
    108,
    109,
    112,
    113,
    115,
    117,
    118,
    119,
    120,
    122,
    123,
    124,
    125,
    127,
    128,
    129,
    130,
]
box = np.array([0, 214, 576, 958])
w, h = box[2:] - box[:2]
frames = np.stack(
    [cv2.imread(str(d / f"f{i:03d}.png"))[214:958, :, :][:, :, ::-1] for i in ids]
)
uv = np.array(
    [
        [219.95, 567.15],
        [235.12, 538.4],
        [242.9, 529.4],
        [250.51, 524.5],
        [257.99, 523.58],
        [273.16, 533.2],
        [280.52, 544.16],
        [295.22, 577.3],
        [302.42, 599.8],
        [309.46, 626.2],
        [316.79, 656.4],
    ]
)
np.savez_compressed(d / "crops.npz", ids=ids, rgb=frames)
np.savez_compressed(
    d / "motion_e.npz",
    video_rgb=np.stack(
        [cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA) for a in frames]
    ),
    frame_ids=ids,
    pts_s=np.array(ids) / 30,
    crop_xyxy=box,
    native_aspect_ratio=w / h,
    uv=uv,
    quv=((uv + 0.5 - box[:2]) * 256 / [w, h] - 0.5) / 255,
    qi=np.arange(10, 21),
)
