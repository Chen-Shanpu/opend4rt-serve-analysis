"""Recover the archived model inputs from a user-supplied video and numeric annotations."""

from pathlib import Path
import subprocess
import json
import numpy as np
import cv2
from align_ref import extract

D = Path(__file__).resolve().parent
S = D / "measurements"
INPUT = S / "inference/input"


def packet(name, loader):
    raw = json.loads((S / f"queries_{name}.json").read_text(encoding="utf-8"))

    def dt(k):
        if k in (
            "query_uv_native",
            "query_uv_norm",
            "query_world_reference_m",
            "query_reference_radius_px",
        ):
            return np.float32
        if k == "pts_s":
            return np.float64
        return None

    d = {k: np.asarray(v, dtype=dt(k)) for k, v in raw.items()}
    x, y, r, b = d["crop_xyxy"]
    sx, sy = 256 / (r - x), 256 / (b - y)
    A = np.array(
        [[sx, 0, (0.5 - x) * sx - 0.5], [0, sy, (0.5 - y) * sy - 0.5], [0, 0, 1.0]]
    )
    frames = [
        cv2.resize(loader(i)[y:b, x:r], (256, 256), interpolation=cv2.INTER_AREA)[
            :, :, ::-1
        ]
        for i in d["frame_ids"]
    ]
    d.update(
        video_rgb=np.asarray(frames),
        native_aspect_ratio=np.float32((r - x) / (b - y)),
        native_to_resized_pixel_affine=A,
        resized_to_native_pixel_affine=np.linalg.inv(A),
        resized_size_wh=np.array([256, 256]),
        original_size_wh=np.array([1600, 720]),
        is_padding=np.zeros(len(frames), bool),
        shot_name=np.array("shot_" + name),
    )
    assert d["video_rgb"].shape == (32, 256, 256, 3)
    assert np.array_equal(
        d["frame_ids"][d["query_src_indices_global"]], d["query_original_frame_ids"]
    )
    uv = (d["query_uv_native"].astype(float) + 0.5 - [x, y]) * [sx, sy] - 0.5
    assert np.allclose(uv, d["query_uv_norm"] * 255, atol=2e-5)
    return d


def decode(video):
    # FFmpeg honours the source display rotation and BT.709 conversion.
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(video),
        "-vf",
        r"select=between(n\,451\,535)",
        "-frames:v",
        "85",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    count = 1600 * 720 * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for i in range(451, 536):
            buf = proc.stdout.read(count)
            if len(buf) != count:
                raise ValueError(f"Expected 1600x720 source at frame {i}")
            yield i, np.frombuffer(buf, dtype=np.uint8).reshape(720, 1600, 3)
        if proc.wait():
            raise RuntimeError("FFmpeg failed")


def main():
    INPUT.mkdir(exist_ok=True, parents=True)
    (D / "source").mkdir(exist_ok=True)
    video = D / "input.mp4"
    for i, image in decode(video):
        if not cv2.imwrite(str(D / "source" / f"{i}.png"), image):
            raise IOError(f"frame {i}")
    for name in "ab":
        packet_data = packet(name, lambda i: cv2.imread(str(D / "source" / f"{i}.png")))
        np.savez_compressed(INPUT / f"shot_{name}.npz", **packet_data)
    # Reproduce the registration reference using sequential OpenCV decoding.
    v = cv2.VideoCapture(str(video))
    v.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    for i in range(389):
        if not v.grab():
            raise ValueError(f"Missing frame {i}")
    ok, img = v.retrieve()
    v.release()
    if not ok:
        raise ValueError("Missing reference image")
    np.save(D / "align_388.npy", img)
    extract(D / "shot_ref.npz")
    from roi import make

    make()


if __name__ == "__main__":
    main()
