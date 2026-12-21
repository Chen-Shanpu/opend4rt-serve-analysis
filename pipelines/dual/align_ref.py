"""Extract the earlier, same-shot static near-left corner for cross-view checks."""

from pathlib import Path
import cv2
import numpy as np


def extract(out):
    base = Path(__file__).resolve().parent
    video = cv2.VideoCapture(str(base / "input.mp4"))
    video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    ids = []
    frames = []
    pts = []
    prev = None
    for i in range(493):
        success, im = video.read()
        if not success:
            break
        if i < 388:
            continue
        small = cv2.resize(im[100:580, 360:1420], (106, 48)).astype(np.float32)
        if prev is not None and np.abs(small - prev).mean() < 0.25:
            continue
        prev = small
        frames.append(
            cv2.cvtColor(
                cv2.resize(
                    im[114:720, 360:1440], (256, 256), interpolation=cv2.INTER_AREA
                ),
                cv2.COLOR_BGR2RGB,
            )
        )
        ids.append(i)
        pts.append(video.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        if len(ids) == 32:
            break
    video.release()
    assert len(ids) == 32 and ids[0] == 388
    np.savez_compressed(
        out,
        video_rgb=np.stack(frames),
        native_aspect_ratio=np.float32(1080 / 606),
        frame_ids=np.array(ids),
        crop_xyxy=np.array([360, 114, 1440, 720]),
        pts_s=np.array(pts),
    )
    print(ids, pts)


if __name__ == "__main__":
    extract(Path(__file__).resolve().with_name("shot_ref.npz"))
