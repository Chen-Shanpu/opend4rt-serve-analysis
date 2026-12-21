import cv2, numpy as np, json
from pathlib import Path

D = Path(__file__).parent
for k, box in [("b", [486, 114, 1114, 602]), ("a", [360, 114, 1440, 600])]:
    d = dict(np.load(D / f"measurements/inference/input/shot_{k}.npz"))
    x, y, x1, y1 = box
    w = x1 - x
    h = y1 - y
    if k == "b":
        d["video_rgb"] = np.stack(
            [
                cv2.resize(
                    cv2.imread(str(D / f"source/{i}.png"))[y:y1, x:x1],
                    (256, 256),
                    interpolation=cv2.INTER_AREA,
                )[:, :, ::-1]
                for i in d["frame_ids"]
            ]
        )
        uv = d["query_uv_native"][:13]
        qi = np.arange(13)
    else:
        rs = json.loads((D / "release.json").read_text(encoding="utf8"))["frames"]
        uv = np.vstack(
            (
                d["query_uv_native"][d["query_types"] == "ball_on_palm"],
                *[rs[str(i)]["uv"] for i in [483, 484, 487, 488]],
            )
        )
        qi = np.array(
            [
                list(d["frame_ids"]).index(i)
                for i in [
                    *d["query_original_frame_ids"][d["query_types"] == "ball_on_palm"],
                    483,
                    484,
                    487,
                    488,
                ]
            ]
        )
    args = dict(
        video_rgb=d["video_rgb"],
        frame_ids=d["frame_ids"],
        pts_s=d["pts_s"],
        crop_xyxy=box,
        native_aspect_ratio=w / h,
        uv=uv,
        quv=((uv + 0.5 - box[:2]) * 256 / [w, h] - 0.5) / 255,
        qi=qi,
    )
    np.savez_compressed(D / f"motion_{k}.npz", **args)
    print(k, qi, uv.shape)
