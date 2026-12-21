from pathlib import Path
import cv2, json, numpy as np

D = Path(__file__).resolve().parent
b = dict(np.load(D / "measurements/inference/input/shot_b.npz"))


def make():
    sel = b["query_types"] == "ball_airborne"
    sparse = {k: v[sel] for k, v in b.items() if k.startswith("query_")}
    for size in [128, 192]:
        l, t = 716 - size // 2, 307 - size // 2
        box = np.array([l, t, l + size, t + size], np.int32)
        f = 256 / size
        mat = np.array(
            [[f, 0, (0.5 - l) * f - 0.5], [0, f, (0.5 - t) * f - 0.5], [0, 0, 1]]
        )
        d = {k: v for k, v in b.items() if not k.startswith("query_")}
        d.update(sparse)
        uv = d["query_uv_native"]
        d["query_uv_norm"] = (
            (np.c_[uv, np.ones(len(uv))] @ mat.T)[:, :2] / 255
        ).astype("float32")
        d["native_to_resized_pixel_affine"] = mat
        d["resized_to_native_pixel_affine"] = np.linalg.inv(mat)
        d["crop_xyxy"] = box
        d["native_aspect_ratio"] = np.float32(1.0)
        d["shot_name"] = np.array("ball" + str(size))
        d["preprocessing_json"] = np.array(
            json.dumps(
                dict(
                    resize="FFmpeg bgr24 then fixed square crop, OpenCV bicubic",
                    normalization="OpenCV half pixel then /255",
                    size=size,
                )
            )
        )
        d["video_rgb"] = np.stack(
            [
                cv2.resize(
                    cv2.imread(str(D / f"source/{i}.png"))[t : t + size, l : l + size],
                    (256, 256),
                    interpolation=cv2.INTER_CUBIC,
                )[:, :, ::-1]
                for i in d["frame_ids"]
            ]
        )
        np.savez_compressed(D / f"ball{size}.npz", **d)


def track(d):
    uv = d["tracks_uv_norm"][:13, :13] * 255
    uv = (
        uv @ d["resized_to_native_pixel_affine"][:2, :2].T
        + d["resized_to_native_pixel_affine"][:2, 2]
    )
    gt = d["query_uv_native"][:13]
    mask = np.linalg.norm(gt[:, None] - gt[None], axis=2) >= 8.0
    visible = d["tracks_visibility"][:13, :13]
    err = np.linalg.norm(uv - gt[:, None], axis=2)
    valid = mask & visible
    consensus = np.array(
        [
            np.median(uv[i, visible[i] & (np.arange(13) != i)], axis=0)
            if (visible[i] & (np.arange(13) != i)).any()
            else [np.nan] * 2
            for i in range(13)
        ]
    )
    dif = np.linalg.norm(consensus - gt, axis=1)
    return dict(
        crop=d["crop_xyxy"].tolist(),
        n=int(mask.sum()),
        visible=int(valid.sum()),
        hits=int(np.count_nonzero(valid & (err <= 4))),
        median_px=float(np.median(err[valid])),
        median_track=consensus.tolist(),
        median_track_rms_px=float(np.sqrt(np.nanmean(dif**2))),
        observed=gt.tolist(),
        median_track_errors_px=dif.tolist(),
    )


def check():
    out = {}
    for k in ["shot_b", "ball192", "ball128"]:
        out[k] = track(np.load(D / f"model/{k}_opend4rt.npz"))
        print(
            k,
            {a: v for a, v in out[k].items() if not isinstance(v, list) or len(v) < 5},
        )
    (D / "roi.json").write_text(json.dumps(out, indent=2).replace("NaN", "null"))


if __name__ == "__main__":
    import sys

    check() if len(sys.argv) > 1 else make()
