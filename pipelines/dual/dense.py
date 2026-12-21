"""Additional same-frame pixel queries with the already loaded OpenD4RT model.
Run from the patched runner, in FP32. No interpolation of missing predictions."""

from pathlib import Path
import numpy as np
import torch, os, json, time
from datetime import datetime, timezone


@torch.inference_mode()
def compute(model, device, indir, outdir, chunk, commit, ckpt):
    from infer_track_3d import (
        _encode_model_memory,
        _run_model_for_queries,
        _build_query_for_targets,
    )

    h = w = 256
    uv = np.stack(
        np.meshgrid(
            np.linspace(0, 1, w, dtype=np.float32),
            np.linspace(0, 1, h, dtype=np.float32),
        ),
        axis=-1,
    ).reshape(-1, 2)
    records = {}
    for shot, k in [("b", 504), ("ref", 388), ("a", 482)]:
        src = (
            Path(__file__).resolve().parent / "shot_ref.npz"
            if shot == "ref"
            else indir / f"shot_{shot}.npz"
        )
        data = dict(np.load(src, allow_pickle=False))
        idx = list(data["frame_ids"]).index(k)
        video = (
            torch.from_numpy(data["video_rgb"])
            .to(device, torch.float32)
            .permute(0, 3, 1, 2)[None]
            / 255.0
        )
        ar = torch.tensor(float(data["native_aspect_ratio"]), device=device).reshape(
            1, 1
        )
        buf = []
        hook = model.encoder.register_forward_hook(
            lambda mod, inputs, out: buf.append(out.detach())
        )
        memory = _encode_model_memory(model, video, ar)
        hook.remove()
        features = buf[0][0, :4096].reshape(16, 16, 16, -1).cpu().numpy()
        print("encoded", shot, features.shape, memory.shape, flush=True)
        records[shot] = (data, idx, video, ar, memory, features)
    for key_only in (True, False):
        for shot, (data, idx, video, ar, memory, features) in records.items():
            if shot == "ref" and not key_only:
                continue
            base = "shot_" + shot + ("_key" if key_only else "_dense")
            start = time.perf_counter()
            frames = [idx] if key_only else list(range(len(video[0])))
            xyz = []
            vis = []
            conf = []
            for i in frames:
                ts = np.full(len(uv), i, dtype=np.int64)
                q = _build_query_for_targets(uv, ts, ts, ts, device)
                p = _run_model_for_queries(model, video, ar, q, chunk, memory)
                xyz.append(p["xyz_3d"].numpy().reshape(h, w, 3))
                vis.append(p["visibility"].numpy().reshape(h, w))
                conf.append(p["confidence"].numpy().reshape(h, w))
                if i % 4 == 0:
                    print(base, i, round(time.perf_counter() - start, 1), flush=True)
            f = lambda a: a[0] if key_only else np.stack(a)
            result = dict(
                xyz=f(xyz),
                visibility_logits=f(vis),
                confidence=f(conf),
                frame_ids=data["frame_ids"][frames],
                pts_s=data["pts_s"][frames],
                crop_xyxy=data["crop_xyxy"],
                features=features,
                feature_layout=np.array("temporal-pair, y, x, encoder-channel"),
                native_aspect_ratio=data["native_aspect_ratio"],
            )
            if key_only:
                ts = np.full(len(uv), idx, dtype=np.int64)
                q = _build_query_for_targets(uv, ts, ts, np.zeros_like(ts), device)
                result["xyz_ref0"] = (
                    _run_model_for_queries(model, video, ar, q, chunk, memory)["xyz_3d"]
                    .numpy()
                    .reshape(h, w, 3)
                )
            assert np.isfinite(result["xyz"]).all()
            np.savez(outdir / (base + ".npz"), **result)
            manifest = dict(
                shot=shot,
                layout="local camera XYZ; depth is xyz[...,2]; same-frame query t_src=t_tgt=t_cam, UV=(x,y)/255",
                frame_ids=result["frame_ids"].tolist(),
                checkpoint=ckpt,
                commit=commit,
                precision="float32",
                features="final normalized ViT-g encoder tokens before memory_proj excluding aspect token",
                shapes={n: v.shape for n, v in result.items()},
                seconds=time.perf_counter() - start,
                utc=datetime.now(timezone.utc).isoformat(),
            )
            (outdir / (base + ".json")).write_text(json.dumps(manifest, indent=2))
            print(base, "saved", round(manifest["seconds"], 2), flush=True)
