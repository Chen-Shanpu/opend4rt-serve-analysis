import numpy as np, torch, time, json
from pathlib import Path


@torch.inference_mode()
def compute(model, device, indir, outdir, chunk, commit, ckpt):
    from infer_track_3d import (
        _encode_model_memory,
        _run_model_for_queries,
        _build_query_for_targets,
    )

    outdir.mkdir(exist_ok=True)
    for k, w, h, ref in [("a", 384, 174, 24), ("b", 320, 248, 0)]:
        d = dict(np.load(indir / f"motion_{k}.npz"))
        vid = (
            torch.from_numpy(d["video_rgb"])
            .to(device, torch.float32)
            .permute(0, 3, 1, 2)[None]
            / 255.0
        )
        ar = torch.tensor([[float(d["native_aspect_ratio"])]], device=device)
        mem = _encode_model_memory(model, vid, ar)
        t0 = time.perf_counter()
        stride = 2
        uv = np.stack(
            np.meshgrid(
                np.linspace(0, 1, w, dtype=np.float32),
                np.linspace(0, 1, h, dtype=np.float32),
            ),
            axis=-1,
        )[::stride, ::stride]

        def query(a, s, t, c):
            ts = [np.full(len(a), int(num), dtype="int64") for num in (s, t, c)]
            q = _build_query_for_targets(a, *ts, device)
            return {
                k: v.cpu().numpy()
                for k, v in _run_model_for_queries(
                    model, vid, ar, q, chunk, mem
                ).items()
            }

        batch = {}
        for i in range(31):
            for tag, s, t in [("f", i, i + 1), ("b", i + 1, i)]:
                r = query(uv.reshape(-1, 2), s, t, ref)
                for n in ["xyz_3d", "uv_2d", "visibility"]:
                    batch.setdefault(tag + n, []).append(
                        r[n].reshape(*uv.shape[:2], -1).astype("f4")
                    )
            if i % 5 == 0:
                print(k, i, round(time.perf_counter() - t0, 1), flush=True)
        np.savez(
            outdir / f"{k}_flows.npz",
            uv=uv,
            ref=ref,
            frames=d["frame_ids"],
            stride=stride,
            commit=commit,
            **{n: np.stack(v) for n, v in batch.items()},
        )
        print("complete", k, flush=True)
