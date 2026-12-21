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
    for k, w, h, ref in [("b", 320, 248, 0), ("a", 384, 174, 24)]:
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
        uv = np.stack(
            np.meshgrid(
                np.linspace(0, 1, w, dtype=np.float32),
                np.linspace(0, 1, h, dtype=np.float32),
            ),
            axis=-1,
        ).reshape(-1, 2)

        def query(a, s, t, c):
            ts = [
                np.broadcast_to(num, (len(a),)).copy().astype("int64")
                for num in (s, t, c)
            ]
            q = _build_query_for_targets(a, *ts, device)
            return {
                k: v.cpu().numpy()
                for k, v in _run_model_for_queries(
                    model, vid, ar, q, chunk, mem
                ).items()
            }

        anchor = uv.reshape(h, w, 2)[::6, ::6].reshape(-1, 2)
        print(
            k,
            "test",
            [(n, v.shape) for n, v in query(anchor, ref, ref, ref).items()],
            flush=True,
        )
        bundle = {}

        def add(name, arr):
            bundle.setdefault(name, []).append(arr)

        qv = np.concatenate((d["quv"], anchor))
        qs = np.r_[d["qi"], np.full(len(anchor), ref)]
        for i in range(32):
            r = query(qv, qs, i, ref)
            for n, v in r.items():
                if n in ("xyz_3d", "visibility", "uv_2d", "confidence"):
                    add("track_" + n, v)
            add("direct_q", query(d["quv"], d["qi"], i, i)["xyz_3d"])
        base = dict(
            uv=qv,
            source=qs,
            cam=ref,
            frames=d["frame_ids"],
            box=d["crop_xyxy"],
            **{n: np.stack(v) for n, v in bundle.items()},
        )
        np.savez_compressed(outdir / f"{k}_temporal.npz", **base)
        for i in range(32):
            r = query(uv, i, i, ref)
            add("xyz", r["xyz_3d"].reshape(h, w, 3))
            add("vis", r["visibility"].reshape(h, w).astype("f2"))
            if i % 5 == 0:
                print(k, i, round(time.perf_counter() - t0, 1), flush=True)
        np.savez(
            outdir / f"{k}_surface.npz",
            xyz=np.stack(bundle["xyz"]),
            vis=np.stack(bundle["vis"]),
            frames=d["frame_ids"],
            cam=ref,
            box=d["crop_xyxy"],
        )
        info = dict(
            fixed_camera_index=ref,
            checkpoint=Path(ckpt).name,
            commit=commit,
            gpu=torch.cuda.get_device_name(),
            device=str(device),
            t_sec=time.perf_counter() - t0,
            frames=d["frame_ids"].tolist(),
            height=h,
            width=w,
        )
        (outdir / f"{k}_info.json").write_text(json.dumps(info, indent=2))
        print("complete", k, flush=True)
