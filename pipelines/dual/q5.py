import torch, numpy as np
from pathlib import Path


@torch.inference_mode()
def compute(model, device, indir, outdir, chunk, commit, ckpt):
    outdir.mkdir(exist_ok=True)
    for k, fid, ref in [("b", 499, 0), ("a", 482, 24)]:
        d = dict(np.load(indir / f"motion_{k}.npz"))
        idx = list(d["frame_ids"]).index(fid)
        qi = list(d["qi"]).index(idx)
        uv = d["quv"][qi]
        z = dict(
            frame_id=fid,
            index=idx,
            ref=ref,
            qi=qi,
            uv=uv,
            pixel=d["uv"][qi],
            commit=commit,
        )
        x = (
            torch.tensor(d["video_rgb"], device=device, dtype=torch.float32).permute(
                0, 3, 1, 2
            )[None]
            / 255
        )
        ar = torch.tensor([[float(d["native_aspect_ratio"])]], device=device)

        def cpu(a):
            return a.detach().float().cpu().numpy()

        def plane(a):
            return a.reshape(-1, a.shape[-1])[:4096].reshape(16, 16, 16, -1)[idx // 2]

        def save(i):
            def cb(m, args, out):
                z[f"block{i:02}"] = cpu(plane(out))

            return cb

        hooks = [
            model.encoder.blocks[i - 1].register_forward_hook(save(i))
            for i in [2, 10, 20, 30, 40]
        ]
        mem = model.encode_video(x, ar)
        z["memory"] = cpu(plane(mem))
        for h in hooks:
            h.remove()
        hooks = []
        layers = {}

        def record(n, a):
            layers.setdefault(n, []).append(cpu(a))

        def fn(m, args, out):
            w = m.in_proj_weight.chunk(3)
            bias = m.in_proj_bias.chunk(3)
            q, key, v = [
                torch.nn.functional.linear(a, w[j], bias[j])[0]
                .reshape(-1, 16, 80)
                .transpose(0, 1)
                for j, a in enumerate(args)
            ]
            logits = q @ key.transpose(1, 2) / 80**0.5
            att = logits.softmax(-1)
            y = att @ v
            pred = m.out_proj(y.transpose(0, 1).reshape(1, -1))
            err = (pred - out[0][0]).abs().max()
            record("max_error", err)
            assert err < 0.002, err
            record("scores", logits[:, 0])
            record("cross_attention", att[:, 0])
            record("Q", q[:, 0])
            record("K", plane(key[0]))
            record("V", plane(v[0]))
            record("weighted", y[:, 0])
            record("projected", out[0][0, 0])

        for b in model.decoder.blocks:
            hooks.append(b.cross_attn.register_forward_hook(fn))
            hooks.append(
                b.register_forward_hook(lambda m, args, out: record("token", out[0, 0]))
            )

        def capture(n):
            def cb(m, args, out):
                z[n] = cpu(out).ravel()
                if n == "patch_proj":
                    z["patch_input"] = cpu(args[0]).ravel()

            return cb

        for n in (
            "uv_proj",
            "t_src_embed",
            "t_tgt_embed",
            "t_cam_embed",
            "patch_proj",
            "out_norm",
        ):
            hooks.append(
                getattr(model.query_embedder, n).register_forward_hook(capture(n))
            )
        query = {
            key: torch.tensor(
                [[val]],
                device=device,
                dtype=torch.float32 if key in ("u", "v") else torch.long,
            )
            for key, val in zip(
                ["u", "v", "t_src", "t_tgt", "t_cam"], [uv[0], uv[1], idx, idx, ref]
            )
        }
        out = model.decode_queries(x, query, mem)
        for h in hooks:
            h.remove()
        for n, y in out.items():
            z[n] = cpu(y)
        for n, y in layers.items():
            z[n] = np.stack(y)
        assert np.allclose(z["cross_attention"].sum(-1), 1.0, atol=3e-5)
        np.savez_compressed(outdir / f"{k}_probe.npz", **z)
        print(
            k,
            fid,
            uv,
            z["xyz_3d"],
            z["cross_attention"].shape,
            z["max_error"],
            flush=True,
        )
