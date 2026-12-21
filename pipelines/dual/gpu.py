"""Run the dual-view reconstruction against a separately installed OpenD4RT checkout."""

import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np

D = Path(__file__).resolve().parent
WEIGHTS = "OpenD4RT_32CLIP_9Dataset_NoAUG"
DIGEST = "1f63305422fdc2000b057fbbc1d37459ac1a8063bbfcd0e3b7d473f5485943f5"
API = "973eb25f6197085ed50ff30e4a49292c2e7370ef"
INPUT = D / "measurements/inference/input"


def pack(d, prediction):
    out = {k: v for k, v in d.items() if k != "video_rgb"}
    out["input_video_shape"] = np.array(d["video_rgb"].shape)
    src = d["query_src_indices_global"]
    i = np.arange(len(src))
    for key in [
        "xyz_local",
        "xyz_ref0",
        "uv_norm",
        "visibility",
        "visibility_logits",
        "confidence",
    ]:
        item = np.swapaxes(np.asarray(prediction["tracks_" + key]), 0, 1)
        if item.shape[:2] != (32, len(src)):
            raise ValueError("Unexpected upstream layout")
        out["tracks_" + key] = item
        if key.startswith("xyz"):
            out["finite_" + key] = np.isfinite(item).all(-1)
        if key in ("xyz_local", "xyz_ref0", "confidence", "uv_norm"):
            out["source_" + key + ("_pred" if key == "uv_norm" else "")] = item[src, i]
    good = out["finite_xyz_local"] & (out["tracks_xyz_local"][..., 2] > 0)
    good &= out["tracks_visibility"].astype(bool) & ~d["is_padding"][:, None]
    out["valid_local_visible"] = good
    out["valid_ref0_visible"] = good & out["finite_xyz_ref0"]
    out["source_valid_visible"] = out["valid_ref0_visible"][src, i]
    return out


def sparse(network, n, output):
    from infer_track_3d import _infer_tracks

    for path in (
        INPUT / "shot_a.npz",
        INPUT / "shot_b.npz",
        D / "ball128.npz",
        D / "ball192.npz",
    ):
        with np.load(path, allow_pickle=False) as packet:
            d = dict(packet)
        if d["video_rgb"].shape != (32, 256, 256, 3):
            raise ValueError(path.name)
        result = _infer_tracks(
            model=network,
            video_model_rgb=d["video_rgb"],
            native_aspect_ratio=float(d["native_aspect_ratio"]),
            query_uv_norm=d["query_uv_norm"].astype(np.float32),
            query_src_indices_global=d["query_src_indices_global"].astype(np.int64),
            query_chunk_size=n,
        )
        np.savez_compressed(output / (path.stem + "_opend4rt.npz"), **pack(d, result))
        print("Saved", path.stem, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["static", "dynamic"])
    parser.add_argument(
        "--repo", type=Path, required=True, help="Local upstream OpenD4RT source folder"
    )
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    repo = args.repo.resolve()
    folder = repo / "checkpoints" / WEIGHTS
    weights = folder / "opend4rt.ckpt"
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError(
                "The checkpoint differs from the 32-frame weights used here"
            )
    import torch
    import dense, motiondecode, q5, flow6

    sys.path.insert(0, str(repo))
    from src.core import load_checkpoint, load_yaml_config, seed_everything
    from src.model import build_model
    from infer_track_3d import _unwrap_state_dict

    runtime = torch.device(args.device)
    if runtime.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(runtime)
    cfg = load_yaml_config(folder / "model.yaml")
    seed_everything(int(cfg.get_path("experiment.seed", 42)), deterministic=True)
    net = build_model(cfg["model"])
    net.load_state_dict(
        _unwrap_state_dict(load_checkpoint(weights, map_location="cpu")), strict=True
    )
    net.to(runtime).eval()
    # The API identifier documents the tested reference version, not checkout detection.
    api = "reference-" + API
    with torch.inference_mode():
        if args.stage == "static":
            output = D / "model"
            output.mkdir(exist_ok=True)
            sparse(net, args.chunk, output)
            dense.compute(net, runtime, INPUT, output, args.chunk, api, weights.name)
        else:
            for module, dest in [
                (motiondecode, D / "motion"),
                (q5, D / "q5out"),
                (flow6, D),
            ]:
                module.compute(net, runtime, D, dest, args.chunk, api, weights.name)


if __name__ == "__main__":
    main()
