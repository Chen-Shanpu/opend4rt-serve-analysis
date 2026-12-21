#!/usr/bin/env python3
"""Run actual pretrained, unofficial OpenD4RT on prepared NPZ inputs.
No model predictions are synthesized or substituted. Outputs use T,N,... order.
"""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import hashlib
import os
import sys

HERE = Path(__file__).resolve().parent
VARIANT = "OpenD4RT_32CLIP_9Dataset_NoAUG"
UPSTREAM_URL = "https://github.com/Lijiaxin0111/Open-d4rt"
REFERENCE_COMMIT = "973eb25f6197085ed50ff30e4a49292c2e7370ef"


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=HERE.parent / "motion_e.npz")
    p.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Local Open-d4rt checkout containing infer_track_3d.py.",
    )
    p.add_argument(
        "--config",
        type=Path,
        help="Override model.yaml for the released 32-frame checkpoint.",
    )
    p.add_argument(
        "--checkpoint", type=Path, help="Path to the released 32-frame opend4rt.ckpt."
    )
    p.add_argument("--output-dir", type=Path, default=HERE)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--query-chunk-size", type=int, default=2048)
    p.add_argument(
        "--revision",
        default="unreported",
        help="Optional user-reported revision of the local upstream checkout.",
    )
    return p.parse_args()


def main():
    args = arguments()
    repo = args.repo.expanduser().resolve()
    src = args.input.expanduser().resolve()
    if not (repo / "infer_track_3d.py").is_file():
        raise FileNotFoundError("Expected infer_track_3d.py under --repo.")
    if args.query_chunk_size <= 0:
        raise ValueError("query-chunk-size must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np

    with np.load(src) as bundle:
        if (
            bundle["video_rgb"].shape != (32, 256, 256, 3)
            or bundle["frame_ids"][14] != 105
        ):
            raise ValueError("Run makein.py first with the case-study recording.")
    import q_e, motion_e

    sys.path.insert(0, str(repo))
    import torch
    from src.core import load_checkpoint, load_yaml_config, seed_everything
    from src.model import build_model
    from infer_track_3d import _unwrap_state_dict

    cfgpath = (args.config or repo / "checkpoints" / VARIANT / "model.yaml").resolve()
    ckptpath = (
        args.checkpoint or repo / "checkpoints" / VARIANT / "opend4rt.ckpt"
    ).resolve()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "This runner requires an available CUDA GPU; no CPU or synthetic-output fallback is used."
        )
    torch.cuda.set_device(device)
    cfg = load_yaml_config(cfgpath)
    seed_everything(int(cfg.get_path("experiment.seed", 42)), deterministic=True)
    print(f"Loading unofficial OpenD4RT from {ckptpath}", flush=True)
    if (
        tuple(cfg.get_path("model.input.image_size", [256, 256])) != (256, 256)
        or int(cfg.get_path("model.input.clip_frames", 32)) != 32
    ):
        raise ValueError("Expected 32 frames at 256 x 256.")
    if cfg.get_path("experiment.name", "") != VARIANT:
        raise ValueError(f"Expected {VARIANT}")
    model = build_model(cfg["model"]).eval()
    payload = load_checkpoint(ckptpath, map_location="cpu")
    state_dict = _unwrap_state_dict(payload)
    # A complete state_dict is required: do not infer with randomly initialized missing layers.
    model.load_state_dict(state_dict, strict=True)
    del state_dict, payload
    model.to(device).eval()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    q_e.compute(model, device, src, out, args.revision)
    motion_e.compute(
        model, device, src, out, args.query_chunk_size, args.revision, ckptpath
    )

    def checksum(path):
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for part in iter(lambda: fh.read(2**20), b""):
                digest.update(part)
        return digest.hexdigest()

    jf = out / "e_info.json"
    info = json.loads(jf.read_text())
    results = ["e_probe.npz", "e_surface.npz", "e_temporal.npz"]
    info.update(
        model_variant=VARIANT,
        precision="float32",
        sha256_input=checksum(src),
        sha256_weights=checksum(ckptpath),
        sha256_config=checksum(cfgpath),
        output_sha256={n: checksum(out / n) for n in results},
        model_params=sum(x.numel() for x in model.parameters()),
        torch_version=torch.__version__,
        utc_completed=datetime.now(timezone.utc).isoformat(),
    )
    jf.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Inference complete.", flush=True)


if __name__ == "__main__":
    main()
