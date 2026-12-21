"""Check a local copy of the exact 32-frame model used for the two case studies."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

REVISION = "973eb25f6197085ed50ff30e4a49292c2e7370ef"
VARIANT = "OpenD4RT_32CLIP_9Dataset_NoAUG"
CHECKSUM = "1f63305422fdc2000b057fbbc1d37459ac1a8063bbfcd0e3b7d473f5485943f5"


def verify(repo: Path, checkpoint: Path | None, config: Path | None):
    """Run before loading a checkpoint, without importing PyTorch or the model."""
    folder = repo / "checkpoints" / VARIANT
    checkpoint = checkpoint or folder / "opend4rt.ckpt"
    config = config or folder / "model.yaml"
    for path in (repo / "infer_track_3d.py", config, checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise ValueError(f"Expected Open-d4rt revision {REVISION}, got {revision}")
    if subprocess.run(
        ["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--"]
    ).returncode:
        raise ValueError("Tracked upstream files differ from the reference checkout")
    with checkpoint.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    if digest != CHECKSUM:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {digest}")
    print(f"Open-d4rt {revision}\nConfig {config}\nWeights SHA-256 {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "repo", type=Path, help="Path to the external Open-d4rt checkout"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    try:
        verify(args.repo, args.checkpoint, args.config)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
