"""Build the small public input and stage the standalone solver from the local source measurements."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D4 = HERE.parent
BASE = D4.parent
OUT = D4.parents[2] / "outputs" / "serve4b_14" / "data"


def main():
    with np.load(D4 / "motion_e.npz") as d:
        uv = d["uv"]
        ids = d["frame_ids"][d["qi"]]
    track = json.loads((BASE / "tracking" / "track.json").read_text(encoding="utf-8"))
    times = {p["frame"]: p["n"] for p in track["centers"]}
    with np.load(BASE / "cal" / "cameras.npz") as d:
        K, R = d["K"], d["R"]
    # The legacy output axes define presentation only. All fitting is in the
    # original reference camera and is independent of horizontal axes.
    frame = 17
    forward = json.loads(
        (D4 / "physics" / "depth_check.json").read_text(encoding="utf-8")
    )["single_view"]["view_direction"]
    rows = []
    for i, p in zip(ids, uv):
        H = K[frame] @ R[frame] @ R[i].T @ np.linalg.inv(K[i])
        H = H / H[2, 2]
        rows.append(
            {
                "frame": int(i),
                "step": times[int(i)],
                "uv_px": p.tolist(),
                "to_reference": H.tolist(),
            }
        )
    src = {
        "convention": "原片帧号从 0 起，像素以左上角为原点，向右、向下为正。step 为扣除重帧并补回漏步后的相对时间。to_reference 是从原片像素到 F17 的 3×3 配准矩阵。",
        "reference_frame": frame,
        "reference_K": K[frame].tolist(),
        "world_to_reference_R": R[frame].tolist(),
        "output_forward_world": forward,
        "release_step": float(track["hand"]["nR"]),
        "observations": rows,
    }
    (HERE / "input.json").write_text(
        json.dumps(src, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in ("input.json", "recompute.py"):
        shutil.copyfile(HERE / fn, OUT / fn)
    subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(OUT / "recompute.py")], check=True
    )


if __name__ == "__main__":
    main()
