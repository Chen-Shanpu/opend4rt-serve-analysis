"""Verify the query, attention slice, temporal answers and all 32 surface grids."""

import numpy as np, hashlib, json
from pathlib import Path

L = Path(__file__).resolve().parent
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=L)
parser.add_argument("--input", type=Path, default=L.parent / "motion_e.npz")
args = parser.parse_args()
D = args.output_dir
i = np.load(args.input)
p = np.load(D / "e_probe.npz")
t = int(p["index"])
assert t == 14 and i["frame_ids"][t] == 105
q = p["Q"][:, 0]
k = p["K"]
v = p["V"]
att = p["cross_attention"]
s = p["scores"]
assert att.shape == (8, 16, 4097)
assert abs(att.sum(-1) - 1).max() < 3e-5
e = s - s.max(-1, keepdims=True)
a = np.exp(e)
a /= a.sum(-1, keepdims=True)
assert np.allclose(a, att, rtol=1e-5, atol=1e-7)
local = s[:, 0, :4096].reshape(8, 16, 16, 16)[:, t // 2]
qk = np.einsum("lc,lhwc->lhw", q, k) / np.sqrt(80)
max_qk_error = float(abs(qk - local).max())
assert max_qk_error < 0.002, max_qk_error
assert p["max_error"].max() < 0.002
xy = p["uv"] * 255
ox, oy = np.meshgrid(np.arange(-4, 5), np.arange(-4, 5))
x = xy[0] + ox
y = xy[1] + oy
x0 = x.astype(int)
y0 = y.astype(int)
dx = x - x0
dy = y - y0
rgb = i["video_rgb"][t].astype(float) / 255
local_patch = sum(
    rgb[y0 + j, x0 + l] * (abs(1 - l - dx) * abs(1 - j - dy))[..., None]
    for j in range(2)
    for l in range(2)
)
max_patch_error = float(
    abs(local_patch - p["patch_input"].reshape(3, 9, 9).transpose(1, 2, 0)).max()
)
assert max_patch_error < 1e-4, max_patch_error
attmass = att[:, :, :4096].reshape(8, 16, 16, 16, 16).sum((-1, -2))
print("uv", p["uv"], "pixel", p["pixel"], "xyz", p["xyz_3d"].ravel())
print(
    "query temporal slice",
    t // 2,
    "head0 mass (%)",
    np.round(attmass[:, 0, t // 2] * 100, 4),
)
print(
    "max errors QK, MHA, RGB patch", max_qk_error, p["max_error"].max(), max_patch_error
)
m = np.load(D / "e_temporal.npz")
qidx = i["qi"]
n = len(qidx)
assert np.array_equal(i["frame_ids"], m["frames"])
assert np.allclose(i["quv"], m["uv"][:n])
assert np.allclose(m["track_xyz_3d"][t, int(p["qi"])], p["xyz_3d"].ravel(), atol=5e-5)
print("raw fixed-camera queries", m["track_xyz_3d"][qidx, np.arange(n)])
print(
    "raw UV-to-crop distances",
    np.linalg.norm(
        (i["quv"] - m["track_uv_2d"][qidx, np.arange(n)])
        * np.diff(i["crop_xyxy"].reshape(2, 2), axis=0),
        axis=1,
    ),
)
z = np.load(D / "e_surface.npz")
assert np.array_equal(i["frame_ids"], z["frames"])
assert z["xyz"].shape == (32, 412, 320, 3) and np.isfinite(z["xyz"]).all()
assert z["vis"].shape == (32, 412, 320) and np.isfinite(z["vis"]).all()
info = json.loads((D / "e_info.json").read_text())
assert info["sha256_input"] == hashlib.sha256((args.input).read_bytes()).hexdigest()
assert info["model_variant"] == "OpenD4RT_32CLIP_9Dataset_NoAUG"
assert int(z["cam"]) == int(m["cam"]) == int(p["ref"]) == t
assert np.array_equal(i["crop_xyxy"], z["box"])
for filename, expected in info.get("output_sha256", {}).items():
    assert filename in {"e_probe.npz", "e_surface.npz", "e_temporal.npz"}
    assert hashlib.sha256((D / filename).read_bytes()).hexdigest() == expected
print(
    "verified",
    info["model_variant"],
    z["xyz"].shape,
    info["precision"],
    info["model_params"],
)
