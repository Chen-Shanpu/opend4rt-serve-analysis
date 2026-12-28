"""Export the native F17 camera-coordinate grids and sample RGB from the decoded frame."""
from pathlib import Path
import hashlib
import json
import struct

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"
OUT = ROOT.parents[2] / "outputs" / "serve4b_opend4rt"
FRAME = 17
DTYPE = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)])


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample_rgb(image, uv):
    """Bilinear RGB at full-image coordinates with integer centres."""
    x, y = uv[..., 0], uv[..., 1]
    u, v = np.floor(x).astype(int), np.floor(y).astype(int)
    assert u.min() >= 0 and v.min() >= 0
    assert u.max() + 1 < image.shape[1] and v.max() + 1 < image.shape[0]
    dx, dy = (x - u)[..., None], (y - v)[..., None]
    upper = (1 - dx) * image[v, u] + dx * image[v, u + 1]
    lower = (1 - dx) * image[v + 1, u] + dx * image[v + 1, u + 1]
    return np.rint((1 - dy) * upper + dy * lower).astype("u1")


def verify(path, xyz, colors):
    with path.open("rb") as stream:
        header = []
        for _ in range(32):
            header.append(stream.readline().decode("ascii").rstrip())
            if header[-1] == "end_header":
                break
        assert header[:2] == ["ply", "format binary_little_endian 1.0"]
        assert header[-1] == "end_header"
        data = stream.read()
    n = xyz.shape[0] * xyz.shape[1]
    assert f"element vertex {n}" in header
    assert len(data) == n * struct.calcsize("<fffBBB")
    # An independent struct reader checks every float and color component.
    rows = np.array(list(struct.iter_unpack("<fffBBB", data)))
    np.testing.assert_array_equal(rows[:, :3], xyz.reshape(n, 3))
    np.testing.assert_array_equal(rows[:, 3:], colors.reshape(n, 3))
    print(path.name, n, "vertices", path.stat().st_size, "bytes", digest(path))


def export(tag, name):
    inp = ROOT / f"motion_{tag}.npz"
    source = MODEL / f"{tag}_surface.npz"
    info_path = MODEL / f"{tag}_info.json"
    manifest = MODEL / ("CHECKSUMS" if tag == "e" else "CHECK_LOCAL")
    checks = {entry: value for value, entry in
              (row.split() for row in manifest.read_text().splitlines() if row.strip())}
    assert all(digest(p) == checks[p.name] for p in (source, info_path))
    info = json.loads(info_path.read_text())
    assert digest(inp) == info["sha256_input"]
    with np.load(source, allow_pickle=False) as field, np.load(inp, allow_pickle=False) as data:
        np.testing.assert_array_equal(field["frames"], data["frame_ids"])
        box = field["box"]
        np.testing.assert_array_equal(box, data["crop_xyxy"])
        index, = np.flatnonzero(field["frames"] == FRAME)
        assert index == field["cam"].item() == info["fixed_camera_index"]
        xyz = field["xyz"][index]
        h, w, channels = xyz.shape
        assert (h, w, channels) == (info["height"], info["width"], 3)
        assert np.isfinite(xyz).all() and np.all(xyz[..., 2] > 0)
        assert xyz.dtype == np.float32
        # The same half-pixel inverse transform must recover every ball query.
        extent = box[2:] - box[:2]
        model_h, model_w = data["video_rgb"].shape[1:3]
        model_shape = np.array([model_w, model_h])

        def native(uv):
            return box[:2] + ((model_shape - 1) * uv + 0.5) * extent / model_shape - 0.5

        np.testing.assert_allclose(native(data["quv"]), data["uv"], atol=1e-6, rtol=0)
        q, = np.flatnonzero(data["qi"] == index)
        ball = data["uv"][q]
        grid = np.stack(np.meshgrid(np.linspace(0, 1, w, dtype="f4"),
                                    np.linspace(0, 1, h, dtype="f4")), axis=-1)
        uv = native(grid)
        image = cv2.imread(str(ROOT.parent / "frames" / f"{FRAME:03d}.png"))[:, :, ::-1]
        x, y, r, b = box
        interpolation = cv2.INTER_AREA if min(extent) >= 256 else cv2.INTER_CUBIC
        resized = cv2.resize(image[y:b, x:r], (model_w, model_h), interpolation=interpolation)
        np.testing.assert_array_equal(resized, data["video_rgb"][index])
        colors = sample_rgb(image, uv)
    header = f"""ply
format binary_little_endian 1.0
comment OpenD4RT {info['model_variant']} {name} dense query grid
comment Source frame {FRAME}, clip index {index}, reference camera frame {FRAME}; zero-based
comment Raw camera XYZ: +X right, +Y down, +Z forward; crop-specific model units
comment Grid {w} x {h}, row-major, all queries; source crop xyxy [{x},{y},{r},{b}) pixels
comment RGB sampled from source at inverse-mapped model pixel centres, bilinear
comment Source ball query centre ({ball[0]:.6f}, {ball[1]:.6f}) pixels
element vertex {h*w}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
"""
    points = np.empty((h, w), dtype=DTYPE)
    points["xyz"], points["rgb"] = xyz, colors
    path = OUT / f"{name}_f{FRAME:03d}.ply"
    path.write_bytes(header.encode("ascii") + points.tobytes())
    verify(path, xyz, colors)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    export("e", "scene")
    export("s", "detail")
