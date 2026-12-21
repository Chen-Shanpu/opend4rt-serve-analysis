"""Check the decoded RGB evidence after removing the phone interface."""

import numpy as np, json
from pathlib import Path

D = Path(__file__).resolve().parent
frames = np.load(D / "crops.npz")
hand = json.loads((D / "hand/hand.json").read_text(encoding="utf8"))
m = np.load(D / "motion_e.npz")
assert np.array_equal(frames["ids"], m["frame_ids"])
imgs = dict(zip(frames["ids"], frames["rgb"]))


def rg(k):
    return imgs[k][:, :, :2].mean(-1)


def center(k):
    x, y = hand["observed"]["seeds"][str(k)]
    h = 6 if k < 102 else 8
    v, u = np.mgrid[y - h : y + h + 1, x - 6 : x + 7]
    weights = np.maximum(rg(k)[v - 214, u] - (240 if k < 102 else 175), 0.0)
    return np.array([np.average(a, weights=weights) for a in [u, v]])


used = [96, 98] + hand["flight"]["frame_ids"]
for k in used:
    point = center(k)
    np.testing.assert_allclose(
        point, hand["observed"]["centres"][str(k)], rtol=0, atol=1e-7
    )
    print(k, *np.round(point, 3))
ends = [691, 641, 614, 603, 610]
for sample, lim in zip(hand["samples"], ends):
    k = sample["frame"]
    x, y = center(k)
    a = round(x)
    col = np.arange(a - 3, a + 4)
    vals = rg(k)[: lim - 214, col]
    edge = lim - 1 - np.argmax(vals[::-1] > 93, axis=0)
    assert np.array_equal(edge, np.array(sample["columns_uv"])[:, 1])
    assert abs(np.median(edge) - y - sample["d_px"]) < 1e-6
print("Verified 13 centres and 5 lower-palm profiles.")
