"""Check the measured 3D endpoints against the white demo and replay TTR readings."""
import csv
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
V5 = ROOT / "TTR_endline_v5"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def replay():
    results = json.loads((ROOT / "Serve3D/analysis/predictions.json").read_text("utf-8"))
    cases = results["cases"]
    refs = {r["id"]: r for r in table(V5 / "reference.csv") if r["split"] == "TTR"}
    rows = table(ROOT / "demo/measurements.csv")
    observations = []
    for row in rows:
        case = row["ID"]
        k = cases[case]["id"]
        with np.load(V5 / "clouds" / f"{k}.npz", allow_pickle=False) as cloud:
            path = cloud["path"]
            np.testing.assert_allclose(path[[0, 50]], [cloud["release"], cloud["apex"]])
            dx, dy, dz = path[50] - path[0]
        with np.load(ROOT / "demo" / f"ball_{k}.npz", allow_pickle=False) as ball:
            np.testing.assert_allclose(ball["weights"].sum(axis=(0, 1)), 1, atol=1e-6)
        distance = math.hypot(dx, dy)
        angle = math.degrees(math.atan2(distance, dz))
        ttr = float(refs[k]["ttr"])
        difference = abs(angle - ttr)
        reported = [float(row[key]) for key in ("TossScope (°)", "TTR (°)", "绝对误差 (°)")]
        np.testing.assert_allclose([angle, ttr, difference], reported,
                                   rtol=0, atol=1e-6)
        np.testing.assert_allclose([dz * 100, distance * 100], [float(row["抛高 (cm)"]), float(row["水平位移 (cm)"])],
                                   rtol=0, atol=0.0001)
        observations.append((case, refs[k]["match_id"], angle, ttr, difference))
    if sorted(v[0] for v in observations) != ["C1", "C2", "C3", "C4", "M1", "M2"]:
        raise ValueError("Expected exactly the six fixed-camera cases.")
    return observations


if __name__ == "__main__":
    data = replay()
    print("Case   TossScope       TTR   |error|  (degrees)")
    for case, match, angle, ttr, difference in data:
        print(f"{case:4}   {angle:9.6f}    {ttr:6.2f}   {difference:.6f}")
    errors = [row[-1] for row in data]
    matches = {row[1] for row in data}
    print(f"{len(data)} serves, {len(matches)} matches, MAE {np.mean(errors):.6f}, max {max(errors):.6f}")

