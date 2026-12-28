"""Paired, match-disjoint refits using a read-only V5 archive. CPU only."""
from __future__ import annotations
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
V5 = HERE.parents[2] / "TTR_endline_v5"
sys.path.insert(0, str(V5))

import align4
import flight4
import hand4
import timing
from reconstruct import IDS, load_case, read
from run import score

METHODS = ("full", "single", "patch", "no_depth", "mono", "mono_edge")
assert timing.MAIN == "quality_steps"
assert len(IDS) == 6


def same_time(x, z, A, method):
    """Restrict even the confidence median to retained ball observations."""
    q = z["qi"]
    n = 1 if method == "single" else 9
    assert z["ball"].shape[1] == 9 and np.all(z["offsets"][0] == 0)
    diag = z["ball"][np.arange(len(q)), :n, q, :]
    # align4 requires a rectangular tensor. Repeat each retained row uniformly
    # so the median is the diagonal median. Its mode mask drops ALL off-diagonal
    # cells before aggregation; no cross-time prediction is read.
    b = np.broadcast_to(diag[:, :, None, :], (len(q), n, len(z["frames"]), 7))
    z0 = dict(qi=q, ball=b, offsets=z["offsets"][:n], radius_px=z["radius_px"])
    r = align4.tracks(x, z0, A, mode=method)
    np.testing.assert_array_equal(r["off_frame_weight"], 0)
    np.testing.assert_allclose(r["src_weights"], np.eye(len(q)), atol=1e-12)
    if n == 1:
        np.testing.assert_allclose(r["depth_m"], r["raw_single_m"] + r["offset_front_m"])
    return r


def image_onset(k, origin, plane, fallback):
    """V5 transverse opening test on measured rays at nominal serving range."""
    detail = read("contour.json")[k]["detail"]
    if detail:
        uv = [[r["cap_uv"], [r["edge_anchor"][0], r["edge_y"]]] for r in detail]
        t = np.asarray([r["step"] for r in detail], float)
    else:
        paired = [r for r in read("palm4.json")[k] if r.get("ball") is not None]
        uv = [[r["ball"], r["palm"]] for r in paired]
        t = np.asarray([r["step"] for r in paired], float)
    if (t < 0).sum() < 2 or len(t) < 5 or (t > 0).sum() < 1:
        return fallback
    e, _ = plane(uv)
    sight = e.mean(1) - origin
    sight /= np.linalg.norm(sight, axis=1, keepdims=True)
    up = np.array([0., 0., 1.]) - sight * sight[:, 2:]
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    gap = np.sum((e[:, 0] - e[:, 1]) * up, axis=1)
    chk = hand4._fit(t, gap[:, None])
    short = hand4._fit(t[:-1], gap[:-1, None])
    overlap = max(chk["profile"][0], short["profile"][0]) <= min(
        chk["profile"][1], short["profile"][1])
    valid = (not chk["endpoint"] and not short["endpoint"] and chk["slope"][0] > 0
             and chk["rms_m"] < .012 and chk["rms_m"] * 4 < gap[-1] - gap[0]
             and overlap and abs(short["step"] - chk["step"]) < 1.)
    if valid:
        return dict(decision=dict(step=chk["step"], mode="image_transverse"))
    return fallback


def mono(k, edge):
    """No network outputs: use annotated rays, contact bracket and table camera."""
    x = read(f"cases/{k}.json")
    K, R, T = (np.asarray(x[v], float) for v in ("K", "R", "T"))
    origin = -T @ R
    y = 1.52 if x["server_end"] == "far" else -1.52

    def plane(uv):
        directions = align4.ray(uv, K) @ R
        d = (y - origin[1]) / directions[..., 1]
        assert np.all(d > 0)
        return origin + directions * d[..., None], d

    points, d = plane(x["uv"])
    # Noise fields are API placeholders: the radial residual is disabled.
    # Only ray direction and transverse scale |X-C| * 0.30 / f enter fit3.
    A = SimpleNamespace(K=K, R=R, T=T, axial=1., s=1., noise=0., field_error=0.)
    r = dict(points=points, depth_m=d, spread_m=np.zeros_like(d))
    t = float(x["release_step"] - x["times"][0])
    assert np.isclose(t, -0.5 * x["contact_span"])
    h = dict(decision=dict(step=t, mode="bracket_midpoint"))
    if edge:
        h = image_onset(k, origin, plane, h)
    return x, A, h, r


def case(k, method):
    if method.startswith("mono"):
        return mono(k, method == "mono_edge")
    x, z, A, h, r = load_case(k)
    if method in ("single", "patch"):
        r = same_time(x, z, A, method)
    return x, A, h, r


def observe(job):
    k, method = job
    x, A, h, r = case(k, method)
    with solver(method):
        response = timing.observe(x, A, h, r)
    return (method, k), response


def solver(method):
    # Both the response grid AND the final refit use the selected objective.
    return patch.object(timing, "fit3", partial(
        flight4.fit3, use_depth=method not in ("no_depth", "mono", "mono_edge")))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, data):
    with (HERE / path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)


def fit_fold(obs, ref, match, test):
    dev = [k for k in IDS if k not in test]
    assert set(match[k] for k in dev).isdisjoint(match[k] for k in test)
    # No test response, angle or calibration parameter enters this optimizer.
    train_obs = {k: obs[k] for k in dev}
    train_y = {k: float(ref[k]["ttr"]) for k in dev}
    train_matches = {k: match[k] for k in dev}
    params = timing.train(train_obs, train_y, train_matches, timing.MAIN)
    return dev, params


def evaluate(method, obs, ref, match):
    folds, predictions = [], {}
    for g in sorted(set(match.values())):
        test = [k for k in IDS if match[k] == g]
        dev, params = fit_fold(obs, ref, match, test)
        folds.append(dict(method=method, held_match=g, train=" ".join(dev),
                          test=" ".join(test), bracket_steps=params.get("bracket_midpoint"),
                          transverse_steps=params.get("cloud_transverse", params.get("image_transverse"))))
        for k in test:
            x, A, h, r = case(k, method)
            c = obs[k]
            with solver(method):
                out, dt = timing.predict(x, A, h, r, params, c)
            interp = c.angle(params.get(c.mode, 0.0), timing.MAIN)
            assert abs(interp - out["angle"]) < .001
            assert k not in predictions
            predictions[k] = dict(
                method=method, id=k, match=g, mode=c.mode,
                observed_step=c.t, quality=c.scale, delta_steps=dt,
                raw_px=c.base["uv_rms_px"], oof_px=out["uv_rms_px"],
                raw=c.base["angle"], oof=out["angle"])
    assert set(predictions) == set(IDS)
    return folds, predictions


def run(workers, mono_only):
    methods = ("mono", "mono_edge") if mono_only else METHODS
    jobs = [(k, m) for m in methods for k in IDS]
    # Build all response curves before loading any angle labels.
    if workers == 1:
        responses = dict(map(observe, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            responses = dict(pool.map(observe, jobs))
    ref = {r["id"]: r for r in rows(V5 / "reference.csv") if r["split"] == "TTR"}
    assert set(ref) == set(IDS)
    match = {k: r["match_id"] for k, r in ref.items()}
    assert len(set(match.values())) == 5 and match["I11"] == match["I13"]
    folds, results = [], {}
    for m in methods:
        table, results[m] = evaluate(m, {k: responses[m, k] for k in IDS}, ref, match)
        folds.extend(table)
    # Score and compare with the archive only after predicting all held matches.
    y = {k: float(ref[k]["ttr"]) for k in IDS}
    detail, summary = [], []
    for m in methods:
        for k in IDS:
            r = results[m][k]
            detail.append(dict(**r, ttr=y[k], raw_abs=abs(r["raw"] - y[k]),
                               oof_abs=abs(r["oof"] - y[k])))
        for phase in ("raw", "oof"):
            stats = score({k: results[m][k][phase] for k in IDS}, y, match)
            summary.append(dict(method=m, phase=phase, **stats))
            print(m, phase, "MAE %.6f Max %.6f" % (stats["mae"], stats["maximum"]), flush=True)
    if mono_only:
        return
    archive = {r["id"]: r for r in rows(V5 / "comparison.csv")}
    for k in IDS:
        for field, old in (("raw", "v4"), ("oof", "v5")):
            assert abs(results["full"][k][field] - float(archive[k][old])) < .001
    for phase, expected in (("raw", 1.271), ("oof", .577)):
        s = next(s for s in summary if s["method"] == "full" and s["phase"] == phase)
        assert round(s["mae"], 3) == expected
    write("summary.csv", summary)
    write("paired.csv", detail)
    write("folds.csv", folds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--mono-only", action="store_true", help="No model files needed; print only")
    args = p.parse_args()
    run(args.workers, args.mono_only)
