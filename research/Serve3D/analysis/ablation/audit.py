"""Independently check V5 parity, masking and held-match isolation. Writes nothing."""
import sys
sys.dont_write_bytecode = True
from unittest.mock import patch
import numpy as np
import ablate as a


def verify():
    summary = a.rows(a.HERE / "summary.csv")
    detail = a.rows(a.HERE / "paired.csv")
    folds = a.rows(a.HERE / "folds.csv")
    ref = {r["id"]:r for r in a.rows(a.V5 / "reference.csv") if r["split"] == "TTR"}
    match = {k:r["match_id"] for k,r in ref.items()}
    assert len(detail) == len(a.METHODS) * len(a.IDS)
    assert len(folds) == len(a.METHODS) * 5
    assert len(summary) == len(a.METHODS) * 2
    saved = {r["id"]:r for r in a.rows(a.V5 / "comparison.csv")}
    max_difference = max(abs(float(r[key])-float(saved[r["id"]][old]))
                         for r in detail if r["method"]=="full"
                         for key,old in (("raw","v4"),("oof","v5")))
    assert max_difference < .001
    print("Full raw/OOF maximum difference from V5 (deg)", max_difference, flush=True)

    # Unused time cells and unused offsets may contain NaNs.
    for k in a.IDS:
        x,z,A,_,_ = a.load_case(k)
        for m,n in (("single",1), ("patch",9)):
            scrubbed = dict(z)
            ball = np.full_like(z["ball"], np.nan)
            i = np.arange(len(z["qi"]))
            ball[i,:n,z["qi"]] = z["ball"][i,:n,z["qi"]]
            scrubbed["ball"] = ball
            ref_track = a.same_time(x,z,A,m)
            masked = a.same_time(x,scrubbed,A,m)
            for key in ("points","depth_m","weights","spread_m"):
                assert np.isfinite(masked[key]).all()
                np.testing.assert_array_equal(masked[key],ref_track[key])
    print("Unused ball queries masked with NaN: 12/12 unchanged", flush=True)

    # Verify the 2-D controls have no data dependency on network archives,
    # and the held angle can be missing altogether when fitting parameters.
    allowed = {"palm4.json","contour.json",*(f"cases/{k}.json" for k in a.IDS)}
    def guarded(f):
        assert str(f) in allowed
        return a_original_read(f)
    a_original_read = a.read
    for m in a.METHODS:
        if m.startswith("mono"):
            with patch.object(a,"read",guarded), patch.object(a,"load_case",side_effect=AssertionError), \
                 patch.object(np,"load",side_effect=AssertionError):
                responses = {k:a.observe((k,m))[1] for k in a.IDS}
        else:
            responses = {k:a.observe((k,m))[1] for k in a.IDS}
        rows = {r["id"]:r for r in detail if r["method"] == m}
        assert set(rows) == set(a.IDS)
        tests = set()
        for fold in (f for f in folds if f["method"] == m):
            g = fold["held_match"]
            hold = [k for k in a.IDS if match[k]==g]
            assert tests.isdisjoint(hold) and hold == fold["test"].split()
            tests.update(hold)
            train = [k for k in a.IDS if k not in hold]
            # Neither holdout references nor holdout responses are available.
            _, params = a.fit_fold({k:responses[k] for k in train},
                                    {k:ref[k] for k in train},match,hold)
            assert train==fold["train"].split()
            for mode,val in params.items():
                col = "bracket_steps" if mode == "bracket_midpoint" else "transverse_steps"
                np.testing.assert_allclose(float(fold[col]),val,atol=1e-5)
            for k in hold:
                c = responses[k]
                offset = params.get(c.mode,0.)
                assert abs(c.shift(offset)-float(rows[k]["delta_steps"])) < 1e-5
                assert abs(c.base["angle"]-float(rows[k]["raw"])) < .001
                assert abs(c.angle(offset)-float(rows[k]["oof"])) < .001
        assert tests==set(a.IDS)
        for phase in ("raw","oof"):
            s, = [r for r in summary if r["method"]==m and r["phase"]==phase]
            err = {k: abs(float(r[phase])-float(ref[k]["ttr"])) for k,r in rows.items()}
            np.testing.assert_allclose(np.mean(list(err.values())),float(s["mae"]))
            np.testing.assert_allclose(max(err.values()),float(s["maximum"]))
            assert sum(v<1 for v in err.values()) == int(s["under_one"])
        print(m,"5/5 group-isolated folds OK",flush=True)


if __name__ == "__main__":
    verify()
