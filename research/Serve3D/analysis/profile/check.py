"""Read-only verification of the constrained fits, including 49 archived checks."""
import csv
import json
import sys
sys.dont_write_bytecode = True
import numpy as np
from sweep import CASES, HERE, V5, read
from toss import integrate


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    grid = table(HERE/"grid.csv")
    sums = table(HERE/"summary.csv")
    counts = table(HERE/"counts.csv")
    saved = json.loads((HERE/"projections.json").read_text("utf8"))
    assert len(grid)==len(saved["uv_pred"])
    reference = {(r["id"],float(r["dy_m_s"])):r for r in table(V5/"depth_profile.csv")}
    matched = []
    stats = dict(projection_px=0.,angle_deg=0.,archived_deg=0.,apex_speed=0.)
    for c,k in CASES.items():
        b = saved["base"][c]
        folder = {"Z5":"macao/","Z51":"macao/","D1":"domestic/"}.get(c,"")
        x = read(f"{folder}cases/{k}.json")
        K,R,T = (np.asarray(x[n]) for n in ("K","R","T"))
        records = [(r,u) for r,u in zip(grid,saved["uv_pred"]) if r["case"]==c]
        expected = np.unique(np.clip(b["tau0"]+np.arange(-2,3)*.25,b["lower"],b["upper"]))
        actual = sorted(set(float(r["tau"]) for r,_ in records if int(r["in_window"])))
        np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)
        all_times = sorted(set(float(r["tau"]) for r,_ in records))
        np.testing.assert_allclose(all_times,np.unique(np.r_[expected,b["lower"],b["upper"]]))
        assert len(records)==37*len(all_times)
        for tau in all_times:
            dvs = sorted(float(r["dv"]) for r,_ in records if float(r["tau"])==tau)
            np.testing.assert_allclose(dvs,np.arange(-18,19)*.025,atol=1e-12)
        for r,u in records:
            assert r["id"] == k
            if r["ok"]=="0":
                assert r["error"] and u is None and r["accepted"]=="0"
                continue
            q = {key:float(v) for key,v in r.items() if key not in ("case","id","error")}
            assert abs(q["vy"]-b["vy0"]-q["dv"]) < 1e-10
            assert abs(q["tau"]-b["tau0"]-q["dt"]) < 1e-10
            def vec(key):
                return np.array([q[key+j] for j in "xyz"])
            origin = vec("release_")
            delta = vec("apex_")-origin
            theta = np.degrees(np.arctan2(np.hypot(*delta[:2]),delta[2]))
            stats["angle_deg"]=max(stats["angle_deg"],abs(theta-q["theta"]))
            steps = np.asarray(x["times"])-x["times"][0]
            t = (np.r_[steps,q["apex_step"]]-q["tau"])/q["hz"]
            disp,velocity = integrate(t,vec("v"),.13)
            stats["apex_speed"]=max(stats["apex_speed"],abs(velocity[-1,2]))
            pos = origin+disp
            assert np.max(np.abs(vec("apex_")-pos[-1]))<1e-9
            assert np.max(np.abs(vec("last_")-pos[-2]))<1e-9
            raw = (pos[:-1]@R.T+T)@K.T
            proj = raw[:,:2]/raw[:,2:]
            stats["projection_px"]=max(stats["projection_px"],np.max(abs(proj-u)))
            d = np.linalg.norm(proj-b["uv"])/np.sqrt(len(proj))
            err = np.linalg.norm(proj-x["uv"])/np.sqrt(len(proj))
            assert abs(d-q["dist_px"])<1e-9 and abs(err-q["rms_px"])<1e-9
            assert int(d <= .30)==q["accepted"]
            assert (int((q["theta"]<30<q["theta0"]) or (q["theta0"]<30<q["theta"]))
                    ==q["opposite"])
            assert abs(q["cost"]-q["cost0"]-q["dcost"])<1e-9
            key = (k,q["dv"])
            if q["dt"]==0 and key in reference:
                old = reference[key]
                err = abs(q["theta"]-float(old["angle"]))
                stats["archived_deg"]=max(stats["archived_deg"],err)
                assert abs(q["dcost"]-float(old["objective_change"]))<1e-5
                matched.append(key)
    assert sorted(matched)==sorted(reference)
    assert stats["archived_deg"]<.001 and stats["projection_px"]<1e-8
    assert stats["apex_speed"]<1e-8 and stats["angle_deg"]<1e-8
    assert len(sums)==9*3*3 and len(counts)==18
    for s in sums:
        items = [r for r in grid if r["case"]==s["case"] and abs(float(r["dv"]))<=float(s["limit"])]
        if s["mode"]=="fixed":
            items = [r for r in items if float(r["dt"])==0]
        elif s["mode"]=="joint":
            items = [r for r in items if r["in_window"]=="1"]
        good = [r for r in items if r["accepted"]=="1"]
        other = [r for r in good if r["opposite"]=="1"]
        assert len(items)==int(s["attempted"]) and len(good)==int(s["n"])
        assert len(other)==int(s["n_cross"]) and bool(other)==bool(int(s["cross"]))
        assert min(float(r["theta"]) for r in good)==float(s["lo"])
        assert max(float(r["theta"]) for r in good)==float(s["hi"])
        if other:
            assert min(abs(float(r["dv"])) for r in other)==float(s["min_abs_dv"])
            assert min(float(r["dist_px"]) for r in other)==float(s["min_dist_px"])
    for g in counts:
        relevant=[r for r in sums if r["limit"]==g["limit"] and r["mode"]==g["mode"]
                  and (g["group"]!="six" or r["case"][0] in "CM")]
        assert int(g["cross"])==sum(int(r["cross"]) for r in relevant)
        assert int(g["attempted"])==sum(int(r["attempted"]) for r in relevant)
        assert int(g["accepted"])==sum(int(r["n"]) for r in relevant)
    print(len(grid),"trials,",len(matched),"archived checks,",len(sums),"summaries")
    print("Max discrepancies",stats)


if __name__=="__main__":
    main()
