"""Refit at fixed initial Y velocity and onset time. CPU only, no angle labels."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
V5 = HERE.parents[2] / "TTR_endline_v5"
sys.path.insert(0, str(V5))
import flight4
from align4 import Align, tracks
from reconstruct import read, digest
from timing import HALF, SIGMA

CASES = {
    "C1": "605123610", "C2": "603250915", "C3": "602895134",
    "C4": "603353676", "M1": "I11", "M2": "I13",
    "Z5": "M01", "Z51": "M01", "D1": "605498321",
}
LIMITS = (.15, .30, .45)
CUT = .30
MODES = ("fixed", "joint", "support")
GRID = tuple(i/40. for i in range(-18,19))
OFFSETS = (-.5, -.25, 0., .25, .5)


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def rms(delta):
    return float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))


@lru_cache(None)
def load(label):
    k = CASES[label]
    folder = "macao/" if label.startswith("Z") else "domestic/" if label=="D1" else ""
    x = read(f"{folder}cases/{k}.json")
    fp = V5 / f"{folder}raw/{k}.npz"
    require(digest(fp) == read(f"{folder}raw/{k}.json")["result_hash"], "query hash")
    with np.load(fp) as d:
        z = dict(d)
    np.testing.assert_array_equal(z["frames"][z["qi"]], x["frames"])
    A = Align(x,z)
    r = tracks(x,z,A)
    noise = SIGMA
    if folder:
        pred = read(f"{folder}{k}_prediction.json")
        t_obs = float(pred["step"])
        target = pred["flight"]
        if label == "Z51":
            final = read("macao/result.json")
            noise = float(final["noise_px"])
            target = final["flight"]
    else:
        src = read(f"tracks/{k}.json")
        t_obs = float(src["observed_release"]["decision"]["step"])
        target = src["flight"]
    tau0 = float(target["release_step"])
    # Recompute the unconstrained point solution once for each configuration.
    b = flight4.fit3(x,r,A,tau0,noise_px=noise)
    for field in ("release","velocity","apex","uv_pred","angle","cost"):
        np.testing.assert_allclose(b[field],target[field],atol=1e-4,rtol=1e-6)
    halfspan = HALF * float(x["contact_span"])
    lower = t_obs-halfspan
    upper = min(0., t_obs+halfspan)
    require(lower-1e-10 <= tau0 <= upper+1e-10,"onset outside support")
    base = dict(case=label,id=k,observed=t_obs,tau0=tau0,lower=lower,upper=upper,
                theta0=b["angle"],vy0=b["velocity"][1],noise_px=noise,
                rms0_px=b["uv_rms_px"],cost0=b["cost"],hz0=b["hz"],
                release=b["release"].tolist(),apex=b["apex"].tolist(),
                last=b["fitted"][-1].tolist(),uv=b["uv_pred"].tolist(),
                uv_obs=x["uv"],frames=x["frames"])
    return x,r,A,base


def times(b):
    pivot,lo,hi = b["tau0"],b["lower"],b["upper"]
    window = sorted(set(float(np.clip(pivot+d,lo,hi)) for d in OFFSETS))
    # Keep the nominal value exact; coalesce floating-point endpoint duplicates.
    values = [pivot]
    for v in window + [lo,hi]:
        if not any(abs(v-w)<1e-10 for w in values):
            values.append(v)
    return [(t,int(any(abs(v-t)<1e-10 for v in window))) for t in sorted(values)]


def constrained(x,r,A,t,vy,sigma):
    def solve(fun,init,bounds,**opts):
        sel = np.arange(8) != 4
        def expand(q):
            return np.insert(q,4,vy)
        require(bounds[0][4] < vy < bounds[1][4],"fixed vy outside bounds")
        result = least_squares(lambda q:fun(expand(q)),init[sel],
                               bounds=tuple(np.asarray(z)[sel] for z in bounds),**opts)
        result.x = expand(result.x)
        return result
    with patch.object(flight4, "least_squares", solve):
        return flight4.fit3(x,r,A,t,noise_px=sigma)


def trial(job):
    label,t,win,dv = job
    x,r,A,b = load(label)
    v = b["vy0"] + dv
    row = dict(case=label,id=b["id"],dv=dv,dt=t-b["tau0"],vy=v,tau=t,
               theta=None,theta0=b["theta0"],dist_px=None,rms_px=None,dcost=None,
               cost=None,opposite=None,ok=0,error="",in_window=win,accepted=0,
               tau0=b["tau0"],vy0=b["vy0"],noise_px=b["noise_px"],
               rms0_px=b["rms0_px"],cost0=b["cost0"],hz=None,
               bias_m=None,apex_step=None,vx=None,vz=None)
    for name in ("release","apex","last"):
        row.update({f"{name}_{axis}":None for axis in "xyz"})
    try:
        s = constrained(x,r,A,t,v,b["noise_px"])
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row, None
    angle = float(s["angle"])
    dist = rms(s["uv_pred"] - b["uv"])
    require(np.all(np.isfinite([angle,dist,s["cost"],s["uv_rms_px"]])),"nonfinite solution")
    row.update(theta=angle,dist_px=dist,rms_px=s["uv_rms_px"],dcost=s["cost"]-b["cost0"],
               cost=s["cost"],opposite=int((angle-30)*(b["theta0"]-30)<0),
               ok=1,accepted=int(dist<=CUT),hz=s["hz"],bias_m=s["bias_m"],
               apex_step=s["apex_step"],vx=s["velocity"][0],vz=s["velocity"][2])
    for name,p in (("release",s["release"]),("apex",s["apex"]),("last",s["fitted"][-1])):
        row.update({f"{name}_{axis}":a for axis,a in zip("xyz",p)})
    if dv==0 and t==b["tau0"]:
        require(abs(angle-b["theta0"])<.001 and dist<.001,"origin parity")
    return row, s["uv_pred"].tolist()


def in_mode(r,mode):
    return r["dt"]==0 if mode=="fixed" else bool(r["in_window"]) if mode=="joint" else True


def summary(rows,mode,limit):
    test = [r for r in rows if abs(r["dv"])<=limit and in_mode(r,mode)]
    good = [r for r in test if r["accepted"]]
    lo,hi = min(good,key=lambda r:r["theta"]),max(good,key=lambda r:r["theta"])
    crossing = [r for r in good if r["opposite"]]
    mv = min(crossing,key=lambda r:(abs(r["dv"]),abs(r["dt"]),r["dist_px"]),default={})
    md = min(crossing,key=lambda r:(r["dist_px"],abs(r["dv"]),abs(r["dt"])),default={})
    b = test[0]
    return dict(case=b["case"],id=b["id"],mode=mode,limit=limit,theta0=b["theta0"],
                lo=lo["theta"],hi=hi["theta"],cross=int(bool(crossing)),n=len(good),
                min_abs_dv=abs(mv["dv"]) if mv else None,min_dist_px=md.get("dist_px"),
                attempted=len(test),failed=sum(not r["ok"] for r in test),n_cross=len(crossing),
                dv_min=mv.get("dv"),dt_min=mv.get("dt"),theta_min=mv.get("theta"),
                dist_at_min_dv=mv.get("dist_px"),dcost_at_min_dv=mv.get("dcost"),
                dv_at_min_dist=md.get("dv"),dt_at_min_dist=md.get("dt"),
                theta_at_min_dist=md.get("theta"),dcost_at_min_dist=md.get("dcost"),
                dv_lo=lo["dv"],dt_lo=lo["dt"],dv_hi=hi["dv"],dt_hi=hi["dt"])


def save(file,rows):
    with (HERE / file).open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def report(out):
    plain,uv = zip(*out)
    labels = list(dict.fromkeys(r["case"] for r in plain))
    res = [summary([r for r in plain if r["case"]==label],mode,lim)
           for label in labels for mode in MODES for lim in LIMITS]
    save("grid.csv",plain)
    save("summary.csv",res)
    counts = []
    for m in MODES:
        for limit in LIMITS:
            for group,subset in (("six",labels[:6]),("all_configurations",labels)):
                steps = [s for s in res if s["case"] in subset and s["mode"]==m and s["limit"]==limit]
                hits = [s["case"] for s in steps if s["cross"]]
                candidates = [r for r in plain if r["case"] in subset and in_mode(r,m)
                              and abs(r["dv"])<=limit]
                counts.append(dict(group=group,mode=m,limit=limit,cross=len(hits),
                                   configurations=len(subset),cases=" ".join(hits),
                                   attempted=len(candidates),failed=sum(1-r["ok"] for r in candidates),
                                   accepted=sum(r["accepted"] for r in candidates),
                                   max_dist_px=max(r["dist_px"] for r in candidates if r["ok"])))
    save("counts.csv",counts)
    # Predicted 2-D arrays align one-to-one with data rows of grid.csv.
    d = dict(cut_px=CUT,base={label:load(label)[3] for label in labels},uv_pred=uv)
    (HERE/"projections.json").write_text(json.dumps(d,allow_nan=False,separators=(",",":")),"utf8")
    print(len(plain),"trials,",sum(1-r["ok"] for r in plain),"failed",flush=True)
    for m in MODES:
        for lim in LIMITS:
            hits = [s["case"] for s in res if s["mode"]==m and s["limit"]==lim and s["cross"]]
            print(m,lim," ".join(hits),flush=True)


def main(workers):
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in (list(CASES)[:6],list(CASES)[6:]):
            jobs = [(k,t,w,dv) for k in group for t,w in times(load(k)[3]) for dv in GRID]
            results.extend(pool.map(trial,jobs,chunksize=12))
    report(results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=5)
    main(p.parse_args().workers)
