"""Independent nominal-orbit mesh audit. No timing refits or official readings."""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

sys.dont_write_bytecode = True
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

import sweep
from sweep import CASES, HERE, constrained, load, rms, save
from toss import integrate

PRIMARY = tuple(CASES)[:6]
MODES = ("fixed","half","full")
EPS = (0.,.003,.01,.03,.10,.30)
BUDGET = .30
SCOPE = HERE.parent / "scope"


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def ode(time,y):
    v = y[3:]
    return np.r_[v, np.array([0.,0.,-9.80665])-.13*np.linalg.norm(v)*v]


def apex(time,y):
    return y[5]


apex.terminal = True
apex.direction = -1


def chord(d):
    return np.degrees(np.arctan2(np.hypot(d[...,0],d[...,1]),d[...,2]))


def check_orbit(sol, b):
    # Backward to earliest admissible time, forward until the apex event.
    tau = b["tau0"]
    low,high = b["lower"]-tau,b["upper"]-tau
    h = sol["hz"]
    hh = [max(-.5,low),min(.5,high)]
    u = np.unique(np.r_[np.linspace(low,high,101),hh,0.])
    t = u/h
    y = np.r_[np.zeros(3),sol["velocity"]]
    opts = dict(method="DOP853",atol=1e-14,rtol=1e-12,dense_output=True)
    left = solve_ivp(ode,(0,t[0]),y,**opts)
    right = solve_ivp(ode,(0,1.),y,events=apex,**opts)
    assert left.success and right.success and len(right.t_events[0])==1
    assert right.t_events[0][0] > t[-1]
    top = right.y_events[0][0,:3]
    p = np.empty((len(u),6))
    p[t<=0] = left.sol(t[t<=0]).T
    p[t>0] = right.sol(t[t>0]).T
    ch = top-p[:,:3]
    angle = chord(ch)
    horizontal = np.linalg.norm(ch[:,:2],axis=1)
    slope = ((horizontal*p[:,5]-ch[:,2]*np.sum(ch[:,:2]*p[:,3:5],axis=1)/horizontal)
             / (horizontal**2+ch[:,2]**2))
    assert np.all(slope>0) and np.all(p[:,5]>0)
    ref = integrate(t,sol["velocity"],.13)[0]
    cached_peak = sol["apex"]-sol["release"]
    reference = chord(cached_peak-ref)
    dtheta = np.abs(reference-angle)
    dpos = np.linalg.norm(ref-p[:,:3],axis=1)
    def at(s):
        return angle[np.flatnonzero(u==s)[0]]
    return dict(lo=angle[0],theta=at(0.),hi=angle[-1],lo_half=at(hh[0]),hi_half=at(hh[1]),
                min_slope_deg_step=np.degrees(slope.min())/h,
                endpoint_diff_deg=max(dtheta[0],dtheta[-1]),
                angle_diff_deg=dtheta.max(),start_diff_m=dpos.max(),
                apex_diff_m=np.linalg.norm(top-cached_peak),early_vy=p[0,4],late_vy=p[-1,4])


def run_one(job):
    c,dv = job
    x,r,A,b = load(c)
    sol = constrained(x,r,A,b["tau0"],b["vy0"]+dv,b["noise_px"])
    timing = check_orbit(sol,b)
    base = dict(case=c,dv=dv,vy=sol["velocity"][1],hz=sol["hz"],
                D=rms(sol["uv_pred"]-b["uv"]),dcost=sol["cost"]-b["cost0"])
    return dict(**base,**timing)


def envelope(rows,mode):
    a,b = {"full":("lo","hi"),"half":("lo_half","hi_half"),"fixed":("theta","theta")}[mode]
    left = min(rows,key=lambda q:q[a])
    right = max(rows,key=lambda q:q[b])
    return left[a],right[b],left["dv"],right["dv"]


def cross(x,y):
    return int(x<=30<y)


def bounded_m1(rows):
    # Bracket *every* sampled local minimum as well as both domain endpoints.
    local = [(left["dv"],right["dv"]) for left,r,right in zip(rows,rows[1:],rows[2:])
             if left["lo"]>=r["lo"]<=right["lo"]]
    candidates = [rows[0], rows[-1],min(rows,key=lambda q:q["lo"])]
    for bounds in local+[(-BUDGET,BUDGET)]:
        fit = minimize_scalar(lambda v: run_one(("M1",v))["lo"],bounds=bounds,
                              method="bounded",options={"xatol":1e-7})
        assert fit.success
        candidates.append(run_one(("M1",fit.x)))
    best = min(candidates,key=lambda q:q["lo"])
    print("M1 local brackets",local,"continuous minimum",best["lo"],"at",best["dv"])
    # A tighter central-difference inner solve checks the stopping tolerance
    # sensitivity near this very flat minimum. Keep this diagnostic separate.
    records = [dict(method=("endpoint" if i<2 else "dense" if i==2 else
                            "local" if i<len(candidates)-1 else "full_domain"), **item)
               for i,item in enumerate(candidates)]
    ls = sweep.least_squares
    def precise(*args,**kwargs):
        kwargs.update(jac="3-point",ftol=1e-13,xtol=1e-13,gtol=1e-13)
        return ls(*args,**kwargs)
    with patch.object(sweep,"least_squares",precise):
        for bounds in local:
            alt = minimize_scalar(lambda v:run_one(("M1",v))["lo"],method="bounded",bounds=bounds,
                                  options={"xatol":1e-8})
            assert alt.success
            print("Tight central-difference minimum",alt.fun,"at",alt.x)
            records.append(dict(method="central_check",**run_one(("M1",alt.x))))
    save("mesh_m1.csv",records)
    return best


def compare(rows):
    # Compare the orbit transport approximation with a different optimization
    # in which the same numeric Y-velocity is constrained at each shifted onset.
    old = read_csv(HERE/"summary.csv")
    refit = {s["case"]:s for s in old if s["mode"]=="support" and float(s["limit"])==BUDGET}
    coarse_summary = SCOPE/"envelopes.csv"
    control = {}
    if coarse_summary.is_file():
        for s in read_csv(coarse_summary):
            if s["case"] in PRIMARY and float(s["budget"])==BUDGET:
                control[s["case"],s["mode"],float(s["epsilon"])] = s
    summary = []
    for c in PRIMARY:
        fine = [r for r in rows if r["case"]==c]
        coarse = fine[::10]
        assert len(fine)==241 and len(coarse)==25
        for eps in EPS:
            for mode in MODES:
                pools = [[r for r in source if r["D"]<=eps+1e-7] for source in (coarse,fine)]
                a,b,vla,vha = envelope(pools[0],mode)
                x,y,vlx,vhx = envelope(pools[1],mode)
                ref = control.get((c,mode,eps))
                if ref:
                    np.testing.assert_allclose([a,b],[float(ref["lo"]),float(ref["hi"])],
                                               rtol=0,atol=1e-7)
                    assert int(ref["cross"])==cross(a,b)
                row = dict(case=c,mode=mode,budget=BUDGET,epsilon=eps,n025=len(pools[0]),
                           n0025=len(pools[1]),lo025=a,hi025=b,lo0025=x,hi0025=y,dlo=x-a,dhi=y-b,
                           max_diff=max(abs(x-a),abs(y-b)),cross025=cross(a,b),cross0025=cross(x,y),
                           dv_lo025=vla,dv_hi025=vha,dv_lo0025=vlx,dv_hi0025=vhx,
                           refit_lo=None,refit_hi=None,refit_cross=None,refit_vs025=None)
                if mode=="full" and eps==.30:
                    l,h = float(refit[c]["lo"]),float(refit[c]["hi"])
                    row.update(refit_lo=l,refit_hi=h,refit_cross=cross(l,h),
                               refit_vs025=max(abs(l-a),abs(h-b)))
                summary.append(row)
    save("mesh.csv",summary)
    for eps in EPS:
        for mode in MODES:
            subset = [r for r in summary if r["epsilon"]==eps and r["mode"]==mode]
            changed = [r["case"] for r in subset if r["cross025"]!=r["cross0025"]]
            if eps==.30 or changed:
                print(mode,eps,"maximum difference",max(r["max_diff"] for r in subset),
                      "crossings",sum(r["cross025"] for r in subset),
                      sum(r["cross0025"] for r in subset),"changed",changed)
    print("Maximum re-fit endpoint difference",max(r["refit_vs025"] or 0 for r in summary))
    print("Coarse envelope controls checked",len(control))


def main(workers):
    jobs = [(c,j/400.) for c in PRIMARY for j in range(-120,121)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_one,jobs,chunksize=9))
    assert len(rows)==1446
    save("mesh_grid.csv",rows)
    print("Maximum D",max(r["D"] for r in rows),"min derivative",
          min(r["min_slope_deg_step"] for r in rows))
    for k in ("angle_diff_deg","endpoint_diff_deg","start_diff_m","apex_diff_m"):
        print("Max",k,max(r[k] for r in rows))
    compare(rows)
    best = bounded_m1([r for r in rows if r["case"]=="M1"])
    assert best["D"]<=.30


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=5)
    main(p.parse_args().workers)
