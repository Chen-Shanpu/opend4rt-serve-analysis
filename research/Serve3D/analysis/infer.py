"""TossScope inference from V5 query arrays and calibrated timing. CPU only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "TTR_endline_v5"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / "profile"))
from align4 import Align, tracks
from flight4 import fit3
from infer4 import digest, read
from sweep import CASES, constrained
from timing import HALF, SIGMA
from toss import integrate

VELOCITY_STEP = .025
DISTANCE_LIMIT = .30
THRESHOLD = 30.


def inputs(case):
    """Read observations and timing metadata, never reference angles or profile tables."""
    k = CASES[case]
    folder = "macao/" if case.startswith("Z") else "domestic/" if case=="D1" else ""
    x = read(f"{folder}cases/{k}.json")
    path = ROOT / f"{folder}raw/{k}.npz"
    if digest(path) != read(f"{folder}raw/{k}.json")["result_hash"]:
        raise ValueError(f"{case}: query hash mismatch")
    with np.load(path,allow_pickle=False) as npz:
        z = dict(npz)
    np.testing.assert_array_equal(z["frames"][z["qi"]],x["frames"])
    A = Align(x,z)
    r = tracks(x,z,A)
    noise = SIGMA
    if folder:
        record = read(f"{folder}{k}_prediction.json")
        onset,delta = record["step"],record["delta"]
        if case=="Z51":
            with np.load(ROOT/"macao/held.npz",allow_pickle=False) as held:
                noise = max(SIGMA,float(np.sqrt(np.mean(held["first_stage_errors"]**2))))
    else:
        record = read(f"tracks/{k}.json")
        onset = record["observed_release"]["decision"]["step"]
        delta = record["calibration"]["delta"]
    tau = onset+delta
    margin = HALF * x["contact_span"]
    support = [onset-margin,min(0.,onset+margin)]
    if not support[0] <= tau <= support[1]:
        raise ValueError(f"{case}: nominal release outside the legal support")
    return x,r,A,tau,support,noise


def endpoint(sol, ref, tau, step, dv, D):
    """Change only the start of the chord. All observed exposure positions stay fixed."""
    dt = (step-tau)/sol["hz"]
    displacement,velocity = integrate([dt],sol["velocity"],.13)
    if velocity[0,2]<=0:
        raise ValueError("Onset must precede the apex")
    start = sol["release"]+displacement[0]
    chord = sol["apex"]-start
    theta = np.degrees(np.arctan2(np.linalg.norm(chord[:2]),chord[2]))
    return dict(theta_deg=theta,dv_m_s=dv,vy_at_nominal_m_s=sol["velocity"][1],
                step=step,dt_steps=step-tau,dt_ms=1000*dt,hz=sol["hz"],
                release_m=start.tolist(),apex_m=sol["apex"].tolist(),
                release_velocity_m_s=velocity[0].tolist(),
                distance_px=D,reprojection_rms_px=sol["uv_rms_px"],
                objective_change_at_nominal=sol["cost"]-ref["cost"])


def interval(pool):
    left = min(pool,key=lambda p:p["theta_deg"])
    right = max(pool,key=lambda p:p["theta_deg"])
    lo,hi = left["theta_deg"],right["theta_deg"]
    return dict(lo_deg=lo,hi_deg=hi,cross=bool(lo<=THRESHOLD<hi),low=left,high=right)


def predict(case):
    x,r,A,tau,support,noise = inputs(case)
    base = fit3(x,r,A,tau,noise_px=noise)
    nominal = endpoint(base,base,tau,tau,0.,0.)
    T = interval([endpoint(base,base,tau,t,0.,0.) for t in support])
    velocities, joint = [], []
    for j in range(-12,13):
        dv = j/40.
        sol = base if j==0 else constrained(x,r,A,tau,base["velocity"][1]+dv,noise)
        diff = sol["uv_pred"]-base["uv_pred"]
        distance = float(np.sqrt(np.mean(np.sum(diff**2,axis=1))))
        if distance > DISTANCE_LIMIT:
            continue
        velocities.append(endpoint(sol,base,tau,tau,dv,distance))
        joint.extend(endpoint(sol,base,tau,t,dv,distance) for t in support)
    V,J = interval(velocities),interval(joint)
    if T["cross"] and V["cross"]:
        reason = "either_alone"
    elif T["cross"]:
        reason = "time_only"
    elif V["cross"]:
        reason = "velocity_only"
    elif J["cross"]:
        reason = "joint_only"
    else:
        reason = "no_crossing"
    critical = None
    if T["cross"]:
        critical = brentq(lambda t:endpoint(base,base,tau,t,0.,0.)["theta_deg"]-THRESHOLD,
                          *support)
        critical = (critical-tau)*1000/base["hz"]
    return dict(id=CASES[case],nominal_step=tau,support_steps=support,noise_px=noise,
                accepted=len(velocities),nominal=nominal,T=T,V=V,J=J,
                crossing_type=reason,critical_time_ms=critical)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cases = p.add_mutually_exclusive_group(required=True)
    cases.add_argument("--case",choices=list(CASES))
    cases.add_argument("--all",action="store_true")
    p.add_argument("--out",type=Path,default=HERE/"predictions.json")
    args = p.parse_args()
    estimates = {}
    for c in CASES if args.all else [args.case]:
        row = predict(c)
        estimates[c] = row
        spans = "  ".join(f"{s} [{row[s]['lo_deg']:.6f}, {row[s]['hi_deg']:.6f}]" for s in "TVJ")
        print(f"{c:3s} {row['nominal']['theta_deg']:.6f}  {spans}  {row['crossing_type']}",flush=True)
    data = dict(budget_m_s=.30,step_m_s=VELOCITY_STEP,distance_limit_px=DISTANCE_LIMIT,
                threshold_deg=THRESHOLD,solves_per_case=25,cases=estimates)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
