"""Check synthetic truth with an independent ODE solver and validate CSV groups."""
import sys
sys.dont_write_bytecode = True
import csv
import numpy as np
from scipy.integrate import solve_ivp
import simulate as s


def read(name):
    with (s.HERE / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def check():
    def rhs(t, p):
        v = p[3:]
        return np.r_[v, [0., 0., -9.80665] - s.DRAG*np.linalg.norm(v)*v]
    initial = np.array([0., 0., 0., s.speed(), 0., s.VZ])
    independent = solve_ivp(rhs, (0., s.TIMES[-1]), initial, method="DOP853",
                            t_eval=s.TIMES, rtol=1e-12, atol=1e-14,
                            events=lambda t,p: p[5])
    peak = independent.y_events[0][0]
    angle = np.degrees(np.arctan2(np.linalg.norm(peak[:2]),peak[2]))
    X = s.integrate(s.TIMES,initial[3:],s.DRAG)[0]
    err = np.linalg.norm(independent.y[:3].T-X,axis=1).max()
    print("Independent ODE: apex angle (deg), max spatial discrepancy (m)",angle,err)
    assert abs(angle-s.DEG)<1e-8 and err<1e-9
    rows, groups = read("trials.csv"), read("summary.csv")
    assert len(groups) == len(s.TESTS)*8
    assert len(set((r["camera"],r["bearing"],r["mode"],r["seed"]) for r in rows))==len(rows)
    for g in groups:
        r = [v for v in rows if v["mode"]==g["mode"] and g["azimuth"] in ("all",v["azimuth"])]
        n = 1 if g["mode"].startswith("clean") else 3
        dirs = 24 if g["azimuth"]=="all" else (2 if g["azimuth"] in ("0","90") else 4)
        assert len(r)==int(g["trials"])==6*dirs*n
        valid = [v for v in r if not v["failure"]]
        assert len(r)-len(valid)==int(g["failed"])
        if valid:
            e = np.array([float(v["angle"]) for v in valid]) - s.DEG
            rms = np.sqrt(np.mean([float(v["uv_rms_px"])**2 for v in valid]))
            assert abs(np.abs(e).mean()-float(g["mae"])) < 1e-10
            assert abs(rms-float(g["uv_rms_px"])) < 1e-10
    print(len(rows),"trials and",len(groups),"aggregates checked")


if __name__ == "__main__":
    check()
