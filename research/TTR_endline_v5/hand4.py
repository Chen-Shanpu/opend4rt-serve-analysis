"""Single-shot 3-D palm/ball release check; all coordinates in metres, Z up.

Only image observations and paired 3D queries are used. The v3 value is for
fallback only. A hinge describes local separation; it is not a force model.
"""
import numpy as np

R = .020  # physical radius of a 40 mm ball, in metres


def _fit(t, values):
    """Fit d = c + v * max(0, t-tau) on a .01-action-step grid.

    Keep two contact observations at minimum. t=0 is the first separately
    visible ball; tau cannot be inferred beyond that time in this window.
    A constrained optimum at either endpoint is flagged by the caller.
    """
    grid = np.linspace(t[1], 0., 1 + max(1, int(np.ceil(-100*t[1]))))
    # A shortened check can end exactly at step 0. At least one later
    # measurement is required for every candidate opening time.
    grid = grid[grid<t[-1]]
    if len(grid)<2:
        raise ValueError('Too few times to bracket an opening')
    x = np.maximum(t[None, :] - grid[:, None], 0.)
    centered = x - x.mean(axis=1, keepdims=True)
    slopes = centered @ (values-values.mean(axis=0)) / np.sum(centered**2, axis=1, keepdims=True)
    bases = values.mean(axis=0) - x.mean(axis=1, keepdims=True)*slopes
    residual = values[None] - bases[:, None] - x[:, :, None]*slopes[:, None]
    mse = (residual**2).sum(axis=(1, 2)) / len(t)
    i = int(np.argmin(mse))
    # Deterministic resolution diagnostic: one additional 1 cm residual in
    # the whole fit. This interval has no probabilistic interpretation.
    keep = grid[mse <= mse[i] + (.5*R)**2/len(t)]
    return dict(step=float(grid[i]), base=bases[i].tolist(), slope=slopes[i].tolist(),
                rms_m=float(np.sqrt(mse[i])), endpoint=i in (0, len(grid)-1),
                profile=[float(keep.min()), float(keep.max())])


def onset(rows, ball_xyz, palm_xyz, old_step):
    """Return a JSON-serialisable decision for one throw.

    Each row is {frame, step, palm:[u,v], optional ball:[u,v]}. Steps are
    corrected exposure times relative to the first clearly separated ball.
    ball_xyz and palm_xyz are aligned (N,3) metric arrays; NaNs mark misses.
    Rows without actual 2D ball observations never enter the fit, even if a
    caller has filled in a predicted 3D centre. No missing row is imputed.
    """
    old = float(old_step)
    if not np.isfinite(old):
        raise ValueError("A finite v3 step is required for fallback")
    qc = {}
    result = dict(step=old, old_step=old, mode="fallback_v3", changed=False,
                  n_pairs=0, qc=qc)

    def reject(reason):
        return dict(result, reason=reason)

    try:
        n = len(rows)
        if not n:
            return reject("no_rows")
        b = np.asarray(ball_xyz, float)
        p = np.asarray(palm_xyz, float)
        t = np.array([r["step"] for r in rows], float)
        f = np.array([r["frame"] for r in rows], float)
        uv = np.asarray([[r.get(k) if r.get(k) is not None else [np.nan]*2
                          for k in ("ball", "palm")] for r in rows], float)
    except (ValueError, TypeError, KeyError, AttributeError):
        return reject("invalid_input")
    if b.shape != (n, 3) or p.shape != (n, 3) or uv.shape != (n, 2, 2):
        return reject("invalid_shape")
    if (not np.isfinite(t).all() or not np.isfinite(f).all()
            or np.any(np.diff(t) <= 0) or np.any(np.diff(f) <= 0)):
        return reject("invalid_exposure_order")
    paired = (np.isfinite(b).all(axis=1) & np.isfinite(p).all(axis=1)
              & np.isfinite(uv).all(axis=(1, 2)) & (t >= -4) & (t <= 3))
    keep = np.flatnonzero(paired)
    t, b, p, uv = t[keep], b[keep], p[keep], uv[keep]
    result["n_pairs"] = len(t)
    qc.update(frames=f[keep].astype(int).tolist(), steps=t.tolist())
    if np.sum(t < 0) < 2 or np.sum(t == 0) != 1 or np.sum(t > 0) < 2:
        return reject("need_two_overlap_zero_and_two_later_pairs")
    if t[t < 0][-1] < -1 or t[t > 0][0] > 2:
        return reject("missing_nearby_exposure")

    d = b - p
    distance = np.linalg.norm(d, axis=1)
    gap = uv[:, 1, 1] - uv[:, 0, 1]  # positive if the ball appears higher
    zero = int(np.flatnonzero(t == 0)[0])
    qc.update(distance_m=distance.tolist(), height_m=d[:, 2].tolist(),
              depth_offset_m=d[:, 1].tolist(), image_gap_px=gap.tolist())
    # The interior palm landmark may be laterally offset from the support
    # point. Permit up to 8 cm separation and 1 cm negative height noise.
    if distance[:2].min() < .25*R:
        return reject("collapsed_ball_and_palm_queries")
    if (distance[:2].max() > 4*R or d[:2, 2].min() < -.5*R
            or d[:2, 2].max() > 3*R):
        return reject("no_near_contact_in_3d")
    if np.linalg.norm(d[1]-d[0]) > 1.5*R:
        return reject("unstable_initial_contact")
    if b[zero, 2] <= b[zero-1, 2] or b[zero+1, 2] <= b[zero, 2]:
        return reject("ball_not_rising")
    if (gap[zero] <= np.mean(gap[:2]) or gap[-1] <= gap[zero]
            or d[-1, 2]-np.mean(d[:2, 2]) < 2*R):
        return reject("missing_opening_signal")
    corr = float(np.corrcoef(gap, d[:, 2])[0, 1])
    qc["image_height_corr"] = corr
    if corr < .80:
        return reject("inconsistent_image_and_world_opening")

    fit = _fit(t, d)
    qc["vector"] = fit
    if fit["endpoint"]:
        return reject("unbracketed_change")
    slope = np.array(fit["slope"])
    if slope[2] <= 0 or slope[2] < .5*np.linalg.norm(slope):
        return reject("opening_not_predominantly_upward")
    if fit["rms_m"] > R or fit["rms_m"]*4 > d[-1, 2]-d[0, 2]:
        return reject("high_3d_residual")
    if fit["profile"][1]-fit["profile"][0] > 1.:
        return reject("weak_time_resolution")

    # Norm tests the choice of landmark direction. XZ drops the most
    # uncertain coordinate. The shorter window detects a late hand reversal.
    checks = dict(radial=_fit(t, distance[:, None]),
                  without_depth=_fit(t, d[:, [0, 2]]),
                  without_last=_fit(t[:-1], d[:-1]))
    qc["checks"] = checks
    spread = max(abs(q["step"]-fit["step"]) for q in checks.values())
    qc["max_shift_steps"] = float(spread)
    if spread > .5 or any(q["endpoint"] for q in checks.values()):
        return reject("timing_sensitive_to_model_or_window")
    result.update(step=fit["step"], mode="3d_hinge", reason="stable_opening",
                  changed=bool(abs(fit["step"]-old) > 1e-8))
    return result

