# Paired projection-distance profiles

This diagnostic asks whether the *same fitted image track* admits a different launch-to-apex angle after a bounded change to the initial velocity along the table's length or to the effective release time. A crossing is defined relative to the fitted nominal angle. Neither the target angle nor any official decision enters the fit. The grid extrema are conditional sensitivity ranges. They have no confidence level or coverage interpretation.

## Reproduce

Run **python -B sweep.py** and **python -B check.py** in this directory with NumPy and SciPy. The input directory TTR_endline_v5 sits next to Serve3D and contains the original V5 solver, query arrays and saved solutions. The sweep runs on CPU with five worker processes by default. Use **python -B sweep.py --workers 1** to restrict the number of workers. The second script performs read-only checks.

| Case | Source | Nominal fit |
|---|---|---|
| C1, C2, C3, C4 | 605123610, 603250915, 602895134, 603353676 | Chengdu, held-match release steps |
| M1, M2 | I11, I13 | Macao, same held match |
| Z5 | M01 | Zoom replay, frozen estimator |
| Z51 | M01 | Same replay and release, reweighted transverse residual |
| D1 | 605498321 | Domestic replay, frozen estimator |

The two Z rows describe **one** serve. The nine configurations cover eight distinct serves. The six fixed-camera development serves form the primary group. Z5 and Z51 use the stabilized reference image coordinates of the camera-compensated fit. Pixel units follow the corresponding input image, without spatial rescaling across cases.

## Construction

For each configuration, recover the archived effective release step $\tau_0$ and refit all eight V5 parameters at that step to verify the point solution $p_0$. The reference velocities are in table coordinates, with +Y toward the far end. Let $g$ be the initial Y velocity change in m/s. For $g=j/40$, $j=-18,\ldots,18$, fix $v_y=v_{y,0}+g$ and minimize the unchanged V5 objective over the remaining seven components at each candidate release time.

$$
p_{g,t}=\arg\min_{p:\ v_y=v_{y,0}+g} J(p;t), \qquad
J(p;t)=\tfrac12\|r_{\rm V5}(p;t)\|_2^2 .
$$

The solver optimizes three release coordinates, two other initial velocity components, rate and shared radial offset. It retains the radial, transverse and prior residuals, including the penalty on the constrained velocity. The image uncertainty scale is 0.30 px except for Z51, which uses its archived 1.05427516 px. The time calibration is held fixed across all refits. No calibration parameter is re-estimated. The grid is a local numerical profile and carries no global optimality guarantee.

For observed onset $a$ and contact span $s$, timing.py uses support $L=a-s/2$, $U=\min(0,a+s/2)$. All times use action steps relative to the first distinct ball exposure.

- **fixed** uses only $\tau_0$.
- **joint** uses the unique values of $\operatorname{clip}(\tau_0+d,L,U)$ for $d\in\{-0.5,-0.25,0,0.25,0.5\}$.
- **support** additionally includes both $L$ and $U$, even if farther than half a step from the calibrated onset. These extra endpoints have in_window=0. The velocity reference remains $v_{y,0}$ at every release time.

With $\hat u_i$ the 2-D projection of the fitted position at the same observed exposure $i$, compute

$$
D(p,p_0)=\sqrt{\frac{1}{N}\sum_i\|\hat u_i(p)-\hat u_i(p_0)\|_2^2},\quad
E(p)=\sqrt{\frac{1}{N}\sum_i\|\hat u_i(p)-u_i\|_2^2}.
$$

The acceptance condition is $D\le0.30$ px and solver success. $E$ is reported separately. The two RMS quantities use Euclidean pixel deviations, with denominator $N$. The angular estimate uses release and apex world coordinates $P,A$,

$$
\theta=\operatorname{atan2}\left(\sqrt{(A_x-P_x)^2+(A_y-P_y)^2},A_z-P_z\right)\frac{180}{\pi}.
$$

A candidate crosses if $(\theta-30)(\theta_0-30)<0$ before rounding. Grid subsets use inclusive $|g|\le 0.15,0.30,0.45$ m/s. The objective change $\Delta J=J(p;t)-J(p_0;\tau_0)$ is reported without an additional objective cutoff. It may be negative after a time change because the point estimate was optimized at a fixed onset. Similar projections alone do not demonstrate equal probability, a physically correct reference trajectory, or an incorrect official decision.

## Primary results

| Velocity bound (m/s) | Fixed | Joint | With support endpoints |
|---:|---:|---:|---:|
| 0.15 | 1/6 | 4/6 | 5/6 |
| 0.30 | 3/6 | 5/6 | 5/6 |
| 0.45 | 3/6 | 5/6 | 5/6 |

At the largest velocity bound, all 222 fixed-time and 1,036 joint fits on the primary six passed the distance cutoff. Their maximum $D$ values were 0.061051 and 0.061834 px. Including the additional endpoints yields 1,295 fits on the six. All 1,924 fitted configurations, including the external controls, succeeded and passed the cutoff. The maximum $D$ was 0.065385 px.

| Case | Nominal (°) | Fixed sampled range (°) | Joint sampled range (°) | Smallest signed fixed crossing (m/s) |
|---|---:|---:|---:|---:|
| C1 | 30.301 | 18.906–45.166 | 17.620–46.044 | −0.025 |
| C2 | 27.323 | 27.297–36.016 | 24.890–39.590 | −0.225 |
| C3 | 24.308 | 16.902–37.444 | 16.251–39.975 | +0.200 |
| C4 | 31.261 | 31.218–36.336 | 29.420–38.875 | — |
| M1 | 31.193 | 31.191–34.001 | 30.001–36.019 | — |
| M2 | 34.224 | 31.354–42.423 | 29.544–42.443 | — |
| Z5 | 43.480 | 35.020–51.977 | 34.406–52.807 | — |
| Z51 | 31.424 | 30.629–37.752 | 30.089–38.502 | — |
| D1 | 17.118 | 16.452–32.016 | 15.118–32.166 | +0.425 |

The joint minimum for M1 is 30.00081°. A lack of crossing on a discrete grid is especially weak evidence of stability here. For M2, the full-support lower endpoint permits a crossing with a −0.05 m/s change at approximately −0.996 steps, beyond the local half-step window. The smallest joint grid crossing for M2 requires −0.25 m/s at −0.5 steps.

## Files

- **grid.csv** has one row per unique case, velocity and onset. dv and dt give the signed perturbations. theta and theta0 are angles in degrees. dist_px, rms_px and dcost report $D,E,\Delta J$. The release, apex and last-exposure coordinates are in metres. The last point is the fitted position at the final observed exposure. ok, accepted, opposite and in_window are binary. Solver failures retain the attempted settings and an error message.
- **projections.json** records nominal solutions, frame numbers, observed and baseline pixels under base, and the fitted 2-D arrays under uv_pred in exact grid.csv row order. A failed fit would have a null array.
- **summary.csv** reports extrema, crossing counts and minimal perturbations by configuration, timing mode and velocity bound. n is the number accepted. The signed dv_min and dt_min fields minimize the tuple $(|g|,|t-\tau_0|,D)$ lexicographically over opposite-side grid points. min_dist_px independently minimizes $D$ and has separate witness fields. An empty minimum indicates no observed crossing.
- **counts.csv** aggregates by timing mode and velocity bound. The all_configurations rows include both fits of the zoom replay.
- **check.py** recomputes trajectories from saved initial states and rates, projects them with the original cameras, checks apex speed, angle, classification and summaries, and compares 49 fixed-time rows with depth_profile.csv. The archived angle discrepancy was zero on the tested machine.
