# Velocity mesh and onset transport audit

Use **python -B mesh.py** in this directory. NumPy, SciPy, the sibling V5 data archive, sweep.py and the earlier summary.csv are required. If scope/envelopes.csv exists the script also compares every matched coarse result. All additional outputs stay in this directory.

For each of C1–C4 and M1–M2 the longitudinal launch speed is constrained at the same calibrated nominal step. The bound is ±0.30 m/s. Each nominal orbit is refitted on a grid of 241 velocities at 0.0025 m/s spacing. The 25-point mesh uses every tenth solution. The 1,446 fits all passed, with maximum projection distance 0.039464 px. DOP853 independently propagates the fitted state backward to the lower time limit and forward until the vertical velocity vanishes. The event defines a fresh apex. Both time endpoints, the nominal step and 101 evenly spaced steps are checked against the original collocation integrator. The largest endpoint discrepancy was 9.99 × 10⁻¹¹ degrees or less. This checks numerical propagation only.

## Endpoint comparison

At the main pixel limit of 0.30 px, the largest shift in a velocity-only endpoint was 0.0010524°. The largest full-support shift was 0.0020262° for C4. Time-only, velocity-only and joint crossings remained 3/6, 3/6 and 5/6 respectively. Crossing uses the same rule as scope.py, lower ≤ 30° < upper. The two meshes agreed on all 108 combinations of six cases, three time modes and six pixel limits. Tight distance cutoffs can admit additional trial velocities when the grid is refined.

| Pixel limit | Max full-support endpoint change (°) | Joint crossings, either mesh |
|---:|---:|---:|
| 0 | 0 | 3/6 |
| 0.003 | 0.686765 | 3/6 |
| 0.01 | 0.619815 | 4/6 |
| 0.03 | 0.332579 | 5/6 |
| 0.10 | 0.002026 | 5/6 |
| 0.30 | 0.002026 | 5/6 |

### M1

The coarse minimum was 30.00074662° at +0.025 m/s. The dense minimum was 30.00050801° at +0.020 m/s. One local minimum was bracketed between +0.0175 and +0.0225 m/s. Bounded continuous optimization within that bracket and over the full velocity interval gave approximately **30.000498° at +0.02085 m/s**. Tightening the inner solve to central differences and solver tolerances of 10⁻¹³ produced 30.00049753°. The two domain boundaries were checked separately. No numerical crossing was found. The margin is far below common reporting precision and gives no assurance of stability under changes to image measurements or model assumptions.

### Why changing onset and refitting differ

In still air the horizontal heading remains constant under quadratic drag. Let $w=\|v_{xy}\|>0$. Then $d(v_z/w)/dt=-g/w<0$. The vertical-to-horizontal apex chord ratio is the average of $v_z/w$ over the remaining ascent weighted by $w$. Moving the start later decreases this ratio, so the angle from vertical increases. The minimum sampled derivative was 2.347 degrees per action step. The ordering applies to each fixed orbit.

The new method transports both position and velocity at any allowed time on that orbit. Observed exposure positions and projection distance remain unchanged. Velocity constraints and prior costs apply at the nominal reference only. The old diagnostic instead held the same numerical Y velocity at the new time, reimposed the launch priors there and reoptimized the other parameters. The transported Y velocity differed from the nominal Y velocity by up to 0.009171 m/s. On the coarse mesh the largest endpoint difference from those support refits was 0.214645° (C3). Both methods found the same five crossing cases. This comparison involves different optimization constraints and is separate from the numerical integrator error.

- **mesh.csv** pairs coarse and dense envelopes, selected velocities and classifications. The refit fields are populated for full support at 0.30 px.
- **mesh_grid.csv** gives the independent propagation and trajectory checks for each velocity.
- **mesh_m1.csv** records both domain boundaries, the sampled minimum, two conventional scalar searches and the tighter central-difference diagnostic.
