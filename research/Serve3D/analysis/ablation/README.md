# Paired diagnostic on six fixed-camera serves

The archived data cover six serves from five matches. I11 and I13 share a match. All six official readings were available during V5 method development. The split isolates parameter fitting by match. The comparison cannot establish accuracy on a new prospective test set.

From this directory run `python -B ablate.py` with NumPy, SciPy and the neighboring `research/TTR_endline_v5` archive. The script checks the archived query hashes and any available input hashes and writes three CSV files here. `python -B ablate.py --mono-only` prints the two image-based controls without reading any network outputs. `python -B audit.py` checks the saved results without writing files.

## Results

All errors are in degrees. MAE gives each serve equal weight. The last three columns report out-of-fold results, using strict inequalities for the 1° error cutoff and the 30° side comparison.

| Configuration | Raw MAE | OOF MAE | OOF max | Error < 1° | Same side of 30° |
|---|---:|---:|---:|---:|---:|
| Full | 1.271 | 0.577 | 0.981 | 6/6 | 5/6 |
| Single center | 1.354 | 0.513 | 1.032 | 5/6 | 6/6 |
| Same-frame patch | 1.290 | 0.582 | 1.009 | 5/6 | 5/6 |
| No radial residual | 1.244 | 0.799 | 1.831 | 4/6 | 5/6 |
| Image rays + palm evidence | 1.238 | 0.710 | 1.565 | 4/6 | 5/6 |
| Image rays + midpoint | 3.558 | 3.953 | 10.189 | 1/6 | 6/6 |

The single-center variant has the lowest calibrated MAE. The full configuration has the smallest calibrated maximum error. At this sample size the results do not demonstrate a consistent ranking. The image-only midpoint control is particularly sensitive to release timing on 603353676.

## Inputs and controls

- `full` uses all nine ball queries per source exposure, cross-time gating and robust aggregation, table registration, hand release evidence and the original V5 flight solver. Its raw result gives the uncalibrated physical baseline.
- `single` restricts ball outputs to one center query with equal source and destination times. `patch` uses the center and eight offsets at 0.52 projected ball radii, also at equal times. Even confidence normalization uses only retained samples. Uniform repetition fills the array axes required by the stock function. All repeated off-diagonal votes receive zero weight. Both controls retain the same 32-frame encoder memory, hand queries and table registration. They test **ball query aggregation**.
- `no_depth` calls `flight4.fit3(use_depth=False)` on the full track. This removes the radial residual and fixes its unused offset to zero. Registration, perspective rays, range-dependent transverse weights and hand release decisions are unchanged. This control still uses OpenD4RT.
- `mono_edge` and `mono` use only the calibrated camera, 2-D observations and action timing. The camera rays intersect the same nominal serving plane Y = ±1.52 m used to initialize the V5 solver. These intersections set the transverse uncertainty scale and impose no additional trajectory constraint. Both solve for free 3-D trajectories without radial residuals, using the original flight dynamics and priors. `mono_edge` projects measured cap/edge or ball/palm pairs onto this plane and applies the original transverse opening fit and acceptance tests. It falls back to the bracket midpoint. `mono` uses only that midpoint. Comparing full with these controls changes more than the radial term.

## Match-disjoint refits

Every method builds its own angle response curves and raw reprojection RMS values before reading labels. For each of five held matches, the unchanged V5 `timing.train(..., MAIN)` learns release shifts from the remaining matches, weighting training matches equally within each release mode. The shared shift is bounded by ±0.5 action steps. The factor min(1, 0.30 px / raw RMS) attenuates the correction. V5 then clips the shift to the observed support and repeats the nonlinear fit. No frozen parameters are loaded. Each test label is excluded when fitting its fold.

- `summary.csv` gives raw and held-match metrics by method. `match_mae` additionally weights the five matches equally.
- `paired.csv` records each serve's release mode, observed step, attenuation, applied shift, reprojection RMS in pixels, raw and held-match angles, official reading and absolute errors.
- `folds.csv` records all training and held IDs and learned shifts in action steps. A blank indicates a release mode absent from that training fold.
- The audit masks unused ball queries with NaNs, removes held labels and response curves during retraining, blocks network array loading for the two image-only controls, and checks prediction parity with V5. The nonlinear held prediction may differ from the interpolated response by less than 0.001°.
