# 4a evaluation metrics reference

What each metric computed by `input/slurm-scripts/4a_analysis_script.py`
means, how it is defined, and where it appears in the outputs. Run the
script with `--args-file <run args>` (config mode) or in manual mode with
`--path-original/--path-nn/--var/--year-min/--year-max`; outputs land in
`--output-dir` as `<var>_maps_<y0>-<y1>.nc`, `<var>_stats_<y0>-<y1>.txt`
and `*.png`.

## Conventions

- **Per-cell maps** are computed per grid cell over all evaluation years
  (mean over years; FGC uses `--fgc-aggregate`, default `ratio-of-sums`)
  and stored in the maps NetCDF. **Pooled scalars** are computed on a
  stride-sub-sampled pool of all valid space-time points
  (`--qq-stride`); bias/RMSE/ubRMSE use all valid points.
- A point is **valid** where NN, reference (and baseline, for FGC) are all
  finite; the optional cell mask (`--steady-masks` etc.) restricts the
  cells.
- With `--deseasonalize`, the per-cell day-of-year climatology (from ALL
  years) is removed from both fields and EV/correlation/R²/ubRMSE/variance
  ratio/FGC are additionally reported on the anomalies (`*_anomaly`).
- The **coarse-input baseline** (the 2° field on the target grid, or its
  bilinear interpolation with `--coarse-centers`) is scored next to the NN
  in every table; without coarse files the FGC falls back to the no-skill
  climatology baseline.

## Error and point metrics

| Metric | Definition | Reading |
|---|---|---|
| Bias (delta mean) | `mean(NN − ref)` | systematic over/underestimation; 0 ideal |
| MSE | `mean((NN − ref)²)` | squared error, dominated by large errors |
| RMSE | `sqrt(MSE)` | error in variable units |
| ubRMSE | `sqrt(MSE − bias²)` = std of the error | RMSE with the bias removed; isolates variability of the error |
| MAE | `mean(|NN − ref|)` | average absolute error, robust to outliers |
| Explained variance (EV) | `1 − var(NN − ref)/var(ref)` | 1 = perfect, 0 = no better than the ref mean |
| Pearson correlation | `corr(NN, ref)` | linear co-variation, −1…1 |
| R² | squared Pearson correlation | fraction of variance linearly explained |
| Spearman | rank correlation of NN vs ref | monotonic agreement, robust to non-linearity/outliers |

Maps: `bias`, `mse`, `rmse`, `ubrmse`, `explained_variance`, `correlation`,
`r2`, `spearman`, plus histogram figures.

## Distribution metrics

| Metric | Definition | Reading |
|---|---|---|
| Variance ratio | `var(NN)/var(ref)` per cell | 1 = matching variability; <1 smoothed, >1 over-dispersed |
| Error quantiles | `q` of `NN − ref` per cell (`--quantiles`, default q05…q95) | shape of the error distribution; q50 ≈ median bias |
| Percentile bias | `P_q(NN) − P_q(ref)` for `q` in `--pct-bias-quantiles`; normalised by the ref mean with `--pct-bias-norm mean` (default), absolute version always stored | distributional bias at each quantile, e.g. tails |
| EMD (1D Wasserstein) | mean over a common quantile grid of `|Q_p(NN) − Q_p(ref)|` (pooled) | distance between the NN and reference distributions in variable units |
| QQ plot / value distribution / CDF | pooled quantiles of NN vs ref; overlaid histograms and empirical CDFs | visual distribution match, tail behaviour |

Maps: `variance_ratio`, `error_q05`…`error_q95`, `pct_bias_*`,
`pct_bias_abs_*`. Figures: `_q05…_q95.png`, `_error_quantiles_hist.png`,
`_qq.png`, `_value_distribution.png`, `_value_summary.png` (box per
metric over grid cells, pooled value as dot).

## Event metrics (exceedance of a threshold)

For each reference quantile `q` in `--roc-quantiles` (default
0.5, 0.9, 0.95, 0.99), the event is `ref > P_q(ref)` at threshold
`P_q(ref)`:

| Metric | Definition | Reading |
|---|---|---|
| AUC | rank/Mann-Whitney area under the ROC curve of NN vs the binary event | 0.5 = no discrimination, 1 = perfect |
| ROCSS | `2·AUC − 1` | ROC skill score, 0 = no skill |
| PSS (Peirce skill score) | `TPR + TNR − 1` at the threshold | 0 = no skill, 1 = perfect; penalises both misses and false alarms |

The same three are computed per grid cell for cell-wise thresholds
(`--rocss-quantiles`, maps `rocss_q*`). For precipitation (auto-detected,
or `--wet-threshold`, default 1 mm/day): wet-day frequencies of NN and ref,
their change (percentage points and %), and ROCSS for wet-day occurrence
(`wet_freq_*`, `rocss_wet`). Figures: `_roc.png` (NN and coarse curves).

For hurdle runs (pass 3, from `<name>_hurdle_params.nc`):

| Metric | Definition | Reading |
|---|---|---|
| CRPS | closed-form CRPS of the hurdle-gamma predictive distribution vs ref (a single-value forecast has CRPS = its absolute error) | proper score for the full distribution; lower is better |
| Brier score + reliability | NN exceedance probability vs 0/1 observations, per `--brier-thresholds` | calibration of the predicted probabilities (`_reliability.png`) |

## Fraction of gap closed (FGC)

`FGC = 1 − E(NN, ref) / E(baseline, ref)`, baseline = coarse input (else
climatology). **1** = gap to the observations fully closed, **0** = no
improvement over the coarse input, **< 0** = worse than the baseline.
`--fgc-error mae|mse` picks the error `E` (default MAE; MSE = training
loss). Per-cell map `fraction_gap_closed` plus pooled scalar in the stats
file.

### FGC per metric

The same ratio is reported for further metrics (printed, in the stats
file, and in the `<tag>_fgc_metrics.png` heatmap, one row per variable,
one column per metric, each cell annotated mean ± std — across grid cells
for the per-cell metrics, across ROC quantiles for PSS):

| Column | Error used |
|---|---|
| MAE | `mean|NN − ref|` (the default FGC) |
| Delta mean | `|mean(NN) − mean(ref)|` (absolute bias) |
| Var ratio | `|var(NN)/var(ref) − 1|` |
| Delta p98 | `|P98(NN) − P98(ref)|` (pooled) |
| EMD | 1D Wasserstein between NN and ref distributions (pooled) |
| PSS | `(PSS_NN − PSS_coarse)/(1 − PSS_coarse)` per ROC quantile |

Caveat for hurdle runs: the evaluated field is the ensemble mean
`p·μ` of the predictive distribution, which is smooth by construction —
for distribution shape use CRPS / the hurdle parameters, not the
MAE-based FGC.

## Spells (pass 3, precipitation)

Dry/wet spells of at least `--spell-days` days (wet = value ≥
`--spell-threshold`): frequency, mean length, annual longest spell, and
day-by-day hit rate / false-alarm rate / CSI / PSS of "inside a long
spell" for the evaluated field, the most likely state of the hurdle
distribution (P(wet) > 0.5) and the coarse input. Maps in
`<tag>_prob_spell_maps.nc`.

## Seasonal statistics (`--seasonal`)

The pooled verification metrics above are additionally computed per
meteorological season — **DJF** (Dec–Feb), **MAM**, **JJA** (summer),
**SON** — over all years and grid cells: bias, RMSE, ubRMSE, MAE, EV,
correlation, R², variance ratio of the NN; RMSE/MAE of the coarse input;
and the MAE fraction of gap closed per season. Printed to stdout, written
to the stats file, and plotted as per-season bars in
`<var>_<y0>-<y1>_seasonal.png` with **JJA highlighted in red**.

## Point / area statistics

Default Hamburg (53.5511 N, 9.9937 E; `--point-lat/--point-lon/--point-name`,
`--no-point-stats` to disable): the nearest grid cell — or all cells within
`--point-radius-km` — pooled over all years: bias/RMSE/ubRMSE/MAE/EV/
correlation/R²/variance ratio (raw and deseasonalized), in the stats file,
plus the area-mean time-series figure `_point_|_area_<name>_timeseries.png`.
