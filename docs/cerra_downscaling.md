# CERRA downscaling: residual targets, native coarse inputs, hurdle head, evaluation

This page describes the downscaling additions for the CERRA (2° → 0.1°) workflow
and how to use them. For each feature: what it does, how to switch it on, and
what it changes for existing runs.

Contents

1. [Evaluation: coarse-input baseline next to every metric](#1-evaluation-coarse-input-baseline-next-to-every-metric)
   (1b. [Further evaluation options](#1b-further-evaluation-options-output-folder-fraction-of-gap-closed-value-metrics);
   1c. [Observations (HYRAS, stations) and MPI-GE](#1c-evaluation-against-observations-hyras-stations-and-for-mpi-ge))
2. [Hurdle-gamma head modes and parameter output](#2-hurdle-gamma-head-modes-and-parameter-output)
   (2b. [Probabilistic scores and dry/wet spells](#2b-probabilistic-scores-and-drywet-spells-4a-pass-3))
3. [Residual targets](#3-residual-targets)
4. [Native coarse-grid inputs](#4-native-coarse-grid-inputs)
5. [Known data issue: zeros over sea in the filled inputs](#5-known-data-issue-zeros-over-sea-in-the-filled-inputs)
6. [Asymmetric U-Net and terrain fields](#6-asymmetric-u-net-and-terrain-fields)
7. [Gaussian head](#7-gaussian-head)
8. [Domain: Central Europe at 0.125°](#8-domain-central-europe-at-0125)
9. [Options from the reference implementation; paper U-Net baseline](#9-options-from-the-reference-implementation-paper-u-net-baseline)
10. [Local predictor standardisation](#10-local-predictor-standardisation)
11. [Workflow overview](#11-workflow-overview)
12. [Masks](#12-masks-notebooks2a_grid_change_cerra_gerpy)
13. [Perfect-prognosis assumption diagnostics](#13-perfect-prognosis-assumption-diagnostics)

---

## 1. Evaluation: coarse-input baseline next to every metric

`input/slurm-scripts/4a_analysis_script.py` already loaded the coarse input to
compute the *fraction of gap closed* (`1 - MAE(NN) / MAE(coarse)`). It now
computes every metric for the coarse input as well and prints/writes it as a
second column:

```
                                                          NN    coarse input
Mean bias (pred - reference):                        -0.6888          0.0012
Root Mean Squared Error (RMSE):                       3.4191          2.9000
...
Fraction of gap closed (vs coarse input):            -0.4302
```

Covered: bias, RMSE, ubRMSE, MAE (new row), explained variance, R², variance
ratio, the deseasonalised metrics, AUC/PSS at each reference quantile and the
point/area statistics (e.g. Hamburg). Bias/RMSE/ubRMSE use all points; MAE, EV,
R² and variance ratio use the same pooled sub-sample as the NN values
(`--qq-stride`). Nothing changes when no coarse input is found.

How to read the numbers:

- **Fraction of gap closed > 0** means the model beats simply repeating the 2°
  value. For a target whose own coarse field is an input (temperature,
  dewpoint), it should be clearly positive.
- For a run **without** the target's coarse field as input (e.g. precipitation
  from atmospheric predictors only), the coarse baseline has information the
  model never sees; a negative value is then expected and not a training failure.
- For hurdle runs evaluated with `--n-ensemble-members > 1`, the output is the
  **mean** of the members, which is smooth by construction: use it for
  RMSE/correlation, and the parameters (section 2) or a single member for
  variance ratio, quantiles and extremes.

## 1b. Further evaluation options: output folder, fraction of gap closed, VALUE metrics

**Output folder.** Without `--output-dir` (`-o` in `4a_submit_evaluation.sh`)
the results go into the experiment's own evaluation folder,
`<evaluation-dirs>/<config-name>/<run-name>/analysis/` (`--output-subdir`,
default `analysis`), next to the NN `data` folder.

**Which NN file.** `--nn-suffix output|sample` (`NN_SUFFIX`): the mean / point
forecast or the single random draw (`--write-sample`). The default file
pattern is `cerra_dm_{var}_{reg}_{year}_crai_{nn}.nc`; `{reg}` comes from the
run's args file, so Germany and `ceu` runs both resolve.

**Fraction of gap closed.** `1 - E_NN / E_baseline` with

| option | values | meaning |
|---|---|---|
| `--fgc-baseline` (`FGC_BASELINE`) | `era5` (default), `coarse`, `climatology`, or a file template | the field to beat, see below |
| `--coarse-interp` | `linear` (default), `nearest` | how a 2° baseline is put onto the target grid |
| `--fgc-error` (`FGC_ERROR`) | `mae` (default), `mse` | error measure; `mse` matches an MSE training loss |
| `--fgc-aggregate` (`FGC_AGGREGATE`) | `ratio-of-sums` (default), `mean-of-ratios` | per-cell value over the years: sum the errors over all years and divide once (robust for dry cells and years with a tiny baseline error, e.g. precipitation), or the old behaviour, one ratio per year averaged |

The baseline files are found from the reference folder and `variables.py`;
nothing has to be named:

- `era5`: `era5_data/<name>/era5_*_<year>_remapcon_<reg>_2deg.nc` next to
  `cerra_data`, e.g. `2d` for dewpoint, `tp` for `tp_startday`. If files are
  missing, `coarse` is tried, then the climatology.
- `coarse`: the CERRA target averaged to 2° (the run's `--data-file-template`,
  else `cerra_dm_<var>_<year>_remapcon*_<reg>_2deg.nc`). For an ERA5-driven run
  this is a very strict baseline: the model never sees the CERRA field.
- a template, e.g. `"/path/{var}/x_{var}_{year}_{reg}.nc"`; the files must exist.

The baseline actually used and its files are in the log and at the top of the
stats file. Compare the FGC of two runs only if that line is the same. This one
option replaces `--coarse-template`, `--era5-template`, `--path-coarse`,
`--file-pattern-coarse`, `--file-pattern-coarse-grid`, `--coarse-centers` and
`--var-file-coarse`.

For derived VPD (`--derive-vpd`) with the default `--fgc-baseline era5`, the
script also looks for a complete set of daily ERA5 temperature and dewpoint
ingredients next to `cerra_data`. It computes VPD from those daily fields into
`<out-dir>/vpd_era5` and supplies those files as the VPD FGC baseline,
interpolated onto the target grid like any other coarse baseline. If any
ingredient or year is unavailable, or another baseline is explicitly selected,
it uses climatology instead of mixing ERA5 with another source. This daily-field
calculation matches the NN/reference VPD derivation; it is not the mean
subdaily VPD produced by `pre_process_era5.py --vpd-from`.

The default changed from the old per-year average to `ratio-of-sums`: per-cell
maps of precipitation runs evaluated before and after this change are not
directly comparable; rerun the old evaluation with `--fgc-aggregate
mean-of-ratios` for a like-for-like comparison.

**Fraction of gap closed per metric** (PR #98 and this extension): besides
MAE, the same "how much of the coarse input's error is removed" is computed
for several scores, printed, written to the stats file and drawn as a heatmap
(`<tag>_fgc_metrics.png`, each cell mean ± std over grid cells or components):

| column | definition (1 = gap closed, 0 = no gain, < 0 = worse than the coarse input) |
|---|---|
| MAE | `1 - MAE_NN / MAE_coarse` (`--fgc-error`, `--fgc-aggregate`) |
| Delta mean | `1 - |bias_NN| / |bias_coarse|` |
| Var ratio | `1 - |vr_NN - 1| / |vr_coarse - 1|` |
| Delta p98 | `1 - |Δp98_NN| / |Δp98_coarse|` |
| EMD | `1 - W1_NN / W1_coarse`; W1 = Earth Mover's / Wasserstein-1 distance to the reference |
| PSS | `(PSS_NN - PSS_c) / (1 - PSS_c)`, mean over the ROC quantiles |
| CRPS | `1 - CRPS_NN / MAE_coarse`: the whole hurdle-gamma distribution (the CRPS of a single value is its absolute error); hurdle runs |
| Brier | `1 - BS_NN / BS_coarse`, mean over `--brier-thresholds` (NN probability vs the coarse input's 0/1 forecast); hurdle runs |
| Dry spells, Wet spells | `1 - |d_NN - d_ref| / |d_coarse - d_ref|`, d = days per year in spells ≥ `--spell-days`; per cell and pooled |
| Spell PSS | `(PSS_NN - PSS_c) / (1 - PSS_c)` of "inside a long spell", mean of dry and wet |

For `EMD`, the 4a script approximates W1 by the mean absolute difference between
199 corresponding quantiles from P01 to P99, in the variable's units; 0 means
identical distributions. This 199-quantile `EMD` is distinct from the climate
evaluation's 49-quantile `quantile_distance`; see the definitions for
[4a EMD](evaluation_indices.md#8-day-by-day-scores-step-4-only) and
[climate quantile distance](evaluation_indices.md#6-comparing-whole-distributions-and-fields),
plus the FGC interpretation.

Bias, variance-ratio, p98 and spell-day values are NaN where the coarse input
has no real gap (`--fgc-min-gap`, default 0.05 × the reference value). The
distribution and spell columns are meant for `--nn-suffix sample`; a mean
output is too smooth by construction. AUC/ROCSS/PSS of exceedance events
(`--roc-quantiles`), the reliability diagram and all spell tables stay in the
stats file as before.

**Seasonal statistics** (`--seasonal`): the pooled verification metrics are
additionally computed per meteorological season — DJF (Dec–Feb), MAM, JJA
(summer), SON — over all years and grid cells: bias, RMSE, ubRMSE, MAE, EV,
correlation, R² and variance ratio of the NN, RMSE/MAE of the coarse input,
and the MAE fraction of gap closed per season. Printed to stdout, written to
the stats file, and plotted as per-season bars in `<tag>_seasonal.png` with
JJA highlighted. The coarse values and the seasonal gap closed use the
points where the network, the reference and the coarse input are all valid,
as the main fraction of gap closed does. `4a_slurm_evaluation.sh` always
passes `--seasonal`.

**VALUE-style metrics** (PR #96, merged into `main`), in the stats file and as
maps, each with the coarse input next to it where it applies:

| metric | option |
|---|---|
| Spearman rank correlation | always |
| percentile biases `P_q(NN) - P_q(ref)` | `--pct-bias-quantiles` (default 0.02, 0.5, 0.98), `--pct-bias-norm mean|none` (relative to the cell mean or in units; use `none` for temperature in °C) |
| ROC skill score (ROCSS = 2·AUC - 1) per cell | `--rocss-quantiles` (default 0.9; empty disables) |
| rain frequency: wet-day frequency and its change | `--wet-threshold auto|<value>|off` (auto: 1 mm/day in the file unit, precipitation only) |
| lag-1 autocorrelation (VALUE BAC1), NN/ref/bias maps `bac1_*` | always |
| fixed-threshold day frequencies (VALUE BFB0/BFA20/BFA25), maps `freq_<label>_nn/_ref/_change` | `--thr-freq auto\|off\|lt:v,ge:v,...` (auto: temperature gets < 0 °C plus > 20 °C for t2min / > 25 °C for t2max, °C converted to K for Kelvin data) |
| VALUE AMS spells: median of the annual longest dry/wet spell (BDryAMS/BWetAMS) and cold/warm spells vs the per-cell 10th/90th reference percentile (BColdAMS/BWarmAMS) | `--ams-metrics auto|on|off` (auto: precip and temperature, needs `--spell-days` > 0) |
| discrete map colour bars | `--cbar-levels` (default 11; 0/1: continuous) |

`4a_submit_evaluation.sh` sets each of these as a variable at the top
(`FGC_ERROR`, `FGC_AGGREGATE`, `PCT_BIAS_QUANTILES`, `PCT_BIAS_NORM`,
`ROCSS_QUANTILES`, `WET_THRESHOLD`,
`NN_SUFFIX`, `BRIER_THRESHOLDS`, `HURDLE_SHIFT`, `SPELL_DAYS`,
`SPELL_THRESHOLD`, `EXTRA_ARGS`) and exports them to the Slurm job.

## 1c. Evaluation against observations (HYRAS, stations) and for MPI-GE

**Which scores are valid where**

| run | reference | day-by-day scores (error, correlation, gap closed, CRPS, Brier, AUC/PSS, spell hit rates, seasonal RMSE) | distribution scores (means, std, quantiles, wet-day frequency, spells, Rx1day) |
|---|---|---|---|
| CERRA-driven (test years) | CERRA, HYRAS, station | yes: `4a_analysis_script.py`, `station_evaluation.py --mode paired` | yes |
| MPI-GE (free-running) | HYRAS, CERRA, station | **no**: the model's days are not the observed days | yes: `4b_climate_evaluation.py` (or `4a_analysis_script.py --climate-mode`), `station_evaluation.py --mode climate` |

Do not run the normal 4a evaluation on MPI-GE output: when the time axes have
the same length it overwrites the NN time axis with the reference's and
reports day-by-day numbers without an error.

**HYRAS on the target grid** (`notebooks/prepare_hyras.py`). HYRAS-DE comes on
a projected grid (ETRS89 / LCC Europe, 5 km or 1 km), temperatures in °C,
humidity in %, precipitation in mm. The script remaps each yearly file to the
target grid (`cdo remapcon`, or `--method bil|dis|nn` if the files lack cell
corners), converts temperatures to K, renames the variables to the CERRA names
(2t, 2tmax, 2tmin, tp, 2r), computes the dewpoint from daily mean T and RH with
the FAO-56 curve (approximate: daily means of a non-linear relation), and drops
29 February. Output `hyras_dm_<var>_<year>_ger_01deg.nc`; evaluate with the 4a
script in manual mode (`--path-original`, `--file-pattern-ref`). Check the
HYRAS precipitation day against the daily window of the CERRA totals. Errors
against HYRAS include the CERRA–HYRAS differences: evaluate the CERRA field
itself against HYRAS too, as the floor for a model trained on CERRA.

**Climate mode** (`input/slurm-scripts/4b_climate_evaluation.py`,
also `4a_analysis_script.py --climate-mode …`). Per season (ANN, DJF, MAM, JJA,
SON) and member: mean, standard deviation of the daily values, quantiles,
quantile distance (mean |q_NN − q_ref| over 49 levels per cell, a Wasserstein-1
estimate), for precipitation also wet-day frequency, wet-day intensity, mean
seasonal maximum (Rx1day) and dry/wet spells ≥ `--spell-days` (ANN). Values for
the reference, the NN (mean and std over `--members`) and the coarse input
(optional, interpolated to the reference grid), with gap closed
`1 − |NN − ref| / |coarse − ref|`. Outputs: stats text, a per-member CSV,
member-mean maps (NetCDF) and a summary figure. The NN time axis is taken from
the file if its years match, else as 1 Jan … 31 Dec of the file's year (365
days = 29 Feb dropped); nothing is matched day by day.

**Stations** (`notebooks/station_evaluation.py`). Reads a DWD CDC daily file
(`produkt_klima_tag_*.txt`: TMK, TXK, TNK, RSK, UPM, VPM; TD = dewpoint from
VPM) or a generic CSV, and the gridded files at the station: the nearest cell
or the mean over the cells within `--radius-km`. `--mode paired` (CERRA-driven
runs): per season n, bias, RMSE, MAE, correlation, std ratio, and for
precipitation wet-day frequencies and the PSS of wet/dry days; each source
(NN, optional gridded reference, optional coarse input) against the station.
`--mode climate` (MPI-GE): distributions per season, members as mean (std),
plus the mean seasonal cycle and a QQ plot. A 0.1° cell mean is not a point:
even a perfect model has less day-to-day variance than a rain gauge, so read
the gridded reference's own scores against the station as the floor.
`--shift-days` moves the station dates if its precipitation day differs.

Checked offline: the DWD parser and dewpoint from VPM on a synthetic file, the
paired and distribution statistics, the cell selection (nearest / radius), the
climate metrics against direct numpy computations, and the HYRAS cdo commands
(dry run). The xarray file reading was not run here.

## 2. Hurdle-gamma head modes and parameter output

### What changed

The original head mapped the decoder output — **one channel per target** — with
a 1×1 convolution to (occurrence logit, gamma shape k, wet-day mean μ). All three
parameters were therefore affine functions of the *same single value* per grid
cell, so rain probability, shape and intensity could only move together along
one fixed curve. The loss itself (Bernoulli BCE + gamma NLL in raw units) is
unchanged and was correct.

`--hurdle-head` selects the head:

| mode | structure | use |
|---|---|---|
| `direct` (default) | the last decoder layer outputs the 3 raw parameters per hurdle variable | default for new runs; works with mixed (hurdle + plain) targets |
| `features` | the last decoder layer outputs `--hurdle-head-features` N maps (default 64, LeakyReLU), then three separate 1×1 convs give p, k, μ | the "STO" head of common downscaling U-Nets; all targets must be hurdle variables |
| `conv1` | the original 1×1 conv from one channel | only to evaluate/continue old checkpoints |

The parameterisation p, k, μ is equivalent to p, α, β (α = k, β = μ / k).

### Old checkpoints

During evaluation the mode (and N for `features`) is detected from the
checkpoint when `--hurdle-head` is not given, so existing runs still evaluate.
To *continue training* an old checkpoint, pass `--hurdle-head conv1`.

`notebooks/cerra_experiment_config.py` sets `hurdle_head="direct"` explicitly in
`METHODS["hurdle"]`, so new hurdle runs get new run names and never overwrite
runs trained with the old head. Use `hurdle_head="features"` on an experiment
(or in `METHODS`) for the features head.

### Parameter output

For every hurdle target the evaluation now also writes
`<eval_name>_hurdle_params.nc` next to the output file, masked like the output:

| variable | meaning |
|---|---|
| `p_wet` | probability that the value exceeds `--hurdle-threshold` |
| `gamma_shape` | gamma shape k of the wet-day amount |
| `wet_mean` | gamma mean μ (raw units). Without `--hurdle-shift` it is the wet-day mean and the point forecast is `p_wet * wet_mean`; with `--hurdle-shift` the gamma models the excess over the threshold, the wet-day mean is `wet_mean + hurdle_threshold` and the point forecast `p_wet * (wet_mean + hurdle_threshold)` |

The file attributes `hurdle_threshold` and `hurdle_shift` (0/1) record the
definition. Files written before `hurdle_shift` was recorded lack it: the 4a
script then assumes no shift unless given `--hurdle-shift 1` (the generator's
`hurdle` method uses the shift).

Fix in the same change: with `--hurdle-shift` and `--n-ensemble-members 1` the
output (mean) omitted the threshold on wet days (`p * μ` instead of
`p * (μ + threshold)`); with more members the mean was already right because
the members add the threshold.

**Exact mean.** With `--n-ensemble-members N > 1` the output is the average of N random
draws: the mean plus noise with about 1/N of the predicted variance, which raises the
RMSE and the variance ratio. The generator therefore writes `--n-ensemble-members 1`
into the eval configs (`EVAL_FLAGS`); the 10 in `TP_TRAIN` only stays for the run-name
hash. `submit-eval-mean-sample.sh <eval config>` does the same for an existing config
and evaluates mean and sample (plus SPI, section 2d). It works for all models; runs
without a sample are evaluated on the output only.

This makes it possible to see whether a bias comes from occurrence or intensity,
and to draw members offline.

## 2b. Probabilistic scores and dry/wet spells (4a, pass 3)

For hurdle runs the 4a script reads the parameter files next to the evaluated
files (`--prob-metrics auto|on|off`) and scores the **full predictive
distribution**, each next to the coarse input:

- **CRPS** in closed form for the hurdle-gamma (point mass at 0 + gamma). The
  CRPS of a single value is its absolute error, so it compares directly with
  the MAE of the output/sample and of the coarse input. `1 - CRPS / MAE_coarse`
  is the probabilistic counterpart of the fraction of gap closed.
- **Brier score** for exceedance of `--brier-thresholds` (default
  `hurdle,1,10,20` in mm/day, converted to the file unit; `hurdle` = the run's threshold), for the NN
  probability `P(X > t) = p · Q(k, (t - s)/θ)`, the evaluated field and the
  coarse input as 0/1 forecasts, and the per-cell climatology of the
  evaluation period (in-sample). BSS against climatology and coarse input,
  plus a reliability table and `<tag>_reliability.png`.

Spells (`--spell-metrics auto|on|off`, on for precipitation): wet day =
value ≥ `--spell-threshold` (default `auto`: 1 mm/day in the file unit, the same conversion as `--wet-threshold auto` from PR #96; the ETCCDI wet day); long spell =
≥ `--spell-days` (default 10) consecutive days; spells run across consecutive
years, missing days end them. For the reference, the evaluated field, the
most likely state of the distribution (`P(wet) > 0.5`) and the coarse input:

| row | meaning |
|---|---|
| dry/wet-day frequency | share of days below/above the threshold |
| spells ≥ N d per year | number of long spells per grid cell and year |
| days per year in spells ≥ N d | days that lie inside a long spell |
| mean length | of the long spells |
| mean annual longest spell | CDD / CWD-like (a spell counts for the year it ends in) |
| POD, FAR, CSI, frequency bias, PSS | each day scored as "inside a long spell" against the reference |

Which column to trust: the **sample** (`--nn-suffix sample`) is the fair one
for spell *statistics* (frequency, length, longest spell), because it has
realistic day-to-day variability. The mean output almost never drops below
1 mm on days with some rain chance, so it has too few dry and too many wet
days. `P(wet) > 0.5` is a yes/no forecast: good for the day-by-day skill rows,
but it is dry whenever rain is less likely than not, so it overstates dry
spells. The coarse input is smooth for the same reason as the mean.

All maps (CRPS, CRPS skill vs. coarse input, BSS per threshold, every spell
statistic per field) go to `<tag>_prob_spell_maps.nc`; the tables are appended
to the stats file. `4a_slurm_evaluation.sh` passes `NN_SUFFIX`,
`BRIER_THRESHOLDS`, `HURDLE_SHIFT`, `SPELL_DAYS`, `SPELL_THRESHOLD` and
`EXTRA_ARGS` through, and its default NN pattern now uses `{reg}` and `{nn}`.
`4a_submit_evaluation.sh` sets and exports them next to the VALUE-style options
of PR #96 (Spearman, percentile biases, ROCSS, rain frequency, threshold maps),
which run in the same evaluation. The wet-day frequency appears in both
sections with the same definition (value ≥ 1 mm/day); the spell table adds it
for the P(wet) > 0.5 state and the coarse input.

## 2c. Width of the noise (`4d_noise_width.py`)

A hurdle sample links neighbouring cells with smoothed noise of the width
`--hurdle-sigma-px` (6 cells in the generator, not fitted). The script draws again
from the saved `*_hurdle_params.nc` with several widths and compares the fields with
the reference. No GPU, no new inference:

```bash
input/slurm-scripts/4d_srun_noise_width.sh input/levante/eval-cnn-cerra-tp-....txt \
    --years 2015-2019 --out-dir evaluations/noise_width
```

- Config: the eval config with which these years were evaluated (its `--test-names`
  must contain them). ERA5-driven runs only: the CRPS compares single days.
- `--widths 0,3,6,9,12` (cells, 0 = every cell on its own), `--draws 10`, `--seed`.
- Choose the width on the validation years, not on the test years.
- The 1 x 1 rows must be (nearly) equal for all widths: the width does not change the
  distribution of a single cell.
- Block means too variable: width too large. Not variable enough: too small. The block
  CRPS is a proper score and punishes both.
- If no width fits all block sizes, the real correlation changes with the weather
  (showers, fronts); one fixed width cannot follow that.

Then change `--hurdle-sigma-px` by hand in the eval config of the trained run. The
network does not have to be trained again, the width is only used for drawing. Do not
change `hurdle_sigma_px` in `cerra_experiment_config.py` for a trained run: it is part of
the hash and gives a new run name.

## 2d. Drought index SPI (`4e_spi.py`)

Monthly totals (SPI-1, 3, 6, 12) expressed as standard normal values, with the gamma and
the exponentiated Weibull distribution (Pieper et al. 2020). Not part of 4a / 4b, because
the fit needs about 30 years:

```bash
S=input/slurm-scripts
$S/4e_srun_spi.sh "$CFG" --years 2020-2025                               # ERA5-driven (also started by submit-eval-mean-sample.sh)
$S/4e_srun_spi.sh "$CFG" --mpi historical --members 1-9                  # MPI-GE today
$S/4e_srun_spi.sh "$CFG" --mpi ssp370 --years 2071-2100 --members 1-9    # change
```

| Run | Fitted to | Compared |
|---|---|---|
| ERA5-driven | CERRA 1985–2014 | network and CERRA, month by month |
| `--mpi historical` | CERRA 1985–2014 | statistics of MPI-GE + network and CERRA |
| `--mpi ssp370` | MPI-GE historical, all members | scenario and historical |

- Uses the `sample` files. The definition, the outputs and all options are in the
  docstring (`python3 $S/4e_spi.py --help`).
- Hurdle threshold 1 mm: the network has no rain below 1 mm, CERRA has. `--min-rain 1`
  removes it from all data; if the drought bias disappears, the threshold is the reason.
- The fit table shows the share of months <= -1 (ideal 15.9 %) and the AICc of both
  distributions. Six test years are few: long droughts there are chance.

## 3. Residual targets

The model predicts only the **correction** to the coarse field: target = 0.1°
field − its blocky 2° value (the same value the model gets as input). An
untrained model then reproduces the coarse baseline, and training learns only
the 0.1° detail (elevation, coasts, valleys). Within each 2° cell the residual
averages to about zero over land, because the coarse value is the land-only
remap of the same field.

### Making the residual files

`notebooks/pre_process_cerra_indv_years_with_sub.py --residual` adds a step 5:

```bash
python3 notebooks/pre_process_cerra_indv_years_with_sub.py t2m 1985-2025 \
    --land-only --01deg --daymax --daymin --residual
```

- For each daily product (daily mean, `--daymax`, `--daymin`):
  `cdo -sub <_ger_01deg product> -remapnn,<_ger_01deg> -setmisstonn <_ger_2deg product>`
  → `$BASE/<var>_res/cerra_dm_<var>_res_<year>_<tag>_ger_01deg.nc`, field `<name>_res`
  (e.g. `t2max_res/cerra_dm_t2max_res_2016_remapcon_land_thr0.5_ger_01deg.nc`, `2tmax_res`).
  2° cells that are missing in the land-only product (mostly sea, but they can
  contain 0.1° land cells along the coast) are first filled from the nearest
  valid 2° cell, the same fill the native inputs use (section 4). The blocky
  0.1° input files of the 2a script hold 0 in those cells instead.
- The subtracted base is written next to the residual as
  `..._ger_01deg_coarsebase.nc`; `add_coarse_back.py` needs it.
- Needs `--01deg` and the 2° products (no `--no-lowres`). Existing complete
  products are skipped, so it can be added to an earlier run.
- The filled and steady masks of `<var>` (written by
  `2a_grid_change_cerra_ger.py` into `$CERRA_TRAIN_MASK_DIR`, default
  `$BASE/mask`) are copied for `<var>_res` with the field renamed. Run the 2a
  script for the base variable first.
- `climatereconstructionai/variables.py` registers `t2max_res`, `t2min_res`,
  `dewpoint_res`, so they can be used as targets in `exp(...)`.

### Training

Use the residual keys as targets, e.g.

```python
"tres-ger-daily-native": exp(["t2max_res", "t2min_res", "dewpoint_res"],
                             ["t2max", "t2min", "dewpoint", "t850", "rh850", "rh700", "mslp", "u", "v"],
                             box="ger", method="l1", window=(1, 1), input_grid="native"),
```

Do **not** combine residual targets with `--temperature-range`,
`--dewpoint-depression` or the VPD loss: those need absolute temperatures. Check
Tmin ≤ Tmax and Td ≤ T after adding the coarse field back. Residual targets are
not meant for precipitation (a residual can be negative, which breaks the hurdle
head).

### Adding the coarse field back

```bash
python3 notebooks/add_coarse_back.py \
    --residual evaluations/<config>/<run>/data/<name>_output.nc \
    --coarse-template "/work/.../cerra_data/t2max_res/cerra_dm_t2max_res_{year}_remapcon_land_thr0.5_ger_01deg_coarsebase.nc" \
    --var-coarse 2tmax \
    --out evaluations/<config>/<run>/data/<name>_output_abs.nc
```

Use the `_coarsebase.nc` files: residual + base reproduces the 0.1° field
exactly. The result is evaluated like any other output (4a script, manual
mode). For MPI-GE output, build the base from the (QDM-corrected) 2° MPI-GE
inputs the model saw with the same operators
(`cdo ifthen <0.1° target> -remapnn,<0.1° target> -setmisstonn <mpi 2° file>`);
if the QDM was applied only in the loader (`--qdm-input-file`), pre-apply it to
the files first (`python -m climatereconstructionai.quantile_mapping apply`).

## 4. Native coarse-grid inputs

Instead of blocky copies on the 0.1° grid, the predictors can enter the model on
their own 2° grid. Orography (and any other static field) becomes the 0.1°
*primary* stream; the 2° fields join the U-Net deeper in the encoder (the deepest
level at least as large as the 2° grid, `--fusion-level` to override) and are
resized there bilinearly. This is supported by the loader and model
(`--n-highres-inputs`, `--fusion-level`, `--fusion-resize`); the experiment
generator now sets it up.

### Switching it on

```python
"tp-ger-daily-hurdle-native":
    exp("tp", ["rh850", "v850", "u850", "t850", "rh700", "v700", "u700", "t700",
               "geopot700", "geopot500", "mslp"],
        box="ger", method="hurdle", window=(1, 1), input_grid="native",
        hurdle_head="features"),
```

`input_grid="native"`:

- puts the static fields first in `--data-types` and sets
  `--n-highres-inputs <number of statics>` (needs at least orography);
- sets `--attention` off (coarse fusion inputs are not supported with attention),
  `--fusion-resize bilinear` and `--time-encoding-entry <number of statics>`
  (the time-of-year channels come from the first 2° input, not from the static
  file);
- reads the 2° products of the CERRA preprocessing,
  `cerra_dm_<var>_<year><sfx>_ger_2deg.nc`, with `<sfx>` = `_remapcon` for the
  upper-air variables (`NATIVE_OTHER`) and `_remapcon_land_thr0.5` otherwise;
- uses copies with all-sea 2° cells filled from the nearest valid cell
  (`*_2deg_nnfill.nc`) and all-ones masks on the 2° grid
  (`mask/cerra_dm_<var>_<year>_ger_filled_mask_2deg.nc`).

When those files are missing, the generator stops (as for any missing file) and
writes the cdo commands that make them to
`input/levante/make_native_inputs_<experiment>.sh`
(`cdo setmisstonn` + `cdo setrtoc`). Run it, then rerun the generator.

Run names of existing (filled) experiments do not change: the native templates
only enter the hash of native experiments.

### Notes

- The Germany box is only 6×5 cells at 2°; a larger input box (e.g. `ceu`) gives
  the model much more context.
- 2° → 0.1° is a factor of 20, not a power of 2, so the 2° grid is resized to the
  size of the encoder level it joins.
- The eval config's `--data-file-template` points to the 2° input files, which
  the evaluation job needs. The baseline of the fraction of gap closed is found
  separately (`--fgc-baseline`, section 1b).
- MPI-GE: `notebooks/mpige_preprocess.py` already writes the MPI fields on this
  2° grid, so no extra 0.1° fill step is needed at inference.

## 5. Known data issue: zeros over sea in the filled inputs

**Fixed for files written by the reworked 2a script (section 12):** the blocky
inputs keep NaN where the 0.1° product has no value, and the masks are 0
there, so the loader treats those cells as missing instead of as valid zeros. Files made by
the old script, and runs trained on them, still have the problem below; rewrite
them with `--overwrite` (new runs need no new names: the file names are the same).

The old `run_filled` in `notebooks/2a_grid_change_cerra_ger.py` cut the blocky coarse
values to the land cells of the 0.1° file and writes the rest as **0 in raw
units**. For the land-only surface variables (t2m, t2max, t2min, dewpoint, msl,
u, v, tp) that means 0 K / 0 Pa over the sea. The loader treats these zeros as
valid data (the filled masks are all ones) and includes them in the
normalisation statistics, so the real day-to-day signal over land ends up in a
few percent of the normalised range. Upper-air inputs (`_remapcon`, not
land-masked) are not affected.

Check a trained run:

```python
import torch
run = "<run name>"
args = open(f"input/levante/eval-cnn-{run}.txt").read().split()
names = args[args.index("--data-types") + 1].split(",")
ck = torch.load(f"snapshots/<config name>/{run}/ckpt/best.pth", map_location="cpu", weights_only=False)
for n, m, s in zip(names, ck["train_stats"]["mean"], ck["train_stats"]["std"]):
    print(f"{n:10s} mean {float(m):11.1f}   std {float(s):9.1f}")
```

If an input such as `2tmax` shows a mean around 240–250 K and a std around
90–100 K (the matching target: ~283 K / ~8 K), the zeros are in. Native inputs
(section 4) avoid the problem, because all-sea cells are filled from the nearest
coarse cell.

Also note: with `--attention`, only the first `--n-highres-inputs` entries enter
the main encoder; all other inputs — including orography — go through the
attention side branch (from 0.2° down) plus a raw copy at the last, linear decoder
layer.

## 6. Asymmetric U-Net and terrain fields

`--asymmetric` (`climatereconstructionai/model/asymmetric_net.py`) replaces the
symmetric U-Net by one whose encoder works on the native coarse grid of the
predictors and whose decoder only upsamples to the target grid. Static
high-resolution fields take the place of the encoder skips:

```
2° predictors (+ statics pooled to 2°)
  → encoder block 0 (3×3, stride 1)            --asym-encoder-layers (default 1;
  → encoder blocks 1.. (stride 2)                 2 for the Germany box, 3 for ceu)
  → bottleneck on the coarsest grid             --asym-bottleneck-blocks (default 1)
      stride-1 3×3 blocks + optional --gnn-layers graph convolutions
  → coarse decoder back to 2° (U-Net skips)
  → upsampling decoder, --asym-up-layers stages (default 4)
      stage s ends on ceil(target / 2**(n-1-s)) cells and gets the statics
      average-pooled to that grid as its skip input; the last stage ends on
      the target grid and produces the output channels
  → shared output head (bounds, hurdle-gamma head, Tmin ≤ Tmax, …)
```

With 4 stages the decoder does 2° → ~1.6° → 0.8° → 0.4° → 0.2° → 0.1°: the
first stage carries the non-power-of-two part of the 20× ratio (bilinear
resize-convolution, like every decoder stage). The static pyramid is computed
on the fly from the primary stream, so no extra files per level are needed.

"Static pyramid" is this repository's name for the design, not a term from the
literature. The closest precedent is DeepSD (Vandal et al. 2017), a stack of
super-resolution CNNs in which every step gets the high-resolution elevation of
its own grid; here the same happens inside one network. The coarse encoder with
an upsampling-only decoder follows the reference U-Net of the intercomparison
(section 9), which has no statics at all; `--paper-unet-statics` adds them at the
2° input and once at 0.1° before the output layer. Whether the multi-scale
terrain input helps is untested. A comparison with `--paper-unet
--paper-unet-statics` changes more than the terrain input (depth, upsampling,
masks, channels), so it does not show the effect of the pyramid alone.

`--gnn-layers` defaults to 0 (off). Only `tp-ceu0125-daily-hurdle-asym` sets
`gnn_layers=1`; compare it with the same run without the GNN.

Data layout and generator: identical to the native inputs of section 4
(`input_grid="native"`), plus `asymmetric=True` and the `asym_*` flags:

```python
"tp-ger-daily-hurdle-asym":
    exp("tp", [...11 upper-air/mslp predictors...], box="ger", method="hurdle",
        window=(1, 1), input_grid="native", static=TERRAIN_STATIC,
        hurdle_head="features", asymmetric=True, asym_encoder_layers=1, asym_up_layers=4),
```

Coarse feature extraction is where this net needs capacity, and it is almost
free there (a 2° grid has tens to a few hundred cells): deepen the encoder
(`asym_encoder_layers`), add bottleneck blocks (`asym_bottleneck_blocks`), give
the coarse side more channels (`--asym-coarse-factor`, independent of
`--conv-factor`, which sets the fine side), and add `--gnn-layers` at the
bottleneck for long-range dependencies across the box. The examples use 2
encoder blocks + 2 bottleneck blocks for the Germany box, and 3 + 2 with 512
coarse channels and one GNN layer for Central Europe.

Supported with it: `--lstm-steps` (ConvLSTM in every block), all hurdle head
modes, `--temperature-range`/`--dewpoint-depression`, `--decoder-upsample`,
`--gnn-layers`. Not supported: `--attention`, `--time-pooling`. `evaluate.py`
picks the model class from `--asymmetric` in the config, so evaluation and the
4a analysis are unchanged.

### Terrain fields (`notebooks/terrain_features.py`)

Because the decoder has to invent all fine-scale structure, the quality of the
static inputs matters more than in the symmetric net. The script derives, once,
from the 0.1° orography (and land-sea mask):

| key | field |
|---|---|
| `dz` | orography minus the 2° cell's orography (nearest-filled) [m]; what lapse-rate corrections act on |
| `slope` | slope angle [deg] |
| `aspect_sin`, `aspect_cos` | sin/cos of the downslope azimuth |
| `tpi` | terrain position index, orography minus its 50 km mean [m] |
| `coast_dist` | distance to the nearest sea cell [km], capped at 500 km |

They are written as static files that follow the static template
(`{base}/{key}/cerra_dm_{key}_2005_remapcon_land_thr0.5_ger_01deg.nc`) plus a
copy of the orography's filled mask, and are registered in `variables.py`, so
`static=TERRAIN_STATIC` (defined in the generator) adds them to any experiment,
symmetric or asymmetric. The fields are NaN where the orography is NaN (sea in
the land-only product); the loader turns that into 0 with a valid mask, which
slightly biases the pooled statics along the coast.

### Multiple inputs and targets

The asymmetric net uses the same data layout as the symmetric one, so nothing
changes for multi-input or multi-target runs: any number of 2° predictors in the
coarse stream (plus the time-of-year channels), any number of 0.1° statics in
the primary stream, and `n_target_data` output channels. Mixed heads work per
target (e.g. a hurdle target next to plain or Gaussian ones) through the shared
output layout; the physical parameterisations (`--temperature-range`,
`--dewpoint-depression`) act between the targets of one model as before.

## 7. Gaussian head

`--gauss-data-types <targets>` (generator: `method="gauss"`) gives continuous
targets a predictive distribution like the "STO" temperature head of the Spain
intercomparison U-Net: the model predicts a mean μ and a standard deviation σ per
target and is trained with the Gaussian negative log-likelihood
(`--loss-criterion 16`, term `gauss_valid`; 17 / `gauss` for the hole region).

How it is built, and why it keeps the constraints:

- The regular output channel of the target *is* μ. Bounds scaling and the
  `--temperature-range` / `--dewpoint-depression` parameterisations apply to it
  unchanged, so Tmin ≤ Tmax and Td ≤ T hold for the predicted means by
  construction.
- σ comes from one extra decoder channel per Gaussian target, appended after
  all regular output channels (`softplus + --gauss-sigma-min`, in normalized
  units). The loss code splits these channels off before the per-channel
  losses run, so L1/VPD/DTR terms can be combined with the NLL via
  `--lambda-loss` (e.g. `lambda_loss="vpd_valid,1.0"` on top of `method="gauss"`).
- Evaluation writes μ as the usual output and σ in physical units to
  `<eval_name>_gauss_params.nc` (`sigma`), masked like the output.
- Works with the symmetric and the asymmetric net, and next to hurdle targets
  in the same model (a target can have only one of the two heads; not with
  `--hurdle-head features`).

Example (joint T/Td, Td ≤ T through the depression, asymmetric net):

```python
"t2m-td-ger-daily-gauss-asym":
    exp(["t2m", "dewpoint"], ["t2m", "dewpoint", "t850", "rh850", "rh700", "mslp", "u", "v"],
        box="ger", method="gauss", window=(1, 1), input_grid="native",
        static=TERRAIN_STATIC, asymmetric=True, dewpoint_depression="dewpoint,2t"),
```

Random draws (`--write-sample`, set by `method="gauss"`): one spatially
coherent draw per target, μ + σ·z, written to `<eval_name>_sample.nc`.

- **Constraints:** the draws are projected onto `--temperature-range` and
  `--dewpoint-depression`: where a draw has Tmin > Tmax both become their
  midpoint, and Td is capped at the drawn mean of the reference temperatures.
  Every draw therefore has Tmin ≤ Tmax and Td ≤ T (VPD ≥ 0), like the mean.
- **Correlated errors:** `--gauss-sample-corr ρ` (default 0 = independent)
  mixes one shared noise field into every Gaussian target,
  z_v = √ρ·z_shared + √(1−ρ)·z_v, so the drawn errors of Tmax, Tmin and Td
  have correlation ρ. Real errors of these variables are correlated; with
  independent draws, VPD computed from the draws has too much spread.
  Estimate ρ on a validation evaluation with `notebooks/estimate_gauss_corr.py`:
  it prints the correlation of the standardised errors (reference − μ)/σ
  between the targets, a suggested ρ, and the std of each standardised error
  (≈ 1 when σ is calibrated). One ρ for all pairs is a simplification; the
  script shows how different the pairs are.

### Joint VPD targets

Daily VPD (FAO-56) needs Tmax, Tmin and Td from one model, so that the three
are consistent on every cell and day: `--temperature-range 2tmax,2tmin` and
`--dewpoint-depression dewpoint,2tmax,2tmin` guarantee Tmin ≤ Tmax and
Td ≤ mean(Tmax, Tmin), hence VPD ≥ 0, **whatever the loss**. A plain L1 loss is
therefore enough for consistency; the VPD term of `--loss-criterion 15`
(`--vpd-data-types`) only adds weight on the VPD error itself (hot, dry days,
where the exponential saturation curve amplifies temperature errors). Whether
it helps is an experiment. Use full-value targets: the residual targets
(section 3) cannot use the constraints or the VPD loss, because both need
absolute temperatures.

| experiment | loss | head |
|---|---|---|
| `vpd-ger-daily-joint-asym` | plain L1 (`method="l1"`) | deterministic |
| `vpd-ger-daily-joint-asym-vpdloss` | L1 + VPD + diurnal range (loss 15 + `dtr_valid`) | deterministic |
| `vpd-ger-daily-joint-gauss-asym` | Gaussian NLL | μ + σ, consistent draws |

All three: native 2° inputs, the asymmetric net and the terrain fields; the
older `vpd-ger-daily-joint-upper-atmo` is the filled/CRAINet counterpart.

## 8. Domain: Central Europe at 0.125°

2° / 0.125° = 16 fine cells per coarse cell: four exact doublings for the
asymmetric decoder, pooled statics and blocky baselines that are exact 16×16
block operations, and the symmetric net's encoder level 4 coincides with the
2° grid. 0.125° (≈14 km) is still 2.5× CERRA's native 5.5 km. Scores are not
comparable with 0.1° runs (coarser target, less variance).

The box must span whole 2° cells: Central Europe 0–24°E, 42–58°N = 12×8 coarse
cells = 192×128 fine cells. Products carry the region name and the fine-grid
suffix: `cerra_dm_<var>_<year>_<tag>_ceu_0125deg.nc`, `..._ceu_2deg.nc`.

Recipe (all steps are opt-in; the defaults still produce the old Germany/0.1° files):

1. **Grid file:** `europe_0125deg.txt` in `CERRA_GRID_DIR` (lonlat, cell centres
   at x.0625 so the 2° cell edges fall on cell edges).
2. **Preprocessing** (`pre_process_cerra_indv_years_with_sub.py`), per variable:
   ```bash
   ... t2m 1985-2025 --land-only --region ceu --box 0,24,42,58 --fine-grid 0125deg \
       --daymax --daymin --residual
   ```
   `--region NAME --box LON1,LON2,LAT1,LAT2` replaces the hard-wired Germany crop
   (`ger` stays the default), `--fine-grid SUFFIX` generalises `--01deg`,
   `--margin` sets the coarse-remap source margin in `--region-only` mode. Statics
   (orography, land-sea mask) and the upper-air variables (without `--land-only`)
   go through the same call.
3. **Masks and blocky inputs** (`2a_grid_change_cerra_ger.py`, section 12): run
   it for the `ceu0125` experiments; it writes the masks those experiments point
   to (land in Germany, or all land of the box with `steady_region="boxland"`).
   Run it before `--residual`, which copies the masks for the `_res` keys.
4. **Terrain fields:** `terrain_features.py ... --reg ceu --res 0125deg` with the
   0.125° orography and the `_ceu_2deg` orography.
5. **Generator:** a box entry with its own fine grid,
   `BOXES["ceu0125"] = dict(reg="ceu", high_res="0125deg", dataset_name="cerra_ceu0125_mult_file", batch_size=32)`
   (in the experiment file since this change; before, the `ceu0125` examples
   failed with "unknown box")
   (the dataset grid is in `static/dataset_format.json`). Experiments on it use
   `box="ceu0125"`; `steady_region="boxland"` puts the loss on all land of the
   box. Example: `tp-ceu0125-daily-hurdle-asym`.

Loss region: for the asymmetric net prefer `steady_region="boxland"` — the
decoder sees many more training cells per day. Evaluate on Germany with the 4a
script's mask file regardless.

`AsymmetricNet` prints its stage grids at construction and flags stages that
are not integer multiples of the coarse grid.

## 9. Options from the reference implementation; paper U-Net baseline

Compared with the reference code of the Spain intercomparison
(deep4downscaling: `UnetTas`/`UnetPr`, `NLLGaussianLoss`, `NLLBerGammaLoss`,
`compute_preds_*`), a few choices differed. They are now options; the generator's
`hurdle` and `gauss` methods switch the recommended ones on.

| option | reference behaviour | default here |
|---|---|---|
| `--hurdle-loss-weighting joint\|balanced` | exact joint NLL: mean over all pixels of Bernoulli + wet·gamma | `joint` (the previous behaviour was `balanced`: gamma term averaged over wet pixels only, ≈ 1/wet-fraction upweighting) |
| `--hurdle-shift` | gamma fitted to the excess over the wet threshold, threshold added back when sampling | off (generator: on) |
| `--hurdle-k-min` | no floor on the gamma shape | 0.5 (needed by the Wilson–Hilferty sampler); lower it with `--hurdle-sampler exact` |
| `--hurdle-sampler wh\|exact` | independent exact gamma draws | `wh` (spatially correlated copula); `exact` for any k, no amount correlation |
| `--write-sample` | predictions are single random draws | off; on: `<name>_sample.nc`, one draw per target (hurdle member or μ + σ·correlated noise), same variable name as the output so the 4a script can evaluate it |

Why the sample file matters: the reference evaluates single draws, our output
file is the mean (p·μ or the member mean). Means score well on RMSE and
correlation and badly on variance and extremes; draws the other way round.
Evaluate both.

To reproduce a hurdle training from before this change exactly, pass
`--hurdle-loss-weighting balanced` (and `--hurdle-head conv1`).

### `--paper-unet`: the reference U-Net as a baseline

`model/paper_unet.py` ports `UnetTas`/`UnetPr` onto the repository's data
layout (same inputs as `--asymmetric`: statics first, predictors on their 2°
grid): UnitConv (2× conv + BN + ReLU) encoder with 3 max-pooling levels
(64/128/256/512), transposed-conv decoder with skips, super-resolution tail of
doublings without skips, 1×1 output conv, then the shared output head (so the
hurdle/Gaussian heads and the temperature constraints apply). The reference
uses no statics and no time window: `--paper-unet-statics` adds the statics
(pooled at the coarse grid and before the output layer); with `--lstm-steps`
the `--recurrent-steps` step is used. Options: `--paper-unet-base`,
`--paper-unet-levels`, `--paper-unet-kernel`, `--paper-unet-no-batch-norm`,
`--paper-unet-upsample-conv`. Examples: `tp-ceu0125-daily-hurdle-paper`,
`t2m-td-ceu0125-daily-gauss-paper`; for `tp_startday`
`tp-ger32-startday-hurdle-paper-localnorm-gerbox-era5` (without statics, as published)
and `tp-ger32-startday-hurdle-paper-terrain-localnorm-gerbox-era5`, with the data,
predictors and loss of `tp-ger32-startday-hurdle-asym-localnorm-gerbox-era5`.

The original symmetric CRAI U-Net (320 -> 10 -> 320, terrain at 0.1°) runs with the same
data and loss as `tp-ger32-startday-hurdle-sym-localnorm-gerbox-era5` (2° predictors
interpolated to 320 × 320 inside the model, `--fusion-level 0`) and
`tp-ger32-startday-hurdle-symdeep-localnorm-gerbox-era5` (2° predictors join at the
20 × 20 encoder level). Both read the native 2° files, also with the MPI-GE driver.

Number of doublings: the reference goes from 1.5° to 0.05° (factor 30) with only two
doublings after the decoder. Its predictors cover a much larger area (31 × 42 cells,
about 46° × 63°, padded to 64 × 64) than its output (256 × 256 cells, about 13° × 13°),
so the maps grow only by a factor of 4 in cells, and the network has to learn which
part of the input belongs to an output cell. Here input and output cover the same box
(16 × 16 cells of 2° and 320 × 320 cells of 0.1°), so five doublings are needed
(16 → 512, resized to 320) and every cell stays above its own location.

Using the reference code directly instead would lose the static fields, the
time window, the joint targets with Td ≤ T, the masks and the whole
QDM/loader/evaluation chain; the port gives the published architecture the
same inputs and metrics as the other two nets.

### Asymmetric net options modelled on it

`--asym-min-channels` (default 64, the reference tail width),
`--asym-double-conv` (second 3×3 block per decoder stage), `--asym-pad-pow2`
(zero-pad the coarse grid to powers of two for the encoder, mask 0, so small
boxes allow more levels), `--asym-static-features N` (learned features per
pyramid level instead of raw pooled statics). The examples switch all of them on.

### Precipitation loss variants (MSE, SQR, ASYM, STO) and replicas

The intercomparison trains precipitation with four losses. All four exist now,
as loss options on any of the three nets:

| name | setup | generator method |
|---|---|---|
| MSE | `--loss-criterion 18` (`mse_valid`) on the raw target | `mse` |
| SQR | MSE on √precipitation: `--precip-transform sqrt` (inverted at evaluation; `--precip-log-transform` is `--precip-transform log1p`) | `sqr` |
| ASYM | `--loss-criterion 19` (`asym_valid`): L1 + G(y)²·max(0, y − ŷ), G the per-cell gamma CDF of wet days (≥ 1 mm) fitted on the training years, computed in raw units | `asym` + `asym_params=<npz>` |
| STO | hurdle head, Bernoulli–gamma NLL, `--write-sample` for the random draw | `hurdle` |

The ASYM parameters come from `notebooks/fit_asym_gamma.py` (one gamma fit per
cell, pooled training years by default, `--per-year` for the reference
procedure); cells with too few wet days get weight ≈ 0.

Replicas: `exp(..., replicas=N)` expands an experiment into `<name>-r1 … -rN`
with different `--loop-random-seed` / `--cuda-random-seed` (and therefore
different run names). The example grid `tp-ceu0125-daily-{mse,sqr,asym}-paper`
has 3 seeds each; pick one replica at random and report the spread, as in the
paper.

Early stopping: the generator's defaults now average the validation loss
over 20 batches per check (`n_iters_val`, one check per `log_interval` = 200
iterations) and stop after 25 checks without a new lowest validation loss
(`--early-stopping-mode best`, the intercomparison's rule; `plateau` is the
original relative-slope criterion). `best.pth` is the lowest-validation-loss
model in both cases. These defaults are part of every experiment's hash, so all
regenerated configs get new run names; existing runs are not overwritten.

What was not copied from the protocol: the random 10 % validation split (the
repository's temporal split, 20 training + 10 validation years, avoids
autocorrelated leakage) and the exact epoch counts / learning rate / batch
size, which stay tunable.

The 4a script evaluates the sample files with `--nn-suffix sample`
(output files are the default); its default NN pattern now carries the region
(`cerra_dm_{var}_{reg}_{year}_crai_{nn}.nc`), so `ceu` runs resolve.

## 10. Local predictor standardisation

`--local-norm gridpoint|monthly` (`climatereconstructionai/utils/local_norm.py`)
turns the time-varying **inputs** into standardised anomalies against a
climatology of the training period before the usual global z-score of
`--normalize-data`:

```
gridpoint:  x'(t, y, x) = (x - mu(y, x)) / sd(y, x)
monthly:    x'(t, y, x) = (x - mu(month(t), y, x)) / sd(month(t), y, x)
```

as in the predictor standardisation of the CORDEX ML benchmark (Rossby-UNet:
local monthly climatologies; DetUNet: grid-point z-scores).

- Targets keep the global statistics: the losses (hurdle-gamma, ASYM, VPD,
  DTR), the bounds and the Tmin ≤ Tmax / Td ≤ T parameterisations
  de-normalise targets with one scalar per variable.
- Static entries (constant in time: orography, terrain fields) are detected
  and left unchanged. `--local-norm-types` restricts it to listed inputs.
- The statistics come from the training split only (after QDM and the
  precipitation transform), are stored in the checkpoint
  (`train_stats["local"]`) and always reused for validation and evaluation,
  also without `--use-train-stats`. `monthly` needs a decodable time axis.
- The global z-score that follows is different: without `--use-train-stats` it
  uses the mean / std of the evaluated file, which re-centres every year and
  removes the climate change signal again. With it, a future climate (MPI-GE)
  reaches the network as an anomaly against the training climate. Step 6
  (`6_apply_mpi_qdm.py`) sets the option for all member runs.

Generator examples: `vpd-ger-daily-joint-upper-atmo-localnorm` (the existing
VPD run with `local_norm="monthly"`) and `tp-ger-daily-hurdle-asym-localnorm`.
Unit tests: `tests/test_local_norm.py`.

## 11. Workflow overview

```
pre_process_cerra_indv_years_with_sub.py  --01deg [--daymax --daymin] [--residual]
        │   0.1° targets, 2° products, (residual targets <var>_res)
        ▼
2a_grid_change_cerra_ger.py <experiments> masks (1/0) + steady masks [--mode filled: blocky 0.1° inputs]
        │                                 (run before --residual for the mask copies)
        ▼
cerra_experiment_config.py                JSON lists + train/eval configs
cerra_experiments_old.py                  ablations / older experiments (CERRA_OLD_EXPERIMENTS=1)
        │   input_grid="native" → make_native_inputs_<exp>.sh if files are missing
        ▼
terrain_features.py (once)                dz, slope, aspect, tpi, coast_dist statics
        ▼
train / evaluate                          --hurdle-head direct|features|conv1
        │                                 --asymmetric (encoder on 2°, static pyramid)
        │                                 --gauss-data-types (mean + sigma, NLL)
        │                                 --paper-unet (published baseline)
        │                                 --local-norm gridpoint|monthly (inputs)
        │                                 --early-stopping-mode best (generator default)
        │                                 <name>_hurdle_params.nc for hurdle targets
        │                                 <name>_sample.nc with --write-sample
        ▼
add_coarse_back.py (residual runs)  →  4a_analysis_script.py (4a_submit_evaluation.sh)
        pass 1: metrics, NN | coarse input; fraction of gap closed (--fgc-*);
                VALUE metrics (Spearman, percentile biases, ROCSS, rain frequency)
        pass 2: deseasonalised metrics
        pass 3: CRPS, Brier / reliability (hurdle runs), dry/wet spells ≥ 10 days
        → <run>/analysis/ (stats file, maps, <tag>_prob_spell_maps.nc)
```

## 12. Masks: `notebooks/2a_grid_change_cerra_ger.py`

The script takes its whole setup from the experiment config and
`climatereconstructionai/variables.py`; there are no variable lists, tags or
regions to edit in it any more.

```
python3 notebooks/2a_grid_change_cerra_ger.py 'vpd-ger16-*' 'tp-ger32-startday-*'
python3 notebooks/2a_grid_change_cerra_ger.py --dry-run '*-ger32-*'     # list only
python3 notebooks/2a_grid_change_cerra_ger.py --mode filled --overwrite rzwc-ger16-daily-agg-boxland
```

- **Selection:** experiment names or wildcards as in `cerra_experiment_config.py`
  (default `EXPERIMENTS` in its settings block: all ger16 / ger32 experiments).
  The config holds the three working-set experiments; for the ablations and
  older ones (`cerra_experiments_old.py`) set `CERRA_OLD_EXPERIMENTS=1` for 2a
  as well.
  For each one it writes exactly the mask files the config's JSON lists refer to,
  for the years of `--splits` (default train, val, test).
- **Mode:** `masks` (default) writes only masks; `filled` also the blocky 0.1°
  inputs of the filled (non-native) experiments.
- **Mask values:** 1 where the data the model reads has a value, 0 where it is
  NaN (int8); steady masks 1 = in the loss, 0 = not. (A NaN in a mask file,
  e.g. from another tool, is read as 0 by the loader.)
  Sources: the 0.1° product of the variable (inputs, targets), the static file
  (statics), the 2° file the native runs read (`*_nnfill.nc`, made by
  `make_native_inputs_<exp>.sh` -- run that first), the ERA5 product block-filled
  on the 0.1° grid (filled ERA5 inputs).
- **Statics** (`static=True` in variables.py) exist only for `STATIC_YEAR` (2005):
  one data file and one mask file each.
- **Steady masks:** only for the targets of each selected experiment (the loader
  reads them only for the targets), for the box and `steady_region` of the
  experiment. A target without its own steady field (`steady_from`: dewpoint and
  relative_humidity -> t2m, tp_startday -> tp, `*_res` -> their base) gets that
  field's mask under its own name. A new target needs `steady=True` or
  `steady_from` in `variables.py` (the config refuses it otherwise). The region
  comes from `STEADY_REGIONS`, always limited to cells where the field has values:

  | `steady_region` | cells | file infix |
  |---|---|---|
  | `""` (default), `"germany"` | land inside / touching the German border | none / `_germany` |
  | `"boxland"` | all land of the box | `_boxland` |
  | `"ger16"` | land of the 16 x 16° box 2–18E, 43–59N | `_ger16` |

  `ger16` on the ger32 box covers the same cells as `boxland` on ger16, so the two
  boxes can be compared with the same loss area. Land = land-sea fraction ≥ 0.5.
  The elevation cut of the old script (`OROG_MAX_M`, 10000 m = off) is gone.
- **Rerun:** files that exist are skipped; `--overwrite` rewrites them. Output is
  written to a temporary file and renamed, so an interrupted run leaves no partial
  file behind. Missing source files are listed (nothing is written for them).
- **Tags from variables.py:** `other` (target/product tag), `other_filled`
  (statics without missing values on ger16 / ger32), `input_other` (products read
  as predictors, e.g. the not land-masked upper-air fields), `src_folder` (u, v:
  products in `uv/`). The global default tag is `remapcon_land_thr0.5` (old ger box);
  on ger16 / ger32 the 0.1° products were processed **without** `--land-only`, so
  `exp()` gives every variable without its own `other` the plain tag `remapcon`
  (files `cerra_dm_<var>_<year>_remapcon_d01_<box>_01deg.nc`, no `_land_thr0.5`),
  including the `steady_from` bases of the targets; the 2° native-input products
  keep the global tag.

The legacy pipelines of the old script (`single`, coarse values at the cell
centres only, old 0.05° Germany setup) are not part of it any more; the
notebooks `2a_grid_change_cerra_*.ipynb` still have them.

### Testing status

Python files compile; the new head's channel mapping and the experiment
generator's native mode (data-types order, templates, JSON lists, prep script)
were checked offline. The PyTorch and cdo paths were **not** run: before a full
training, run a short job (e.g. `--max-iter 200`) plus an evaluation for one
hurdle run (`direct` and `features`), one residual run, one native run and one
asymmetric run (`tp-ger-daily-hurdle-asym`) and one Gaussian-head run
(`t2m-td-ger-daily-gauss-asym`).

Checked offline in addition: the closed-form hurdle-gamma CRPS against
numerical integration (agrees to 5 decimals) and Monte-Carlo, the exceedance
probabilities (calibrated on synthetic data), the spell counting on
hand-made series, and pass 3 of the 4a script end to end on synthetic data
with stubbed file loaders (no real NetCDF files, xarray not available
offline). `--local-norm` has unit tests (`tests/test_local_norm.py`).

## 13. Perfect-prognosis assumption diagnostics

`python -m climatereconstructionai.pp_diagnostics` tests the two
predictor-side perfect-prognosis assumptions of Maraun & Widmann (2018) that
Quesada-Chacón et al. (2023, doi:10.1029/2023EF003531) check before trusting a
projected ensemble, on the 2° input grid and over the calibration period:

1. **bias-free predictors**: per variable and ensemble member, the raw and the
   QDM-corrected driving fields (e.g. MPI-GE historical) are compared against
   the reference (ERA5) with relative mean bias, variance ratio and the
   two-sample KS statistic + p-value (the portrait-plot metrics of their
   Fig. 4; ideal 0, 1, p >= 0.05). The corrected fields should be clearly
   closer to the ideal than the raw ones — this measures whether the QDM
   actually closed the gap.
2. **informativeness / time-invariance**: range coverage, the fraction of
   driving values inside the reference training period's [min, max], per
   variable (pooled; per cell with `--maps-out`). A unit or grid mismatch
   between the datasets (their total-cloud-cover [0,1] vs [0,100] anecdote)
   shows up as coverage near 0; future-climate values outside the training
   range as coverage < 1.

```bash
python -m climatereconstructionai.pp_diagnostics \
    --ref "/work/.../era5_data/{key}/era5_dm_{var}_*_{reg}_2deg.nc" \
    --mod "/work/mpige_2deg/{key}/{key}_day_MPI-ESM1-2-LR_historical_*.nc" \
    --qdm-mod "/work/mpige_2deg_qdm/{key}/{key}_day_MPI-ESM1-2-LR_historical_*_qdm.nc" \
    --vars t2m,tp,q850 --keys auto \
    --period 1985-2014 --time-floor D \
    --out pp_diagnostics.csv --maps-out pp_coverage.nc
```

`--vars` takes `MOD_NAME[:REF_NAME]` as in `quantile_mapping.ensemble` (folder
keys of `variables.py` work); members are grouped from the file names
(`--member-regex`). Output: a CSV with one row per variable/member/dataset
(raw, qdm), a printed member-mean summary, and optionally a NetCDF with the
per-cell coverage maps (`cov_<var>_<dataset>`, member/lat/lon). Statistics pool
all cells and time steps (NaNs masked); the KS test is subsampled to
`--ks-max-points` values (fixed seed). Tests: `tests/test_pp_diagnostics.py`,
including an end-to-end check that QDM-corrected fields score closer to the
ideal than raw ones.
