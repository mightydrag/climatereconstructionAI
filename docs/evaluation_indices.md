# Evaluation indices

What the numbers in the evaluation output mean, how they are calculated and how to
read them.

- **Step 7** (`7_evaluate_mpi.sh` → `4b_climate_evaluation.py`, `climate_extras.py`):
  downscaled MPI-GE runs. Sections 2 to 7.
- **Step 4** (`4a_submit_evaluation.sh` → `4a_analysis_script.py`): runs driven by ERA5
  in the test period 2020–2025. Section 8.

How to run the scripts: `input/slurm-scripts/WORKFLOW_mpi_ge.md` and
`docs/cerra_downscaling.md`.

## Contents

1. [Which index for which run](#1-which-index-for-which-run)
2. [How to read the step 7 output](#2-how-to-read-the-step-7-output)
3. [Mean, variability and quantiles](#3-mean-variability-and-quantiles)
4. [Precipitation indices](#4-precipitation-indices)
5. [Temperature indices](#5-temperature-indices)
6. [Comparing whole distributions and fields](#6-comparing-whole-distributions-and-fields)
7. [Bias in percent, map RMSE and gap closed](#7-bias-in-percent-map-rmse-and-gap-closed)
8. [Day-by-day scores (step 4 only)](#8-day-by-day-scores-step-4-only)
9. [`output` or `sample`?](#9-output-or-sample)
10. [Suggested set for `tp_startday`](#10-suggested-set-for-tp_startday)
11. [Climate change signal vs the GCM signal (scenario runs)](#11-climate-change-signal-vs-the-gcm-signal-scenario-runs)
12. [References](#12-references)

## 1. Which index for which run

MPI-GE is a free-running climate model. Its 1 March 1990 is not the real 1 March 1990.

| Run | Same days as the reference? | Usable |
|---|---|---|
| ERA5 → network, compared with CERRA | yes | everything |
| MPI-GE → network, compared with CERRA | **no** | only statistics of a whole period |

Day-by-day scores (RMSE of the daily values, correlation, R², CRPS, Brier score, ROC)
are poor for an MPI-GE run even if its climate is perfect. Step 7 leaves them out.

## 2. How to read the step 7 output

| Term | Meaning |
|---|---|
| `reference`, `ref` | CERRA (`--ref cerra`) or HYRAS |
| `NN` | your network driven by MPI-GE; mean over the members |
| `(std)`, `NN std` | spread between the members; `nan` for one member |
| `coarse` | MPI-GE itself on the 2° grid, interpolated to 0.1° |
| `ANN`, `DJF`, `MAM`, `JJA`, `SON` | whole year and seasons; DJF is January, February and December of the **same** calendar year |

Unless stated otherwise, an index is calculated for each grid cell and member, then
averaged over the cells of the evaluation area. All cells have the same weight. Units are
those of the file, mm/day for precipitation.

| File | Content |
|---|---|
| `<tag>_climate_stats.txt` | all tables |
| `<tag>_value_metrics.pdf` | definitions, tables and figures |
| `<tag>_climate_bias.csv` | relative bias and map RMSE |
| `<tag>_climate_members.csv` | area mean per member |
| `<tag>_climate_maps.nc` | map of each index |

### Plots and figures

All figures are also embedded in `<tag>_value_metrics.pdf`. NN lines show the member
mean; when there are several members, the shaded band is the member min–max range
(violin plots show the full distribution).

| Figure | What it shows |
|---|---|
| `<tag>_climate_summary.png` | Seasonal area means of the main metrics (mean, std, P98, KSS, wet-day freq, Rx1day). Reference as black dash, NN as **violin plots** (member distribution per season), coarse as orange squares |
| `<tag>_climate_pdfs.png` | Probability density of all daily values per season, log–log for precipitation. Individual NN members as thin lines, member mean as thick blue, reference black |
| `<tag>_climate_doy.png` | Day-of-year climatology: mean (thick), P05 and P95 (thin). NN member range as shaded band |
| `<tag>_climate_maps.png` / `_maps2.png` / `_maps3.png` | Maps of each metric (ANN): reference value, NN bias/ratio, coarse bias/ratio. Area mean in the title |
| `<tag>_climate_qq.png` | Q-Q plot of all cells: reference quantiles P1–P99.95 on x, model on y. Diagonal = perfect. Thin lines = individual NN members, thick = member mean with range band. Log–log for precipitation. P99 marked |
| `<tag>_point_<name>.png` | Point statistics (e.g. Hamburg): monthly mean, monthly std or wet-day share, and a Q-Q plot of the point's daily values |
| `<tag>_climate_bias_boxes.png` | Box plots (25–75 % box, 5–95 % whiskers) of the per-cell bias of each metric, relative (%) or absolute. NN and coarse side by side |
| `<tag>_climate_spatial.png` | Precipitation spatial structure: daily wet-area CDF, and block-mean std/P99 as model/reference ratio vs block size |
| `<tag>_climate_lhd_ralsd.png` | Whole-year histogram (log y) and radially averaged power spectrum (log–log, wavelength in km). LHD and RALSD values in dB in the legend |
| `<tag>_climate_gap_closed.png` | Heatmap of gap closed per metric × season (red = better than coarse, blue = worse). Values annotated in each cell |

## 3. Mean, variability and quantiles

"Perfect" means: equal to the reference value.

| Key | Definition | What it tells you |
|---|---|---|
| `mean` | mean of the daily values | overall too wet / dry, too warm / cold |
| `std` | standard deviation of the daily values | too small: fields too smooth |
| `skewness` | mean((x − mean)³) / std³ | asymmetry; large for precipitation |
| `q2`, `q10`, `q50`, `q90`, `q98`, `q99` | quantiles P02 … P99 of all daily values, dry days included | which part of the distribution is wrong. P02 and P10 of precipitation are usually 0 mm. `q99` is only calculated for precipitation |
| `ac1` | correlation of consecutive days (lag 1) within the season | persistence of the weather |
| `interannual_std` | standard deviation of the yearly (or seasonal) means | year-to-year variability; needs many years |
| `ac_amplitude` | maximum − minimum of the mean annual cycle, smoothed over 31 days | strength of the annual cycle |
| `ac_phase` | day of the year of its maximum | timing. The year is circular: 360 and 5 are 10 days apart, but their area mean is not meaningful. Look at the map |
| `ac_rel_amplitude` | `ac_amplitude` / mean (precipitation) | annual cycle relative to the total |

Variance ratio = (`std` of the NN / `std` of the reference)².

## 4. Precipitation indices

Wet day: at least 1 mm/day (`--wet-threshold`).

| Key | Name | Definition | What it tells you |
|---|---|---|---|
| `wet_day_freq` | R01 | share of days that are wet | too high: too much light rain |
| `wet_day_intensity` | SDII | mean precipitation of the wet days | with R01: a correct mean can hide too many but too weak rain days |
| `rx1day` | Rx1day | highest daily value of each year (or season), averaged over the years | extremes; noisy for short periods |

**Dry and wet spells** (whole year). A long spell has at least 10 days (`--spell-days`).

| Key (`dry_…` / `wet_…`) | Definition |
|---|---|
| `spells_per_year` | long spells per year |
| `spell_days_per_year` | days per year inside long spells |
| `annual_longest_spell` | longest spell of each year, mean over the years |
| `annual_longest_spell_median` | the same as median (VALUE: DryAMS, WetAMS) |

If spells are too short, compare `ac1` as well. Possible reasons: MPI-GE changes its
weather too quickly, or the random draw of `sample`, which is independent from day to day
(section 9).

## 5. Temperature indices

| Key | Definition |
|---|---|
| `freq_fb0` | share of days below 0 °C (FB0) |
| `freq_fa20`, `freq_fa25` | share of days above 20 °C / 25 °C (FA20, FA25) |
| `cold_annual_longest_spell_median` | median of the longest spell per year below the reference P10 of the cell (ColdAMS) |
| `warm_annual_longest_spell_median` | the same above the reference P90 (WarmAMS) |

## 6. Comparing whole distributions and fields

These are distances to the reference. **0 is perfect, smaller is better.**

### KSS (`kss`), Kolmogorov-Smirnov statistic

Largest vertical distance between the two cumulative distributions F:

$$KSS = \max_x |F_{NN}(x) - F_{ref}(x)|$$

Range 0 to 1. Most sensitive in the middle of the distribution, hardly to extremes.
Calculated per cell from 199 quantiles.

### Quantile distance (`quantile_distance`)

In the step 7 climate evaluation, this is an estimate of the Earth Mover's /
Wasserstein-1 distance (EMD): the mean absolute difference between 49
corresponding quantiles from P01 to P99, in the variable's units. The most
extreme 1 % on both sides is excluded; 0 means identical distributions.

Step 4 instead labels its related 199-quantile metric `EMD`; see
[section 8](#8-day-by-day-scores-step-4-only) for that definition and its FGC.

### LHD (`lhd`), logarithmic histogram distance

Compares the histograms of all days and cells, with 1 mm bins (`--lhd-bin-width`;
0.5 for other variables):

$$LHD = \sqrt{\frac{1}{B}\sum_{b=1}^{B}\left(10\,\log_{10}\frac{H_{NN}(b)}{H_{ref}(b)}\right)^2}$$

H(b) is the share of all values in bin b. Unit: dB. All bins count equally, so rare heavy
rain has as much weight as light rain. As a guide, 3 dB means that the frequencies
differ by a factor of about 2, and 10 dB by a factor of 10.

Only bins with more than 10 values in **both** data sets are used. If the network never
produces the heaviest rain, those bins are missing from the number. Check
`<tag>_climate_lhd_ralsd.png`.

### RALSD (`ralsd`), radially averaged log spectral distance

Shows whether the fields have the right amount of structure at each spatial scale. The
power spectrum P(k) of each daily field is averaged over all directions, then:

$$RALSD = \sqrt{\frac{1}{K}\sum_{k=1}^{K}\left(10\,\log_{10}\frac{P_{NN}(k)}{P_{ref}(k)}\right)^2}$$

Unit: dB. The number does not show the direction of the error, the figure does:

- NN line below the reference at short wavelengths: too smooth
- NN line above it: too noisy or patchy

Differences from Harris et al. (2022):

- The spectra are averaged over all days **before** they are compared, because the days
  of MPI-GE and CERRA do not belong together. Harris et al. compare single images and
  average the distances.
- Cells outside the evaluation area are set to 0 in all data sets.
- The area mean (k = 0) is left out.

Use LHD and RALSD to compare your own runs. Published values are based on other bins,
areas and averaging.

### Spatial structure (precipitation)

- **Daily wet area:** share of the cells that are wet on a day. The table has its mean,
  spread, P95 and the share of days with almost no rain (< 1 % of the cells) or rain
  nearly everywhere (> 90 %).
- **Block means:** the field is averaged over blocks of 5, 10, 20 and 40 cells (0.5° to 4°)
  and over the whole area. The table has standard deviation, P95, P99 and Rx1day.
  If they are right for single cells but too small for large blocks, the rain is too
  patchy: single cells are fine, but they do not get wet together.

### Quantile (Q-Q) plot

Quantiles of the model against those of the reference. On the diagonal: equal. Points
below it on the right: heavy rain is too weak.

## 7. Bias in percent, map RMSE and gap closed

**Relative bias [%]** = 100 × (NN / reference − 1), from the area means. Empty for
temperatures, which have no natural zero, and where the reference is almost 0, e.g. P02
of precipitation.

**Map RMSE.** The index is first calculated per cell and averaged over the members, then:

$$RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(I_{NN,i} - I_{ref,i}\right)^2}$$

over the N cells. In the area mean, regions that are too wet and too dry cancel out. Here
they do not. This is the RMSE of a **climatology** and valid for MPI-GE, unlike the RMSE
of the daily values.

**Gap closed** compares the network with MPI-GE used directly:

$$gap\ closed = 1 - \frac{|NN - ref|}{|coarse - ref|}$$

For KSS, quantile distance, LHD, RALSD and map RMSE: 1 − NN / coarse.

| Value | Meaning |
|---|---|
| 1 | same as the reference |
| 0.5 | half of the error of the coarse input is left |
| 0 | no better than the coarse input |
| < 0 | worse than the coarse input |
| `nan` | no coarse input, or it is already as good as the reference (less than 5 % off, `--fgc-min-gap`) |

If the coarse error is small, gap closed becomes strongly negative very easily. Always
look at the bias too.

## 8. Day-by-day scores (step 4 only)

For ERA5-driven runs. ŷ is the prediction, y the reference on the same day.

| Score | Definition | Perfect |
|---|---|---|
| Bias | mean(ŷ − y) | 0 |
| RMSE | √mean((ŷ − y)²); large errors count more | 0 |
| ubRMSE | √(RMSE² − bias²): error without the mean bias | 0 |
| MAE | mean(\|ŷ − y\|) | 0 |
| Explained variance (EV) | 1 − var(ŷ − y) / var(y); ignores a constant bias | 1 |
| Pearson correlation, R² | linear relation; `R²` here is the **squared correlation**, not 1 − SSE/SST | 1 |
| Spearman correlation | correlation of the ranks; better suited to precipitation | 1 |
| Variance ratio | var(ŷ) / var(y) | 1 |
| Percentile bias | P02, P50 and P98 of ŷ minus those of y, by default divided by the mean of y | 0 |
| KGE | 1 − √((r − 1)² + (α − 1)² + (β − 1)²); r correlation, α ratio of the standard deviations, β ratio of the means | 1 |
| ROCSS | 2 × AUC − 1: does the model separate days with and without an event, e.g. rain above P90? 0 = no skill | 1 |
| PSS | **Peirce** skill score: hit rate − false alarm rate | 1 |
| Brier score | mean((p − o)²); p predicted probability, o = 1 if the event happened, else 0 | 0 |
| BSS | 1 − Brier / Brier of a simple forecast; 0 = no better | 1 |
| CRPS | error of the whole predicted distribution; equals the MAE for a single value | 0 |
| Hit rate, FAR, CSI | hits / events; false alarms / predicted events; hits / (hits + misses + false alarms) | 1, 0, 1 |
| Fraction of gap closed (FGC) | 1 − MAE(NN) / MAE(coarse); see section 7 | 1 |

**EMD in the per-metric FGC table.** Step 4 calls its Earth Mover's /
Wasserstein-1 distance `EMD`. It is approximated by the mean absolute difference
between 199 corresponding quantiles from P01 to P99, in the variable's units;
0 means identical distributions. The reported FGC is
`1 - EMD_NN / EMD_coarse`, where both distances are measured against the
reference: 1 = gap closed, 0 = no gain, and < 0 = worse than the coarse input.
This is a distribution metric, not a day-by-day error, and uses a different
quantile grid from step 7's 49-quantile
[`quantile_distance`](#6-comparing-whole-distributions-and-fields).

**Do the dry spells match day by day?** Step 4 scores each day and cell as "inside a dry
spell of at least 10 days" (`--spell-days`), section `Dry / wet spells` of the stats file:

| Forecast | Use it for |
|---|---|
| `sample` | number and length of spells. As a match of days it is strict: one randomly placed wet day breaks a spell |
| `P(wet)>0.5` | matching days; has too many and too long dry spells |
| Probability of being in a spell | matching days without this bias: Brier skill, reliability, CSI for probability >= 0.5 |

The probability is calculated exactly from the daily rain probabilities. It assumes, like
`sample`, that the random part of one day is independent of the next. If the expected
number of days in dry spells is clearly below the reference although the number of dry days
is right, that assumption is too simple.

**PSS has two meanings.** In this repository it is the Peirce skill score, for events. In
climate papers, PSS is often the **Perkins** skill score: the overlap of two histograms,
Σ min(p, q), 1 = identical. The scripts do not calculate it. For daily precipitation most
values fall into the first bin, so the Perkins score is high for almost every model. KSS
and LHD show more.

Step 4 also has the indices of sections 3 to 5 for the same days, e.g. SDII, Rx1day, TXx
(highest daily maximum temperature of the year), TNn (lowest daily minimum) and spells.

## 9. `output` or `sample`?

For each day and cell, the hurdle-gamma network predicts a probability of rain p and a
gamma distribution of the amount.

| File | Content | Use it for |
|---|---|---|
| `…_output.nc` | expected value (probability × mean amount) | bias, RMSE, MAE, correlation |
| `…_sample.nc` | one random draw from the distribution | wet days, quantiles, extremes, spells, spatial structure |
| `…_hurdle_params.nc` | p, shape and mean of the distribution | CRPS, Brier score, new draws |

`output` is too smooth by design: too many days with a little rain, too few with a lot.
Step 7 uses `sample` automatically.

**How `sample` is drawn**

1. Two random fields are made per day, one for wet / dry and one for the amount.
2. Both are smoothed with a Gaussian kernel, so that neighbouring cells get similar random
   numbers and rain falls in connected areas.
3. Each random number is translated into rain or no rain with p, and into an amount with
   the gamma distribution.

Driving occurrence and amount with two correlated Gaussian fields is an established
approach (Berrocal et al. 2008; for neural networks, a spatial Gaussian copula: Huk et al.
2023).

**Limits**

- The kernel width `--hurdle-sigma-px 6` (60 km at 0.1°) is a setting of this repository,
  not a value from the literature, and has not been fitted to CERRA. The correlation of
  the random numbers is exp(−d² / 4σ²): 0.78 at 60 km, 0.37 at 120 km, 0.11 at 180 km.
- It is the same in all seasons and directions, although summer showers are smaller than
  winter fronts.
- The fields of consecutive days are independent. Persistence only comes from the
  weather in the predictors.

RALSD and the block means show whether the width fits. Tune it on the validation years
2015–2019, not on the test period.

## 10. Suggested set for `tp_startday`

| Question | Index |
|---|---|
| Is the amount right? | `mean`, relative bias |
| Too many weak rain days? | `wet_day_freq` (R01), `wet_day_intensity` (SDII) |
| Are the extremes right? | `q99`, `rx1day`, LHD |
| Is it right in each region? | map RMSE |
| Do the fields look like real rain? | RALSD, block means |
| Dry periods? | `dry_annual_longest_spell_median`, `ac1` |
| Variability between years? | `interannual_std` |
| Better than MPI-GE itself? | gap closed |

Extremes, spells and `interannual_std` need many years: use several members and at least
20 to 30 years.

CERRA is a reanalysis, not an observation. A perfect value means that the network
reproduces CERRA, including its errors.

## 11. Climate change signal vs the GCM signal (scenario runs)

`4b_signal_evaluation.py` (after both step-7 evaluations of `WORKFLOW_mpi_ge.md`
exist) follows González-Abad & Gutiérrez (2025, doi:10.1175/AIES-D-24-0121.1,
Figs. 7–10): the climate change signal of the downscaled run,
`delta NN = nn_scenario − nn_historical`, is compared with the driving model's
own signal, `delta GCM = coarse_scenario − coarse_historical`, per index
(default: the paper's set — mean, R01, SDII, Rx1day, P99 for precipitation;
mean, P02/P98, std, interannual std, threshold frequencies for temperature).

| Score | Definition | Perfect |
|---|---|---|
| `signal_rmse` | RMSE over the cells of `delta NN − delta GCM` | 0 |
| `pattern_corr` | Pearson correlation of the two signal maps over the cells | 1 |
| `magnitude_diff` | area mean of `delta NN` − area mean of `delta GCM` | 0 |
| `magnitude_ratio` | area mean of `delta NN` / area mean of `delta GCM` (NaN if the GCM signal is 0) | 1 |
| `member_spread_std` | std over the members of each member's area-mean signal (from the two `*_climate_members.csv`) | small |

Outputs: `<tag>_signal_stats.txt`, `<tag>_signal.csv`, `<tag>_signal_maps.nc`
(`delta_NN_*`, `delta_GCM_*`, `signal_residual_*` maps) and
`<tag>_signal_maps.png` (GCM signal, NN signal, difference per index). The
maps are member means; the member spread is of the area-mean signal, because
`4b` writes only member-mean maps.

The paper's warning applies here: a good historical assessment cannot certify
a scenario — extrapolation failures (trend artifacts, wrong extreme-value
changes) are only visible in this signal comparison. For the stochastic head,
the extremes of the scenario (Rx1day, P99) are part of the signal: the paper
found that distributional (STO) losses overestimate the Rx1day signal.

## 12. References

- Berrocal, Raftery and Gneiting (2008): Probabilistic quantitative precipitation field
  forecasting using a two-stage spatial model. Annals of Applied Statistics 2(4),
  1170–1193. [arXiv:0901.3484](https://arxiv.org/pdf/0901.3484)
- González-Abad & Gutiérrez (2025): Are deep learning methods suitable for downscaling
  global climate projections? An intercomparison for temperature and precipitation over
  Spain. Artif. Intell. Earth Syst. 4(4), e240121.
  [doi:10.1175/AIES-D-24-0121.1](https://doi.org/10.1175/AIES-D-24-0121.1)
- Gutiérrez et al. (2019): An intercomparison of a large ensemble of statistical
  downscaling methods over Europe: Results from the VALUE perfect predictor
  cross-validation experiment. Int. J. Climatol. 39, 3750–3785.
  [doi:10.1002/joc.5462](https://doi.org/10.1002/joc.5462)
- Harris et al. (2022): A Generative Deep Learning Approach to Stochastic Downscaling of
  Precipitation Forecasts. JAMES 14(10), e2022MS003120 (RALSD).
  [doi:10.1029/2022MS003120](https://doi.org/10.1029/2022MS003120)
- Huk, Adewoyin and Dutta (2023): Probabilistic Rainfall Downscaling: Joint Generalized
  Neural Models with Censored Spatial Gaussian Copula.
  [arXiv:2308.09827](https://arxiv.org/pdf/2308.09827)
- Maraun et al. (2015): VALUE: A framework to validate downscaling approaches for climate
  change studies. Earth's Future 3, 1–14.
- LHD with the same formula (10 log, in dB): An intercomparison of generative machine
  learning methods for downscaling precipitation at fine spatial scales.
  [arXiv:2512.13987](https://arxiv.org/pdf/2512.13987)
