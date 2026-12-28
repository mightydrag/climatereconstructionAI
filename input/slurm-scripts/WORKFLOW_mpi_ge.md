# Workflow: from training to downscaled MPI-GE

All steps with commands, for the precipitation model (`tp_startday`, box ger32).
The VPD and soil water runs work the same way with their own eval config.
Background on the options: [`docs/cerra_downscaling.md`](../../docs/cerra_downscaling.md).

| Step | What | Script |
|---|---|---|
| 1 | define and write the configs | `notebooks/cerra_experiment_config.py` |
| 2 | train | `submit-train-cerra.sh` |
| 3 | test against CERRA, 2020–2025 | `submit-eval-mean-sample.sh` |
| 4 | prepare and bias-correct MPI-GE (QDM against ERA5) | `submit-qdm-mpige.sh` |
| 5 | run the network with MPI-GE | `6_srun_apply_mpi.sh` (runs `6_apply_mpi_qdm.py`) |
| 6 | evaluate the climate | `7_evaluate_mpi.sh` |
| 7 | future scenario | steps 5 and 6 with `--ssp` |

**From step 3 on, one file identifies the run: its eval config.** It holds the
predictors, box and model name the network was trained with. Later changes of
`cerra_experiment_config.py` therefore do not affect a run that is already trained.

## 0. Setup

Run everything on Levante, from the repository folder:

```bash
cd /work/uo1075/u244085/trees_in_the_city/ML_downscaling/Physics-Informed-CNN-Reconstructions
mamba activate crai
module load cdo
S=./input/slurm-scripts
```

Needed beforehand: the CERRA targets and static fields (0.1°) and the ERA5
predictors (2°), including the next-day `lead1` files, for 1985–2025.

## 1. Write the configs

Settings are in sections 2 and 3 of `notebooks/cerra_experiment_config.py`.

```bash
EXP=tp-ger32-startday-hurdle-asym-localnorm-gerbox-era5
python3 notebooks/cerra_experiment_config.py list                 # all experiments
python3 notebooks/2a_grid_change_cerra_ger.py "$EXP" --mode masks # masks, once per box and predictor list
python3 notebooks/cerra_experiment_config.py "$EXP" "$EXP-smoke"  # config files, lists missing data
```

This writes two files per run to `input/levante/`: `train-cnn-cerra-<run>.txt` and
`eval-cnn-cerra-<run>.txt`. `<run>` ends in a hash of the settings.

Set both names for the following steps (file names only, no folder):

```bash
ls -t input/levante/*tp-ger32-startday* | head
TRAIN=train-cnn-cerra-<run>.txt
CFG=eval-cnn-cerra-<run>.txt        # same <run>
```

## 2. Train

```bash
$S/submit-train-cerra.sh "$TRAIN"
squeue -u "$USER"
```

Run the smoke test (500 iterations) first: same command with the
`train-cnn-cerra-...-smoke-...txt` file.

Check the result:

```bash
ls -lt snapshots/tp_startday/<run-name>/ckpt/ | head              # <run-name> = cerra-<run>
```

| Found | Meaning | Do |
|---|---|---|
| `best.pth` | training finished | continue with step 3 |
| only numbers | stopped at the 6 h limit, crashed or still running | if no job is running, submit the same command again; it resumes from the last checkpoint |
| nothing | no checkpoint saved yet | read `input/slurm-scripts/train_slurm_output/` |

After a restart, `best.pth` is the best model since that restart. Without
`best.pth`, steps 3 and 5 use the newest numbered checkpoint (`Using model:` in
the log). To choose one, put `MODEL_NAMES=24000` in front of the command, and use
the same checkpoint in steps 3, 5 and 7.

## 3. Test against CERRA (2020–2025)

```bash
$S/submit-eval-mean-sample.sh "$CFG"
```

For a hurdle run this sets `--n-ensemble-members 1` in the eval config (output = exact
mean), submits the inference and, after it has succeeded, one 4a job each for `output`
(`analysis_mean/`) and `sample` (`analysis_sample/`), and one SPI job (`analysis_spi/`,
precipitation only, off with `SPI=0`). Runs without a sample (VPD, soil moisture) get one
4a job for `output` (`analysis/`). If the inference fails, the other jobs are cancelled.
`--no-inference` only repeats the 4a and SPI jobs. The inference overwrites the files in
`data/`.

Use `output` for bias, RMSE and correlation, and `sample` for variance, extremes
and spells.

## 4. Prepare and bias-correct MPI-GE

Three jobs, each started when the previous one has succeeded. `--eval-config`
selects the predictors and the box. The historical run and the scenario
(default ssp370) are processed together.

```bash
MEM='r?i1p1f1'          # members 1-9 for a first test; 'r*i1p1f1' for all
jid() { tee /dev/stderr | sed -n 's/.*submitted: job id \([0-9]*\).*/\1/p'; }

J1=$($S/submit-qdm-mpige.sh -t 04:00:00 -- preprocess --eval-config "$CFG" --members "$MEM" | jid)
J2=$($S/submit-qdm-mpige.sh -t 04:00:00 --dependency=afterok:$J1 -- fit --eval-config "$CFG" --members "$MEM" | jid)
J3=$($S/submit-qdm-mpige.sh -t 04:00:00 --dependency=afterok:$J2 -- apply --eval-config "$CFG" --members "$MEM" | jid)
```

| Stage | Does | Writes to `/work/uo1075/u244085/` |
|---|---|---|
| `preprocess` | reads CMIP6 from the DKRZ pool, remaps to the 2° grid | `mpi-ge_ger32/` |
| `fit` | QDM per predictor against ERA5, calibration 1985–2015 | `qdm_mpige_ger32/` |
| `apply` | corrects every member | `mpige_2deg_qdm_ger32/` |

Check before going on:

```bash
grep -h "MISSING\|FAILED\|ERROR" $S/qdm_slurm_output/qdm-mpige-*.{o,e}*   # job logs
grep -il "error" qdm-mpige_fit_*.log qdm-mpige_apply_*.log                # one log per predictor, in the repository folder
ls /work/uo1075/u244085/mpige_2deg_qdm_ger32/                             # one folder per predictor
```

`MISSING` lists members without a predictor (500 hPa humidity may be missing for
some). Step 5 skips those members.

A different run with the same or fewer predictors can reuse these files. After
adding predictors, repeat step 4 with the new eval config.

## 5. Run the network with MPI-GE

Wait until the `apply` job has **finished**: this script looks for the corrected
files and splits them into years right away, before it submits the jobs.

```bash
$S/6_srun_apply_mpi.sh "$CFG" --historical --dry-run        # check members and files
$S/6_srun_apply_mpi.sh "$CFG" --historical
```

- The wrapper runs `6_apply_mpi_qdm.py` on a compute node with cdo and the `crai`
  environment loaded. Keep the terminal open until the jobs are submitted.
- One GPU job per member, 1985–2014 by default (`--years 1995-2014` for fewer).
- `GPU_TIME=04:00:00` in front of the command changes the time limit of the GPU
  jobs (default 2 h).
- `--members 1-3` limits the members; default: all that have every predictor.
- Job logs: `eval_slurm_output/` in the repository folder.
- After a time limit, submit the same command again: finished years are left out.
  A year is repeated if the model, its input files or the settings have changed, or
  with `--overwrite`.
- Each year is processed at once; if it does not fit into the GPU memory, the block
  is halved until it does (the log says `365 time steps processed in blocks of …`).
- Output: `evaluations/tp_startday/<run-name>/mpi-historical/<member>/data/`, inside the
  evaluation folder of the trained run

## 6. Evaluate the climate

```bash
$S/7_evaluate_mpi.sh "$CFG" --historical --ref cerra --members 1-9
```

- `--members`: the members that were run in step 5.
- Job logs: `input/slurm-scripts/7_eval_log/`.
- All indices are explained in `docs/evaluation_indices.md`.
- `--ref cerra` is required for `tp_startday`; HYRAS (the default) is available for
  `tp`, `t2m`, `t2max`, `t2min`, `dewpoint` and `relative_humidity`.
- The `sample` field is used automatically where the run writes one.
- As in step 3, there are also statistics and a figure for Hamburg (nearest cell, or all
  cells within `--point-radius-km 25`), Q-Q plots, box plots over the grid cells and the
  spatial structure, and from CORDEX-ML-Bench LHD (histogram, heavy rain), RALSD
  (spatial spectrum) and the RMSE of the SDII / Rx1day / P99 maps. Day-by-day scores (RMSE, correlation, CRPS, ROC) are left out.
- Gap closed needs the raw MPI precipitation on the 2° grid as coarse input. Prepare it
  once, then repeat the evaluation:

  ```bash
  MPI=/work/uo1075/u244085/mpi-ge_ger32 $S/submit-qdm-mpige.sh -t 02:00:00 -- \
      preprocess --reg ger32 --vars tp --era5-vars "" --ssp ssp370 --members "$MEM"
  ```
- Results: `evaluations/tp_startday/<run-name>/mpi-historical/analysis_climate_1985-2014/`
  (`--out-dir <folder>` for another place).

**Do not use the 4a evaluation for MPI-GE.** The model has its own weather, so
comparing single days is meaningless. Compare statistics: mean, wet-day frequency,
dry spells, extremes and the seasons.

## 7. Future scenario

Once the historical statistics look right:

```bash
$S/6_srun_apply_mpi.sh "$CFG" --ssp ssp370 --years 2071-2100
$S/7_evaluate_mpi.sh "$CFG" --ssp ssp370 --years 2071-2100 --ref cerra --ref-years 1985-2014 --members 1-9
```

The difference from CERRA contains the climate change signal and the remaining
bias. For the signal alone, compare with the historical MPI-GE run of step 6.

### Climate change signal vs the GCM's own signal

As in González-Abad & Gutiérrez (2025, doi:10.1175/AIES-D-24-0121.1, Figs. 7–10),
judge the scenario by its climate change signal (scenario minus historical)
against the signal of MPI-GE itself, per index (mean, R01, SDII, Rx1day, P99
for precipitation), incl. the spread of the signal over the members. Run it
after both step-7 evaluations exist (it reads only their small output files):

```bash
E=evaluations/tp_startday/<run-name>
python3 input/slurm-scripts/4b_signal_evaluation.py \
    --hist-dir $E/mpi-historical/analysis_climate_1985-2014 \
    --scen-dir $E/mpi-ssp370/analysis_climate_2071-2100 \
    --var tp_startday --out-dir $E/analysis_signal_2071-2100 --tag tp_startday_ssp370_signal
```

Outputs: `<tag>_signal_stats.txt` / `.csv` (signal RMSE, pattern correlation,
magnitude ratio vs the GCM signal, member spread), `<tag>_signal_maps.nc` and
`<tag>_signal_maps.png` (GCM signal, NN signal, difference). A good historical
step-7 assessment cannot certify the scenario; extrapolation failures show up
only here.

Drought (SPI) today and in the scenario, see `docs/cerra_downscaling.md`, section 2d:

```bash
$S/4e_srun_spi.sh "$CFG" --mpi historical --members 1-9
$S/4e_srun_spi.sh "$CFG" --mpi ssp370 --years 2071-2100 --members 1-9
```

For another scenario, run step 4 again with `--ssp ssp585` in all three stages.

## Problems

| Message or symptom | Cause and solution |
|---|---|
| `eval config not found` with an experiment name | the definition changed since training; pass the eval config of the trained run |
| `inputs without an ERA5 reference and MPI source` | the run was not trained with ERA5 predictors; use an `-era5` run |
| `is not a native-input run` | the run reads 0.1° inputs; only runs with 2° inputs work here |
| `no member files found` | step 4 is not finished, or no member has all predictors |
| inference stops at the time limit | higher `GPU_TIME` or fewer `--years` |
| `files of the trained run not found` | masks or targets are missing; the message lists the files (step 1, masks) |
| `cdo failed` | cdo's own message follows; use the wrapper, which loads the right environment |
| `no trained model 'best' in …` | training of this run is not finished or is in another repository copy (step 2) |
| `FileNotFoundError: …-mpi-<experiment>-<member>/ckpt` | member config from an older version; update the repository and repeat step 5 |
| results unchanged after repeating step 4 | step 5 reuses its yearly files; delete `/work/uo1075/u244085/mpige_2deg_qdm_ger32/years/` first |
| scores differ between steps for no reason | different checkpoints; compare `Using model:` in the logs |

In steps 4–6, an experiment name (`$EXP`; `--experiment "$EXP"` in step 4) still
works in place of the eval config. It then stands for the **current** definition in
`cerra_experiment_config.py`.
