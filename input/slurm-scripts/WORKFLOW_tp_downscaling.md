# Example workflow: precipitation downscaling (`tp_startday`, ger32)

From the experiment definition to the evaluation, for the hurdle-gamma
precipitation model. Run everything on Levante. Background on the options:
[`docs/cerra_downscaling.md`](../../docs/cerra_downscaling.md).

| Period | Role |
|---|---|
| 1985–2014 | training (updates the weights) |
| 2015–2019 | validation (chooses `best.pth`, early stopping) |
| 2020–2025 | test (evaluation only) |

## 0. Setup

```bash
cd /work/uo1075/u244085/trees_in_the_city/ML_downscaling/Physics-Informed-CNN-Reconstructions
git pull
mamba activate crai
```

All commands below start from this folder.

## 1. Define the experiments

Add to section 3.2 of `notebooks/cerra_experiment_config.py`, after the existing
`add(f"tp-{TP_BOX}-startday-hurdle-asym-localnorm-gerbox", ...)`:

```python
_tp = dict(box=TP_BOX, method="hurdle", window=None, steady_region="gerbox",
           local_norm="gridpoint", n_ensemble_members=1, **TP_HEAD, **ASYM)
TP_IN = UPPER_AIR_PR + PR_LEADS

# A: every validation check covers all of 2015-2019
add(f"tp-{TP_BOX}-startday-fullval", exp("tp_startday", TP_IN, n_iters_val=229,
    log_interval=1000, early_stopping_patience=6, **_tp), era5="only")

# B: as A, with batch size 32
add(f"tp-{TP_BOX}-startday-fullval-b32", exp("tp_startday", TP_IN, batch_size=32, lr=1e-4,
    n_iters_val=58, log_interval=500, early_stopping_patience=8, **_tp), era5="only")
```

| Setting | Reason |
|---|---|
| `n_ensemble_members=1` | `*_output.nc` is the exact mean instead of the mean of 10 random draws |
| `n_iters_val` | validation batches per check: `ceil(1825 / batch_size)`, so 229 for 8 and 58 for 32 |
| `log_interval` | training iterations between checks; larger values limit the validation cost |
| `early_stopping_patience` | number of checks without a new best before stopping |

**Batch size.** The training job reserves a whole GPU node and `--multi-gpus`
(`DataParallel`) splits each batch over its GPUs. With 4 GPUs, batch size 8 is
only 2 days per GPU. Batch norm is computed per GPU, and the running statistics
used for validation and evaluation come from the first GPU only. Batch size 32
gives 8 days per GPU. The learning rate is raised by sqrt(32 / 8) = 2, from 5e-5
to 1e-4 (a starting point, not a tuned value). Compare B with A to see the effect.

Write the config files:

```bash
python3 notebooks/cerra_experiment_config.py list | grep fullval
python3 notebooks/cerra_experiment_config.py "tp-ger32-startday-fullval*"
```

The script ends with the submit commands. File names contain a hash of the
settings. Set the names of one run for the steps below:

```bash
TRAIN=train-cnn-cerra-tp-ger32-startday-fullval-...txt        # from the script output
EVAL=eval-cnn-cerra-tp-ger32-startday-fullval-...txt
SMOKE=train-cnn-cerra-tp-ger32-startday-fullval-...smoke...txt
```

## 2. Smoke test (500 iterations)

It uses the same batch size as the full run, so it also shows whether the batch
fits into GPU memory.

```bash
./input/slurm-scripts/submit-train-cerra.sh "$SMOKE"
squeue -u "$USER"
```

Check in `input/slurm-scripts/train_slurm_output/` that `* Number of GPUs:` is as
expected and that there is no `out of memory` error. If there is, use batch size
16 with `lr=7e-5` and `n_iters_val=115`.

## 3. Training

```bash
./input/slurm-scripts/submit-train-cerra.sh "$TRAIN"
```

- `best.pth` is written only when training **ends by itself** (early stopping or
  `max_iter`), not when Slurm stops the job at the 6 h limit.
- After a time limit, submit the same command again. The job resumes from the
  last numbered checkpoint (`--continue-training`). Early stopping starts afresh,
  so `best.pth` is then the best model **since the last restart**.
- Do not resubmit a finished run: it would train on and overwrite `best.pth`.

## 4. Inference for 2020–2025

After training has finished:

```bash
(cd input/slurm-scripts && ./submit-eval-cerra.sh "$EVAL")
```

This writes to `evaluations/tp_startday/<run-name>/data/`:

| File | Content |
|---|---|
| `*_output.nc` | mean forecast (exact with `n_ensemble_members=1`) |
| `*_sample.nc` | one random draw |
| `*_hurdle_params.nc` | wet probability, gamma shape, wet-day mean |

## 5. Exact mean and median

```bash
python3 input/slurm-scripts/hurdle_point_fields.py evaluations/tp_startday/<run-name>/data
```

This adds `*_mean.nc` and `*_median.nc`, without a GPU. For older runs with
`--n-ensemble-members 10`, it removes the sampling noise of `*_output.nc` without
new inference.

## 6. Evaluation

After step 5:

```bash
for s in mean median sample; do
    NN_SUFFIX=$s ./input/slurm-scripts/4a_submit_evaluation.sh --config "$EVAL"
done
```

Results are in `evaluations/tp_startday/<run-name>/analysis/`, with the suffix in
the file names. Read each score from the field that suits it:

| Field | Use for |
|---|---|
| `mean` | bias, RMSE, R², correlation |
| `median` | MAE and the MAE-based fraction of gap closed |
| `sample` | variance ratio, p98, rx1day, wet-day frequency, spatial structure |
| any (same in all three) | CRPS, Brier, reliability, spells from P(wet) > 0.5 |

The variance ratio of a mean or median is below 1 by construction, so its skill
threshold (0.8–1.25) is only meaningful for `sample`.

## 7. Comparing runs

- Compare runs with the step 6 scores, on the same mask.
- Validation losses are comparable only between runs with the same loss region
  (`steady_region`) and target.
- Change one thing at a time: A against the previous run also includes any
  predictors added to `UPPER_AIR_PR` since then; B against A changes batch size
  and learning rate together.
