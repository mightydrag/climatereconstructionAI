# CRAI (Climate Reconstruction AI)

Software to train/evaluate models to reconstruct missing values in climate data (e.g., HadCRUT4) based on a U-Net with partial convolutions.

## Dependencies
- pytorch>=1.11.0
- tqdm>=4.64.0
- torchvision>=0.12.0
- torchmetrics>=0.11.2
- numpy>=1.21.6
- matplotlib>=3.5.1
- tensorboardX>=2.5
- tensorboard>=2.9.0
- xarray>=2022.3.0
- dask>=2022.7.0
- netcdf4>=1.5.8
- setuptools==59.5.0
- xesmf>=0.6.2
- cartopy>=0.20.2
- numba>=0.55.1

Use the python version 3.10.20

Install and use mamba following these instructions:
https://github.com/conda-forge/miniforge

An Anaconda environment with all the required dependencies can be created using `environment.yml`:
```bash
mamba env create -f environment.yml
```
To activate the environment, use:
```bash
mamba activate crai
```

`environment-cuda.yml` should be used when working with GPUs using CUDA.

Add the libraries to the bashrc:
```
echo 'export LD_LIBRARY_PATH=/home/u/u244085/miniforge3/envs/crai/lib:$LD_LIBRARY_PATH' >> ~/.bashrc
```

Additionally these packages are required:

- properscoring
- torch==2.12.1 torchvision==0.27.1
- spei
- wandb

## Installation

`climatereconstructionAI` can be installed using `pip` in the current directory:
```bash
pip install .
```

## Usage

The software can be used to:
- train a model (**training**)
- infill climate datasets using a trained model (**evaluation**)

### Input data
The directory containing the climate datasets should have the following sub-directories:
- `data` and `val` for training
- `test` for evaluation

The climate datasets should be in netCDF format and placed in the corresponding sub-directories.

The missing values can be defined separately as masks containing zeros (for the missing values) and ones (for the valid values). These masks should be in netCDF format and have the same dimension as the climate dataset. For the training, it is possible to shuffle the sequence of masks by using the "shuffle-masks" option.

A PyTorch model is required for the evaluation.

### Inputs on different grids (multi-resolution inputs)
With `--n-target-data > 0` the inputs do not all have to be on the output grid. The first `--n-highres-inputs` (default 1) `--data-types` entries (the *primary* inputs, e.g. 0.1° orography and land-sea mask) and the targets define the high-resolution grid; all further inputs (the *fusion* stream, e.g. native 2° predictors) may be stored on one common coarser grid instead of being regridded/painted onto the high-resolution grid. Their masks must be on the same coarse grid. Example: `--n-highres-inputs 2 --data-types orography,lsm,tp,t2m,u,v,tp`.

The coarse fields are concatenated to the input of the encoder level whose grid matches: by default the deepest level that is still at least as large as the coarse grid, so no information is lost (each encoder level halves the grid, e.g. 160 → 80 → 40 → 20 → 10 cells). If the sizes are not an exact power-of-two ratio (e.g. 0.1° → 2°, factor 20), the coarse fields are resized to that level with `--fusion-resize nearest` (default, keeps the coarse cell values) or `bilinear`. `--fusion-level N` selects the encoder level explicitly. This works with channel fusion only (not with `--attention`); all inputs after the high-resolution ones must share one grid.

### Bias-correcting driving inputs with quantile delta mapping (QDM)
If a model trained on a reference dataset (e.g. CERRA) should be driven with another dataset (e.g. MPI-GE), the driving fields can first be mapped into the reference space with quantile delta mapping (QDM; Cannon, Sobie & Murdock 2015, *Journal of Climate* 28(17), 6938-6959, https://doi.org/10.1175/JCLI-D-14-00754.1). Fit on the same grid the model gets as input (e.g. the 2° fields before they are filled onto the 0.1° grid), with the reference processed exactly like the training inputs.

How it works, per grid cell: a value `x` of the application period is ranked within that period's own distribution, `tau = F_fut(x)`; the model's change at that quantile is then put on top of the reference quantile:
- additive variables (temperature, ...): `F_ref^-1(tau) + (x - F_hist^-1(tau))`
- multiplicative variables (precipitation: `tp`, `precip`, `pr`, `prate`): `F_ref^-1(tau) * x / F_hist^-1(tau)`

So the reference fixes the baseline and the driving model's own change is kept at every quantile, also beyond the calibration range. Without a scenario period (`mod_fut = mod_hist`) this is empirical quantile mapping (EQM), the right choice for historical data. For precipitation set a dry-day threshold, e.g. `--precip-trace 0.05` (data units; mm/day here): values below it are jittered before fitting/applying and set to 0 afterwards, which corrects the dry-day frequency and keeps the ratio well defined.

A QDM fitted with a scenario period must only be applied to data of that period. For a whole scenario use sliding windows (below).

Single driving dataset:
```bash
# historical EQM (overlap of CERRA and MPI-GE historical)
python -m climatereconstructionai.quantile_mapping fit \
  --ref cerra.nc --mod mpi-ge-historical.nc --vars tas,pr --hist-period 1985-2005 \
  --precip-trace 0.05 --out qdm_hist.npz

# QDM for one scenario window
python -m climatereconstructionai.quantile_mapping fit \
  --ref cerra.nc --mod mpi-ge-historical.nc --mod-fut mpi-ge-scenario.nc \
  --vars tas,pr --hist-period 1985-2005 --fut-period 2071-2100 \
  --precip-trace 0.05 --out qdm_2071-2100.npz

python -m climatereconstructionai.quantile_mapping apply \
  --in mpi-ge-scenario-2071-2100.nc --out mpi-ge-scenario-2071-2100-qdm.nc --qdm qdm_2071-2100.npz
```

Ensembles (e.g. MPI-GE members): `climatereconstructionai.quantile_mapping.ensemble` groups the files by member (regex on the file name, default `r\d+i\d+p\d+`), pools all members for the fit (each member is still corrected with its own values, so the ensemble spread is kept) and fits scenario QDMs in sliding windows; each scenario year is corrected with the window whose centre is closest:
```bash
python -m climatereconstructionai.quantile_mapping.ensemble list \
  --mod "/data/mpige_2deg/{var}/{var}_day_MPI-ESM_historical_*.nc" --vars tas

python -m climatereconstructionai.quantile_mapping.ensemble fit \
  --ref "/data/cerra_2deg/{var}/cerra_dm_{var}_*_2deg.nc" \
  --mod "/data/mpige_2deg/{var}/{var}_day_MPI-ESM_historical_*.nc" \
  --fut-mod "/data/mpige_2deg/{var}/{var}_day_MPI-ESM_rcp85_*.nc" \
  --vars tas:t2m,pr:tp --period 1985-2005 --fut-period 2006-2100 --window 30 --step 10 \
  --precip-trace 0.05 --out qdm_rcp85.npz   # -> qdm_rcp85_<YYYY>-<YYYY>.npz + qdm_rcp85_windows.json

python -m climatereconstructionai.quantile_mapping.ensemble apply \
  --qdm qdm_rcp85_windows.json \
  --mod "/data/mpige_2deg/{var}/{var}_day_MPI-ESM_rcp85_*.nc" --out-dir /data/mpige_2deg_qdm
```
All variables are defined once in `climatereconstructionai/variables.py`: config key (folder name), CERRA short name, training defaults, MPI-ESM1-2-LR source (or why there is none), rolling definition, and whether QDM is additive or multiplicative. `notebooks/cerra_experiment_config.py`, `notebooks/mpige_preprocess.py` and the QDM commands all read it, so a variable is added or renamed in one place. `--keys` and `--ratio-vars` of `ensemble fit`/`apply` default to `auto`, which takes the folder keys (`2t` → `t2m`, `msl` → `mslp`, …) and the multiplicative variables (`tp`, `tp_10dsum`, `tp_30dsum`) from the table. `python3 climatereconstructionai/variables.py table` prints an overview.

For MPI-ESM1-2-LR (CMIP6 MPI-GE) on the DKRZ pool, `notebooks/mpige_preprocess.py` prepares these files with cdo: newest version per member, year selection, pressure level, conservative remapping onto the grid of a coarse CERRA input file, unit conversion (`pr` → mm/day, `zg` → geopotential) and renaming to the CERRA names in folders named like the CERRA keys (`t2m/` holding `2t`). Run it with `--dry-run` first; at the end it prints the matching `--vars`/`--keys` for `fit` (`--keys 2t=t2m,...` fills the `{key}` placeholder in `--ref`/`--mod`). CMIP daily means are stamped 12:00, so fit with `--time-floor D` (or preprocess with `--settime`) if the CERRA files use another time of day.

Rolling input variables (`tp_10dsum`, `tp_30dsum`, `t2m_10dmean`, `relative_humidity_10dmean`) are built by the same script from the **raw** daily MPI fields and then QDM-corrected against the CERRA rolling variables. Correcting the daily values first and summing afterwards would not reproduce CERRA's distribution of multi-day sums if the model's wet/dry-spell persistence differs. Each member's historical and scenario runs are joined into one continuous series, with one spin-up year before the first requested year so the first days of a year have a full window. The window is trailing by default (`--rolling-align centered` puts it around day t). **The window position and the handling of the start of a year must match how the CERRA rolling files were made.** Sums are corrected multiplicatively: pass them with `--ratio-vars tp_10dsum,tp_30dsum` to `fit` (the preprocessing script prints the matching options).

Without `--fut-mod`, `fit` writes one pooled EQM `.npz` for the historical members.

An alternative built on [xsdba](https://xsdba.readthedocs.io) (the former `xclim.sdba`), with the same inputs, member pooling and `{key}` layout, is `climatereconstructionai.quantile_mapping.ensemble_xsdba` (`fit`, then `apply` with `--window 30 --step 10` for scenarios; `--group month` by default). It needs `pip install xsdba`. Use it as a citable implementation or to validate the in-house QDM. Small differences are expected: xsdba ranks scenario values within each member's window, while the in-house version uses all members pooled. `--vars` takes `MOD_NAME[:REF_NAME]` when the reference names its variables differently.

The data loader can also apply an annually fitted EQM on the fly when loading inputs (`--qdm-input-file qdm_hist.npz` for `crai-train`/`crai-evaluate`). It applies the file to every loaded time step and only works on the grid of the loaded files, so pre-apply scenario QDMs (and fits on a coarser grid) with `apply` instead.

### Paper-comparable evaluation metrics (Wang & Tian 2024)

`crai-evaluate-paper-skill` computes the evaluation metrics used by Wang & Tian (2024, *Climate Dynamics* 62:9651–9672, doi:10.1007/s00382-024-07406-9) for their SRDRN-QDM downscaling study, so CRAI runs can be compared against that paper:

- KGE (Kling–Gupta efficiency) and the two-sample Kolmogorov–Smirnov statistic (KSS), plus RMSE, per variable on the ensemble mean
- RMSE / KGE / KSS stratified by observation percentile bins (1st, 33rd, 66th, 99th percentiles) to assess extremes
- map correlation of the day-of-year climatology between output and ground truth
- per-grid-cell Spearman rank correlation fields between all variable pairs (intervariable dependence), with the RMSE of the correlation-field differences
- for SPEI variables: average drought intensity of events (SPEI ≤ −1) and the frequency of moderate / severe / extreme drought (SPEI in [−1.49, −1.0] / [−1.99, −1.5] / < −2.0)

It reads the same evaluation outputs as the other skill scripts (`<eval-name>_ly<lead-year>_output.nc` / `_gt.nc`) and writes `paper_skill.json` and `paper_skill_maps.npz` into the evaluation directory. The metric functions live in `climatereconstructionai/utils/paper_metrics.py` and are NumPy-only.

### Execution

Once installed, the package can be used as:
- a command line interface (CLI):
  - training:
  ```bash
  crai-train
  ```
  - evaluation:
  ```bash
  crai-evaluate
  ```
- a Python library:
  - training:
  ```python
  from climatereconstructionai import train
  train()
  ```
  - evaluation:
  ```python
  from climatereconstructionai import evaluate
  evaluate()
  ```

For more information about the arguments:
```bash
usage: crai-train [-h] [--data-root-dir DATA_ROOT_DIR] [--mask-dir MASK_DIR] [--log-dir LOG_DIR] [--data-names DATA_NAMES] [--mask-names MASK_NAMES] [--data-types DATA_TYPES]
                  [--n-target-data N_TARGET_DATA] [--device DEVICE] [--shuffle-masks] [--channel-steps CHANNEL_STEPS] [--lstm-steps LSTM_STEPS] [--gru-steps GRU_STEPS]
                  [--encoding-layers ENCODING_LAYERS] [--pooling-layers POOLING_LAYERS] [--conv-factor CONV_FACTOR] [--weights WEIGHTS] [--steady-masks STEADY_MASKS]
                  [--loop-random-seed LOOP_RANDOM_SEED] [--cuda-random-seed CUDA_RANDOM_SEED] [--deterministic] [--attention] [--channel-reduction-rate CHANNEL_REDUCTION_RATE] [--disable-skip-layers]
                  [--disable-first-bn] [--masked-bn] [--lazy-load] [--global-padding] [--gnn-layers GNN_LAYERS] [--gnn-neighbors GNN_NEIGHBORS] [--target-aggregation {none,sum,mean}] [--target-time-offset TARGET_TIME_OFFSET] [--time-pooling {none,mean,last,sum,attention}] [--normalize-data] [--n-filters N_FILTERS] [--out-channels OUT_CHANNELS] [--dataset-name DATASET_NAME]
                  [--min-bounds MIN_BOUNDS] [--max-bounds MAX_BOUNDS] [--profile] [--val-names VAL_NAMES] [--snapshot-dir SNAPSHOT_DIR] [--resume-iter RESUME_ITER] [--batch-size BATCH_SIZE]
                  [--n-threads N_THREADS] [--multi-gpus] [--finetune] [--lr LR] [--lr-finetune LR_FINETUNE] [--max-iter MAX_ITER] [--log-interval LOG_INTERVAL]
                  [--lr-scheduler-patience LR_SCHEDULER_PATIENCE] [--save-model-interval SAVE_MODEL_INTERVAL] [--n-final-models N_FINAL_MODELS] [--final-models-interval FINAL_MODELS_INTERVAL]
                  [--loss-criterion LOSS_CRITERION] [--eval-timesteps EVAL_TIMESTEPS] [-f LOAD_FROM_FILE] [--vlim VLIM] [--lambda-loss LAMBDA_LOSS] [--val-metrics VAL_METRICS]
                  [--tensor-plots TENSOR_PLOTS] [--early-stopping-delta EARLY_STOPPING_DELTA] [--early-stopping-patience EARLY_STOPPING_PATIENCE] [--n-iters-val N_ITERS_VAL]

options:
  -h, --help            show this help message and exit
  --data-root-dir DATA_ROOT_DIR
                        Root directory containing the climate datasets
  --mask-dir MASK_DIR   Directory containing the mask datasets
  --log-dir LOG_DIR     Directory where the log files will be stored
  --data-names DATA_NAMES
                        Comma separated list of netCDF files (climate dataset) for training/infilling
  --mask-names MASK_NAMES
                        Comma separated list of netCDF files (mask dataset). If None, it extracts the masks from the climate dataset
  --data-types DATA_TYPES
                        Comma separated list of variable types, in the same order as data-names and mask-names
  --n-target-data N_TARGET_DATA
                        Number of data-names (from last) to be used as target data
  --device DEVICE       Device used by PyTorch (cuda or cpu)
  --shuffle-masks       Select mask indices randomly
  --channel-steps CHANNEL_STEPS
                        Comma separated number of considered sequences for channeled memory:past_steps,future_steps
  --lstm-steps LSTM_STEPS
                        Comma separated number of considered sequences for lstm: past_steps,future_steps
  --gru-steps GRU_STEPS
                        Comma separated number of considered sequences for gru: past_steps,future_steps
  --encoding-layers ENCODING_LAYERS
                        Number of encoding layers in the CNN
  --pooling-layers POOLING_LAYERS
                        Number of pooling layers in the CNN
  --conv-factor CONV_FACTOR
                        Number of channels in the deepest layer
  --weights WEIGHTS     Initialization weight
  --steady-masks STEADY_MASKS
                        Comma separated list of netCDF files containing a single mask to be applied to all timesteps. The number of steady-masks must be the same as out-channels
  --loop-random-seed LOOP_RANDOM_SEED
                        Random seed for iteration loop
  --cuda-random-seed CUDA_RANDOM_SEED
                        Random seed for CUDA
  --deterministic       Disable cudnn backends for reproducibility
  --attention           Enable the attention module
  --channel-reduction-rate CHANNEL_REDUCTION_RATE
                        Channel reduction rate for the attention module
  --disable-skip-layers
                        Disable the skip layers
  --disable-first-bn    Disable the batch normalization on the first layer
  --masked-bn           Use masked batch normalization instead of standard BN
  --lazy-load           Use lazy loading for large datasets
  --global-padding      Use a custom padding for global dataset
  --gnn-layers GNN_LAYERS
                        Number of graph convolution (GNN) layers applied at the bottleneck of the U-Net, treating grid cells as nodes (0 disables the GNN)
  --gnn-neighbors GNN_NEIGHBORS
                        Number of grid neighbours per node used for message passing in the GNN layers (4 or 8)
  --target-aggregation {none,sum,mean}
                        Aggregate the model output over the input time window before the loss/evaluation ('sum' or 'mean'), for sub-daily inputs with an aggregated (e.g. daily) target. Requires --n-target-data > 0 and recurrent steps (--lstm-steps/--gru-steps). Default 'none' keeps the center-timestep behavior
  --target-time-offset TARGET_TIME_OFFSET
                        Offset (in input time steps) of each aggregated target sample within the input files, used with --target-aggregation. Example: 2 for 3-hourly inputs starting at 00 UTC when the daily target is a 06UTC-06UTC accumulation
  --time-pooling {none,mean,last,sum,attention,attention_sum}
                        Collapse the input time window to a single (aggregated, e.g. daily) output field inside the model, instead of producing one output per input step. 'attention' learns per-step, per-channel, per-pixel weights (softmax over time); 'attention_sum' uses positive unnormalized weights so accumulated variables are not forced to a mean. Requires --target-aggregation and --lstm-steps/--gru-steps. Default 'none'
  --time-pooling-channel-modes TIME_POOLING_CHANNEL_MODES
                        Comma-separated per-channel pooling modes aligned with the input channels of the first encoder level, e.g. 'attention,attention_sum' for a mean-like and an accumulated variable; tiled to the feature channels of the deeper levels. Entries: mean, sum, last, attention, attention_sum. Requires --time-pooling
  --precip-log-transform Apply log1p to precipitation data types before normalization (reduces skewness of the precipitation distribution)
  --precip-log-names PRECIP_LOG_NAMES
                          Comma separated data type names treated as precipitation for --precip-log-transform
  --normalize-data      Normalize the input climate data to 0 mean and 1 std
  --n-filters N_FILTERS
                        Number of filters for the first/last layer
  --out-channels OUT_CHANNELS
                        Number of channels for the output data
  --dataset-name DATASET_NAME
                        Name of the dataset for format checking
  --min-bounds MIN_BOUNDS
                        Comma separated list of values defining the permitted lower-bound of output values
  --max-bounds MAX_BOUNDS
                        Comma separated list of values defining the permitted upper-bound of output values
  --profile             Profile code using tensorboard profiler
  --val-names VAL_NAMES
                        Comma separated list of netCDF files (climate dataset) for validation
  --snapshot-dir SNAPSHOT_DIR
                        Parent directory of the training checkpoints and the snapshot images
  --resume-iter RESUME_ITER
                        Iteration step from which the training will be resumed
  --continue-training   Resume training from the highest numbered snapshot in
                        --snapshot-dir (cannot be combined with --resume-iter)
  --batch-size BATCH_SIZE
                        Batch size
  --n-threads N_THREADS
                        Number of workers used in the data loader
  --multi-gpus          Use multiple GPUs, if any
  --finetune            Enable the fine tuning mode (use fine tuning parameterization and disable batch normalization
  --lr LR               Learning rate
  --lr-finetune LR_FINETUNE
                        Learning rate for fine tuning
  --max-iter MAX_ITER   Maximum number of iterations
  --log-interval LOG_INTERVAL
                        Iteration step interval at which a tensorboard summary log should be written
  --lr-scheduler-patience LR_SCHEDULER_PATIENCE
                        Patience for the lr scheduler
  --save-model-interval SAVE_MODEL_INTERVAL
                        Iteration step interval at which the model should be saved
  --n-final-models N_FINAL_MODELS
                        Number of final models to be saved
  --final-models-interval FINAL_MODELS_INTERVAL
                        Iteration step interval at which the final models should be saved
  --loss-criterion LOSS_CRITERION
                        Index defining the loss function (0=original from Liu et al., 1=MAE of the hole region, 4=precipitation-weighted hole loss, 5/8=precipitation-weighted + Bernoulli, 9/10=two-stage Bernoulli-Gamma, 11=gamma; individual loss terms can also be set via --lambda-loss)
  --eval-timesteps EVAL_TIMESTEPS
                        Sample indices for which a snapshot is created at each iter defined by log-interval
  -f LOAD_FROM_FILE, --load-from-file LOAD_FROM_FILE
                        Load all the arguments from a text file
  --vlim VLIM           Comma separated list of vmin,vmax values for the color scale of the snapshot images
  --lambda-loss LAMBDA_LOSS
                        Comma separated list of lambda factors (key) followed by their corresponding values.Overrides the loss_criterion pre-setting
  --precip-loss-alpha PRECIP_LOSS_ALPHA
                        Weight boost factor for wet pixels in the precipitation loss (used with loss-criterion 4)
  --bern-pos-weight BERN_POS_WEIGHT
                        Weight for wet pixels in the Bernoulli (rain occurrence) loss
  --bern-threshold BERN_THRESHOLD
                        Threshold on the (normalized) target above which a pixel counts as wet in the Bernoulli loss
  --gamma-shape GAMMA_SHAPE
                        Shape parameter of the gamma distribution used in the gamma and Bernoulli-Gamma losses
  --gamma-threshold GAMMA_THRESHOLD
                        Threshold on the (normalized) target above which a pixel contributes to the gamma (amount) loss
  --gamma-data-types GAMMA_DATA_TYPES
                        Comma separated data type names to which the gamma/Bernoulli-Gamma loss is applied (default: all output channels)
  --val-metrics VAL_METRICS
                        Comma separated list of metrics that are evaluated on the val dataset at log-interval
  --tensor-plots TENSOR_PLOTS
                        Comma separated list of 2D plots to be added to tensorboard (error, distribution, correlation)
  --early-stopping-delta EARLY_STOPPING_DELTA
                        Mean relative delta of the val loss used for the termination criterion
  --early-stopping-patience EARLY_STOPPING_PATIENCE
                        Number of log-interval iterations used for the termination criterion
  --n-iters-val N_ITERS_VAL
                        Number of batch iterations used to average the validation loss
```

```bash
usage: crai-evaluate [-h] [--data-root-dir DATA_ROOT_DIR] [--mask-dir MASK_DIR] [--log-dir LOG_DIR] [--data-names DATA_NAMES] [--mask-names MASK_NAMES] [--data-types DATA_TYPES]
                     [--n-target-data N_TARGET_DATA] [--device DEVICE] [--shuffle-masks] [--channel-steps CHANNEL_STEPS] [--lstm-steps LSTM_STEPS] [--gru-steps GRU_STEPS]
                     [--encoding-layers ENCODING_LAYERS] [--pooling-layers POOLING_LAYERS] [--conv-factor CONV_FACTOR] [--weights WEIGHTS] [--steady-masks STEADY_MASKS]
                     [--loop-random-seed LOOP_RANDOM_SEED] [--cuda-random-seed CUDA_RANDOM_SEED] [--deterministic] [--attention] [--channel-reduction-rate CHANNEL_REDUCTION_RATE] [--disable-skip-layers]
                     [--disable-first-bn] [--masked-bn] [--lazy-load] [--global-padding] [--gnn-layers GNN_LAYERS] [--gnn-neighbors GNN_NEIGHBORS] [--target-aggregation {none,sum,mean}] [--target-time-offset TARGET_TIME_OFFSET] [--time-pooling {none,mean,last,sum,attention}] [--normalize-data] [--n-filters N_FILTERS] [--out-channels OUT_CHANNELS] [--dataset-name DATASET_NAME]
                     [--min-bounds MIN_BOUNDS] [--max-bounds MAX_BOUNDS] [--profile] [--model-dir MODEL_DIR] [--model-names MODEL_NAMES] [--evaluation-dirs EVALUATION_DIRS] [--eval-names EVAL_NAMES]
                     [--use-train-stats] [--create-graph] [--plot-results PLOT_RESULTS] [--partitions PARTITIONS] [--maxmem MAXMEM] [--split-outputs] [-f LOAD_FROM_FILE]

options:
  -h, --help            show this help message and exit
  --data-root-dir DATA_ROOT_DIR
                        Root directory containing the climate datasets
  --mask-dir MASK_DIR   Directory containing the mask datasets
  --log-dir LOG_DIR     Directory where the log files will be stored
  --data-names DATA_NAMES
                        Comma separated list of netCDF files (climate dataset) for training/infilling
  --mask-names MASK_NAMES
                        Comma separated list of netCDF files (mask dataset). If None, it extracts the masks from the climate dataset
  --data-types DATA_TYPES
                        Comma separated list of variable types, in the same order as data-names and mask-names
  --n-target-data N_TARGET_DATA
                        Number of data-names (from last) to be used as target data
  --device DEVICE       Device used by PyTorch (cuda or cpu)
  --shuffle-masks       Select mask indices randomly
  --channel-steps CHANNEL_STEPS
                        Comma separated number of considered sequences for channeled memory:past_steps,future_steps
  --lstm-steps LSTM_STEPS
                        Comma separated number of considered sequences for lstm: past_steps,future_steps
  --gru-steps GRU_STEPS
                        Comma separated number of considered sequences for gru: past_steps,future_steps
  --encoding-layers ENCODING_LAYERS
                        Number of encoding layers in the CNN
  --pooling-layers POOLING_LAYERS
                        Number of pooling layers in the CNN
  --conv-factor CONV_FACTOR
                        Number of channels in the deepest layer
  --weights WEIGHTS     Initialization weight
  --steady-masks STEADY_MASKS
                        Comma separated list of netCDF files containing a single mask to be applied to all timesteps. The number of steady-masks must be the same as out-channels
  --loop-random-seed LOOP_RANDOM_SEED
                        Random seed for iteration loop
  --cuda-random-seed CUDA_RANDOM_SEED
                        Random seed for CUDA
  --deterministic       Disable cudnn backends for reproducibility
  --attention           Enable the attention module
  --channel-reduction-rate CHANNEL_REDUCTION_RATE
                        Channel reduction rate for the attention module
  --disable-skip-layers
                        Disable the skip layers
  --disable-first-bn    Disable the batch normalization on the first layer
  --masked-bn           Use masked batch normalization instead of standard BN
  --lazy-load           Use lazy loading for large datasets
  --global-padding      Use a custom padding for global dataset
  --gnn-layers GNN_LAYERS
                        Number of graph convolution (GNN) layers applied at the bottleneck of the U-Net, treating grid cells as nodes (0 disables the GNN)
  --gnn-neighbors GNN_NEIGHBORS
                        Number of grid neighbours per node used for message passing in the GNN layers (4 or 8)
  --normalize-data      Normalize the input climate data to 0 mean and 1 std
  --n-filters N_FILTERS
                        Number of filters for the first/last layer
  --out-channels OUT_CHANNELS
                        Number of channels for the output data
  --dataset-name DATASET_NAME
                        Name of the dataset for format checking
  --min-bounds MIN_BOUNDS
                        Comma separated list of values defining the permitted lower-bound of output values
  --max-bounds MAX_BOUNDS
                        Comma separated list of values defining the permitted upper-bound of output values
  --profile             Profile code using tensorboard profiler
  --model-dir MODEL_DIR
                        Directory of the trained models
  --model-names MODEL_NAMES
                        Model names. If 'best', 'latest' or 'final' is given but no such file exists in model-dir, the checkpoint with the highest iteration number is used
  --evaluation-dirs EVALUATION_DIRS
                        Directory where the output files will be stored
  --eval-names EVAL_NAMES
                        Prefix used for the output filenames
  --use-train-stats     Use mean and std from training data for normalization
  --create-graph        Create a Tensorboard graph of the NN
  --plot-results PLOT_RESULTS
                        Create plot images of the results for the comma separated list of time indices
  --partitions PARTITIONS
                        Split the climate dataset into several partitions along the time coordinate
  --maxmem MAXMEM       Maximum available memory in MB (overwrite partitions parameter)
  --split-outputs       Do not merge the outputs when using multiple models and/or partitions
  -f LOAD_FROM_FILE, --load-from-file LOAD_FROM_FILE
                        Load all the arguments from a text file
```

## Distribution-aware losses, GNN and temporal architectures

Besides the reconstruction losses above, the training supports distribution-aware loss terms that improve the representation of variance and tail behaviour (e.g. of sub-daily precipitation, wind or humidity):

- `--loss-criterion 9` / `10`: two-stage **Bernoulli-Gamma** loss (Bernoulli negative log-likelihood for the occurrence plus a gamma negative log-likelihood for the amount on wet pixels), on the hole or the valid region. The occurrence threshold and wet-pixel weight are set via `--bern-threshold` / `--bern-pos-weight`; the gamma shape via `--gamma-shape`.
- `--loss-criterion 11`: **gamma** loss (negative log-likelihood of a gamma distribution) on the hole region, e.g. for wind speed or humidity.
- Individual loss terms can also be combined freely via `--lambda-loss`, e.g. `--lambda-loss valid,1.0 bern_gamma,6.0 tv,0.1`. The available terms are `valid`, `hole`, `tv`, `tv_valid`, `precip`, `precip_valid`, `bern`, `bern_valid`, `gamma`, `gamma_valid`, `bern_gamma`, `bern_gamma_valid`, `hurdle_gamma`, `hurdle_gamma_valid`, `prc` and `style`.
- With `--gamma-data-types pr,hurs` the gamma/Bernoulli-Gamma terms are restricted to the output channels of the listed data types (useful for multi-variable setups where, e.g., only precipitation and humidity should be treated distributionally).
- `--bern-threshold` / `--gamma-threshold` are compared against the (normalized) target. Exception: for precipitation types with `--precip-log-transform` **and** `--normalize-data`, the threshold is interpreted in **raw units** and converted automatically via log1p + z-norm using the training statistics, so `--bern-threshold 0.0` means exactly "dry" (raw 0). Without `--normalize-data`, `0.0` in log1p space is already dry.
- `--loss-criterion 13` / `14`: **hurdle-gamma distributional head** (requires `--hurdle-data-types`, e.g. `--hurdle-data-types pr`). The listed target variables get 3 output channels each — occurrence logit, gamma shape `k = softplus(raw) + 0.5`, conditional mean `mu = exp(log_mu)` — trained with a hurdle NLL (Bernoulli on occurrence + gamma NLL on wet pixels), on the hole or the valid region. `--hurdle-threshold` is in raw units. With the hurdle head, use only the hurdle loss term (the scalar per-channel losses iterate over output channels and would misalign with the 3-channel output), and keep `--time-pooling` on so the time axis is collapsed inside the model. At evaluation the head output is collapsed to the point forecast `p * mu` per variable; with `--n-ensemble-members N > 1` the mean of `N` spatially coherent samples from the predicted distribution is used instead (Gaussian copula with correlated noise, decorrelation length `--hurdle-sigma-px`; `climatereconstructionai/utils/sampling.py` also offers per-member conservation against a coarse field via `conserve_hurdle` / `sample_members`). The head optionally takes the interpolated coarse field as a log1p residual on `mu` (`CRAINet.forward(..., coarse_up=...)`). Default off: without `--hurdle-data-types` every variable keeps its single bounds-scaled output channel.
- Physical consistency: when the target channels include both a temperature (`2t`, `t2m`, `tas`, ...) and a dewpoint (`dewpoint`, `tdps`, `dew_point`) variable, the dewpoint output is clamped to the temperature output (`Td <= T`, hence RH <= 100%) after bounds scaling. This applies in both the default and the hurdle-head output paths (for plain channels; a hurdle dewpoint is constrained only in expectation).

For the architecture:

- `--gnn-layers N` adds N graph convolution layers at the bottleneck of the U-Net, where each grid cell is a node and messages are passed between its `--gnn-neighbors` (4 or 8) nearest grid neighbours (circular in longitude with `--global-padding`). This provides GNN-style spatial message passing without additional dependencies.
- Temporal dependence between time steps is modelled with the recurrent options `--lstm-steps past,future` (ConvLSTM) or `--gru-steps past,future` (TrajGRU), or with `--channel-steps past,future` for channeled memory; these can be combined with the GNN layers.
- `--target-aggregation sum|mean` enables **sub-daily inputs with an aggregated (e.g. daily) target**: the last `--n-target-data` files have the target (e.g. daily) time axis; input files may be sub-daily (3-hourly, hourly, ...) or daily themselves (e.g. daily precipitation as an additional predictor). Each sample is indexed in target space, sub-daily inputs are loaded with the window (`--lstm-steps past,future`) around `sample_index * steps_per_day + --target-time-offset` (e.g. `--lstm-steps 0,7` for 3-hourly inputs covering exactly one day; `--target-time-offset 2` if the daily target is a 06UTC-06UTC accumulation but the 3-hourly files start at 00 UTC), daily inputs are broadcast over the window, and the model output is aggregated over the window (`sum` for precipitation totals, `mean` for the other variables) before the loss and at evaluation. Pass the same flags to `crai-evaluate`. Note: if the sub-daily inputs are only interpolations of daily data, they carry no additional information and this will not improve results.
- `--time-pooling mean|last|sum|attention|attention_sum` moves the temporal aggregation **inside the model**: the time dimension of every encoder level is collapsed (with learned per-channel, per-pixel weights for `attention`, or positive unnormalized weights for `attention_sum`) and the decoder produces a single daily field directly, so the network learns the 8-timestep → daily mapping itself instead of emitting one field per step that is only summed in the loss. The recurrent states handed to the decoder are pooled with the same weights. Per-channel modes (e.g. `attention` for temperature, `attention_sum` for precipitation) can be set with `--time-pooling-channel-modes`. Requires `--target-aggregation` and `--lstm-steps`/`--gru-steps`.

Example (sub-daily precipitation infilling with a Bernoulli-Gamma loss, GNN bottleneck and temporal recurrence):

```bash
crai-train --data-names pr.nc --data-types pr --n-target-data 1 --out-channels 1 \
  --precip-log-transform --normalize-data \
  --loss-criterion 9 --gamma-data-types pr \
  --gnn-layers 2 --gnn-neighbors 8 --lstm-steps 2,1
```

Example (genuinely sub-daily inputs downscaled to a daily precipitation target):

```bash
crai-train --data-names tas_3h.nc,pr_day.nc --data-types tas,pr \
  --n-target-data 1 --out-channels 1 \
  --precip-log-transform --normalize-data \
  --loss-criterion 9 \
  --lstm-steps 3,4 --target-aggregation sum \
  --gnn-layers 2 --gnn-neighbors 8
```

## Example

An example can be found in the directory `demo`.
The instructions to run the example are given in the README.md file.

## License

`CRAI` is licensed under the terms of the BSD 3-Clause license.

## Contributions

`CRAI` is maintained by the Climate Informatics and Technology group at DKRZ (Deutsches Klimarechenzentrum).
- Previous contributing authors: Naoto Inoue, Christopher Kadow, Stephan Seitz
- Current contributing authors: Johannes Meuer, Maximilian Witte, Étienne Plésiat.

## CERRA downscaling

The CERRA downscaling additions (evaluation against the coarse input incl. probabilistic, VALUE and dry/wet-spell scores; hurdle-gamma and Gaussian heads; residual targets; native coarse-grid inputs; the asymmetric and paper U-Nets; the 0.125° Central Europe domain; precipitation loss variants; early stopping; local predictor standardisation) are documented in [docs/cerra_downscaling.md](docs/cerra_downscaling.md). The evaluation indices are explained in [docs/evaluation_indices.md](docs/evaluation_indices.md).
