#!/usr/bin/env python3
"""CERRA experiment generator (DAILY data).
 
Writes the JSON file lists and the train/eval config files for the CRAINet
downscaling runs. Script version of cerra_experiment_config.ipynb.
 
=============================================================================
 QUICK START
=============================================================================
    python3 cerra_experiment_config.py list                    # table of all experiments
    python3 cerra_experiment_config.py t2max-ceu-daily         # one experiment
    python3 cerra_experiment_config.py "t2max-ceu*" tp-ceu-daily-hurdle   # several / wildcards
    python3 cerra_experiment_config.py all                     # every experiment
    CERRA_SELECTED=t2max-ceu-daily python3 cerra_experiment_config.py
    (in Jupyter: set `selected` in section 4)
 
=============================================================================
 ADD AN EXPERIMENT = one line in EXPERIMENTS (section 3)
=============================================================================
    "<name>": exp(TARGET, INPUTS, box=..., method=..., window=(past, future), **flags)
 
 Examples
    # Germany box (default), default loss
    "t2m-ger":          exp("t2m", DRIVERS),
    # 16 x 16 deg box (2 deg: 8 x 8) / 32 x 32 deg Central Europe (2 deg: 16 x 16)
    "t2m-ger16":        exp("t2m", DRIVERS, box="ger16"),
    "t2m-ger32-boxland": exp("t2m", DRIVERS, box="ger32", steady_region="boxland"),
    # Central Europe box, plain L1, +-1 day window, seasonal inputs
    "t2m-ceu-l1":       exp("t2m", DRIVERS + SEASON, box="ceu", method="l1", window=(1, 1)),
    # precipitation: hurdle-gamma head with ensemble / Bernoulli-gamma
    "tp-ceu-hurdle":    exp("tp", ["tp"] + DRIVERS + SEASON, box="ceu", method="hurdle", window=(1, 1)),
    "tp-ger-bg":        exp("tp", ["tp"] + DRIVERS, method="bernoulli_gamma", window=(2, 0)),
    # soil moisture with a causal window (past 6 days only)
    "rzwc-ceu":         exp("rzwc", ["rzwc", "tp", "t2max"] + SEASON, box="ceu", method="l1", window=(6, 0)),
    # variations
    "t2m-ceu-boxland":  exp("t2m", DRIVERS, box="ceu", steady_region="boxland"),  # loss on all land of the box
    "t2m-ceu-noorog":   exp("t2m", DRIVERS, box="ceu", static=[]),                # no orography
    "t2m-ceu-summer":   exp("t2m", DRIVERS, box="ceu", input_months=[5, 6, 7, 8, 9]),
    "t2m-ceu-long":     exp("t2m", DRIVERS, box="ceu", lr=1e-4, max_iter=200_000),   # any flag of config.py
    # multi-target run: one model with several target channels (they become
    # the LAST --data-types entries; n_target_data/out_channels default to 3)
    "t2max-t2min-dewpoint-ger": exp(["t2max", "t2min", "dewpoint"], DRIVERS, box="ger"),
 
 Arguments of exp()
    TARGET         key of VARIABLES (2a), or a list of keys = multi-target run
                   INPUTS   list of VARIABLES keys
    box            key of BOXES (2b), default "ger"  method   key of METHODS (2c), default "default"
                   a box entry may set high_res (fine-grid suffix of its products,
                   e.g. "0125deg") and d01=True (products of the direct native ->
                   0.1 deg route, names remapcon_d01_...) besides reg /
                   steady_region / dataset_name
    window         (days before, days after) -> --lstm-steps; None = no temporal window
    static         static fields, default ["orography"]
                   Inputs with an `era5` source in variables.py (q850, q700) are
                   read from the ERA5 products instead of CERRA (see ERA5_NC_TPL);
                   they can only be inputs, not targets or static fields
    input_grid     "filled" (default): inputs as blocky 2 deg values on the 0.1 deg grid;
                   "native": inputs on their own 2 deg grid (the _ger_2deg products),
                   static fields first as the 0.1 deg primary stream, no attention
                   (see NATIVE_NC_TPL)
    steady_region  steady mask region; default = the box's one; "" = plain steady mask
                   (land in Germany). Masks of 2a_grid_change_cerra_ger.py (STEADY_REGIONS):
                   "germany" (= "", by name), "gerbox" (land of the Germany bounding box
                   5.8-15.1E, 47.2-55.1N), "boxland" (all land of the box),
                   "land128" (land of the 12.8 deg core 3.6-16.4E, 44.6-57.4N)
    replicas       N > 1: N copies of the experiment with different random seeds
                   (keys <name>-r1 .. -rN, --loop-random-seed/--cuda-random-seed set)
    **flags        ANY argument of climatereconstructionai/config.py (underscores ok);
                   overrides everything else; value None removes the flag
 
 Priority (later wins): MODEL_DEFAULTS < box < target-variable defaults < method
                        < window < **flags
 
 New variable -> climatereconstructionai/variables.py (shared with the MPI-GE
                 preprocessing and QDM)   New box -> BOXES (2b)   New method -> METHODS (2c)
 
=============================================================================
 WHAT THE SCRIPT DOES
=============================================================================
  1. checks that every required .nc file exists (writes nothing if one is missing),
  2. writes the JSON file lists under {ml_path}/data/...,
  3. derives a unique run name per experiment: readable tag + hash of ALL
     settings (same settings -> same name -> re-run in place; any change ->
     new name, never a silent overwrite),
  4. writes train-cnn-cerra-*.txt and eval-cnn-cerra-*.txt into input/levante/
     and prints the submit commands.
"""
import fnmatch
import re
import hashlib
import json
import os
import sys
 
 
# =============================================================================
# 1. PATHS AND DATA LAYOUT (shared by all experiments)
# =============================================================================
ml_path = "/work/uo1075/u244085/trees_in_the_city/ML_downscaling/Physics-Informed-CNN-Reconstructions"
data_root = "/work/uo1075/u244085/cerra_data"
# products of input/slurm-scripts/pre_process_era5.py (its ERA5_BASE); read for
# the input variables with an era5 source in variables.py (q850, q700, ...)
era5_root = "/work/uo1075/u244085/era5_data"
 
res = "2deg"                  # coarse input resolution (part of the file names)
high_res = "01deg"            # target grid
other = "remapcon_land_thr0.5"   # default processing suffix of the target/static files
# year of the static files (orography, lsm, ...): STATIC_YEAR in variables.py
 
mask_folder = f"{data_root}/mask"
mask_folder_test = f"{data_root}/test/mask"
steady_mask_year = 1985
 
splits = {
    "train": (1985, 2005),
    "val":   (2006, 2015),
    "test":  (2016, 2025),
}
 
 
# =============================================================================
# 2. BUILDING BLOCKS
# =============================================================================
 
# ---- 2a. VARIABLES ----------------------------------------------------------
#   key        = data folder name under data_root (used in INPUTS / TARGET)
#   short      = CERRA short name (`cdo showname`), goes into --data-types
#   other      = (optional) file processing suffix if it differs from `other`
#   as_target  = (optional) flags used whenever this variable is the TARGET
def _load_variables_table():
    """climatereconstructionai/variables.py, loaded by path (no torch import);
    from the notebook (no __file__) via ml_path."""
    import importlib.util
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    except NameError:
        root = ml_path
    path = os.path.join(root, "climatereconstructionai", "variables.py")
    spec = importlib.util.spec_from_file_location("crai_variables", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.check()
    return mod


# key -> dict(short, [other], [as_target]); edit climatereconstructionai/variables.py
_VARTAB = _load_variables_table()
VARIABLES = _VARTAB.cerra_config()
static_year = _VARTAB.STATIC_YEAR          # year of every static file
STEADY_REGIONS = _VARTAB.STEADY_REGIONS    # steady_region names (loss areas)
# CERRA input keys -> their ERA5 twins (<key>_era5, variables.py ERA5_TWINS)
era5_twin = _VARTAB.era5_twin
 
# ---- input groups (just lists, combine with +) ----
DRIVERS = ["t2m", "dewpoint", "mslp", "u", "v"]
UPPER_ATMO_850 = ["rh850","v850","u850","t850"]
UPPER_ATMO_700 = ["rh700","v700","u700","t700"]
# specific humidity aloft: trained from ERA5 (CERRA has no q on pressure levels),
# MPI-GE hus at inference (variables.py: era5 source, multiplicative QDM)
UPPER_ATMO_Q = ["q850", "q700"]
SOIL_STATIC = ["orography","vwp","vtso"]
THERMO = ["t2max", "t2min", "dewpoint",
          "mslp", "u", "v", "tp"]

OLD_DRIVERS = ["t2m", "relative_humidity","surface_pressure", "wind_speed", "wind_direction"]
 
# ---- 2b. BOXES (domains) -----------------------------------------------------
#   reg            = region tag in the file names (..._{reg}_...)
#   steady_region  = (optional) default steady mask region, e.g. "germany" ->
#                    cerra_dm_{var}_{reg}_germany_steady_mask_01deg.nc
#   anything else  = training flags (dataset_name must exist in
#                    climatereconstructionai/static/dataset_format.json)
BOXES = {
    # Germany, 46-56N 4-16E, 0.1 deg
    "ger":    dict(reg="ger", dataset_name="cerra_ger01_mult_file"),
    # Central Europe, 42-58N 0-24E, 0.1 deg (160 x 240); loss on Germany only
    "ceu":    dict(reg="ceu", dataset_name="cerra_ceu01_mult_file", batch_size=32,
                   steady_region="germany"),
    # Central Europe, 42-58N 0-24E, 0.125 deg (128 x 192 = 12 x 8 coarse 2 deg
    # cells of 16 x 16 fine cells); LEGACY: products of the former notebooks/ copy
    # of the preprocessing script (--region ceu --box 0,24,42,58 --fine-grid
    # 0125deg), which the slurm-scripts version does not support -- use the
    # ger16 / ger32 boxes for new runs; steady_region="boxland"
    # in an experiment puts the loss on all land of the box (docs, section 8)
    "ceu0125": dict(reg="ceu", high_res="0125deg", dataset_name="cerra_ceu0125_mult_file",
                    batch_size=32),
    # Germany on the old 0.05 deg dataset definition (legacy runs)
    "ger005": dict(reg="ger", dataset_name="cerra_ger_mult_file"),
    # 16 x 16 deg box around Germany, cell edges 2-18E, 43-59N, 0.1 deg
    # (160 x 160 = 8 x 8 coarse 2 deg cells); region ger16 of
    # input/slurm-scripts/pre_process_cerra_indv_years_with_sub.py (--regions)
    # and of pre_process_era5.py. Loss on land in Germany by default,
    # steady_region="boxland" -> all land of the box. batch_size: first guess
    # from the pixel count (ceu 160 x 240 runs with 32), tune to the GPU memory
    # d01: products of the direct native -> 0.1 deg route (the default of the
    # preprocessing script): file suffixes remapcon_d01_..., see d01_other()
    "ger16":  dict(reg="ger16", dataset_name="cerra_ger16_01_mult_file", batch_size=32,
                   d01=True),
    # 32 x 32 deg Central Europe box, same centre as ger16, cell edges 6W-26E,
    # 35-67N, 0.1 deg (320 x 320 = 16 x 16 coarse 2 deg cells); region ger32 of
    # the same scripts. Much sea (North Sea, Baltic, Mediterranean, Biscay):
    # all-sea 2 deg cells are missing in the land-only products
    "ger32":  dict(reg="ger32", dataset_name="cerra_ger32_01_mult_file", batch_size=8,
                   d01=True),
}
 
# ---- 2c. METHODS (downscaling method = loss setup) ---------------------------
# TARGET is replaced by the short name of the experiment's target variable.
TARGET = "<target>"
METHODS = {
    # loss 7: 6*L1(valid) + tv + prc + style (style weight from MODEL_DEFAULTS)
    "default":         {},
    # loss 3: plain L1 on the valid region, nothing else
    "l1":              dict(loss_criterion=3, lambda_loss=None),
    # loss 2: 7*L1(valid) + tv + prc + style 10
    "l1_style":        dict(loss_criterion=2),
    # loss 12: gamma likelihood on the valid region (positive variables)
    "gamma":           dict(loss_criterion=12, gamma_data_types=TARGET),
    # loss 10: Bernoulli-gamma (precipitation)
    "bernoulli_gamma": dict(loss_criterion=10, gamma_data_types=TARGET),
    # loss 14: hurdle-gamma head, spatially coherent ensemble at eval
    "hurdle":          dict(loss_criterion=14, lambda_loss=None,
                            hurdle_data_types=TARGET,
                            hurdle_head="direct",      # p, k, mu straight from the decoder;
                                                       # explicit -> new run names, so runs
                                                       # with the old 1x1-conv head are kept
                            hurdle_loss_weighting="joint",   # exact joint NLL (reference code)
                            hurdle_shift=True,         # gamma on the excess over the threshold
                            write_sample=True,         # eval: one random draw -> *_sample.nc
                            hurdle_threshold=0.1,      # mm
                            hurdle_sigma_px=6,         # 60 km at 0.1 deg
                            n_ensemble_members=10),
    # loss 16: Gaussian head (mean + sigma per target, Gaussian NLL on the valid
    # region); the Tmin<=Tmax / Td<=T parameterisations apply to the mean
    "gauss":           dict(loss_criterion=16, lambda_loss=None, gauss_data_types=TARGET,
                            write_sample=True),
    # precipitation loss variants of the Spain intercomparison (deterministic head):
    # loss 18: MSE on the valid region
    "mse":             dict(loss_criterion=18, lambda_loss=None),
    # SQR: MSE on sqrt(precipitation) (inverted at evaluation)
    "sqr":             dict(loss_criterion=18, lambda_loss=None, precip_transform="sqrt"),
    # ASYM (Doury et al. 2024): L1 + per-cell gamma-CDF^2 weight on underestimation;
    # needs asym_params=<npz> from notebooks/fit_asym_gamma.py (pass it as a flag)
    "asym":            dict(loss_criterion=19, lambda_loss=None),
    # loss 8: L1 + precip + Bernoulli terms (legacy precipitation runs)
    "precip_l8":       dict(loss_criterion=8),
}
 
# ---- 2d. MODEL_DEFAULTS: flags shared by every run ---------------------------
# Every key ends up as "--<key> <value>" in the config files (True -> bare flag,
# False/None -> omitted, lists comma-joined). Changing a value here changes the
# hash of EVERY experiment (= new run names).
MODEL_DEFAULTS = {
    "device": "cuda",
    "n_threads": 64,
    "n_target_data": 1,
    "multi_gpus": True,
    "lr": 5e-4,
    "out_channels": 1,
    "dataset_name": "cerra_ger_mult_file",
    "plot_results": "0,100",
    "shuffle_masks": True,
    "encoding_layers": "5",
    "pooling_layers": "0",
    "normalize_data": True,
    "decoder_upsample": "bilinear",
    "conv_factor": 256,
    "batch_size": 128,
    "loss_criterion": 7,
    "lambda_loss": "style,10.0",
    "save_model_interval": 200,
    "log_interval": 200,
    "eval_timesteps": "0,100",
    "max_iter": 100000,
    "attention": False,
    "precip_log_transform": False,
    "input_months": None,        # e.g. [5,6,7,8,9] -> May-Sep only
    "model_names": "best",       # eval: which checkpoint(s)
    "time_encoding": True,       # add information to each channel which day of the year it is for seasonal information
    # validation and early stopping: the validation loss is averaged over
    # n_iters_val batches per check (one check per log_interval iterations);
    # training stops after early_stopping_patience checks without a new best
    # (25 x 200 = 5000 iterations); best.pth is the lowest-validation-loss model
    "n_iters_val": 20,
    "early_stopping_mode": "best",
    "early_stopping_patience": 25,
}
 
 
# static 0.1 deg fields for the asymmetric runs (notebooks/terrain_features.py
# writes all but orography)
TERRAIN_STATIC = ["orography", "dz", "slope", "aspect_sin", "aspect_cos", "tpi", "coast_dist"]

# ---- shared settings of the new-domain experiments (section 3, "new domains") ----
NEW_BOXES = ("ger16", "ger32")   # 16 x 16 deg (2 deg: 8 x 8) and 32 x 32 deg (16 x 16)
# dataset format of the native 2 deg inputs (input_grid="native"): CRAI checks
# those files against it instead of regridding them to the 0.1 deg format
LOWRES_DATASET = {"ger16": "cerra_ger16_2_mult_file", "ger32": "cerra_ger32_2_mult_file"}
# Statics of the experiments on NEW_BOXES: the versions without missing values
# over sea, i.e. the same variables with another processing tag (exp() sets
# them as per-variable overrides); older runs keep their land-masked files.
#   orography / terrain fields: processed without --land-only  -> remapcon_d01
#   vwp / vtso: sea nearest-filled (--fill-missing-nn)         -> remapcon_d01_nnfill
# (other_filled of the static entries in variables.py)
STATIC_OTHER_NEW_BOXES = {k: v["other_filled"] for k, v in _VARTAB.VARIABLES.items()
                          if v.get("other_filled")}
# asymmetric U-Net: predictors on their native 2 deg grid, 0.1 deg terrain statics
# CERRA land-sea fraction as an extra static input of the new-domain runs
# (land_sea_mask in variables.py: land fraction 0..1 over the whole box, file
# cerra_dm_land_sea_mask_2005_remapcon_d01_<box>_01deg.nc, i.e. processed without --land-only)
LSM = ["land_sea_mask"]
ASYM = dict(input_grid="native", static=TERRAIN_STATIC + LSM, asymmetric=True,
            asym_encoder_layers=2, asym_bottleneck_blocks=2, asym_up_layers=4)
# Tmin <= Tmax and Td <= mean(Tmax, Tmin) by construction (VPD >= 0)
VPD_CONSTRAINTS = dict(temperature_range="2tmax,2tmin",
                       dewpoint_depression="dewpoint,2tmax,2tmin")
# loss 15: L1 + FAO-56 VPD term, plus the diurnal-range term
VPD_LOSS = dict(loss_criterion=15, lambda_loss="dtr_valid,1.0",
                vpd_data_types="2tmax,2tmin,dewpoint", temperature_unit="K")
UPPER_AIR_PR = ["rh850", "v850", "u850", "t850", "rh700", "v700", "u700", "t700",
                "z700", "z500", "mslp"]
# root-zone memory as plain input channels (no LSTM): precipitation sums of one
# week to three months, temperature / humidity means (CERRA: --ndays, MPI-GE:
# "rolling" entries in variables.py)
RZWC_AGG = ["tp_7dsum", "tp_30dsum", "tp_90dsum",
            "t2m_10dmean", "t2m_30dmean", "relative_humidity_10dmean"]
# the same memory with the evaporative demand as Tmax and dew point means (the
# ingredients of VPD) instead of T2m and RH; every channel has an ERA5 twin
# (ERA5: pre_process_era5.py --roll, CERRA: t2max / dewpoint --ndays 10,30)
# the same with a dew point mean instead of the RH mean: every window has an ERA5
# twin (ERA5 has no 2 m RH product), so these runs also exist as <key>-era5
# (CERRA: dewpoint --ndays 10; ERA5: pre_process_era5.py 2d --roll 10)
RZWC_AGG_DEW = [("dewpoint_10dmean" if v == "relative_humidity_10dmean" else v)
                for v in RZWC_AGG]
RZWC_BOXES = ("ger16",)           # rzwc-*-aggtd runs (see EXPERIMENTS)
RZWC_AGG_TD = ["tp_7dsum", "tp_30dsum", "tp_90dsum",
               "t2max_10dmean", "t2max_30dmean", "dewpoint_10dmean", "dewpoint_30dmean"]
# energy for evapotranspiration: trailing means of the daily mean surface solar
# radiation (ERA5 ssrd, MPI-GE rsds; no CERRA version, ERA5 runs only)
RZWC_RAD = ["ssrd_10dmean", "ssrd_30dmean"]
# Precipitation target relabeled to the start day (tp_startday: 06 UTC d -> 06 UTC
# d+1, 18 h on day d). Inputs stay 00-00 UTC daily values as at MPI-GE inference;
# the 00-06 UTC part of d+1 comes from next-day (lead) inputs, no LSTM.
# ERA5 tp (00-00) of d-1, d, d+1 (not CERRA tp, which is 06-06)
TP_LAGS = ["tp_era5", "tp_era5_lag1", "tp_era5_lead1"]
# next-day dynamics for the 00-06 UTC part of the target window
PR_LEADS = ["rh850_lead1", "u850_lead1", "v850_lead1", "mslp_lead1"]


def exp(targets, inputs, box="ger", method="default", window=None,
        static=("orography",), steady_region=None, var_defaults=True,
        input_grid="filled", replicas=1, **flags):
    """Build one experiment. See the module docstring for the arguments.
    `target` may be a list of VARIABLES keys (multi-target run); a single
    target stays a plain string in cfg so existing run names remain stable.
    var_defaults=False skips the target variables' `as_target` flags."""
    def need(name, table, what):
        if name not in table:
            raise ValueError(f"unknown {what} '{name}' -- valid: {', '.join(table)}")
    targets = [targets] if isinstance(targets, str) else list(targets)
    need(box, BOXES, "box")
    need(method, METHODS, "method")
    for v in [*targets, *inputs, *static]:
        need(v, VARIABLES, "variable")
    bad = [v for v in [*targets, *static] if VARIABLES[v].get("era5")]
    if bad:
        raise ValueError(f"{bad}: variables with an ERA5 source can only be inputs")
    bad = [v for v in static if not _VARTAB.is_static(v)]
    if bad:
        raise ValueError(f"{bad}: not static in variables.py (static=True), use them as inputs")
    for t in targets:
        _VARTAB.steady_base(t)   # KeyError: no steady mask source in variables.py
    bad = [v for v in [*targets, *inputs] if _VARTAB.is_static(v)]
    if bad:
        raise ValueError(f"{bad}: static fields go into static=[...]")
 
    b = dict(BOXES[box])
    cfg = {
        "target": list(targets),
        "input_vars": list(inputs),
        "static_vars": list(static),
        "reg": b.pop("reg"),
        "box": box,
        "method": method,
    }
    if b.pop("d01", False):
        cfg["d01"] = True                   # products of the direct native -> 0.1 deg route
    box_high_res = b.pop("high_res", None)
    if box_high_res and box_high_res != high_res:
        cfg["high_res"] = box_high_res      # e.g. "0125deg" for the Central Europe box
    box_steady = b.pop("steady_region", None)
    sr = box_steady if steady_region is None else steady_region
    _VARTAB.steady_region(sr)                  # KeyError for an unknown region
    if sr:
        cfg["steady_region"] = sr
 
    short = ",".join(VARIABLES[t]["short"] for t in targets)
    model = dict(b)
    if var_defaults:
        for t in targets:
            model.update(VARIABLES[t].get("as_target", {}))
    model.update({k: (short if v == TARGET else v) for k, v in METHODS[method].items()})
    if window is not None:
        model["lstm_steps"] = list(window)
    if input_grid not in ("filled", "native"):
        raise ValueError(f"input_grid must be 'filled' or 'native', got {input_grid!r}")
    if flags.get("asymmetric") and input_grid != "native":
        raise ValueError("asymmetric=True needs input_grid='native' (predictors on their "
                         "own coarse grid, statics as the 0.1 deg stream)")
    if input_grid == "native":
        if not static:
            raise ValueError("input_grid='native' needs a 0.1 deg static field "
                             "(orography) as the high-resolution primary stream")
        cfg["input_grid"] = "native"
        # statics lead --data-types (primary stream), the 2 deg inputs form the
        # fusion stream; coarse fusion inputs are not supported with attention
        model.update(n_highres_inputs=len(static), attention=False,
                     fusion_resize="bilinear", time_encoding_entry=len(static))
        if box in LOWRES_DATASET:
            model["lowres_dataset_name"] = LOWRES_DATASET[box]
    model.update({k.replace("-", "_"): v for k, v in flags.items()})
    if len(targets) > 1:   # multi-target: one output channel per target
        model.setdefault("n_target_data", len(targets))
        model.setdefault("out_channels", len(targets))
    # None = "no flag": keep it only where it has to switch off a MODEL_DEFAULTS entry
    cfg["model"] = {k: v for k, v in model.items() if v is not None or k in MODEL_DEFAULTS}
 
    other_vars = {v: VARIABLES[v]["other"]
                  for v in dict.fromkeys([*inputs, *static, *targets]) if "other" in VARIABLES[v]}
    if box in NEW_BOXES:
        other_vars.update({v: STATIC_OTHER_NEW_BOXES[v] for v in static
                           if v in STATIC_OTHER_NEW_BOXES})
    if other_vars:
        cfg["other_vars"] = other_vars
    if replicas and int(replicas) > 1:
        cfg["replicas"] = int(replicas)
    return cfg


REPLICA_SEED_BASE = (1000, 2000)   # --loop-random-seed, --cuda-random-seed of replica r: base + r


def expand_replicas(experiments):
    """Experiments with replicas=N become N entries <key>-r1..-rN that differ
    only in their random seeds (part of the model flags -> different run names)."""
    out = {}
    for key, cfg in experiments.items():
        n = cfg.get("replicas", 1)
        if n <= 1:
            out[key] = cfg
            continue
        for r in range(1, n + 1):
            c = dict(cfg)
            c.pop("replicas")
            c["model"] = dict(cfg.get("model", {}),
                              loop_random_seed=REPLICA_SEED_BASE[0] + r,
                              cuda_random_seed=REPLICA_SEED_BASE[1] + r)
            c["replica"] = r
            out[f"{key}-r{r}"] = c
    return out
 
 
# =============================================================================
# 3. EXPERIMENTS
#    The key is part of the run name -- renaming an existing experiment gives
#    it a new run name (= a new experiment).
# =============================================================================
EXPERIMENTS = {
 
    # ---------------- Central Europe box, loss on Germany ----------------
    # Model A: Tmax, Tmin, Td separately; VPD afterwards with
    #   python -m climatereconstructionai.utils.humidity (FAO-56)
    "t2max-ceu-daily":         exp("t2max",    THERMO, box="ceu", method="l1", window=(1, 1)),
    "t2min-ceu-daily":         exp("t2min",    THERMO, box="ceu", method="l1", window=(1, 1)),
    "dewpoint-ceu-daily":      exp("dewpoint", THERMO, box="ceu", method="l1", window=(1, 1)),
    # ablations of t2max-ceu-daily
    "t2max-ceu-daily-noseason": exp("t2max", THERMO,          box="ceu", method="l1", window=(1, 1)),
    "t2max-ceu-daily-boxland":  exp("t2max", THERMO, box="ceu", method="l1", window=(1, 1),
                                    steady_region="boxland"),
    "t2max-ceu-daily-w0":       exp("t2max", THERMO, box="ceu", method="l1", window=(0, 0)),
 
    # Model B: precipitation, hurdle-gamma with ensemble sampling
    # (tp-ger-daily-hurdle and tp-ger-daily-hurdle-upper-atmo: Germany box section)
    "tp-ceu-daily-hurdle-notp": exp("tp", DRIVERS,          box="ceu", method="hurdle", window=(1, 1)),
 
    # Model C: root-zone soil moisture, causal window (past week)
    "rzwc-ceu-daily": exp("rzwc", ["rzwc", "tp", "t2max", "dewpoint", "t2m", "surface_pressure"],
                          box="ceu", method="l1", window=(6, 0), static=()),
 
    # Joint, physically constrained Tmax/Tmin/Td as one multi-target run
    # (flag names are the short names of the LAST n_target_data --data-types entries)
    "vpd-ger-daily-joint": exp(["t2max", "t2min", "dewpoint"], THERMO, box="ger", window=(1, 1),
        loss_criterion=15, lambda_loss="dtr_valid,1.0",
        temperature_range="2tmax,2tmin", dewpoint_depression="dewpoint,2tmax,2tmin",
        vpd_data_types="2tmax,2tmin,dewpoint", temperature_unit="K"),
    "vpd-ger-daily-joint-upper-atmo": 
        exp(["t2max", "t2min", "dewpoint"], ["t2max","t2min","dewpoint","t850", "rh850", "rh700", "mslp","u","v"],  box="ger", window=(1, 1),
        loss_criterion=15, lambda_loss="dtr_valid,1.0",
        temperature_range="2tmax,2tmin", dewpoint_depression="dewpoint,2tmax,2tmin",
        vpd_data_types="2tmax,2tmin,dewpoint", temperature_unit="K"),
    # the same on the larger boxes (ger16: 2 deg 8 x 8, ger32: 2 deg 16 x 16),
    # loss on all land of the box
    **{f"vpd-{bx}-daily-joint-upper-atmo-boxland":
        exp(["t2max", "t2min", "dewpoint"], ["t2max","t2min","dewpoint","t850", "rh850", "rh700", "mslp","u","v"],  box=bx, window=(1, 1),
        steady_region="boxland",
        loss_criterion=15, lambda_loss="dtr_valid,1.0",
        temperature_range="2tmax,2tmin", dewpoint_depression="dewpoint,2tmax,2tmin",
        vpd_data_types="2tmax,2tmin,dewpoint", temperature_unit="K")
       for bx in ("ger16", "ger32")},
    # the same with specific humidity (ERA5) instead of relative humidity aloft
    **{f"vpd-{bx}-daily-joint-upper-atmo-q-boxland":
        exp(["t2max", "t2min", "dewpoint"], ["t2max","t2min","dewpoint","t850"] + UPPER_ATMO_Q + ["mslp","u","v"],  box=bx, window=(1, 1),
        steady_region="boxland", static=["orography"] + LSM,
        loss_criterion=15, lambda_loss="dtr_valid,1.0",
        temperature_range="2tmax,2tmin", dewpoint_depression="dewpoint,2tmax,2tmin",
        vpd_data_types="2tmax,2tmin,dewpoint", temperature_unit="K")
       for bx in ("ger16", "ger32")},

    # ---------------- new domains: ger16 / ger32, loss on all land of the box ----------------
    # The MPI-GE-ready set (every input has a daily MPI-ESM1-2-LR source in
    # variables.py); one entry per box in NEW_BOXES. The VPD run with the
    # symmetric CRAINet is vpd-{box}-daily-joint-upper-atmo-q-boxland above.
    # Tmax, Tmin, Td: asymmetric U-Net counterpart, q850/q700 instead of rh aloft
    **{f"vpd-{bx}-daily-joint-asym-q-vpdloss-boxland":
        exp(["t2max", "t2min", "dewpoint"],
            ["t2max", "t2min", "dewpoint", "t850"] + UPPER_ATMO_Q + ["mslp", "u", "v"],
            box=bx, method="l1", window=(1, 1), steady_region="boxland",
            **ASYM, **VPD_CONSTRAINTS, **VPD_LOSS)
       for bx in NEW_BOXES},
    # T, Td: Gaussian head, Td <= T by construction, asymmetric U-Net, q aloft
    **{f"t2m-td-{bx}-daily-gauss-asym-q-boxland":
        exp(["t2m", "dewpoint"],
            ["t2m", "dewpoint", "t850"] + UPPER_ATMO_Q + ["mslp", "u", "v"],
            box=bx, method="gauss", window=(1, 1), steady_region="boxland",
            dewpoint_depression="dewpoint,2t", **ASYM)
       for bx in NEW_BOXES},
    # tp: hurdle-gamma, upper-air predictors only (no tp input), monthly local norm
    **{f"tp-{bx}-daily-hurdle-asym-localnorm-boxland":
        exp("tp", UPPER_AIR_PR, box=bx, method="hurdle", window=(1, 1),
            steady_region="boxland", hurdle_head="features", local_norm="monthly",
            asym_double_conv=True, asym_pad_pow2=True, asym_static_features=32, **ASYM)
       for bx in NEW_BOXES},
    # rzwc: rolling precipitation sums and T / RH means, soil statics, symmetric CRAINet
    **{f"rzwc-{bx}-daily-sums-boxland":
        exp("rzwc", ["tp_30dsum", "tp_10dsum", "t2m_10dmean", "relative_humidity_10dmean"],
            box=bx, static=SOIL_STATIC + LSM, method="l1_style", window=(2, 0),
            steady_region="boxland")
       for bx in NEW_BOXES},
    # rzwc without an LSTM: memory only from the rolling windows; coarse rzwc
    # first (MPI-GE: JSBACH mrsol over 0-1 m), soil statics; + ablation without
    # the coarse rzwc (only the transferable forcing windows)
    **{f"rzwc-{bx}-daily-agg-boxland":
        exp("rzwc", ["rzwc"] + RZWC_AGG, box=bx, static=SOIL_STATIC + LSM,
            method="l1_style", window=None, steady_region="boxland")
       for bx in NEW_BOXES},
    **{f"rzwc-{bx}-daily-agg-norzwc-boxland":
        exp("rzwc", RZWC_AGG, box=bx, static=SOIL_STATIC + LSM,
            method="l1_style", window=None, steady_region="boxland")
       for bx in NEW_BOXES},
    # the same two with the dew point mean instead of the RH mean (ERA5-ready)
    **{f"rzwc-{bx}-daily-agg-td-boxland":
        exp("rzwc", ["rzwc"] + RZWC_AGG_DEW, box=bx, static=SOIL_STATIC + LSM,
            method="l1_style", window=None, steady_region="boxland")
       for bx in NEW_BOXES},
    **{f"rzwc-{bx}-daily-agg-td-norzwc-boxland":
        exp("rzwc", RZWC_AGG_DEW, box=bx, static=SOIL_STATIC + LSM,
            method="l1_style", window=None, steady_region="boxland")
       for bx in NEW_BOXES},
    # Tmax / dew point means instead of T2m / RH (RZWC_AGG_TD). ERA5 predictors
    # only: these entries are templates, only their -era5 versions are kept
    # (RZWC_ERA5_ONLY below). ger16 only: soil water is local (no lateral flow in
    # the land model) and its memory comes in through the rolling windows, so
    # the larger ger32 context adds cost, not information. Ablations: without the
    # coarse rzwc, and the coarse rzwc as a monthly local anomaly (--local-norm
    # on that channel only), which transfers better between land models (ERA5
    # HTESSEL in training, JSBACH in MPI-GE) than absolute soil water
    **{f"rzwc-{bx}-daily-aggtd-boxland":
        exp("rzwc", ["rzwc"] + RZWC_AGG_TD, box=bx, static=SOIL_STATIC + LSM,
            method="l1_style", window=None, steady_region="boxland")
       for bx in RZWC_BOXES},
    **{f"rzwc-{bx}-daily-aggtd-norzwc-boxland":
        exp("rzwc", RZWC_AGG_TD, box=bx, static=SOIL_STATIC + LSM,
            method="l1_style", window=None, steady_region="boxland")
       for bx in RZWC_BOXES},
    **{f"rzwc-{bx}-daily-aggtd-rzwclocal-boxland":
        exp("rzwc", ["rzwc"] + RZWC_AGG_TD, box=bx, static=SOIL_STATIC + LSM,
            method="l1_style", window=None, steady_region="boxland",
            local_norm="monthly", local_norm_types=["vsw"])
       for bx in RZWC_BOXES},
    # + radiation (RZWC_RAD): does the energy term add to Tmax / Td?
    **{f"rzwc-{bx}-daily-aggtdrad-boxland":
        exp("rzwc", ["rzwc"] + RZWC_AGG_TD + RZWC_RAD, box=bx, static=SOIL_STATIC + LSM,
            method="l1_style", window=None, steady_region="boxland")
       for bx in RZWC_BOXES},
    # tp without an LSTM, start-day target (tp_startday); as
    # tp-{bx}-daily-hurdle-asym-localnorm-boxland otherwise.
    # 1) no tp input: predictors of day d only (baseline) / + next-day predictors
    # 2) ERA5 tp of d-1, d, d+1 as inputs (+ q850/q700/q500)
    **{f"tp-{bx}-startday-hurdle-asym-localnorm-boxland":
        exp("tp_startday", UPPER_AIR_PR, box=bx, method="hurdle", window=None,
            steady_region="boxland", hurdle_head="features", local_norm="monthly",
            asym_double_conv=True, asym_pad_pow2=True, asym_static_features=32, **ASYM)
       for bx in NEW_BOXES},
    **{f"tp-{bx}-startday-hurdle-asym-leads-localnorm-boxland":
        exp("tp_startday", UPPER_AIR_PR + PR_LEADS, box=bx, method="hurdle", window=None,
            steady_region="boxland", hurdle_head="features", local_norm="monthly",
            asym_double_conv=True, asym_pad_pow2=True, asym_static_features=32, **ASYM)
       for bx in NEW_BOXES},
    **{f"tp-{bx}-startday-hurdle-asym-tplags-localnorm-boxland":
        exp("tp_startday", TP_LAGS + UPPER_AIR_PR, box=bx, method="hurdle", window=None,
            steady_region="boxland", hurdle_head="features", local_norm="monthly",
            asym_double_conv=True, asym_pad_pow2=True, asym_static_features=32, **ASYM)
       for bx in NEW_BOXES},
    **{f"tp-{bx}-startday-hurdle-asym-tplags-q-localnorm-boxland":
        exp("tp_startday", TP_LAGS + UPPER_AIR_PR + UPPER_ATMO_Q + ["q500"], box=bx,
            method="hurdle", window=None, steady_region="boxland",
            hurdle_head="features", local_norm="monthly",
            asym_double_conv=True, asym_pad_pow2=True, asym_static_features=32, **ASYM)
       for bx in NEW_BOXES},

    # local predictor standardisation (--local-norm monthly), targets unchanged
    "vpd-ger-daily-joint-upper-atmo-localnorm":
        exp(["t2max", "t2min", "dewpoint"], ["t2max","t2min","dewpoint","t850", "rh850", "rh700", "mslp","u","v"],  box="ger", window=(1, 1),
        loss_criterion=15, lambda_loss="dtr_valid,1.0",
        temperature_range="2tmax,2tmin", dewpoint_depression="dewpoint,2tmax,2tmin",
        vpd_data_types="2tmax,2tmin,dewpoint", temperature_unit="K",
        local_norm="monthly"),
    "vpd-ger-daily-joint-upper-atmo-atten": 
        exp(["t2max", "t2min", "dewpoint"], ["t2max","t2min","dewpoint","t850", "rh850", "rh700", "mslp","u","v"], box="ger", window=(1, 1),
        loss_criterion=15, lambda_loss="dtr_valid,1.0",
        temperature_range="2tmax,2tmin", dewpoint_depression="dewpoint,2tmax,2tmin",
        vpd_data_types="2tmax,2tmin,dewpoint", temperature_unit="K",attention=True, n_highres_inputs=3),
 
 
    # ---------------- Germany box ----------------
    "t2m-all_var-daily":      exp("t2m", DRIVERS, method="l1_style", window=(2, 1)),
    "dewpoint-all_var-daily": exp("dewpoint", ["dewpoint", "t2m", "surface_pressure", "mslp", "u", "v"],
                                  method="l1_style", window=(2, 1)),
    #"vpd-indv-var-daily: "    exp("t2m", DRIVERS, method="l1_style", window=(2, 1)),
    "tp-all_var-daily-bg":    exp("tp",   ["tp"] + DRIVERS,           method="hurdle", window=(2, 1)),
    "rzwc-all_var-daily":     exp("rzwc", ["rzwc", "tp"] + DRIVERS,   method="l1_style",        window=(7, 0)),
    "rzwc-all_var-daily-sums":     
        exp("rzwc", ["rzwc","tp_30dsum","tp_10dsum","t2m_10dmean", "relative_humidity_10dmean"],static=SOIL_STATIC, method="l1_style",window=(2, 0)),
    "rzwc-all_var_wo_rzwc-daily-sums":     
        exp("rzwc", ["tp_30dsum","tp_10dsum","t2m_10dmean","relative_humidity_10dmean"],static=SOIL_STATIC, method="l1_style",window=(2, 0)),
    
    "tp-ger-daily-hurdle":      
        exp("tp", ["tp"] + DRIVERS, box="ger", method="hurdle", window=(1, 1)),
    "tp-ger-daily-hurdle-with-tp-upper-atmo":      
        exp("tp", ["tp"] + UPPER_ATMO_850 + UPPER_ATMO_700 + ["z700","z500", "mslp"], box="ger", method="hurdle", window=(1, 1)),
    "tp-ger-daily-hurdle-upper-atmo":      
        exp("tp", ["tp"] + UPPER_ATMO_850 + UPPER_ATMO_700 + ["z700","z500", "mslp"], box="ger", method="hurdle", window=(1, 1)),
    # ---------------- native 2 deg inputs (orography = 0.1 deg primary stream) ----------------
    "tp-ger-daily-hurdle-native":
        exp("tp", ["rh850", "v850", "u850", "t850", "rh700", "v700", "u700", "t700",
                   "z700", "z500", "mslp"],
            box="ger", method="hurdle", window=(1, 1), input_grid="native",
            hurdle_head="features"),
    # asymmetric U-Net (model/asymmetric_net.py): encoder on the 2 deg grid, decoder
    # upsamples to 0.1 deg with the statics (orography + terrain fields from
    # notebooks/terrain_features.py) as its skip pyramid
    "tp-ger-daily-hurdle-asym":
        exp("tp", ["rh850", "v850", "u850", "t850", "rh700", "v700", "u700", "t700",
                   "z700", "z500", "mslp"],
            box="ger", method="hurdle", window=(1, 1), input_grid="native",
            static=TERRAIN_STATIC, hurdle_head="features",
            asymmetric=True, asym_encoder_layers=2, asym_bottleneck_blocks=2, asym_up_layers=4,
            asym_double_conv=True, asym_pad_pow2=True, asym_static_features=32),
    # the same with local predictor standardisation (--local-norm monthly): each
    # predictor becomes a standardised anomaly against the monthly climatology
    # of its grid cell in the training period (statics stay as they are)
    "tp-ger-daily-hurdle-asym-localnorm":
        exp("tp", ["rh850", "v850", "u850", "t850", "rh700", "v700", "u700", "t700",
                   "z700", "z500", "mslp"],
            box="ger", method="hurdle", window=(1, 1), input_grid="native",
            static=TERRAIN_STATIC, hurdle_head="features",
            asymmetric=True, asym_encoder_layers=2, asym_bottleneck_blocks=2, asym_up_layers=4,
            asym_double_conv=True, asym_pad_pow2=True, asym_static_features=32,
            local_norm="monthly"),
    # Central Europe box at 0.125 deg (BOXES["ceu0125"]: 12 x 8 coarse cells, 16 x 16
    # fine cells per 2 deg cell -> 4 exact doublings), loss on all land of the box
    "tp-ceu0125-daily-hurdle-asym":
        exp("tp", ["rh850", "v850", "u850", "t850", "rh700", "v700", "u700", "t700",
                   "z700", "z500", "mslp"],
            box="ceu0125", method="hurdle", window=(1, 1), input_grid="native",
            static=TERRAIN_STATIC, steady_region="boxland", hurdle_head="features",
            asymmetric=True, asym_encoder_layers=3, asym_bottleneck_blocks=2,
            asym_coarse_factor=512, gnn_layers=1, asym_up_layers=4,
            asym_double_conv=True, asym_pad_pow2=True, asym_static_features=32),
    # published baseline: the Spain-intercomparison U-Net (model/paper_unet.py) on the
    # same inputs; predictors only (paper_unet_statics=True adds the statics)
    "tp-ceu0125-daily-hurdle-paper":
        exp("tp", ["rh850", "v850", "u850", "t850", "rh700", "v700", "u700", "t700",
                   "z700", "z500", "mslp"],
            box="ceu0125", method="hurdle", window=None, input_grid="native",
            static=["orography"], steady_region="boxland", hurdle_head="features",
            paper_unet=True),
    # precipitation loss comparison as in the intercomparison (MSE / SQR / ASYM / STO),
    # 3 seeds each; the ASYM runs need asym_params (notebooks/fit_asym_gamma.py)
    **{f"tp-ceu0125-daily-{m}-paper": exp(
        "tp", ["rh850", "v850", "u850", "t850", "rh700", "v700", "u700", "t700",
               "z700", "z500", "mslp"],
        box="ceu0125", method=m, window=None, input_grid="native", static=["orography"],
        steady_region="boxland", paper_unet=True, replicas=3,
        **({"asym_params": f"{ml_path}/data/asym_tp_ceu_0125deg.npz"} if m == "asym" else {}))
       for m in ("mse", "sqr", "asym")},
    "t2m-td-ceu0125-daily-gauss-paper":
        exp(["t2m", "dewpoint"], ["t2m", "dewpoint", "t850", "rh850", "rh700", "mslp", "u", "v"],
            box="ceu0125", method="gauss", window=None, input_grid="native",
            static=["orography"], steady_region="boxland", paper_unet=True,
            dewpoint_depression="dewpoint,2t"),
    "tres-ger-daily-asym":
        exp(["t2max_res", "t2min_res", "dewpoint_res"],
            ["t2max", "t2min", "dewpoint", "t850", "rh850", "rh700", "mslp", "u", "v"],
            box="ger", method="l1", window=(1, 1), input_grid="native",
            static=TERRAIN_STATIC, asymmetric=True, asym_encoder_layers=2,
            asym_bottleneck_blocks=2, asym_up_layers=4),
    # Gaussian head, joint T/Td with Td <= T by construction (depression), asymmetric
    "t2m-td-ger-daily-gauss-asym":
        exp(["t2m", "dewpoint"], ["t2m", "dewpoint", "t850", "rh850", "rh700", "mslp", "u", "v"],
            box="ger", method="gauss", window=(1, 1), input_grid="native",
            static=TERRAIN_STATIC, asymmetric=True, asym_encoder_layers=2,
            asym_bottleneck_blocks=2, asym_up_layers=4,
            dewpoint_depression="dewpoint,2t"),
    # joint VPD targets (Tmax, Tmin, Td: FAO-56 daily VPD) on native 2 deg inputs with
    # the asymmetric U-Net; full-value targets (not residuals), so the constraints
    # hold: Tmin <= Tmax (--temperature-range) and Td <= mean(Tmax, Tmin)
    # (--dewpoint-depression) by construction, VPD >= 0 for every cell and day.
    # 1) plain L1 on the three targets -- the constraints do not need a VPD loss
    "vpd-ger-daily-joint-asym":
        exp(["t2max", "t2min", "dewpoint"],
            ["t2max", "t2min", "dewpoint", "t850", "rh850", "rh700", "mslp", "u", "v"],
            box="ger", method="l1", window=(1, 1), input_grid="native",
            static=TERRAIN_STATIC, asymmetric=True, asym_encoder_layers=2,
            asym_bottleneck_blocks=2, asym_up_layers=4,
            temperature_range="2tmax,2tmin", dewpoint_depression="dewpoint,2tmax,2tmin"),
    # 2) the same + the FAO-56 VPD term in the loss (loss 15: L1 + VPD) and the
    #    diurnal-range term, as in vpd-ger-daily-joint-upper-atmo
    "vpd-ger-daily-joint-asym-vpdloss":
        exp(["t2max", "t2min", "dewpoint"],
            ["t2max", "t2min", "dewpoint", "t850", "rh850", "rh700", "mslp", "u", "v"],
            box="ger", method="l1", window=(1, 1), input_grid="native",
            static=TERRAIN_STATIC, asymmetric=True, asym_encoder_layers=2,
            asym_bottleneck_blocks=2, asym_up_layers=4,
            temperature_range="2tmax,2tmin", dewpoint_depression="dewpoint,2tmax,2tmin",
            loss_criterion=15, lambda_loss="dtr_valid,1.0",
            vpd_data_types="2tmax,2tmin,dewpoint", temperature_unit="K"),
    # 3) Gaussian head (mean + sigma per target) with consistent random draws:
    #    the draws are projected onto the same constraints; set gauss_sample_corr
    #    to the error correlation from notebooks/estimate_gauss_corr.py (run on a
    #    validation evaluation of this experiment) -- 0 = independent draws
    "vpd-ger-daily-joint-gauss-asym":
        exp(["t2max", "t2min", "dewpoint"],
            ["t2max", "t2min", "dewpoint", "t850", "rh850", "rh700", "mslp", "u", "v"],
            box="ger", method="gauss", window=(1, 1), input_grid="native",
            static=TERRAIN_STATIC, asymmetric=True, asym_encoder_layers=2,
            asym_bottleneck_blocks=2, asym_up_layers=4,
            temperature_range="2tmax,2tmin", dewpoint_depression="dewpoint,2tmax,2tmin",
            gauss_sample_corr=0.0),
    # residual targets (pre_process_cerra_indv_years_with_sub.py --residual); add the
    # coarse input back after the evaluation (notebooks/add_coarse_back.py)
    "tres-ger-daily-native":
        exp(["t2max_res", "t2min_res", "dewpoint_res"],
            ["t2max", "t2min", "dewpoint", "t850", "rh850", "rh700", "mslp", "u", "v"],
            box="ger", method="l1", window=(1, 1), input_grid="native"),
    # ---------------- legacy (Germany, old 0.05 deg dataset definition) ----------------
    "tp_tciwv-all_var":       exp("tp", ["tciwv"] + OLD_DRIVERS,
                                  box="ger005", method="precip_l8", min_bounds=None),
    "tp_tciwv-all_var-atten": exp("tp", ["tciwv"] + OLD_DRIVERS,
                                  box="ger005", method="precip_l8", min_bounds=None, attention=True),
    "tp-all_var":             exp("tp", ["tp"] + OLD_DRIVERS, box="ger005", method="precip_l8", min_bounds=None),
    "tp-all_var-atten":       exp("tp", ["tp"] + OLD_DRIVERS, box="ger005", method="precip_l8", min_bounds=None,
                                  attention=True),
    "relative_humidity-all_var":       exp("relative_humidity", ["relative_humidity", "t2m", "surface_pressure",
                                                                 "wind_speed", "wind_direction"], box="ger005"),
    "relative_humidity-all_var-atten": exp("relative_humidity", ["relative_humidity", "t2m", "surface_pressure",
                                                                 "wind_speed", "wind_direction"], box="ger005",
                                           attention=True),
    "t2m-all_var":            exp("t2m", OLD_DRIVERS, box="ger005"),
    "t2m-all_var-atten":      exp("t2m", OLD_DRIVERS, box="ger005", attention=True),
    # single-input baselines
    "t2m-single":               exp("t2m", ["t2m"], box="ger005", static=[]),
    "relative_humidity-single": exp("relative_humidity", ["relative_humidity"], box="ger005", static=[]),
    "tp-single":                exp("tp", ["tp"], box="ger005", static=[], var_defaults=False),
}


# ---- ERA5 instead of CERRA as predictors (targets stay CERRA) ----
# The new-domain setups with every input replaced by its ERA5 twin (<key>_era5,
# variables.py ERA5_TWINS; q850/q700 are ERA5 already). Key <name>-era5.
# rzwc: the -agg-td- runs (RZWC_AGG_DEW) and the -aggtd- runs (RZWC_AGG_TD); the
# RH mean of RZWC_AGG has no ERA5 twin, so the -agg- runs stay CERRA-only. In the
# -era5 versions the coarse rzwc is ERA5 too (rzwc_era5, pre_process_era5.py rzwc
# --land-only; MPI-GE: JSBACH mrsol, QDM against it).
def era5_version(cfg):
    """Copy of an experiment whose inputs are their ERA5 twins; --local-norm-types
    (input short names) follow the twins' short names (vsw -> vsw_era5)."""
    out = dict(cfg, input_vars=era5_twin(cfg["input_vars"]))
    lnt = cfg.get("model", {}).get("local_norm_types")
    if lnt:
        keys = [_VARTAB.key_of(s) for s in lnt]
        out["model"] = dict(cfg["model"], local_norm_types=[
            _VARTAB.short_of(k) for k in era5_twin(keys)])
    return out


ERA5_OF = [name.format(bx=bx) for bx in NEW_BOXES for name in (
    "vpd-{bx}-daily-joint-upper-atmo-q-boxland",
    "vpd-{bx}-daily-joint-asym-q-vpdloss-boxland",
    "t2m-td-{bx}-daily-gauss-asym-q-boxland",
    "tp-{bx}-daily-hurdle-asym-localnorm-boxland",
    # start-day precipitation target, all inputs from ERA5 (00-00 UTC as MPI-GE)
    "tp-{bx}-startday-hurdle-asym-localnorm-boxland",
    "tp-{bx}-startday-hurdle-asym-leads-localnorm-boxland",
    "tp-{bx}-startday-hurdle-asym-tplags-localnorm-boxland",
    "tp-{bx}-startday-hurdle-asym-tplags-q-localnorm-boxland",
    # root-zone soil moisture with the dew point window
    "rzwc-{bx}-daily-agg-td-boxland",
    "rzwc-{bx}-daily-agg-td-norzwc-boxland",
)]
# root-zone soil water: coarse ERA5 rzwc (0-1 m) + ERA5 rolling windows; ERA5
# versions only (the CERRA-predictor templates are removed below)
RZWC_ERA5_ONLY = [name.format(bx=bx) for bx in RZWC_BOXES for name in (
    "rzwc-{bx}-daily-aggtd-boxland",
    "rzwc-{bx}-daily-aggtd-norzwc-boxland",
    "rzwc-{bx}-daily-aggtd-rzwclocal-boxland",
    "rzwc-{bx}-daily-aggtdrad-boxland",
)]
ERA5_OF += RZWC_ERA5_ONLY
EXPERIMENTS.update({f"{k}-era5": era5_version(EXPERIMENTS[k]) for k in ERA5_OF})
for _k in RZWC_ERA5_ONLY:
    del EXPERIMENTS[_k]


# ---- short smoke tests: same data/model/loss, only a few thousand iterations ----
# Checks that files, masks, inputs and the loss run end to end (train -> best.pth
# -> eval) before the full run. Own key -> own run name, the full runs are untouched.
# Early stopping (25 checks x log_interval) cannot fire before max_iter.
SMOKE_FLAGS = dict(max_iter=2000, log_interval=100, save_model_interval=500, n_iters_val=5)
SMOKE_OF = [name.format(bx=bx) for bx in NEW_BOXES for name in (
    "vpd-{bx}-daily-joint-upper-atmo-q-boxland",    # Tmax, Tmin, Td (CRAINet)
    "vpd-{bx}-daily-joint-asym-q-vpdloss-boxland",  # Tmax, Tmin, Td (asymmetric)
    "t2m-td-{bx}-daily-gauss-asym-q-boxland",       # T, Td
    "tp-{bx}-daily-hurdle-asym-localnorm-boxland",  # tp
    "rzwc-{bx}-daily-sums-boxland",                 # rzwc (LSTM window, legacy)
    # start-day tp (no LSTM): baseline, next-day predictors, ERA5 tp lags (+ q)
    "tp-{bx}-startday-hurdle-asym-localnorm-boxland",
    "tp-{bx}-startday-hurdle-asym-leads-localnorm-boxland",
    "tp-{bx}-startday-hurdle-asym-tplags-localnorm-boxland",
    "tp-{bx}-startday-hurdle-asym-tplags-q-localnorm-boxland",
    # rzwc without an LSTM (rolling windows), with / without the coarse rzwc
    "rzwc-{bx}-daily-agg-boxland",
    "rzwc-{bx}-daily-agg-norzwc-boxland",
    "rzwc-{bx}-daily-agg-td-boxland",
    "rzwc-{bx}-daily-agg-td-norzwc-boxland",
)]
SMOKE_OF += [f"{k}-era5" for k in ERA5_OF]          # the ERA5-predictor versions


def smoke(cfg, **flags):
    """Copy of an experiment with the SMOKE_FLAGS (plus flags) on top of its model flags."""
    c = dict(cfg)
    c["model"] = {**cfg.get("model", {}), **SMOKE_FLAGS,
                  **{k.replace("-", "_"): v for k, v in flags.items()}}
    return c


EXPERIMENTS.update({f"{k}-smoke": smoke(EXPERIMENTS[k]) for k in SMOKE_OF})

EXPERIMENTS = expand_replicas(EXPERIMENTS)


# =============================================================================
# 4. RUN SELECTION AND OUTPUT
# =============================================================================
# experiment name, list of names (wildcards ok), "all", or "list"
# (overridden by command-line arguments or the CERRA_SELECTED env var)
selected = "t2m-single"
 
config_out_dir = f"{ml_path}/input/levante"
train_prefix = "train-cnn-cerra-"   # prefixes expected by input/slurm-scripts/submit-*-cerra.sh
eval_prefix = "eval-cnn-cerra-"
 
# False: rewrite a config file only if its content changed; True: always
force_rewrite = False
 
 
# #############################################################################
#  Nothing below needs editing for normal use.
# #############################################################################
 
CONFIGS = EXPERIMENTS          # old name, kept for notebooks that import it
var_names = {k: v["short"] for k, v in VARIABLES.items()}
 
reg = "ger"                    # region used by experiments without a "reg"
descriptor = f"_lowres_values_{res}_filled_highres_grid"
 
 
def _sfx(s):
    return f"_{s}" if s else ""
 
 
res_sfx = _sfx(res)
high_res_sfx = _sfx(high_res)
 
 
# ---- file-name layout ----
# placeholders: {data_root} {mask_folder} {mask_folder_test} {var} {year} {reg}
# {reg_sfx} {other_sfx} {res_sfx} {high_res_sfx} {descriptor} {static_year}
# {steady_mask_year} {key} {split}
# NOTE: the templates are part of the hash -- editing them renames all runs.
NC_TPL = {
    "input":       "{data_root}/{var}/cerra_dm_{var}_{year}{reg_sfx}{descriptor}{high_res_sfx}.nc",
    "target":      "{data_root}/{var}/cerra_dm_{var}_{year}{other_sfx}{reg_sfx}{high_res_sfx}.nc",
    "static":      "{data_root}/{var}/cerra_dm_{var}_{static_year}{other_sfx}{reg_sfx}{high_res_sfx}.nc",
    "mask":        "{mask_folder}/cerra_dm_{var}_{year}{reg_sfx}_filled_mask{high_res_sfx}.nc",
    "mask_static": "{mask_folder}/cerra_dm_{var}_{static_year}{reg_sfx}_filled_mask{high_res_sfx}.nc",
    # swap {mask_folder} -> {mask_folder_test} to use separate test masks
    "mask_test":   "{mask_folder}/cerra_dm_{var}_{year}{reg_sfx}_filled_mask{high_res_sfx}.nc",
    "steady_mask": "{data_root}/mask/cerra_dm_{var}{reg_sfx}_steady_mask{high_res_sfx}.nc",
}
JSON_TPL = {
    "input":       "cerra_{var}{reg_sfx}{descriptor}_{split}{high_res_sfx}.json",
    "static":      "cerra_{var}{reg_sfx}_{split}{high_res_sfx}.json",
    "target":      "cerra_{var}{reg_sfx}{other_sfx}_target_{split}{high_res_sfx}.json",
    "mask":        "cerra_{var}{reg_sfx}{other_sfx}_mask{high_res_sfx}.json",
    "mask_test":   "cerra_{var}{reg_sfx}{other_sfx}_mask_test{high_res_sfx}.json",
    "steady_mask": "cerra_{key}_{reg_sfx}{other_sfx}_steady_mask{high_res_sfx}.json",
}
 
# ---- native coarse-grid inputs (exp(..., input_grid="native")) ----
# The predictors enter on their own 2 deg grid (the _ger_2deg products of
# pre_process_cerra_indv_years_with_sub.py) instead of as blocky copies on the
# 0.1 deg grid; the static fields (orography) lead --data-types and form the
# 0.1 deg primary stream, the model joins the 2 deg fields deeper in the
# encoder (--fusion-level, auto). All-sea 2 deg cells are NaN in the land-only
# products, so the model reads a copy filled from the nearest valid cell
# (*_nnfill.nc) plus an all-ones mask on the 2 deg grid. When they are missing,
# the script writes the cdo commands that make them (make_native_inputs_*.sh).
# These templates only enter the hash of native experiments.
NATIVE_NC_TPL = {
    "source": "{data_root}/{var}/cerra_dm_{var}_{year}{native_sfx}{reg_sfx}{res_sfx}.nc",
    "input":  "{data_root}/{var}/cerra_dm_{var}_{year}{native_sfx}{reg_sfx}{res_sfx}_nnfill.nc",
    "mask":   "{mask_folder}/cerra_dm_{var}_{year}{reg_sfx}_filled_mask{res_sfx}.nc",
}
NATIVE_JSON_TPL = {
    "input":     "cerra_{var}{reg_sfx}_native{res_sfx}_{split}.json",
    "mask":      "cerra_{var}{reg_sfx}_native_mask{res_sfx}.json",
    "mask_test": "cerra_{var}{reg_sfx}_native_mask_test{res_sfx}.json",
}
# processing suffix of the 2 deg products per variable (as ADD_SFX_VAR in
# 2a_grid_change_cerra_ger.py: upper-air fields are not land-masked); all
# other variables use `other`
# (input_other in variables.py)
NATIVE_OTHER = {k: v["input_other"] for k, v in _VARTAB.VARIABLES.items()
                if v.get("input_other")}

# ---- ERA5 inputs (variables with an `era5` source in variables.py) ----
# CERRA has no specific humidity on pressure levels, so q850/q700 are trained
# from ERA5 (MPI-GE supplies hus at inference). The 2 deg product of
# pre_process_era5.py ("source", e.g. era5_data/q/era5_dm_q_lev85000_1985_remapcon_ger16_2deg.nc)
# is turned into the same two layouts as the CERRA inputs, with the variable
# renamed to its short name:
#   filled : 2a_grid_change_cerra_ger.py (ERA5_VARS) -- the identical block fill
#            on the 0.1 deg grid of the region, all-ones filled mask
#   native : cdo setmisstonn + chname (make_native_inputs_*.sh, like the CERRA ones)
# These templates only enter the hash of experiments that use an ERA5 variable.
ERA5_NC_TPL = {
    "source":       "{era5_root}/{evar}/era5_dm_{evar}{elev}_{year}_{etag}{reg_sfx}{res_sfx}.nc",
    "input":        "{data_root}/{var}/era5_dm_{var}_{year}{reg_sfx}{descriptor}{high_res_sfx}.nc",
    "mask":         "{mask_folder}/era5_dm_{var}_{year}{reg_sfx}_filled_mask{high_res_sfx}.nc",
    "native_input": "{data_root}/{var}/era5_dm_{var}_{year}{reg_sfx}{res_sfx}_nnfill.nc",
    "native_mask":  "{mask_folder}/era5_dm_{var}_{year}{reg_sfx}_filled_mask{res_sfx}.nc",
}
# The pre_process_era5.py product actually read: era5_dm_* for daily means,
# era5_day_* for --stat max/min/sum (prefix in the era5 entry of variables.py).
# Kept apart from ERA5_NC_TPL["source"] (hash only, unchanged) so the run names
# of the existing q850/q700 experiments stay the same.
ERA5_SOURCE_TPL = "{era5_root}/{evar}/era5_{eprefix}_{evar}{elev}_{year}_{etag}{reg_sfx}{res_sfx}.nc"

# Former sub-daily templates. NOT used for any file -- they only enter the hash
# so that run names of experiments created before the sub-daily removal stay
# the same (existing snapshots keep matching).
_HASH_ONLY_NC_TPL = {
    "input_sub":     "{data_root}/{var}/cerra_{subdaily_sfx}_{var}_{year}{reg_sfx}{descriptor}{high_res_sfx}.nc",
    "mask_sub":      "{mask_folder}/cerra_{subdaily_sfx}_{var}_{year}{reg_sfx}_filled_mask{high_res_sfx}.nc",
    "mask_test_sub": "{mask_folder}/cerra_{subdaily_sfx}_{var}_{year}{reg_sfx}_filled_mask{high_res_sfx}.nc",
}
_HASH_ONLY_JSON_TPL = {
    "input_sub":     "cerra_{subdaily_sfx}_{var}{reg_sfx}{descriptor}_{split}{high_res_sfx}.json",
    "mask_sub":      "cerra_{subdaily_sfx}_{var}{reg_sfx}{other_sfx}_mask{high_res_sfx}.json",
    "mask_test_sub": "cerra_{subdaily_sfx}_{var}{reg_sfx}{other_sfx}_mask_test{high_res_sfx}.json",
}
 
BASE = dict(
    data_root=data_root,
    mask_folder=mask_folder,
    mask_folder_test=mask_folder_test,
    reg=reg,
    reg_sfx=_sfx(reg),
    other_sfx=_sfx(other),
    res_sfx=res_sfx,
    high_res_sfx=high_res_sfx,
    descriptor=descriptor,
    static_year=static_year,
    steady_mask_year=steady_mask_year,
)
 
 
# ---- per-experiment context ----
def cfg_reg(cfg):
    return (cfg or {}).get("reg", reg)
 
 
def d01_other(o):
    """Processing suffix of the direct native -> 0.1 deg route of
    pre_process_cerra_indv_years_with_sub.py (its default): _d01 follows the
    remap tag, e.g. remapcon_land_thr0.5 -> remapcon_d01_land_thr0.5,
    remapcon_s1bil_land_thr0.5 -> remapcon_s1bil_d01_land_thr0.5."""
    if not o or "_d01" in o or not o.startswith("remap"):
        return o
    # _d01 right after the remap tag (remapcon, remapcon_s1bil, ...), before the
    # land / nnfill markers: remapcon_nnfill -> remapcon_d01_nnfill
    head, sep, tail = re.match(r"(remap[a-z0-9]*(?:_s1bil)?)(_?)(.*)$", o).groups()
    return f"{head}_d01{sep}{tail}"


def cfg_other(cfg, var=None):
    """Processing suffix: per-variable override, else experiment's, else global;
    with "d01" (box setting) in its direct-route form."""
    cfg = cfg or {}
    if var is not None and var in (cfg.get("other_vars") or {}):
        o = cfg["other_vars"][var]
    else:
        o = cfg.get("other", other)
    return d01_other(o) if cfg.get("d01") else o
 

def cfg_targets(cfg, key):
    """Target variables of an experiment as a list (a single target stays a str in cfg)."""
    t = cfg.get("target", key)
    return [t] if isinstance(t, str) else list(t)
 
 
def cfg_context(cfg):
    ctx = dict(BASE)
    ctx["reg"] = cfg_reg(cfg)
    ctx["reg_sfx"] = _sfx(ctx["reg"])
    ctx["other_sfx"] = _sfx(cfg_other(cfg))
    ctx["d01"] = bool((cfg or {}).get("d01"))
    if (cfg or {}).get("high_res"):
        ctx["high_res_sfx"] = _sfx(cfg["high_res"])
    return ctx
 
 
def is_native(cfg):
    return (cfg or {}).get("input_grid") == "native"


def native_ctx(ctx, var):
    o = NATIVE_OTHER.get(var, other)
    return dict(ctx, native_sfx=_sfx(d01_other(o) if ctx.get("d01") else o))


def ordered_inputs(cfg):
    """(kind, var) of the input entries in --data-types order: native runs put
    the static (0.1 deg) fields first, the classic layout puts them last."""
    ins = [("input", v) for v in cfg["input_vars"]]
    sts = [("static", v) for v in cfg.get("static_vars", [])]
    return sts + ins if is_native(cfg) else ins + sts


def era5_spec(var):
    """ERA5 source of an input variable (dict var/level/tag/prefix/name) or None (CERRA)."""
    e = VARIABLES.get(var, {}).get("era5")
    return {"tag": "remapcon", "prefix": "dm", "name": e["var"], **e} if e else None


def era5_vars(cfg):
    return [v for v in cfg["input_vars"] if era5_spec(v)]


def era5_ctx(ctx, var):
    e = era5_spec(var)
    return dict(ctx, era5_root=era5_root, evar=e["var"], etag=e["tag"], eprefix=e["prefix"],
                # level in hPa in variables.py, in Pa in the file names
                # (pre_process_era5.py was run with --level 85000 etc.)
                elev=f"_lev{int(e['level']) * 100}" if e.get("level") else "")


def era5_source_file(ctx, var, year):
    """pre_process_era5.py 2 deg product of an ERA5 input variable"""
    return ERA5_SOURCE_TPL.format(**era5_ctx(ctx, var), var=var, year=year)


def input_file(ctx, cfg, var, year):
    if era5_spec(var):
        tpl = ERA5_NC_TPL["native_input" if is_native(cfg) else "input"]
        return tpl.format(**ctx, var=var, year=year)
    if is_native(cfg):
        return NATIVE_NC_TPL["input"].format(**native_ctx(ctx, var), var=var, year=year)
    return fmt_tpl(NC_TPL["input"], ctx, cfg, var=var, year=year)


def input_mask_file(ctx, cfg, var, year, json_key="mask"):
    if era5_spec(var):
        # the filled ERA5 masks are all ones: the same file for train and test
        tpl = ERA5_NC_TPL["native_mask" if is_native(cfg) else "mask"]
        return tpl.format(**ctx, var=var, year=year)
    if is_native(cfg):
        return NATIVE_NC_TPL["mask"].format(**ctx, var=var, year=year)
    return fmt_tpl(NC_TPL[json_key], ctx, cfg, var=var, year=year)


def native_prep_commands(key, cfg):
    """cdo commands that make the missing native inputs (nearest-neighbour
    filled 2 deg files) and their all-ones 2 deg masks, all splits. ERA5
    inputs are taken from the pre_process_era5.py product and renamed to
    their short name."""
    ctx = cfg_context(cfg)
    cmds = []
    for year in _years("train", "val", "test"):
        for var in cfg["input_vars"]:
            e = era5_spec(var)
            if e:
                src = era5_source_file(ctx, var, year)
                prep = f"-chname,{e['name']},{var_names[var]} -setmisstonn"
            else:
                src = NATIVE_NC_TPL["source"].format(**native_ctx(ctx, var), var=var, year=year)
                folder = _VARTAB.src_folder(var)          # u, v: products in uv/
                if folder != var:
                    src = src.replace(f"/{var}/", f"/{folder}/", 1)
                prep = "setmisstonn"
            dst = input_file(ctx, cfg, var, year)
            msk = input_mask_file(ctx, cfg, var, year)
            if not os.path.isfile(dst):
                cmds.append(f"cdo -s {prep} {src} {dst}")
            if not os.path.isfile(msk):
                cmds.append(f"cdo -s -setrtoc,-1e30,1e30,1 {dst} {msk}")
    return cmds


def era5_filled_hint(key, cfg):
    """What to run when the filled ERA5 inputs of an experiment are missing."""
    ev = era5_vars(cfg)
    if not ev or is_native(cfg):
        return ""
    ctx = cfg_context(cfg)
    reg_ = cfg_reg(cfg)
    srcs = "\n".join(f"      {era5_source_file(ctx, v, '<year>')}" for v in ev)
    return (f"  [{key}] filled ERA5 inputs ({', '.join(ev)}): make them with "
            f"python3 notebooks/2a_grid_change_cerra_ger.py --mode filled {key}\n"
            f"      (sources: pre_process_era5.py\n{srcs})")


def fmt_tpl(tpl, ctx, cfg, **kw):
    """Format a template; a passed var gets its own other_sfx."""
    if kw.get("var") is not None:
        kw = dict(kw, other_sfx=_sfx(cfg_other(cfg, kw["var"])))
    return tpl.format(**{**ctx, **kw})
 
 
def cfg_steady_sfx(cfg):
    return _sfx((cfg or {}).get("steady_region", ""))
 
 
def steady_mask_file(target_var, ctx, cfg):
    tpl = NC_TPL["steady_mask"].replace("_steady_mask", cfg_steady_sfx(cfg) + "_steady_mask", 1)
    return fmt_tpl(tpl, ctx, None, var=target_var)
 
 
def model_params(cfg):
    """MODEL_DEFAULTS overridden by the experiment's "model" dict."""
    m = {k.replace("-", "_"): v for k, v in MODEL_DEFAULTS.items()}
    m.update({k.replace("-", "_"): v for k, v in cfg.get("model", {}).items()})
    return m
 
 
def data_types(key, cfg):
    """--data-types: inputs, statics, targets (LAST, one entry per target)."""
    return ([var_names[v] for _, v in ordered_inputs(cfg)]
            + [var_names[t] for t in cfg_targets(cfg, key)])
 
 
# ---- eval templates: {var}/{year}/{reg} stay literal for the slurm scripts ----
def eval_tpl(nc_key, ctx, other_sfx=None):
    c = dict(ctx)
    if other_sfx is not None:
        c["other_sfx"] = other_sfx
    return (NC_TPL[nc_key]
            .replace("{var}", "{{var}}")
            .replace("{year}", "{{year}}")
            .replace("{reg_sfx}", "_{{reg}}" if c["reg"] else "")
            .format(**c))
 
 
def eval_templates(cfg, targets):
    ctx = cfg_context(cfg)
    et = {flag: eval_tpl(k, ctx) for flag, k in {
        "data": "input", "static": "static", "mask": "mask",
        "static_mask": "mask_static", "steady_mask": "steady_mask"}.items()}
    # one {var}-generic template; all targets are expected to share its suffix
    et["target"] = eval_tpl("target", ctx, other_sfx=_sfx(cfg_other(cfg, targets[0])))
    et["steady_mask"] = et["steady_mask"].replace(
        "_steady_mask", cfg_steady_sfx(cfg) + "_steady_mask", 1)
    if is_native(cfg):
        # 2 deg inputs: the analysis script interpolates them onto the target grid
        c = native_ctx(ctx, targets[0])
        for flag, k in (("data", "input"), ("mask", "mask")):
            et[flag] = (NATIVE_NC_TPL[k]
                        .replace("{var}", "{{var}}").replace("{year}", "{{year}}")
                        .replace("{reg_sfx}", "_{{reg}}" if c["reg"] else "")
                        .format(**c))
    return et
 
 
# ---- checks ----
def _years(*split_names):
    return sorted({y for s in split_names for y in range(splits[s][0], splits[s][1] + 1)})
 
 
def check_files(key, cfg):
    """Missing .nc files of one experiment (empty list = all present)."""
    ctx = cfg_context(cfg)
    targets = cfg_targets(cfg, key)
    missing = []
    for year in _years("train", "val"):   # test split: per-year templates, checked at eval
        for t in targets:
            missing.append(fmt_tpl(NC_TPL["target"], ctx, cfg, var=t, year=year))
        for var in cfg["input_vars"]:
            missing.append(input_file(ctx, cfg, var, year))
            missing.append(input_mask_file(ctx, cfg, var, year))
    for var in cfg.get("static_vars", []):
        missing.append(fmt_tpl(NC_TPL["static"], ctx, cfg, var=var))
    for t in targets:
        missing.append(steady_mask_file(t, ctx, cfg))
    return [f for f in dict.fromkeys(missing) if not os.path.isfile(f)]
 
 
def check_dataset_names(run_configs):
    """Warn if a dataset_name is not defined in dataset_format.json."""
    here = os.path.dirname(os.path.abspath(globals().get("__file__", os.getcwd() + "/x")))
    for base in (ml_path, os.path.join(here, "..")):
        f = os.path.join(base, "climatereconstructionai", "static", "dataset_format.json")
        if os.path.isfile(f):
            with open(f) as fh:
                known = json.load(fh)
            break
    else:
        return
    for key, cfg in run_configs.items():
        m = model_params(cfg)
        for flag in ("dataset_name", "lowres_dataset_name"):
            ds = m.get(flag)
            if ds is not None and ds not in known:
                print(f"WARNING [{key}]: {flag} '{ds}' is not defined in {f} "
                      f"-- add its grid there before training")
 
 
# ---- JSON file lists ----
def _dump(subdir, var, name, files):
    path = os.path.join(ml_path, "data", *subdir, var)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, name), "w") as f:
        json.dump(files, f, indent=2)
    return path
 
 
def write_json_lists(key, cfg):
    """Write all JSON file lists of one experiment; return (flags, steady_mask_names)."""
    ctx = cfg_context(cfg)
    targets = cfg_targets(cfg, key)
    input_vars = cfg["input_vars"]
    static_vars = cfg.get("static_vars", [])
    flags = {}
 
    for split in splits:
        years = _years(split)
        flags[split] = []
        for kind, var in ordered_inputs(cfg):
            if kind == "input":
                tpl = NATIVE_JSON_TPL["input"] if is_native(cfg) else JSON_TPL["input"]
                name = fmt_tpl(tpl, ctx, cfg, var=var, split=split)
                files = [input_file(ctx, cfg, var, y) for y in years]
            else:   # static: one file, repeated so all lists have equal length
                name = fmt_tpl(JSON_TPL["static"], ctx, cfg, var=var, split=split)
                files = [fmt_tpl(NC_TPL["static"], ctx, cfg, var=var)] * len(years)
            _dump([split], var, name, files)
            flags[split].append(f"{var}/{name}")
        for t in targets:   # targets always LAST, one list per target variable
            name = fmt_tpl(JSON_TPL["target"], ctx, cfg, var=t, split=split)
            files = [fmt_tpl(NC_TPL["target"], ctx, cfg, var=t, year=y) for y in years]
            _dump([split], t, name, files)
            flags[split].append(f"{t}/{name}")
        print(f"  {split:5s}: {len(input_vars)} input, {len(static_vars)} static, "
              f"{len(targets)} target list(s) x {len(years)} years")
 
    # binary masks: train+val years ("mask") and test years ("mask_test")
    for flag, subdir, json_key, years in (
            ("mask", ["masks"], "mask", _years("train", "val")),
            ("mask_test", ["test", "masks"], "mask_test", _years("test"))):
        flags[flag] = []
        # one entry per data channel, aligned with --data-names (target LAST,
        # even if it is also an input)
        for kind, var in [*ordered_inputs(cfg), *(("target", t) for t in targets)]:
            if kind == "input" and is_native(cfg):
                name = fmt_tpl(NATIVE_JSON_TPL[json_key], ctx, cfg, var=var)
                files = [input_mask_file(ctx, cfg, var, y) for y in years]
            elif kind == "static":
                name = fmt_tpl(JSON_TPL[json_key], ctx, cfg, var=var)
                files = [fmt_tpl(NC_TPL["mask_static"], ctx, cfg, var=var)] * len(years)
            else:
                name = fmt_tpl(JSON_TPL[json_key], ctx, cfg, var=var)
                files = [fmt_tpl(NC_TPL[json_key], ctx, cfg, var=var, year=y) for y in years]
            _dump(subdir, var, name, files)
            flags[flag].append(f"{var}/{name}")
        print(f"  {flag}: {len(flags[flag])} lists ({years[0]}-{years[-1]})")
 
    # steady mask: one per target variable (the loader expects len == out_channels);
    # train mask dir + test mask dir (evaluate resolves it under --mask-dir)
    steady_names = {}
    for t in targets:
        name_steady = fmt_tpl(JSON_TPL["steady_mask"], ctx, cfg, key=key, var=t)
        for subdir in (["masks"], ["test", "masks"]):
            _dump(subdir, t, name_steady, [steady_mask_file(t, ctx, cfg)])
        steady_names[t] = name_steady
        print(f"  steady mask [{t}]: {steady_mask_file(t, ctx, cfg)}")
    return flags, steady_names
 
 
# ---- run names ----
def experiment_fingerprint(key, cfg):
    """Hash over everything that defines the experiment (same -> same run name)."""
    spec = {
        "config_key": key,
        "target": cfg.get("target", key),
        "input_vars": cfg["input_vars"],
        "static_vars": cfg.get("static_vars", []),
        "model": model_params(cfg),
        "reg": cfg_reg(cfg),
        "other": cfg_other(cfg),
        "other_vars": cfg.get("other_vars", {}),
        "res": res,
        "descriptor": descriptor,
        "splits": {k: list(v) for k, v in splits.items()},
        "static_year": static_year,
        "steady_mask_year": steady_mask_year,
        "nc_tpl": {**NC_TPL, **_HASH_ONLY_NC_TPL},
        "json_tpl": {**JSON_TPL, **_HASH_ONLY_JSON_TPL},
    }
    if cfg.get("steady_region"):
        spec["steady_region"] = cfg["steady_region"]
    if cfg.get("high_res"):
        spec["high_res"] = cfg["high_res"]
    if cfg.get("d01"):
        spec["d01"] = True
    if is_native(cfg):
        spec["input_grid"] = "native"
        spec["native_tpl"] = {**NATIVE_NC_TPL, **NATIVE_JSON_TPL}
        spec["native_other"] = NATIVE_OTHER
    if era5_vars(cfg):
        spec["era5_tpl"] = ERA5_NC_TPL
        spec["era5_root"] = era5_root
        # prefix/name only when they differ from their defaults, so the run names
        # of experiments made before these fields existed stay the same
        spec["era5_vars"] = {
            v: {f: x for f, x in era5_spec(v).items()
                if not (f == "prefix" and x == "dm")
                and not (f == "name" and x == era5_spec(v)["var"])}
            for v in era5_vars(cfg)}
    blob = json.dumps(spec, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:8]
 
 
def experiment_names(key, cfg):
    """(config_name, run_name); config_name = target variable(s) (4a eval scripts)."""
    m = model_params(cfg)
 
    def num_tag(v):
        if isinstance(v, (list, tuple)):
            return "-".join(str(x) for x in v)
        return str(v).replace(",", "-")
 
    up_tag = {"bilinear": "bilin", "nearest": "near"}.get(m["decoder_upsample"], str(m["decoder_upsample"]))
    run_name = (
        f"cerra-{key}-{cfg_reg(cfg)}-{res}"
        f"-el{num_tag(m['encoding_layers'])}-po{num_tag(m['pooling_layers'])}-cf{m['conv_factor']}"
        f"-l{m['loss_criterion']}-{up_tag}-b{m['batch_size']}-{experiment_fingerprint(key, cfg)}"
    )
    targets = cfg_targets(cfg, key)
    config_name = targets[0] if len(targets) == 1 else "+".join(targets)
    return config_name, run_name
 
 
# ---- config file rendering ----
def header_block(config_name, run_name):
    return [
        "--data-root-dir ./data/",
        "--mask-dir ./data/masks/",
        "--model-dir ./snapshots/",
        "--evaluation-dirs ./evaluations/",
        "--log-dir ./logs/",
        "",
        f"--config-name {config_name}",
        f"--run-name {run_name}",
        "",
    ]
 
 
def model_block(m, for_eval=False):
    """Every model param as a --flag line. True -> bare flag, False/None -> omitted.
    encoding/pooling layers: train gets the first number, eval "n,n" (fusion)."""
    lines = []
    for key, val in m.items():
        if val is None:
            continue
        flag = "--" + key.replace("_", "-")
        if key in ("encoding_layers", "pooling_layers"):
            nums = val if isinstance(val, (list, tuple)) else str(val).split(",")
            if for_eval:
                nums = nums * 2 if len(nums) == 1 else nums
                lines.append(f"{flag} {','.join(str(v) for v in nums)}")
            else:
                lines.append(f"{flag} {nums[0]}")
        elif isinstance(val, bool):
            if val:
                lines.append(flag)
        elif isinstance(val, (list, tuple)):
            lines.append(f"{flag} {','.join(str(v) for v in val)}")
        elif isinstance(val, dict):
            lines.append(f"{flag} {','.join(f'{k},{v}' for k, v in val.items())}")
        else:
            lines.append(f"{flag} {val}")
        if key in ("dataset_name", "loss_criterion", "save_model_interval"):
            lines.append("")
    while lines and lines[-1] == "":
        lines.pop()
    return lines
 
 
def render_train_config(key, cfg, flags, steady_names, names):
    targets = cfg_targets(cfg, key)
    lines = header_block(*names) + [
        f"--data-names {','.join(flags['train'])}",
        f"--mask-names {','.join(flags['mask'])}",
        f"--steady-masks {','.join(f'{t}/{steady_names[t]}' for t in targets)}",
        f"--val-names {','.join(flags['val'])}",
        f"--test-names {','.join(flags['test'])}",
        f"--xrdss-paths masks/{targets[0]}",
        f"--data-types {','.join(data_types(key, cfg))}",
        "",
    ] + model_block(model_params(cfg))
    return "\n".join(lines) + "\n"
 
 
def render_eval_config(key, cfg, flags, names):
    et = eval_templates(cfg, cfg_targets(cfg, key))
    lines = header_block(*names) + [
        f"--data-file-template {et['data']}",
        f"--static-file-template {et['static']}",
        f"--target-file-template {et['target']}",
        f"--mask-file-template {et['mask']}",
        f"--static-mask-template {et['static_mask']}",
        f"--steady-mask-file {et['steady_mask']}",
        f"--region {cfg_reg(cfg)}",
    ]
    if cfg.get("static_vars"):
        lines.append(f"--static-vars {','.join(var_names[v] for v in cfg['static_vars'])}")
    lines += [
        f"--test-names {','.join(flags['test'])}",
        f"--data-types {','.join(data_types(key, cfg))}",
        f"--start-year {splits['test'][0]}",
        f"--end-year {splits['test'][1]}",
        "",
    ] + model_block(model_params(cfg), for_eval=True)
    return "\n".join(lines) + "\n"
 
 
# ---- selection ----
def resolve_selection(sel):
    """str / list of names or wildcards / "all" / None -> {key: cfg}."""
    if sel is None or sel == "all" or sel == ["all"]:
        return dict(EXPERIMENTS)
    patterns = [sel] if isinstance(sel, str) else list(sel)
    chosen, bad = {}, []
    for p in patterns:
        hits = fnmatch.filter(EXPERIMENTS, p)
        if not hits:
            bad.append(p)
        for k in hits:
            chosen[k] = EXPERIMENTS[k]
    if bad:
        print(f"ERROR: no experiment matches {bad}. Run with 'list' to see all names.")
        raise SystemExit(1)
    return chosen
 
 
def print_table(configs):
    rows = []
    for key, cfg in configs.items():
        m = model_params(cfg)
        win = m.get("lstm_steps")
        rows.append((key, "+".join(cfg_targets(cfg, key)), cfg.get("box", cfg_reg(cfg)),
                     cfg.get("method", f"loss {m['loss_criterion']}"),
                     ",".join(map(str, win)) if win else "-",
                     str(len(cfg["input_vars"])), cfg.get("steady_region", "-")))
    head = ("experiment", "target", "box", "method", "window", "#in", "steady")
    w = [max(len(r[i]) for r in rows + [head]) for i in range(len(head))]
    for r in [head] + rows:
        print("  ".join(c.ljust(n) for c, n in zip(r, w)))
 
 
# =============================================================================
# MAIN
# =============================================================================
def main(sel):
    if sel == "list" or sel == ["list"]:
        print_table(EXPERIMENTS)
        return
    run_configs = resolve_selection(sel)
    print(f"selected: {', '.join(run_configs)}")
 
    unknown = sorted({v for k, c in run_configs.items()
                      for v in c["input_vars"] + c.get("static_vars", []) + cfg_targets(c, k)
                      if v not in var_names})
    if unknown:
        print(f"ERROR: variables missing in VARIABLES: {unknown}")
        raise SystemExit(1)
 
    names = {}
    for key, cfg in run_configs.items():
        n = experiment_names(key, cfg)
        if n in names.values():
            print(f"ERROR: '{key}' gets the same run name as another experiment: {n}")
            raise SystemExit(1)
        names[key] = n
 
    check_dataset_names(run_configs)
 
    missing = {k: m for k, c in run_configs.items() if (m := check_files(k, c))}
    if missing:
        print(f"ERROR: {sum(map(len, missing.values()))} file(s) missing -- nothing written:")
        for key, files in missing.items():
            print(f"  [{key}] {len(files)} missing:")
            for f in files:
                print(f"    {f}")
            hint = era5_filled_hint(key, run_configs[key])
            if hint:
                print(hint)
            cmds = native_prep_commands(key, run_configs[key]) if is_native(run_configs[key]) else []
            if cmds:
                os.makedirs(config_out_dir, exist_ok=True)
                sh = os.path.join(config_out_dir, f"make_native_inputs_{key}.sh")
                with open(sh, "w") as fh:
                    fh.write("#!/bin/bash\n# native 2 deg inputs: nearest-neighbour fill of "
                             "all-sea cells + all-ones masks\nset -e\nmodule load cdo 2>/dev/null || true\n"
                             + "\n".join(cmds) + "\n")
                print(f"  [{key}] {len(cmds)} cdo command(s) for the native inputs written to {sh}"
                      " -- run it, then rerun this script")
        raise SystemExit(1)
 
    os.makedirs(config_out_dir, exist_ok=True)
    submit = []
    for key, cfg in run_configs.items():
        print(f"\n==================== {key}  (target {'+'.join(cfg_targets(cfg, key))}) ====================")
        flags, steady_names = write_json_lists(key, cfg)
        config_name, run_name = names[key]
        tag = run_name[len("cerra-"):]
        train_file, eval_file = f"{train_prefix}{tag}.txt", f"{eval_prefix}{tag}.txt"
        texts = {
            train_file: render_train_config(key, cfg, flags, steady_names, names[key]),
            eval_file: render_eval_config(key, cfg, flags, names[key]),
        }
        for fname, text in texts.items():
            path = os.path.join(config_out_dir, fname)
            if not force_rewrite and os.path.isfile(path) and open(path).read() == text:
                print(f"  unchanged: {path}")
            else:
                with open(path, "w") as f:
                    f.write(text)
                print(f"  wrote:     {path}")
        print(f"  config-name: {config_name}\n  run-name:    {run_name}")
        if len(run_configs) == 1:
            print("\n----- train config -----\n" + texts[train_file])
            print("----- eval config -----\n" + texts[eval_file])
        submit.append((key, train_file, eval_file))
 
    print("\n----- submit -----")
    for key, train_file, eval_file in submit:
        print(f"# {key}")
        print(f"../input/slurm-scripts/submit-train-cerra.sh {train_file}")
        print(f"../input/slurm-scripts/submit-eval-cerra.sh {eval_file}")
        print(f"../input/slurm-scripts/4a_submit_evaluation.sh --config {eval_file}")
 
 
# command line (ignored in Jupyter, where argv holds kernel flags starting with "-")
_args = [a for a in sys.argv[1:] if not a.startswith("-")]
if _args:
    selected = _args if len(_args) > 1 else _args[0]
if os.environ.get("CERRA_SELECTED"):
    selected = os.environ["CERRA_SELECTED"].split(",")
 
if __name__ == "__main__":
    main(selected)
 