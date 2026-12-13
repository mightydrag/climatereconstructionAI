"""cerra_experiments_old.py -- ablations and older setups of cerra_experiment_config.py.

Not a module: cerra_experiment_config.py executes this file in its own namespace
(section 3.4), so exp(), add(), the boxes, the methods and the settings of the
working set (VPD_ASYM_CFG, TTD_ASYM_CFG, TP_CFG, RZWC_ASYM_CFG, VPD_INPUTS_Q, ...) are available
here and every experiment lands in the same EXPERIMENTS table.

Loaded only on request -- the working set stays three experiments otherwise:

    CERRA_OLD_EXPERIMENTS=1 python3 notebooks/cerra_experiment_config.py list
    CERRA_OLD_EXPERIMENTS=1 python3 notebooks/cerra_experiment_config.py <name>

(or INCLUDE_OLD_EXPERIMENTS = True in cerra_experiment_config.py). The same
switch for 2a_grid_change_cerra_ger.py, which reads the experiments from there.
Keys, settings and run names are those the experiments always had, so runs that
were trained before still match their configs.
"""

# ger box version of ASYM (terrain statics without the land-sea fraction)
ASYM_GER = dict(input_grid="native", static=TERRAIN_STATIC, asymmetric=True,
                asym_encoder_layers=2, asym_bottleneck_blocks=2, asym_up_layers=4)


# -----------------------------------------------------------------------------
# A. Tmax / Tmin / Td (VPD) and T / Td
# -----------------------------------------------------------------------------
# predictors with relative humidity aloft (the working set uses q: VPD_INPUTS_Q)
VPD_INPUTS = ["t2max", "t2min", "dewpoint", "t850", "rh850", "rh700", "mslp", "u", "v"]
TTD_INPUTS = ["t2m", "dewpoint", "t850", "rh850", "rh700", "mslp", "u", "v"]

# ---- VPD_BOX, loss on all land of the box: ablations of the working set ----
# joint Tmax, Tmin, Td, symmetric CRAINet, relative humidity aloft
add(f"vpd-{VPD_BOX}-daily-joint-upper-atmo-boxland",
    exp(VPD_TARGETS, VPD_INPUTS, box=VPD_BOX, window=(1, 1), steady_region="boxland",
        **VPD_CONSTRAINTS, **VPD_LOSS))
# standard CRAINet with filled inputs (the working set before the switch to the
# asymmetric U-Net): CERRA and ERA5 predictors
VPD_CFG = exp(VPD_TARGETS, VPD_INPUTS_Q, box=VPD_BOX, window=(1, 1),
              steady_region="boxland", static=["orography"] + LSM,
              **VPD_CONSTRAINTS, **VPD_LOSS)
add(f"vpd-{VPD_BOX}-daily-joint-upper-atmo-q-boxland", VPD_CFG, era5=True, smoke=True)
# T / Td mode, standard CRAINet, ERA5 predictors
TTD_CFG = exp(["t2m", "dewpoint"], TTD_INPUTS_Q, box=VPD_BOX, window=(1, 1),
              steady_region="boxland", static=["orography"] + LSM, **TTD_LOSS)
add(f"t2m-td-{VPD_BOX}-daily-joint-upper-atmo-q-boxland", TTD_CFG, era5="only")
# the same with grid-point standardisation (--local-norm gridpoint) of the
# dynamic inputs only (mslp, u, v: weather situation, local meaning); the
# thermodynamic inputs keep the global z-score, i.e. their absolute levels,
# which saturation vapour pressure and VPD depend on
add(f"vpd-{VPD_BOX}-daily-joint-upper-atmo-q-dynlocal-boxland",
    exp(VPD_TARGETS, VPD_INPUTS_Q, box=VPD_BOX, window=(1, 1), steady_region="boxland",
        static=["orography"] + LSM, **VPD_CONSTRAINTS, **VPD_LOSS,
        local_norm="gridpoint", local_norm_types=["msl", "u", "v"]),
    era5=True, smoke=True)
# the working-set run (VPD_ASYM_CFG) with CERRA predictors
add(f"vpd-{VPD_BOX}-daily-joint-asym-q-vpdloss-boxland", VPD_ASYM_CFG, smoke=True)
# T, Td: Gaussian head, Td <= T by construction, asymmetric U-Net
add(f"t2m-td-{VPD_BOX}-daily-gauss-asym-q-boxland",
    exp(["t2m", "dewpoint"], TTD_INPUTS_Q, box=VPD_BOX, method="gauss", window=(1, 1),
        steady_region="boxland", dewpoint_depression="dewpoint,2t", **ASYM),
    era5=True, smoke=True)

# ---- ger box (46-56N, 4-16E), loss on Germany ----
# joint, physically constrained Tmax/Tmin/Td as one multi-target run
# (flag names are the short names of the LAST n_target_data --data-types entries)
add("vpd-ger-daily-joint",
    exp(VPD_TARGETS, THERMO, box="ger", window=(1, 1), **VPD_CONSTRAINTS, **VPD_LOSS))
add("vpd-ger-daily-joint-upper-atmo",
    exp(VPD_TARGETS, VPD_INPUTS, box="ger", window=(1, 1), **VPD_CONSTRAINTS, **VPD_LOSS))
# local predictor standardisation (--local-norm monthly), targets unchanged
add("vpd-ger-daily-joint-upper-atmo-localnorm",
    exp(VPD_TARGETS, VPD_INPUTS, box="ger", window=(1, 1), **VPD_CONSTRAINTS, **VPD_LOSS,
        local_norm="monthly"))
add("vpd-ger-daily-joint-upper-atmo-atten",
    exp(VPD_TARGETS, VPD_INPUTS, box="ger", window=(1, 1), **VPD_CONSTRAINTS, **VPD_LOSS,
        attention=True, n_highres_inputs=3))
# native 2 deg inputs, asymmetric U-Net; full-value targets, so the constraints
# hold for every cell and day (VPD >= 0)
# 1) plain L1 on the three targets -- the constraints do not need a VPD loss
add("vpd-ger-daily-joint-asym",
    exp(VPD_TARGETS, VPD_INPUTS, box="ger", method="l1", window=(1, 1),
        **ASYM_GER, **VPD_CONSTRAINTS))
# 2) the same + the FAO-56 VPD term and the diurnal-range term in the loss
add("vpd-ger-daily-joint-asym-vpdloss",
    exp(VPD_TARGETS, VPD_INPUTS, box="ger", method="l1", window=(1, 1),
        **ASYM_GER, **VPD_CONSTRAINTS, **VPD_LOSS))
# 3) Gaussian head (mean + sigma per target); the draws are projected onto the
#    same constraints; set gauss_sample_corr to the error correlation from
#    notebooks/estimate_gauss_corr.py (validation evaluation) -- 0 = independent
add("vpd-ger-daily-joint-gauss-asym",
    exp(VPD_TARGETS, VPD_INPUTS, box="ger", method="gauss", window=(1, 1),
        **ASYM_GER, **VPD_CONSTRAINTS, gauss_sample_corr=0.0))
# T, Td: Gaussian head, Td <= T by construction (depression), asymmetric
add("t2m-td-ger-daily-gauss-asym",
    exp(["t2m", "dewpoint"], TTD_INPUTS, box="ger", method="gauss", window=(1, 1),
        **ASYM_GER, dewpoint_depression="dewpoint,2t"))
# residual targets (pre_process_cerra_indv_years_with_sub.py --residual); add the
# coarse input back after the evaluation (notebooks/add_coarse_back.py)
add("tres-ger-daily-asym",
    exp(["t2max_res", "t2min_res", "dewpoint_res"], VPD_INPUTS, box="ger", method="l1",
        window=(1, 1), **ASYM_GER))
add("tres-ger-daily-native",
    exp(["t2max_res", "t2min_res", "dewpoint_res"], VPD_INPUTS, box="ger", method="l1",
        window=(1, 1), input_grid="native"))
# single targets, symmetric CRAINet
add("t2m-all_var-daily", exp("t2m", DRIVERS, method="l1_style", window=(2, 1)))
add("dewpoint-all_var-daily",
    exp("dewpoint", ["dewpoint", "t2m", "surface_pressure", "mslp", "u", "v"],
        method="l1_style", window=(2, 1)))

# ---- ceu box (42-58N, 0-24E), loss on Germany: Tmax, Tmin, Td separately ----
# VPD afterwards with python -m climatereconstructionai.utils.humidity (FAO-56)
add("t2max-ceu-daily",    exp("t2max",    THERMO, box="ceu", method="l1", window=(1, 1)))
add("t2min-ceu-daily",    exp("t2min",    THERMO, box="ceu", method="l1", window=(1, 1)))
add("dewpoint-ceu-daily", exp("dewpoint", THERMO, box="ceu", method="l1", window=(1, 1)))
# ablations of t2max-ceu-daily (-noseason has the same settings, only its key differs)
add("t2max-ceu-daily-noseason", exp("t2max", THERMO, box="ceu", method="l1", window=(1, 1)))
add("t2max-ceu-daily-boxland",  exp("t2max", THERMO, box="ceu", method="l1", window=(1, 1),
                                    steady_region="boxland"))
add("t2max-ceu-daily-w0",       exp("t2max", THERMO, box="ceu", method="l1", window=(0, 0)))

# ---- ceu0125 box: published baseline (Spain-intercomparison U-Net) ----
add("t2m-td-ceu0125-daily-gauss-paper",
    exp(["t2m", "dewpoint"], TTD_INPUTS, box="ceu0125", method="gauss", window=None,
        input_grid="native", static=["orography"], steady_region="boxland",
        paper_unet=True, dewpoint_depression="dewpoint,2t"))


# -----------------------------------------------------------------------------
# B. Precipitation
# -----------------------------------------------------------------------------
# ERA5 tp (00-00) of d-1, d, d+1 as inputs (not CERRA tp, which is 06-06)
TP_LAGS = ["tp_era5", "tp_era5_lag1", "tp_era5_lead1"]

# ---- TP_BOX, hurdle-gamma, asymmetric U-Net, monthly local norm ----
# upper-air predictors only (no tp input), CERRA tp target (06-06 UTC)
add(f"tp-{TP_BOX}-daily-hurdle-asym-localnorm-boxland",
    exp("tp", UPPER_AIR_PR, box=TP_BOX, method="hurdle", window=(1, 1),
        steady_region="boxland", local_norm="monthly", **TP_HEAD, **ASYM),
    era5=True, smoke=True)
# start-day target, no LSTM: 1) predictors of day d only (baseline of the working set)
add(f"tp-{TP_BOX}-startday-hurdle-asym-localnorm-boxland",
    exp("tp_startday", UPPER_AIR_PR, box=TP_BOX, method="hurdle", window=None,
        steady_region="boxland", local_norm="monthly", **TP_HEAD, **ASYM),
    era5=True, smoke=True)
# the working-set run (TP_CFG) with CERRA predictors
add(f"tp-{TP_BOX}-startday-hurdle-asym-leads-localnorm-boxland", TP_CFG, smoke=True)
# 2) ERA5 tp of d-1, d, d+1 as inputs (+ q850 / q700 / q500)
add(f"tp-{TP_BOX}-startday-hurdle-asym-tplags-localnorm-boxland",
    exp("tp_startday", TP_LAGS + UPPER_AIR_PR, box=TP_BOX, method="hurdle", window=None,
        steady_region="boxland", local_norm="monthly", **TP_HEAD, **ASYM),
    era5=True, smoke=True)
add(f"tp-{TP_BOX}-startday-hurdle-asym-tplags-q-localnorm-boxland",
    exp("tp_startday", TP_LAGS + UPPER_AIR_PR + UPPER_ATMO_Q + ["q500"], box=TP_BOX,
        method="hurdle", window=None, steady_region="boxland", local_norm="monthly",
        **TP_HEAD, **ASYM),
    era5=True, smoke=True)

# ---- ger box, hurdle-gamma with ensemble sampling ----
add("tp-ger-daily-hurdle",
    exp("tp", ["tp"] + DRIVERS, box="ger", method="hurdle", window=(1, 1)))
# (-with-tp-upper-atmo and -upper-atmo have the same settings, only their keys differ)
add("tp-ger-daily-hurdle-with-tp-upper-atmo",
    exp("tp", ["tp"] + UPPER_AIR_PR, box="ger", method="hurdle", window=(1, 1)))
add("tp-ger-daily-hurdle-upper-atmo",
    exp("tp", ["tp"] + UPPER_AIR_PR, box="ger", method="hurdle", window=(1, 1)))
add("tp-all_var-daily-bg",
    exp("tp", ["tp"] + DRIVERS, method="hurdle", window=(2, 1)))
# native 2 deg inputs (orography = 0.1 deg primary stream)
add("tp-ger-daily-hurdle-native",
    exp("tp", UPPER_AIR_PR, box="ger", method="hurdle", window=(1, 1), input_grid="native",
        hurdle_head="features"))
# asymmetric U-Net, decoder skip pyramid from orography + terrain fields
add("tp-ger-daily-hurdle-asym",
    exp("tp", UPPER_AIR_PR, box="ger", method="hurdle", window=(1, 1),
        **ASYM_GER, **TP_HEAD))
# the same with local predictor standardisation (--local-norm monthly): each
# predictor becomes a standardised anomaly against the monthly climatology of
# its grid cell in the training period (statics stay as they are)
add("tp-ger-daily-hurdle-asym-localnorm",
    exp("tp", UPPER_AIR_PR, box="ger", method="hurdle", window=(1, 1),
        **ASYM_GER, **TP_HEAD, local_norm="monthly"))

# ---- ceu box, loss on Germany ----
add("tp-ceu-daily-hurdle-notp",
    exp("tp", DRIVERS, box="ceu", method="hurdle", window=(1, 1)))

# ---- ceu0125 box (12 x 8 coarse cells of 16 x 16 fine cells), loss on all land ----
add("tp-ceu0125-daily-hurdle-asym",
    exp("tp", UPPER_AIR_PR, box="ceu0125", method="hurdle", window=(1, 1),
        input_grid="native", static=TERRAIN_STATIC, steady_region="boxland",
        hurdle_head="features", asymmetric=True, asym_encoder_layers=3,
        asym_bottleneck_blocks=2, asym_coarse_factor=512, gnn_layers=1, asym_up_layers=4,
        asym_double_conv=True, asym_pad_pow2=True, asym_static_features=32))
# published baseline: the Spain-intercomparison U-Net (model/paper_unet.py) on the
# same inputs; predictors only (paper_unet_statics=True adds the statics)
add("tp-ceu0125-daily-hurdle-paper",
    exp("tp", UPPER_AIR_PR, box="ceu0125", method="hurdle", window=None,
        input_grid="native", static=["orography"], steady_region="boxland",
        hurdle_head="features", paper_unet=True))
# precipitation loss comparison as in the intercomparison (MSE / SQR / ASYM),
# 3 seeds each; the ASYM runs need asym_params (notebooks/fit_asym_gamma.py)
for _m in ("mse", "sqr", "asym"):
    add(f"tp-ceu0125-daily-{_m}-paper",
        exp("tp", UPPER_AIR_PR, box="ceu0125", method=_m, window=None,
            input_grid="native", static=["orography"], steady_region="boxland",
            paper_unet=True, replicas=3,
            **({"asym_params": f"{ml_path}/data/asym_tp_ceu_0125deg.npz"}
               if _m == "asym" else {})))


# -----------------------------------------------------------------------------
# C. Root-zone soil water (rzwc)
# -----------------------------------------------------------------------------
# root-zone memory as plain input channels (no LSTM): precipitation sums of one
# week to three months, temperature / humidity means (CERRA: --ndays, ERA5:
# pre_process_era5.py --roll, MPI-GE: "rolling" entries in variables.py)
RZWC_AGG = ["tp_7dsum", "tp_30dsum", "tp_90dsum",
            "t2m_10dmean", "t2m_30dmean", "relative_humidity_10dmean"]
# the same with a dew point mean instead of the RH mean: every window has an ERA5
# twin (ERA5 has no 2 m RH product), so these runs also exist as <key>-era5
RZWC_AGG_DEW = [("dewpoint_10dmean" if v == "relative_humidity_10dmean" else v)
                for v in RZWC_AGG]
# energy for evapotranspiration: trailing means of the daily mean surface solar
# radiation (ERA5 ssrd, MPI-GE rsds; no CERRA version, ERA5 runs only)
RZWC_RAD = ["ssrd_10dmean", "ssrd_30dmean"]

# ---- RZWC_BOX, loss on all land of the box, no LSTM: ablations of the working set ----
# standard CRAINet with filled inputs (the working set before the switch to the
# asymmetric U-Net), ERA5 predictors
RZWC_CFG = exp("rzwc", ["rzwc"] + RZWC_AGG_TD, box=RZWC_BOX, static=RZWC_STATIC,
               method="l1_style", window=None, steady_region="boxland")
add(f"rzwc-{RZWC_BOX}-daily-aggtd-boxland", RZWC_CFG, era5="only")
# ERA5 predictors only: without the coarse rzwc, the coarse rzwc as a monthly
# local anomaly (--local-norm on that channel only, transfers better between land
# models: ERA5 HTESSEL in training, JSBACH in MPI-GE), + radiation (RZWC_RAD)
add(f"rzwc-{RZWC_BOX}-daily-aggtd-norzwc-boxland",
    exp("rzwc", RZWC_AGG_TD, box=RZWC_BOX, static=RZWC_STATIC,
        method="l1_style", window=None, steady_region="boxland"),
    era5="only")
add(f"rzwc-{RZWC_BOX}-daily-aggtd-rzwclocal-boxland",
    exp("rzwc", ["rzwc"] + RZWC_AGG_TD, box=RZWC_BOX, static=RZWC_STATIC,
        method="l1_style", window=None, steady_region="boxland",
        local_norm="monthly", local_norm_types=["vsw"]),
    era5="only")
add(f"rzwc-{RZWC_BOX}-daily-aggtdrad-boxland",
    exp("rzwc", ["rzwc"] + RZWC_AGG_TD + RZWC_RAD, box=RZWC_BOX, static=RZWC_STATIC,
        method="l1_style", window=None, steady_region="boxland"),
    era5="only")
# T2m means + 10-day dew point mean (RZWC_AGG_DEW), CERRA and ERA5 predictors
add(f"rzwc-{RZWC_BOX}-daily-agg-td-boxland",
    exp("rzwc", ["rzwc"] + RZWC_AGG_DEW, box=RZWC_BOX, static=RZWC_STATIC,
        method="l1_style", window=None, steady_region="boxland"),
    era5=True, smoke=True)
add(f"rzwc-{RZWC_BOX}-daily-agg-td-norzwc-boxland",
    exp("rzwc", RZWC_AGG_DEW, box=RZWC_BOX, static=RZWC_STATIC,
        method="l1_style", window=None, steady_region="boxland"),
    era5=True, smoke=True)
# T2m / RH means (RZWC_AGG), CERRA predictors only (no ERA5 RH)
add(f"rzwc-{RZWC_BOX}-daily-agg-boxland",
    exp("rzwc", ["rzwc"] + RZWC_AGG, box=RZWC_BOX, static=RZWC_STATIC,
        method="l1_style", window=None, steady_region="boxland"),
    smoke=True)
add(f"rzwc-{RZWC_BOX}-daily-agg-norzwc-boxland",
    exp("rzwc", RZWC_AGG, box=RZWC_BOX, static=RZWC_STATIC,
        method="l1_style", window=None, steady_region="boxland"),
    smoke=True)
# rolling sums + LSTM window (2 past days)
add(f"rzwc-{RZWC_BOX}-daily-sums-boxland",
    exp("rzwc", ["tp_30dsum", "tp_10dsum", "t2m_10dmean", "relative_humidity_10dmean"],
        box=RZWC_BOX, static=RZWC_STATIC, method="l1_style", window=(2, 0),
        steady_region="boxland"),
    smoke=True)

# ---- ger box, loss on Germany, LSTM window ----
add("rzwc-all_var-daily",
    exp("rzwc", ["rzwc", "tp"] + DRIVERS, method="l1_style", window=(7, 0)))
add("rzwc-all_var-daily-sums",
    exp("rzwc", ["rzwc", "tp_30dsum", "tp_10dsum", "t2m_10dmean", "relative_humidity_10dmean"],
        static=SOIL_STATIC, method="l1_style", window=(2, 0)))
add("rzwc-all_var_wo_rzwc-daily-sums",
    exp("rzwc", ["tp_30dsum", "tp_10dsum", "t2m_10dmean", "relative_humidity_10dmean"],
        static=SOIL_STATIC, method="l1_style", window=(2, 0)))

# ---- ceu box, causal window (past week) ----
add("rzwc-ceu-daily",
    exp("rzwc", ["rzwc", "tp", "t2max", "dewpoint", "t2m", "surface_pressure"],
        box="ceu", method="l1", window=(6, 0), static=()))


# -----------------------------------------------------------------------------
# D. Legacy: Germany on the old 0.05 deg dataset definition (box ger005)
# -----------------------------------------------------------------------------
add("tp_tciwv-all_var",
    exp("tp", ["tciwv"] + OLD_DRIVERS, box="ger005", method="precip_l8", min_bounds=None))
add("tp_tciwv-all_var-atten",
    exp("tp", ["tciwv"] + OLD_DRIVERS, box="ger005", method="precip_l8", min_bounds=None,
        attention=True))
add("tp-all_var",
    exp("tp", ["tp"] + OLD_DRIVERS, box="ger005", method="precip_l8", min_bounds=None))
add("tp-all_var-atten",
    exp("tp", ["tp"] + OLD_DRIVERS, box="ger005", method="precip_l8", min_bounds=None,
        attention=True))
add("relative_humidity-all_var",
    exp("relative_humidity", ["relative_humidity", "t2m", "surface_pressure",
                              "wind_speed", "wind_direction"], box="ger005"))
add("relative_humidity-all_var-atten",
    exp("relative_humidity", ["relative_humidity", "t2m", "surface_pressure",
                              "wind_speed", "wind_direction"], box="ger005", attention=True))
add("t2m-all_var",       exp("t2m", OLD_DRIVERS, box="ger005"))
add("t2m-all_var-atten", exp("t2m", OLD_DRIVERS, box="ger005", attention=True))
# single-input baselines
add("t2m-single",               exp("t2m", ["t2m"], box="ger005", static=[]))
add("relative_humidity-single", exp("relative_humidity", ["relative_humidity"],
                                    box="ger005", static=[]))
add("tp-single",                exp("tp", ["tp"], box="ger005", static=[], var_defaults=False))
