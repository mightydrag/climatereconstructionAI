"""One table of all variables: CERRA names, training defaults, MPI-GE source, QDM.

This is the single place to add or rename a variable. It is read by
  * notebooks/cerra_experiment_config.py   (CERRA names, target defaults)
  * notebooks/mpige_preprocess.py          (MPI-ESM1-2-LR source, rolling variables)
  * climatereconstructionai.quantile_mapping.ensemble[_xsdba]
                                           (--keys auto, --ratio-vars auto)

The module uses only the standard library and can be loaded by its file path
(see load_by_path), so scripts that must not import torch can read it too.

Fields per key (the key is the folder name of the files, e.g. cerra_data/t2m/):
  short      variable name in the CERRA files and in --data-types (required)
  other      processing suffix of the target files if it differs from the
             experiment default (cerra_experiment_config "other")
  as_target  training flags used whenever the variable is the target
  static     True: time-independent 0.1 deg field, one file of STATIC_YEAR
             (cerra_dm_<key>_<STATIC_YEAR>_...); never a target
  other_filled  processing suffix of the static's version without missing
             values (sea included), used on the ger16 / ger32 boxes
  steady     True: steady (loss) masks are built from this CERRA field (statics are
             always included; the other ones: tp, t2m, t2max, t2min, rzwc)
  steady_from  target without steady=True: its steady mask is built from this
             CERRA field instead (dewpoint -> t2m, tp_startday -> tp, ...)
  src_folder folder of the preprocessing products under the data root if it is
             not the key (u, v: uv/); files written for the experiments stay in <key>/
  input_other  processing suffix of the products read as a predictor (2 deg
             native input, source of the blocky 0.1 deg input) if it differs
             from the experiment default (upper-air fields: not land-masked ->
             remapcon)
  mpi        MPI-ESM1-2-LR daily source, or None:
               var    CMIP6 variable          table   CMIP6 table (day, Eday)
               level  pressure level [Pa]     ops     cdo operators after remapping
               units  units after conversion  renamed_by_ops  ops already name it
               reduce_dim  drop the size-1 vertical axis left by ops (soil columns)
  rolling    multi-day variable built from another key's RAW MPI field:
               base (key), stat (sum | mean), days
  lag        the base key's field of another day: value(d) = base(d - days),
               days > 0 = previous day(s) (tp_lag1), days < 0 = next day(s)
               (tp_lead1); built from the RAW MPI field like rolling
  qdm        "add" | "mul" (multiplicative, e.g. precipitation and its sums)
             | None (static field, or not taken from MPI)
  era5       training source is ERA5 instead of CERRA (input variables only):
               var    ERA5 short name as in pre_process_era5.py (q, t, ...)
               level  pressure level [hPa] (x 100 = Pa in the file name)
               tag    coarse product tag
                                              (default remapcon = no land mask)
               prefix file prefix: dm (daily mean, default) | day (--stat max/min/sum)
               name   netCDF variable in the file (default: var)
             files: {era5_root}/{var}/era5_{prefix}_{var}[_lev<L in Pa>]_<year>_{tag}_<reg>_2deg.nc
             (see ERA5_SOURCE_TPL in cerra_experiment_config)
  note       why a variable has no MPI source

Command line (no package import, prints for shell scripts):
  python3 climatereconstructionai/variables.py shorts t2m,tp_30dsum   -> 2t,tp_30dsum
  python3 climatereconstructionai/variables.py keys   2t,tp_30dsum    -> t2m,tp_30dsum
  python3 climatereconstructionai/variables.py ratio  2t,tp,tp_30dsum -> tp,tp_30dsum
  python3 climatereconstructionai/variables.py table                  -> overview
  python3 climatereconstructionai/variables.py era5keys               -> q850,q700,...
  python3 climatereconstructionai/variables.py era5ref ROOT REG q850,tp_era5
      -> per key one line "key short name glob" of its ERA5 QDM reference
"""

import importlib.util
import os
import sys

G = 9.80665  # m s-2

_NO_DAILY = "not available daily from MPI-ESM1-2-LR (day/Eday)"

# JSBACH soil layers of MPI-ESM1-2-LR (depth_bnds of Eday mrsol) [m]
JSBACH_SOIL_BOUNDS = ((0.0, 0.065), (0.065, 0.319), (0.319, 1.232),
                      (1.232, 4.134), (4.134, 9.834))


def soil_column_expr(var, name, bottom, top=0.0, bounds=JSBACH_SOIL_BOUNDS):
    """cdo expr for the volumetric water content [m3 m-3] of the soil column
    top..bottom from per-layer water mass [kg m-2] (CMIP6 mrsol): every layer
    weighted by the share of its thickness inside the column (water assumed
    evenly spread within a layer), divided by 1000 kg m-3 x column depth.
    0-1 m on JSBACH: layers 1-2 in full + 0.746 x layer 3, / 1000."""
    if not 0.0 <= top < bottom:
        raise ValueError("need 0 <= top < bottom, got {}..{}".format(top, bottom))
    terms = []
    for i, (a, b) in enumerate(bounds, 1):
        w = max(0.0, min(b, bottom) - max(a, top)) / (b - a)
        if w <= 0.0:
            continue
        lev = "sellevidx({},{})".format(var, i)
        terms.append(lev if w >= 1.0 - 1e-9 else "{:.4f}*{}".format(w, lev))
    return "{}=({})/{:g}".format(name, "+".join(terms), 1000.0 * (bottom - top))


VARIABLES = {
    # ---- temperature / humidity ------------------------------------------------
    "t2m": dict(short="2t", steady=True, qdm="add", mpi=dict(var="tas", table="day")),
    "t2max": dict(short="2tmax", steady=True, qdm="add", mpi=dict(var="tasmax", table="day")),
    "t2min": dict(short="2tmin", steady=True, qdm="add", mpi=dict(var="tasmin", table="day")),
    "t2m_10dmean": dict(short="2t_10dmean", qdm="add",
                        rolling=dict(base="t2m", stat="mean", days=10)),
    "dewpoint": dict(short="dewpoint", steady_from="t2m", qdm="add", mpi=dict(var="tdps", table="Eday")),
    "relative_humidity": dict(short="2r", steady_from="t2m", qdm="add", mpi=dict(var="hurs", table="day")),
    "relative_humidity_10dmean": dict(short="relative_humidity_10dmean", qdm="add",
                                      rolling=dict(base="relative_humidity", stat="mean",
                                                   days=10)),
    # humidity memory with an ERA5 twin (ERA5 has no 2 m relative humidity product):
    # CERRA: pre_process_cerra_indv_years_with_sub.py dewpoint --ndays 10 --ndays-op mean
    "dewpoint_10dmean": dict(short="dewpoint_10dmean", qdm="add",
                             rolling=dict(base="dewpoint", stat="mean", days=10)),
    "vpd": dict(short="vpd", qdm=None, mpi=None,
                note="derive from the corrected 2t and dewpoint (only a target so far)"),
    # ---- precipitation, soil ---------------------------------------------------
    "tp": dict(short="tp", steady=True, qdm="mul",
               as_target=dict(lr=5e-5, conv_factor=512, min_bounds=[0]),
               mpi=dict(var="pr", table="day", ops=["-mulc,86400"],  # kg m-2 s-1 -> mm/day
                        units="kg m-2")),
    "tp_30dsum": dict(short="tp_30dsum", qdm="mul",
                      rolling=dict(base="tp", stat="sum", days=30)),
    "tp_10dsum": dict(short="tp_10dsum", qdm="mul",
                      rolling=dict(base="tp", stat="sum", days=10)),
    # memory of the root zone: short and long precipitation sums, T means
    # (CERRA: pre_process_cerra_indv_years_with_sub.py tp --ndays 7,90 --ndays-op sum,
    #  t2m --ndays 30)
    "tp_7dsum": dict(short="tp_7dsum", qdm="mul",
                     rolling=dict(base="tp", stat="sum", days=7)),
    "tp_90dsum": dict(short="tp_90dsum", qdm="mul",
                      rolling=dict(base="tp", stat="sum", days=90)),
    "t2m_30dmean": dict(short="2t_30dmean", qdm="add",
                        rolling=dict(base="t2m", stat="mean", days=30)),
    # evaporative demand of the root zone: Tmax and dew point means (the two
    # ingredients of VPD; each has a single daily MPI source, VPD itself has none)
    # (CERRA: t2max / dewpoint --ndays 10,30; ERA5: pre_process_era5.py --roll 10,30)
    "t2max_10dmean": dict(short="2tmax_10dmean", qdm="add",
                          rolling=dict(base="t2max", stat="mean", days=10)),
    "t2max_30dmean": dict(short="2tmax_30dmean", qdm="add",
                          rolling=dict(base="t2max", stat="mean", days=30)),
    # (dewpoint_10dmean: above, with the other humidity entries)
    "dewpoint_30dmean": dict(short="dewpoint_30dmean", qdm="add",
                             rolling=dict(base="dewpoint", stat="mean", days=30)),
    # CERRA tp relabeled to the START of its accumulation window: CERRA stamps the
    # 24 h total 06 UTC d-1 -> 06 UTC d with its END (d); tp_startday(d) is the total
    # 06 UTC d -> 06 UTC d+1, i.e. 18 h of calendar day d (the 1-day shift /
    # majority-day convention, Becherini et al. 2024, doi:10.3390/atmos15040412).
    # The remaining 6 h (00-06 UTC of d+1) come from the d+1 inputs (*_lead1).
    # CERRA: pre_process_cerra_indv_years_with_sub.py tp --relabel-start (needs the
    # first day of the year after the last one). Target only; its masks and steady
    # masks come from notebooks/2a_grid_change_cerra_ger.py like any other target.
    # other="remapcon": tp is processed without --land-only (cerra_dm_tp_*_remapcon_d01_*),
    # the relabeled product inherits that tag
    "tp_startday": dict(short="tp_startday", steady_from="tp", other="remapcon",
                        as_target=dict(lr=5e-5, conv_factor=512, min_bounds=[0]),
                        qdm=None, mpi=None,
                        note="target only: CERRA tp relabeled to the start day"),
    # volumetric water content 0-1 m [m3 m-3], as the CERRA product (depth-weighted
    # layers, 0-1 m); MPI: JSBACH layer water mass mrsol [kg m-2] over 0-1 m
    # (layers 1-2 in full, 74.6 % of layer 3 = 0.319-1.0 of 0.319-1.232 m), see
    # soil_column_expr. Shallow-soil cells hold little water below their soil
    # depth and come out low; the per-cell QDM absorbs most of that offset.
    "rzwc": dict(short="vsw", steady=True, other="remapcon_s1bil_d01",
                 as_target=dict(min_bounds=[0]), qdm="add",
                 mpi=dict(var="mrsol", table="Eday",
                          ops=["-expr," + soil_column_expr("mrsol", "vsw", 1.0)],
                          units="m3 m-3", renamed_by_ops=True, reduce_dim=True)),
    "tciwv": dict(short="tciwv", qdm=None, mpi=None,
                  note=_NO_DAILY + " (no prw); could be integrated from hus on 8 levels"),
    # ---- pressure, wind ----------------------------------------------------------
    "surface_pressure": dict(short="sp", qdm=None, mpi=None,
                             note=_NO_DAILY + " (no ps); psl QDM'd against sp is an option"),
    "mslp": dict(short="msl", qdm="add", mpi=dict(var="psl", table="day")),
    # u and v come from one preprocessing call (process_cerra.py uv): products in uv/
    "u": dict(short="u", src_folder="uv", qdm="add", mpi=dict(var="uas", table="day")),
    "v": dict(short="v", src_folder="uv", qdm="add", mpi=dict(var="vas", table="day")),
    "wind_speed": dict(short="10si", qdm="add", mpi=dict(var="sfcWind", table="day")),
    "wind_direction": dict(short="10wdir", qdm=None, mpi=None,
                           note="circular: derive from the corrected u and v"),
    # ---- upper atmosphere (day table: 1000, 850, 700, 500, 250, 100, 50, 10 hPa) --
    "rh850": dict(short="rh850", input_other="remapcon", qdm="add", mpi=dict(var="hur", table="day", level=85000)),
    "v850": dict(short="v850", input_other="remapcon", qdm="add", mpi=dict(var="va", table="day", level=85000)),
    "u850": dict(short="u850", input_other="remapcon", qdm="add", mpi=dict(var="ua", table="day", level=85000)),
    "t850": dict(short="t850", input_other="remapcon", qdm="add", mpi=dict(var="ta", table="day", level=85000)),
    # dew point at 850 hPa from specific humidity (Bolton 1980):
    #   e = q p / (0.622 + 0.378 q),  Td = 243.5 ln(e/611.2) / (17.67 - ln(e/611.2))
    "dewpoint850": dict(short="dewpoint850", other="remapcon_d01", qdm="add",
                        mpi=dict(var="hus", table="day", level=85000,
                                 ops=["-expr,_e=hus*85000/(0.622+0.378*hus);"
                                      "dewpoint850=273.15+243.5*ln(_e/611.2)"
                                      "/(17.67-ln(_e/611.2))"],
                                 units="K", renamed_by_ops=True)),
    "rh700": dict(short="rh700", input_other="remapcon", other="remapcon_d01", qdm="add",
                  mpi=dict(var="hur", table="day", level=70000)),
    "v700": dict(short="v700", input_other="remapcon", other="remapcon_d01", qdm="add",
                 mpi=dict(var="va", table="day", level=70000)),
    "u700": dict(short="u700", input_other="remapcon", other="remapcon_d01", qdm="add",
                 mpi=dict(var="ua", table="day", level=70000)),
    "t700": dict(short="t700", input_other="remapcon", other="remapcon_d01", qdm="add",
                 mpi=dict(var="ta", table="day", level=70000)),
    "rh500": dict(short="rh500", other="remapcon_d01", qdm="add",
                  mpi=dict(var="hur", table="day", level=50000)),
    "v500": dict(short="v500", other="remapcon_d01", qdm="add",
                 mpi=dict(var="va", table="day", level=50000)),
    "u500": dict(short="u500", other="remapcon_d01", qdm="add",
                 mpi=dict(var="ua", table="day", level=50000)),
    "t500": dict(short="t500", other="remapcon_d01", qdm="add",
                 mpi=dict(var="ta", table="day", level=50000)),
    # specific humidity [kg kg-1]: CERRA has no q on pressure levels, so the
    # training predictor comes from ERA5 (pre_process_era5.py q --level 850);
    # positive and skewed -> multiplicative QDM against MPI hus
    "q850": dict(short="q850", qdm="mul",
                 mpi=dict(var="hus", table="day", level=85000),
                 era5=dict(var="q", level=850)),
    "q700": dict(short="q700", qdm="mul",
                 mpi=dict(var="hus", table="day", level=70000),
                 era5=dict(var="q", level=700)),
    # surface solar radiation downwards, daily mean flux [W m-2] (ERA5 only:
    # pre_process_era5.py ssrd = accumulations / 3600 s; MPI-GE rsds, day table).
    # Multiplicative QDM: positive, near zero in winter. rzwc inputs: the trailing
    # means (pre_process_era5.py ssrd --roll 10,30), energy for evapotranspiration
    "ssrd": dict(short="ssrd", qdm="mul",
                 mpi=dict(var="rsds", table="day"),
                 era5=dict(var="ssrd")),
    "ssrd_10dmean": dict(short="ssrd_10dmean", qdm="mul",
                         rolling=dict(base="ssrd", stat="mean", days=10),
                         era5=dict(var="ssrd_10dmean")),
    "ssrd_30dmean": dict(short="ssrd_30dmean", qdm="mul",
                         rolling=dict(base="ssrd", stat="mean", days=30),
                         era5=dict(var="ssrd_30dmean")),
    # mid-troposphere moisture (ablation; MPI-ESM1-2-LR has no daily prw, so the
    # column water vapour is approximated by the q profile 850/700/500)
    "q500": dict(short="q500", qdm="mul",
                 mpi=dict(var="hus", table="day", level=50000),
                 era5=dict(var="q", level=500)),
    # ---- next-day predictors (d+1) for the 00-06 UTC part of a start-day 06-06
    # precipitation target (tp_startday). CERRA: --leads 1 of the variable; ERA5:
    # input/slurm-scripts/shift_daily.py; MPI-GE: "lag" entries (mpige_preprocess)
    "rh850_lead1": dict(short="rh850_lead1", qdm="add", lag=dict(base="rh850", days=-1)),
    "u850_lead1": dict(short="u850_lead1", qdm="add", lag=dict(base="u850", days=-1)),
    "v850_lead1": dict(short="v850_lead1", qdm="add", lag=dict(base="v850", days=-1)),
    "mslp_lead1": dict(short="msl_lead1", qdm="add", lag=dict(base="mslp", days=-1)),
    "q850_lead1": dict(short="q850_lead1", qdm="mul", lag=dict(base="q850", days=-1),
                       era5=dict(var="q_lead1", level=850)),
    # geopotential height [m] -> geopotential [m2 s-2] as in CERRA
    "z850": dict(short="z850", qdm="add",
                 mpi=dict(var="zg", table="day", level=85000,
                          ops=["-mulc,{}".format(G)], units="m2 s-2")),
    "z700": dict(short="z700", input_other="remapcon", qdm="add",
                 mpi=dict(var="zg", table="day", level=70000,
                          ops=["-mulc,{}".format(G)], units="m2 s-2")),
    "z500": dict(short="z500", input_other="remapcon", qdm="add",
                 mpi=dict(var="zg", table="day", level=50000,
                          ops=["-mulc,{}".format(G)], units="m2 s-2")),
    # ---- residual targets (2a_grid_change_cerra_ger.py, RESIDUAL_VARS) ----------
    # HR field minus its blocky 2 deg value; targets only. After the evaluation
    # add the coarse input back with notebooks/add_coarse_back.py.
    "t2max_res": dict(short="2tmax_res", steady_from="t2max", qdm=None, mpi=None,
                      note="residual target (HR - blocky coarse t2max), only a target"),
    "t2min_res": dict(short="2tmin_res", steady_from="t2min", qdm=None, mpi=None,
                      note="residual target (HR - blocky coarse t2min), only a target"),
    "dewpoint_res": dict(short="dewpoint_res", steady_from="t2m", qdm=None, mpi=None,
                         note="residual target (HR - blocky coarse dewpoint), only a target"),
    # ---- static fields (always from CERRA, no MPI, no QDM) ----------------------
    "orography": dict(short="orog", static=True, other_filled="remapcon",
                      qdm=None, mpi=None, note="static, from CERRA"),
    # land fraction 0..1 over the whole box: processed WITHOUT --land-only
    # (tag remapcon, e.g. cerra_dm_land_sea_mask_2005_remapcon_d01_ger16_01deg.nc)
    "land_sea_mask": dict(short="lsm", other="remapcon", static=True, qdm=None, mpi=None,
                          note="static, from CERRA"),
    "vwp": dict(short="vwiltm", static=True, other_filled="remapcon",
                qdm=None, mpi=None, note="static, from CERRA"),
    # derived terrain fields (notebooks/terrain_features.py), static 0.1 deg
    "dz": dict(short="dz", static=True, other_filled="remapcon", qdm=None, mpi=None,
               note="static: 0.1 deg orography minus the 2 deg cell's orography [m]"),
    "slope": dict(short="slope", static=True, other_filled="remapcon", qdm=None, mpi=None,
                  note="static: slope angle [deg]"),
    "aspect_sin": dict(short="aspect_sin", static=True, other_filled="remapcon",
                       qdm=None, mpi=None, note="static: sin of the downslope azimuth"),
    "aspect_cos": dict(short="aspect_cos", static=True, other_filled="remapcon",
                       qdm=None, mpi=None, note="static: cos of the downslope azimuth"),
    "tpi": dict(short="tpi", static=True, other_filled="remapcon", qdm=None, mpi=None,
                note="static: terrain position index (orography minus 50 km mean) [m]"),
    "coast_dist": dict(short="coast_dist", static=True, other_filled="remapcon",
                       qdm=None, mpi=None, note="static: distance to the nearest sea cell [km]"),
    "vtso": dict(short="voltso", static=True, other_filled="remapcon",
                 qdm=None, mpi=None, note="static, from CERRA"),
}

# ---- static fields and steady (loss) regions -------------------------------------
STATIC_YEAR = 2005    # year of every static file (orography, land-sea mask, soil, terrain)

# steady_region of an experiment (cerra_experiment_config) -> the cells of its loss.
# File: mask/cerra_dm_<target>_<reg>[_<name>]_steady_mask_01deg.nc (no infix for "").
# Every region is restricted to cells where the target has values; besides
#   land     land-sea fraction >= LAND_THRESHOLD (CERRA land_sea_mask)
#   germany  cell centre inside, or a corner touching, the German border
#            (Natural Earth admin-0)
#   box      (lon0, lon1, lat0, lat1): cell centres inside the box
# ger16 = the 16 x 16 deg box (cell edges 2-18E, 43-59N): on the ger32 box it puts
# the loss on the same cells as boxland on ger16 (same-area comparison of the boxes)
STEADY_REGIONS = {
    "":        dict(land=True, germany=True),             # land in Germany (default)
    "germany": dict(land=True, germany=True),             # the same, infix _germany (ceu box)
    "boxland": dict(land=True),                           # all land of the box
    "ger16":   dict(land=True, box=(2.0, 18.0, 43.0, 59.0)),
    # Germany bounding box (5.87-15.04E, 47.27-55.06N) rounded out to 0.1 deg
    # cell centres; includes the border strips of the neighbouring countries
    "gerbox":  dict(land=True, box=(5.8, 15.1, 47.2, 55.1)),
    "land128": dict(land=True, box=(3.6, 16.4, 44.6, 57.4)),   # 12.8 deg core (legacy)
}
LAND_THRESHOLD = 0.5


def src_folder(key):
    """Folder of the preprocessing products of a key (u, v: uv)."""
    return VARIABLES.get(key, {}).get("src_folder", key)


def steady_keys():
    """CERRA fields steady masks are built from: the statics + steady=True."""
    return [k for k, v in VARIABLES.items() if v.get("steady") or v.get("static")]


def steady_base(key):
    """Field the steady mask of a target is built from (KeyError if none)."""
    v = VARIABLES[key]
    if v.get("steady") or v.get("static"):
        return key
    if v.get("steady_from"):
        return v["steady_from"]
    raise KeyError("{} has no steady mask source: set steady=True or steady_from=<key> "
                   "in climatereconstructionai/variables.py".format(key))


def is_static(key):
    return bool(VARIABLES.get(key, {}).get("static"))


def static_keys():
    return [k for k, v in VARIABLES.items() if v.get("static")]


def steady_region(name):
    """Definition of a steady region (STEADY_REGIONS); KeyError lists the valid names."""
    name = name or ""
    if name not in STEADY_REGIONS:
        raise KeyError("unknown steady region {!r} -- valid: {}".format(
            name, ", ".join(repr(n) for n in STEADY_REGIONS)))
    return STEADY_REGIONS[name]


# ---- ERA5 twins of the CERRA predictors: <key>_era5 ---------------------------------
# Same quantity, MPI source and QDM type as the CERRA key, but the training
# predictor is the 2 deg product of input/slurm-scripts/pre_process_era5.py.
# Inputs only (CERRA stays the target). Short name <CERRA short>_era5, so ERA5
# and CERRA predictors can be mixed in one run. The pre_process_era5.py call
# that makes each product is given in the comment.
# Coarse product tag of the surface fields: "remapcon" (default, no --land-only)
# or "remapcon_land" if they were processed with --land-only. Upper-air fields
# are always taken without land mask.
ERA5_SURFACE_TAG = "remapcon"
_S = dict(tag=ERA5_SURFACE_TAG)
ERA5_TWINS = {
    # surface
    "t2m": dict(var="2t", **_S),                    # 2t
    "t2max": dict(var="t2max", prefix="day", **_S),   # 2t --stat max
    "t2min": dict(var="t2min", prefix="day", **_S),   # 2t --stat min
    "dewpoint": dict(var="2d", **_S),                    # 2d
    "mslp": dict(var="msl", **_S),                   # msl
    "u": dict(var="10u", **_S),                   # 10u
    "v": dict(var="10v", **_S),                   # 10v
    "tp": dict(var="tp", prefix="day", **_S),      # tp --stat sum  (mm/day, as CERRA)
    # pressure levels
    "t850": dict(var="t", level=850), "t700": dict(var="t", level=700),  # t --level 850|700|500
    "t500": dict(var="t", level=500),
    "rh850": dict(var="r", level=850), "rh700": dict(var="r", level=700),
    "rh500": dict(var="r", level=500),
    "q850": dict(var="q", level=850), "q700": dict(var="q", level=700),
    "q500": dict(var="q", level=500),
    "u850": dict(var="u", level=850), "u700": dict(var="u", level=700),
    "u500": dict(var="u", level=500),
    "v850": dict(var="v", level=850), "v700": dict(var="v", level=700),
    "v500": dict(var="v", level=500),
    "z850": dict(var="z", level=850),
    "z700": dict(var="z", level=700),               # z --level 700  (m2 s-2, as CERRA)
    "z500": dict(var="z", level=500),               # z --level 500
    # next-day predictors: shift_daily.py --days -1 on the products above
    "rh850_lead1": dict(var="r_lead1", level=850),
    "u850_lead1": dict(var="u_lead1", level=850),
    "v850_lead1": dict(var="v_lead1", level=850),
    "mslp_lead1": dict(var="msl_lead1", **_S),
    # root-zone (0-1 m) soil water: pre_process_era5.py rzwc --land-only
    # (0.07 swvl1 + 0.21 swvl2 + 0.72 swvl3, m3 m-3; cells without land stay
    # missing, as in the CERRA and MPI-GE rzwc)
    "rzwc":     dict(var="rzwc", tag="remapcon"),
    # rolling means/sums: pre_process_era5.py --roll N[,N...] (or roll_daily.py
    # directly on the daily products): trailing N-day window across year
    # boundaries, 365 steps per year, field <field>_<N>d<op>, e.g.
    #   tp --stat sum --roll 7,10,30,90 / 2t --stat max --roll 10,30 / 2d --roll 10,30
    "t2m_10dmean":      dict(var="2t_10dmean", **_S),
    "t2m_30dmean":      dict(var="2t_30dmean", **_S),
    "t2max_10dmean":    dict(var="t2max_10dmean", prefix="day", **_S),
    "t2max_30dmean":    dict(var="t2max_30dmean", prefix="day", **_S),
    "dewpoint_10dmean": dict(var="2d_10dmean", **_S),
    "dewpoint_30dmean": dict(var="2d_30dmean", **_S),
    "tp_7dsum":         dict(var="tp_7dsum", prefix="day", **_S),
    "tp_10dsum":        dict(var="tp_10dsum", prefix="day", **_S),
    "tp_30dsum":        dict(var="tp_30dsum", prefix="day", **_S),
    "tp_90dsum":        dict(var="tp_90dsum", prefix="day", **_S),
}
for _k, _e in ERA5_TWINS.items():
    _v = VARIABLES[_k]
    _m = _v.get("mpi")
    if _m and _m.get("renamed_by_ops"):
        # the ops name the field after the CERRA short name (e.g. rzwc: expr
        # "vsw=..."); the twin is renamed to <short>_era5 after the ops instead
        _m = {f: x for f, x in _m.items() if f != "renamed_by_ops"}
    VARIABLES[_k + "_era5"] = dict(short=_v["short"] + "_era5", qdm=_v["qdm"],
                                   mpi=_m, era5=_e,
                                   **({"lag": _v["lag"]} if _v.get("lag") else {}),
                                   **({"rolling": _v["rolling"]} if _v.get("rolling") else {}))

# ERA5 tp (00-00 UTC, like MPI-GE) of the previous / next day as inputs; with a
# 06-06 CERRA target the 00-00 inputs must come from ERA5, not from CERRA tp.
# ERA5: input/slurm-scripts/shift_daily.py on era5_day_tp_* (--days 1 / -1)
for _k, _d, _lab in (("tp_era5_lag1", 1, "lag1"), ("tp_era5_lead1", -1, "lead1")):
    VARIABLES[_k] = dict(short=_k, qdm="mul", lag=dict(base="tp", days=_d),
                         era5=dict(var="tp_" + _lab, prefix="day", **_S))
del _k, _e, _v, _S, _d, _lab


def era5_twin(keys):
    """CERRA keys -> their ERA5 twins where one exists (static fields stay as
    they are): era5_twin(["t2m", "q850"]) -> ["t2m_era5", "q850_era5"]."""
    return [k + "_era5" if k in ERA5_TWINS else k for k in keys]


# ------------------------------------------------------------------ helpers ---
def cerra_config():
    """{key: dict(short, [other], [as_target], [era5])} -- cerra_experiment_config.VARIABLES."""
    out = {}
    for key, v in VARIABLES.items():
        out[key] = {f: v[f] for f in ("short", "other", "as_target", "era5") if f in v}
    return out


def era5_source(key):
    """ERA5 source of a variable with defaults filled in, or None (CERRA)."""
    e = VARIABLES.get(key, {}).get("era5")
    if not e:
        return None
    return {"tag": "remapcon", "prefix": "dm", "name": e["var"], **e}


def variable_category(key):
    """Category of a variable for comparative diagnostics: (group, level_hpa).

    group is "surface", "upper_air", or "other"; level_hpa is the pressure
    level in hPa for upper-air variables (850, 700, 500, ...), else None.
    Derived/rolling/lagged variables inherit the category of their base."""
    key = key_of(key)
    v = VARIABLES.get(key)
    if v is None:
        return ("other", None)
    if v.get("static"):
        return ("other", None)
    m = v.get("mpi") or {}
    if m.get("level"):
        return ("upper_air", m["level"] // 100)
    e = v.get("era5") or {}
    if e.get("level"):
        return ("upper_air", e["level"])
    r = v.get("rolling")
    if r:
        return variable_category(r["base"])
    lg = v.get("lag")
    if lg:
        return variable_category(lg["base"])
    if v.get("mpi") or v.get("era5"):
        return ("surface", None)
    return ("other", None)


def era5_keys():
    """Keys trained on ERA5 that MPI-GE can drive (era5 source and an MPI source)."""
    return [k for k, v in VARIABLES.items()
            if v.get("era5") and (v.get("mpi") or v.get("rolling") or v.get("lag"))]


def era5_ref(key, era5_root, reg, res="2deg"):
    """(netCDF name, glob) of the ERA5 product a key was trained on: the QDM
    reference of MPI-GE for that key (pre_process_era5.py / shift_daily.py files,
    same layout as ERA5_SOURCE_TPL of cerra_experiment_config)."""
    e = era5_source(key)
    if e is None:
        raise KeyError("{} has no era5 source".format(key))
    lev = "_lev{}".format(e["level"] * 100) if e.get("level") else ""
    pat = "{root}/{var}/era5_{prefix}_{var}{lev}_[12][0-9][0-9][0-9]_{tag}_{reg}_{res}.nc".format(
        root=era5_root, var=e["var"], prefix=e["prefix"], lev=lev, tag=e["tag"],
        reg=reg, res=res)
    return e["name"], pat


def mpi_daily():
    """Daily MPI sources in the layout of mpige_preprocess.VARIABLES."""
    out = {}
    for key, v in VARIABLES.items():
        m = v.get("mpi")
        if not m:
            continue
        d = dict(short=v["short"], mpi=m["var"], table=m["table"])
        for f in ("level", "ops", "units", "renamed_by_ops", "reduce_dim"):
            if f in m:
                d[f] = m[f]
        out[key] = d
    return out


def mpi_rolling():
    """Rolling variables in the layout of mpige_preprocess.ROLLING."""
    return {key: dict(short=v["short"], **v["rolling"])
            for key, v in VARIABLES.items() if v.get("rolling")}


def mpi_lagged():
    """Lagged / led variables in the layout of mpige_preprocess.LAGGED."""
    return {key: dict(short=v["short"], **v["lag"])
            for key, v in VARIABLES.items() if v.get("lag")}


def short_to_key():
    return {v["short"]: key for key, v in VARIABLES.items()}


def key_of(name):
    """Folder key of a CERRA short name (or a key); unknown names map to themselves."""
    if name in VARIABLES:
        return name
    return short_to_key().get(name, name)


def short_of(key):
    if key not in VARIABLES:
        raise KeyError("unknown variable key {!r}".format(key))
    return VARIABLES[key]["short"]


def is_multiplicative(name):
    v = VARIABLES.get(key_of(name))
    return bool(v and v.get("qdm") == "mul")


def check():
    """Consistency of the table; raises ValueError."""
    for name, r in STEADY_REGIONS.items():
        unknown = set(r) - {"land", "germany", "box"}
        if unknown:
            raise ValueError("steady region {!r}: unknown fields {}".format(name, sorted(unknown)))
        if "box" in r and len(r["box"]) != 4:
            raise ValueError("steady region {!r}: box is (lon0, lon1, lat0, lat1)".format(name))
    shorts = [v["short"] for v in VARIABLES.values()]
    dup = sorted({s for s in shorts if shorts.count(s) > 1})
    if dup:
        raise ValueError("duplicate short names: {}".format(dup))
    clash = sorted(s for s, k in short_to_key().items() if s in VARIABLES and s != k)
    if clash:
        raise ValueError("short names that are other variables' keys: {}".format(clash))
    for key, v in VARIABLES.items():
        if v.get("qdm") not in ("add", "mul", None):
            raise ValueError("{}: qdm must be add, mul or None".format(key))
        r = v.get("rolling")
        if r:
            if r["base"] not in VARIABLES or not VARIABLES[r["base"]].get("mpi"):
                raise ValueError("{}: rolling base {!r} has no MPI source".format(
                    key, r["base"]))
            if r["stat"] not in ("sum", "mean"):
                raise ValueError("{}: rolling stat must be sum or mean".format(key))
        lg = v.get("lag")
        if lg:
            if r:
                raise ValueError("{}: rolling and lag are exclusive".format(key))
            if lg["base"] not in VARIABLES or not VARIABLES[lg["base"]].get("mpi"):
                raise ValueError("{}: lag base {!r} has no MPI source".format(
                    key, lg["base"]))
            if not isinstance(lg["days"], int) or lg["days"] == 0:
                raise ValueError("{}: lag days must be a non-zero integer".format(key))
        if v.get("qdm") and not (v.get("mpi") or r or lg):
            raise ValueError("{}: qdm set but no MPI source".format(key))
        if v.get("static") and (v.get("mpi") or v.get("qdm") or v.get("era5")):
            raise ValueError("{}: a static field has no mpi / qdm / era5 source".format(key))
        sf = v.get("steady_from")
        if sf and (sf not in VARIABLES or not (VARIABLES[sf].get("steady")
                                               or VARIABLES[sf].get("static"))):
            raise ValueError("{}: steady_from {!r} is not a steady field".format(key, sf))
        if v.get("other_filled") and not v.get("static"):
            raise ValueError("{}: other_filled is for static fields only".format(key))
        e = v.get("era5")
        if e is not None:
            if not isinstance(e, dict) or not e.get("var"):
                raise ValueError("{}: era5 needs at least var".format(key))
            unknown = set(e) - {"var", "level", "tag", "prefix", "name"}
            if unknown:
                raise ValueError("{}: unknown era5 fields {}".format(key, sorted(unknown)))


def load_by_path(path=None):
    """Load this module from its file, without importing the package (torch)."""
    path = path or os.path.abspath(__file__)
    spec = importlib.util.spec_from_file_location("crai_variables", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _table():
    rows = ["{:<26s} {:<26s} {:<5s} {}".format("key", "CERRA short", "QDM", "MPI source")]
    for key, v in VARIABLES.items():
        if v.get("mpi"):
            m = v["mpi"]
            src = "{}/{}".format(m["table"], m["var"])
            if "level" in m:
                src += " @{} hPa".format(m["level"] // 100)
        elif v.get("rolling"):
            r = v["rolling"]
            src = "{}-day {} of raw {}".format(r["days"], r["stat"], r["base"])
        elif v.get("lag"):
            d = v["lag"]["days"]
            src = "raw {} of day d{:+d}".format(v["lag"]["base"], -d)
        else:
            src = "-- " + v.get("note", "")
        if v.get("era5"):
            e = v["era5"]
            src += "   [training: ERA5 {}{}]".format(
                e["var"], " @{} hPa".format(e["level"]) if e.get("level") else "")
        rows.append("{:<26s} {:<26s} {:<5s} {}".format(key, v["short"], v.get("qdm") or "-",
                                                       src))
    return "\n".join(rows)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("shorts", "keys", "ratio", "table", "check",
                                   "era5keys", "era5ref"):
        print(__doc__.split("Command line")[1] if "Command line" in __doc__ else __doc__)
        return 2
    check()
    if argv[0] == "era5keys":
        print(",".join(era5_keys()))
        return 0
    if argv[0] == "era5ref":
        if len(argv) != 4:
            print("usage: variables.py era5ref ERA5_ROOT REGION KEY[,KEY...]")
            return 2
        for k in (x for x in argv[3].split(",") if x):
            k = key_of(k)
            name, pat = era5_ref(k, argv[1], argv[2])
            print(k, short_of(k), name, pat)
        return 0
    cmd, items = argv[0], [x for x in (argv[1] if len(argv) > 1 else "").split(",") if x]
    if cmd == "shorts":
        print(",".join(short_of(k) for k in items))
    elif cmd == "keys":
        print(",".join(key_of(s) for s in items))
    elif cmd == "ratio":
        print(",".join(s for s in items if is_multiplicative(s)))
    elif cmd == "table":
        print(_table())
    else:
        print("ok: {} variables".format(len(VARIABLES)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
