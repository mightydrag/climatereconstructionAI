#!/usr/bin/env python3
"""2a_grid_change_cerra_ger.py -- script version of 2a_grid_change_cerra_ger.ipynb.

Provides the masked data for infilling-based downscaling on the Germany (_ger)
domain. For every variable/year it reads the high-resolution (HR) CERRA file and
the coarse (e.g. 2 deg) file and writes:

  mask/cerra_dm_{var}_{reg}{year}_mask.nc                    1 where coarse values are placed
  mask/cerra_dm_{var}{year}_{reg}_steady_mask.nc             1 = valid training pixel:
                                                             land (lsm >= THRESHOLD),
                                                             inside/touching the Germany
                                                             border polygon, orog <= OROG_MAX_M
  {var}/cerra_dm_{var}_{reg}{year}_lowres_values_in_highres_grid{coarse_res}.nc
                                                             coarse values on the HR grid
                                                             (0 off the coarse centers)

plus the "filled" variants (blocky: every HR cell of a coarse cell gets the coarse
value), named ..._{year}{add_sfx}{reg}{high_res}.nc, ..._filled_mask{high_res}.nc and
..._steady_mask{high_res}.nc under mask/ and {var}/.

ERA5 inputs (ERA5_VARS, variables with an `era5` source in
climatereconstructionai/variables.py, e.g. q850 / q700): the 2 deg product of
input/slurm-scripts/pre_process_era5.py is block-filled the same way onto the
HR grid of the region (taken from the static HR orography) and written as

  {var}/era5_dm_{var}_{year}{reg}_lowres_values{coarse_res}_filled_highres_grid{high_res}.nc
  mask/era5_dm_{var}_{year}{reg}_filled_mask{high_res}.nc      (all ones)

the names notebooks/cerra_experiment_config.py expects (ERA5_NC_TPL).

Mask convention: mask 0 = gridpoint to be infilled, 1 = value used for infilling;
steady_mask 1 = gridpoint contributing to the training, 0 = ignored.

MODE = "masks" writes ONLY the mask files (no blocky data), for the variables
in VAR_NAMES and ERA5_VARS, on the grids in MASK_GRIDS:
  "high"   (0.1 deg, HIGH_RES): mask/cerra_dm_{var}_{year}{reg}_filled_mask{high_res}.nc,
           the steady masks mask/cerra_dm_{var}{reg}[_boxland]_steady_mask{high_res}.nc
           and mask/era5_dm_{var}_{year}{reg}_filled_mask{high_res}.nc -- targets,
           static fields (orography: YEARS = 2005) and the inputs of the filled runs
  "coarse" (2 deg, COARSE_RES): mask/cerra_dm_{var}_{year}{reg}_filled_mask{coarse_res}.nc
           and mask/era5_dm_{var}_{year}{reg}_filled_mask{coarse_res}.nc -- the inputs
           of the native / asymmetric runs (input_grid="native")
The filled masks are all ones on the grid and time axis of the product (except
variables in MASK_FROM_DATA: 0 where the product is missing); the
steady masks carry the land / Germany / elevation selection.

Edit the SETTINGS block below, then run:

    python3 notebooks/2a_grid_change_cerra_ger.py
"""

import ctypes
import gc
import multiprocessing as mp
from pathlib import Path

import numpy as np
import xarray as xr

# =========================================================
# SETTINGS
# =========================================================
YEAR_MIN = 1985
YEAR_MAX = 2025

# per-variable year override; variables not listed use YEAR_MIN..YEAR_MAX.
# value: a single year, a list of years, a range, or a (first, last) tuple
YEARS = {
    #"orography": 2005,       # static field: one year is enough
    "orography": 2005, 
    "land_sea_mask": 2005,
    "vwp":2005,
    "vtso":2005,
    "tpi":        2005,
    "slope":        2005,
    "dz":        2005,
    "aspect_sin":        2005,
    "aspect_cos":        2005,
    "coast_dist":        2005,
    #"vtso":2005, 
    #"vwp": 2005, 
    # "mslp": [2005, 2010],
    # "tp":   (1990, 2000),
    #"v700": (2015, 2025),
    #"u700": (2015, 2025),

}
VAR_NAMES = {
    #"t2m":               "2t",
    "orography":         "orog",
    "vwp":               "vwp",
    "vtso":              "vtso",
    "land_sea_mask":     "lsm",
    "tpi":               "tpi",
    "slope":             "slope",
    "dz":                "dz",
    "aspect_sin":        "aspect_sin",
    "aspect_cos":        "aspect_cos",
    "coast_dist":        "coast_dist",
    #"tp":                "tp",
    #"relative_humidity": "2r",
    #"surface_pressure":  "sp",
    #"wind_speed":        "10si",
    #"wind_direction":    "10wdir",
    #"tciwv":             "tciwv",
    # "v":    "v",
    # "u":    "u",
    # "dewpoint": "dewpoint",
    #"rzwc": "rzwc",
    # "mslp": "msl",
    # "rh850": "rh850",
    # "v850": "v850",
    # "u850": "u850",
    # "t850": "t850",
    #"rh700": "rh700",
    # "v700": "v700",
    # "u700": "u700",
    #"t700": "t700",
    #"dewpoint850": "dewpoint850",
    #"geopot500": "z",
    #"geopot700": "z700"
    #"t2max": "2tmax",
    #"t2min": "2tmin",
    #"vpd": "vpd",
    # "tp_30dsum": "tp_30dsum",
    # "tp_10dsum": "tp_10dsum",    
    #"t2m_10dmean": "2t_10dmean",
    #"relative_humidity_10dmean": "relative_humidity_10dmean",
}
STATIC_VARS = {    "orography":         "orog",
    "vwp":               "vwp",
    "vtso":              "vtso",
    "land_sea_mask":     "lsm",
    "tpi":               "tpi",
    "slope":             "slope",
    "dz":                "dz",
    "aspect_sin":        "aspect_sin",
    "aspect_cos":        "aspect_cos",
    "coast_dist":        "coast_dist",} 

# STATIC_VARS = {}
# Domain: the products of input/slurm-scripts/pre_process_cerra_indv_years_with_sub.py
# carry the region tag (--regions) and the grid suffix in their names:
#     REG = "_ger",   HIGH_RES = "_01deg"   Germany 4-16E, 46-56N (original setup)
#     REG = "_ger16", HIGH_RES = "_01deg"   16 x 16 deg, 2-18E, 43-59N (160 x 160, 2 deg 8 x 8)
#     REG = "_ger32", HIGH_RES = "_01deg"   32 x 32 deg Central Europe, 6W-26E, 35-67N
#                                           (320 x 320, 2 deg 16 x 16)
# (legacy: REG = "_ceu", HIGH_RES = "_0125deg" from the former notebooks/ copy
# of the preprocessing script, --region ceu --box 0,24,42,58 --fine-grid 0125deg)
REG = "_ger16"                     # region tag of the products
COARSE_RES = "_2deg"             # coarse-resolution suffix
HIGH_RES = "_01deg"              # high-resolution suffix
# steady (loss) masks written per variable, {suffix: region}; region is
#   True                     land inside / touching the Germany border polygon
#   False                    all land of the box
#   (lon0, lon1, lat0, lat1) land inside this sub-box only (cell centres within
#                            the bounds), e.g. a 12.8 x 12.8 deg core = 128 x 128
#                            cells at 0.1 deg
#   ""         cerra_dm_{var}{REG}_steady_mask{HIGH_RES}.nc          land in Germany
#   "_boxland" cerra_dm_{var}{REG}_boxland_steady_mask{HIGH_RES}.nc  all land of the box
#   "_land128" cerra_dm_{var}{REG}_land128_steady_mask{HIGH_RES}.nc  land of the 12.8 deg core
# (cerra_experiment_config: steady_region="" / "boxland" / "land128"); all apply
# land (land-sea mask >= THRESHOLD) and orog <= OROG_MAX_M
# 12.8 x 12.8 deg around the centre of ger16 / ger32 (10E, 51N): 3.6-16.4E, 44.6-57.4N
STEADY_REGIONS = {"": True, "_boxland": False, "_land128": (3.6, 16.4, 44.6, 57.4)}

ADD_SFX = "_remapcon_d01"  # processing suffix of the filled products
ADD_SFX_VAR = {                  # per-variable override of ADD_SFX
    "rzwc": "_remapcon_s1bil_d01",
    #"orography": "_remapcon_land_d01",
    #"land_sea_mask": "_remapcon",   # land fraction over the whole box (no land mask)
    # "rh850": "_remapcon",
    # "v850": "_remapcon",
    # "u850": "_remapcon",
    # "t850": "_remapcon",
    # "rh700": "_remapcon_d01",
    # "v700": "_remapcon_d01",
    # "u700": "_remapcon_d01",
    # "t700": "_remapcon_d01",
    # "geopot500": "_remapcon",
    # "geopot700": "_remapcon",
    # "dewpoint850": "_remapcon_d01",
    # "t2m_10dmean": "_remapcon_d01",
    # "relative_humidity_10dmean": "_remapcon_d01",
}
STATIC_ADD_SFX = "_remapcon_land_thr0.5" 
# Variables whose filled masks come from the data instead of all ones:
# mask = 1 where the product has data, 0 where it is missing (e.g. the sea of
# a land-masked product). The partial convolutions then ignore those cells
# instead of reading the 0 the loader writes for NaN. Keep land_sea_mask OUT
# of this set (all-ones mask), so the model still knows where sea is.
MASK_FROM_DATA = {
    # "vwp", "vtso", "rzwc",
}


def data_mask(data, name):
    """MASK_FROM_DATA mask of a product: 1 where it has data, 0 where missing,
    same grid and time axis as the data."""
    return data.notnull().astype("int8").rename(name)


# products of the direct native -> 0.1 deg route (the default of
# pre_process_cerra_indv_years_with_sub.py) carry _d01 after the remap tag
# (_remapcon_d01_land_thr0.5); the suffixes above are then used in that form.
# None = automatic: on for the regions processed with the direct route
# (ger16, ger32), off for the older 0.05 deg-route products (ger, ceu)
D01 = None
THRESHOLD = 0.5                  # land is a cell with >= 50% land share
OROG_MAX_M = 10000.0              # steady mask: discard cells above this elevation
# Land of the steady (loss) masks: from the land-sea mask (land fraction >=
# THRESHOLD), independent of how the target was processed -- targets without a
# land mask (tp, tp_startday) or with filled sea have no missing values to tell
# land from sea. False: old behaviour (cells where the target has data).
STEADY_LAND_FROM_LSM = True
STEADY_LSM_SFX = "_remapcon"            # land_sea_mask: processed without --land-only
# elevation of the cut: the unmasked orography (processed without --land-only,
# tag remapcon) if it exists, else the land-masked one
STEADY_OROG = (("orog", "orography", "_remapcon"),
               ("orog", "orography", STATIC_ADD_SFX))
STATIC_YEAR = 2005               # year of the static files (lsm, orography)

GER_SHAPEFILE = None             # None: Natural Earth admin-0 via cartopy (first use downloads)

BASE = Path("/work/uo1075/u244085/cerra_data")
# ERA5 inputs: products of input/slurm-scripts/pre_process_era5.py (its ERA5_BASE)
ERA5_BASE = Path("/work/uo1075/u244085/era5_data")
# ERA5 inputs to block-fill (MODE filled/both) or to mask (MODE masks): keys
# with an era5 source in climatereconstructionai/variables.py -- q850/q700 and
# the ERA5 twins <key>_era5 of the CERRA predictors (ERA5_TWINS there). The
# variables.py entry names the pre_process_era5.py product each one is read from.
ERA5_VARS = [
    #"q850", "q700",
    # surface
    #"t2m_era5", "t2max_era5", "t2min_era5", "dewpoint_era5", "mslp_era5",
    #"u_era5", "v_era5",
    # "tp_era5",                   # not an input of the current experiments
    # pressure levels
    #"t850_era5", "t700_era5", "t500_era5", 
    #"q850_era5", "q700_era5", "q500_era5",
    #"u850_era5", "u700_era5", "u500_era5",
    #"v850_era5", "v700_era5", "v500_era5",
    #"z850_era5", "z700_era5", "z500_era5",
    #"tp_10dsum_era5",
    #"tp_30dsum_era5",
    #"tp_90dsum_era5",
    #"t2m_10dmean",
]
# BASE = Path("/work/uo1075/u241308/reanalysis/cerra")   # alternative source

MODE = "masks"                    # "single", "filled", "both" or "masks" (masks only)
MASK_GRIDS = ("high", "coarse")  # MODE "masks": 0.1 deg ("high") and/or 2 deg ("coarse")
PLOT = False                     # quick-look plots of mask / steady mask
ISOLATE = True                   # run each (var, year) in a forked child process:
                                 # all its memory goes back to the OS when it exits

# int8 + compression for the 0/1 mask files
MASK_ENC = {"dtype": "int8", "_FillValue": None, "zlib": True, "complevel": 4}


# =========================================================
# Helpers
# =========================================================
def years_for(var):
    """years to process for var: YEARS[var] if given, else YEAR_MIN..YEAR_MAX"""
    y = YEARS.get(var)
    if y is None:
        return list(range(YEAR_MIN, YEAR_MAX + 1))
    if isinstance(y, int):
        return [y]
    if isinstance(y, tuple) and len(y) == 2:
        return list(range(y[0], y[1] + 1))
    return list(y)


def free_memory():
    """drop unreferenced objects and hand freed heap back to the OS
    (glibc keeps freed numpy buffers < ~32 MB in its arenas otherwise)"""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def nearest_idx(grid_vals, target_vals):
    """index into grid_vals nearest to each target value"""
    return np.abs(np.asarray(grid_vals, dtype="f8")[:, None]
                  - np.asarray(target_vals, dtype="f8")[None, :]).argmin(axis=0)


def use_d01():
    return D01 if D01 is not None else REG in ("_ger16", "_ger32")


def sfx_d01(sfx):
    """processing suffix in its direct-route form when use_d01():
    _remapcon_land_thr0.5 -> _remapcon_d01_land_thr0.5"""
    if not use_d01() or not sfx or "_d01" in sfx or not sfx.startswith("_remap"):
        return sfx
    head, sep, tail = sfx.partition("_land")
    return f"{head}_d01{sep}{tail}"


def block_fill(coarse_data, lat_hr, lon_hr):
    """Blocky coarse values on the HR grid: every HR cell gets the value of the
    coarse cell it lies in (nearest centre), 0 outside all coarse cells.
    Returns a (time, lat_hr, lon_hr) numpy array."""
    dlat_c = abs(coarse_data.lat.values[1] - coarse_data.lat.values[0])
    dlon_c = abs(coarse_data.lon.values[1] - coarse_data.lon.values[0])
    ic_lat = nearest_idx(coarse_data.lat.values, lat_hr)
    ic_lon = nearest_idx(coarse_data.lon.values, lon_hr)
    inside = ((np.abs(coarse_data.lat.values[ic_lat] - lat_hr) <= dlat_c / 2 + 1e-6)[:, None]
              & (np.abs(coarse_data.lon.values[ic_lon] - lon_hr) <= dlon_c / 2 + 1e-6)[None, :])
    blocky = coarse_data.values[:, ic_lat[:, None], ic_lon[None, :]]
    return np.where(inside[None, :, :], blocky, 0)


def to_time(da, template):
    """Tile a time-independent (lat, lon) field onto template's time axis
    (broadcast view, no T-fold copy in memory)."""
    da = da.squeeze()
    if "time" in da.dims:                 # static file may still carry a dummy time
        da = da.isel(time=0, drop=True)
    return da.expand_dims(time=template.time).transpose("time", "lat", "lon")


def check_same_grid(a, b, what=""):
    """Fail loudly instead of letting xarray broadcast two different grids
    into a huge (lat, lon, y, x) array (-> out of memory, dead kernel)."""
    if a.dims != b.dims or a.shape != b.shape:
        raise ValueError(f"grid mismatch {what}: {dict(a.sizes)} vs {dict(b.sizes)}")
    for d in a.dims:
        if not np.allclose(a[d].values, b[d].values, atol=1e-4):
            raise ValueError(f"grid mismatch {what}: coordinate '{d}' differs")


_GER_MASK_CACHE = {}


def germany_polygon_mask(lat, lon, shapefile=None):
    """Cached wrapper: the polygon test is done once per grid."""
    key = (np.asarray(lat).tobytes(), np.asarray(lon).tobytes(), shapefile)
    if key not in _GER_MASK_CACHE:
        _GER_MASK_CACHE[key] = _germany_polygon_mask(lat, lon, shapefile)
    return _GER_MASK_CACHE[key]


def _germany_polygon_mask(lat, lon, shapefile=None):
    """(lat, lon) boolean DataArray: True for grid cells whose center lies inside
    the Germany polygon OR whose corners touch it (cells within or containing the
    border)."""
    import shapely
    import shapely.ops
    from cartopy.io import shapereader

    shp = shapefile or shapereader.natural_earth(
        resolution="10m", category="cultural", name="admin_0_countries")
    geoms = [r.geometry for r in shapereader.Reader(shp).records()
             if "Germany" in (r.attributes.get("ADMIN"), r.attributes.get("NAME"),
                              r.attributes.get("NAME_EN"))]
    if not geoms:
        raise ValueError(f"Germany not found in {shp}")
    geom = shapely.ops.unary_union(geoms)
    if hasattr(shapely, "contains_xy"):                      # shapely >= 2.0
        contains = shapely.contains_xy
    else:                                                    # shapely 1.8
        from shapely import vectorized
        contains = vectorized.contains
    lon2d, lat2d = np.meshgrid(lon, lat)
    inside = contains(geom, lon2d, lat2d)
    dlat = abs(lat[1] - lat[0]) if lat.size > 1 else 0.0
    dlon = abs(lon[1] - lon[0]) if lon.size > 1 else 0.0
    for dy, dx in ((-dlat / 2, -dlon / 2), (-dlat / 2, dlon / 2),
                   (dlat / 2, -dlon / 2), (dlat / 2, dlon / 2)):
        inside = inside | contains(geom, lon2d + dx, lat2d + dy)
    return xr.DataArray(inside, coords={"lat": lat, "lon": lon},
                        dims=("lat", "lon"))


def load_static(var_file, name, sfx=""):
    """Load a static (STATIC_YEAR) field from BASE/<name>/ as a (lat, lon) array.
    The field is picked by name (STATIC_VARS), else the first data variable on
    the lat/lon grid -- files may also hold e.g. time_bnds or crs variables."""
    file = (f"cerra_dm_{name}_{STATIC_YEAR}{sfx}.nc" if sfx
            else f"cerra_dm_{name}_{STATIC_YEAR}{REG}.nc")
    with xr.open_dataset(BASE / name / file) as ds:
        want = STATIC_VARS.get(name)
        if want in ds.data_vars:
            da = ds[want]
        else:
            grid_vars = [v for v in ds.data_vars
                         if {"lat", "lon"} <= set(ds[v].dims)]
            if not grid_vars:
                raise ValueError(f"no (lat, lon) variable in {file}: {list(ds.data_vars)}")
            da = ds[grid_vars[0]]
        if "time" in da.dims:
            da = da.isel(time=0, drop=True)
        return da.load().rename(var_file)

def load_orog_hr(var_file="orog"):
    """HR orography static for the current REG: the land-masked suffix first,
    then the unmasked one (direct-route ger16/ger32 statics may exist only as
    ..._remapcon_d01_<reg>_01deg.nc, without _land_thr0.5)."""
    tried = []
    for sfx in (STATIC_ADD_SFX, "_remapcon"):
        path = f"{sfx_d01(sfx)}{REG}{HIGH_RES}"
        tried.append(f"cerra_dm_orography_{STATIC_YEAR}{path}.nc")
        try:
            return load_static(var_file, "orography", sfx=path)
        except (FileNotFoundError, OSError):
            continue
    raise FileNotFoundError("no HR orography static for "
                            f"REG={REG}: tried {tried}")


def build_steady_mask(var_file, lat, lon):
    """Steady mask (time-independent, lat/lon): 1 where land (lsm >= THRESHOLD),
    inside/touching the Germany border and orog <= OROG_MAX_M, else 0."""
    lsm = load_static(var_file, "land_sea_mask")
    check_same_grid(lsm, xr.DataArray(np.zeros((lat.size, lon.size)),
                                      coords={"lat": lat, "lon": lon},
                                      dims=("lat", "lon")), "lsm vs HR data")
    lsm_binary = lsm.where(lsm >= THRESHOLD, 0)
    steady = lsm_binary.where(lsm_binary < THRESHOLD, 1)
    steady = steady.where(germany_polygon_mask(steady.lat.values,
                                               steady.lon.values), 0)
    orog = load_static("orog", "orography")
    check_same_grid(orog, steady, "orography vs lsm")
    steady = steady.where(orog <= OROG_MAX_M, 0)
    return steady


def open_var(var, var_file, year, suffix=""):
    """Open a {var}/ product file: cerra_dm_{var}_{REG}{year}{suffix}.nc
    (suffix e.g. '_2deg' for the coarse file)."""
    with xr.open_dataset(BASE / var / f"cerra_dm_{var}_{REG}{year}{suffix}.nc") as ds:
        return ds[var_file].load()


def normalize_lon(da):
    """lon in [-180, 180), ascending lon"""
    da["lon"] = np.where(da.lon > 180, da.lon - 360, da.lon)
    return da.isel(lon=np.argsort(da.lon.values))


# =========================================================
# Pipeline 1: single input (coarse value at the coarse cell centers only)
# =========================================================
def run_single(var, var_file, year):
    # ---- high resolution data ----
    original_data = open_var(var, var_file, year)
    if original_data.time.size > 365:
        print("Days corrupt", var, year, original_data.time.size)

    # ---- low resolution data ----
    coarse_data = normalize_lon(open_var(var, var_file, year, suffix=f"_{COARSE_RES}"))

    # ---- coarse cell centers on the HR grid (nearest HR cell per coarse center)
    lat_hr, lon_hr = original_data.lat.values, original_data.lon.values
    dlat = abs(lat_hr[1] - lat_hr[0])
    dlon = abs(lon_hr[1] - lon_hr[0])
    ilat = nearest_idx(lat_hr, coarse_data.lat.values)
    ilon = nearest_idx(lon_hr, coarse_data.lon.values)
    lat_valid = np.abs(lat_hr[ilat] - coarse_data.lat.values) < dlat / 2 + 1e-6
    lon_valid = np.abs(lon_hr[ilon] - coarse_data.lon.values) < dlon / 2 + 1e-6
    coarse_valid = coarse_data.isel(lat=np.where(lat_valid)[0],
                                    lon=np.where(lon_valid)[0])

    # ---- masked data: coarse values at the centers, 0 elsewhere, ocean NaN ----
    masked_data = original_data.copy()
    masked_data[:] = 0
    masked_data = masked_data.where(~np.isnan(original_data), other=np.nan)
    masked_data.values[:, ilat[:, None], ilon[None, :]] = coarse_valid.values

    # ---- mask file: 1 only where coarse values are ----
    mask = xr.where((masked_data != 0) & (~np.isnan(masked_data)), 1, 0)
    steady_mask = (~np.isnan(original_data)).astype(int)
    mask = mask * steady_mask
    (BASE / "mask").mkdir(parents=True, exist_ok=True)
    mask.to_netcdf(BASE / "mask" / f"cerra_dm_{var}_{REG}{year}_mask.nc")

    # ---- steady mask file: land + Germany border + elevation ----
    steady_mask = build_steady_mask(var_file, original_data.lat.values,
                                    original_data.lon.values)
    steady_mask = to_time(steady_mask, original_data).rename(var_file)
    steady_mask.to_netcdf(BASE / "mask" / f"cerra_dm_{var}{year}_{REG}_steady_mask.nc")

    # ---- use HR values where not used for infilling; ocean NaN -> 0 ----
    masked_data = xr.where(masked_data == 0, original_data, masked_data)
    masked_data = xr.where(np.isnan(original_data), 0, masked_data)
    masked_data.to_netcdf(
        BASE / var / f"cerra_dm_{var}_{REG}{year}_lowres_values_in_highres_grid{COARSE_RES}.nc")

    print(f"single: var {var} year {year} done")
    return original_data, coarse_data, masked_data, mask, steady_mask


_FILLED_STEADY = {}   # var -> 2-D steady mask (written once per var)


def open_filled_hr(var, var_file, year):
    var_path = "uv" if var in ("u", "v") else var
    file = f"cerra_dm_{var}_{year}{ADD_SFX}{REG}{HIGH_RES}.nc"
    with xr.open_dataset(BASE / var_path / file) as ds:
        return ds[var_file].load()


def ensure_filled_steady(var, var_file, year, original_data=None):
    """2-D filled steady masks of var (STEADY_REGIONS: land in Germany and/or
    all land of the box, each with orog <= OROG_MAX_M), built from the HR
    orography and written once per var. The file names have no year, so they
    are not rebuilt for every year. Returns the default ("") mask."""
    if var in _FILLED_STEADY:
        return _FILLED_STEADY[var]
    if original_data is None:
        original_data = open_filled_hr(var, var_file, year)
    has_data = original_data.notnull().any(dim="time").astype("int8")
    if STEADY_LAND_FROM_LSM:
        lsm = load_static("lsm", "land_sea_mask",
                          sfx=f"{sfx_d01(STEADY_LSM_SFX)}{REG}{HIGH_RES}")
        check_same_grid(lsm, has_data, "HR land-sea mask vs HR data")
        # land by the mask, and only where the target exists (a land-masked target
        # with a slightly different coast must not put missing cells in the loss)
        land2d = ((lsm >= THRESHOLD) & (has_data == 1)).astype("int8")
    else:
        land2d = has_data
    orog = None
    for ovar, oname, osfx in STEADY_OROG:
        try:
            orog = load_static(ovar, oname, sfx=f"{sfx_d01(osfx)}{REG}{HIGH_RES}")
            break
        except (FileNotFoundError, OSError):
            continue
    if orog is None:
        raise FileNotFoundError("no orography for the elevation cut of the steady mask "
                                f"(tried {[o[1] for o in STEADY_OROG]})")
    check_same_grid(orog, land2d, "HR orography vs HR data")
    # NaN orography (sea of a land-masked file) compares False -> 0
    land2d = land2d.where(orog <= OROG_MAX_M, 0)
    (BASE / "mask").mkdir(parents=True, exist_ok=True)
    default = None
    for sfx, region in STEADY_REGIONS.items():
        steady2d = land2d
        if isinstance(region, (tuple, list)):
            lon0, lon1, lat0, lat1 = region
            inside = ((land2d.lon >= lon0) & (land2d.lon <= lon1)
                      & (land2d.lat >= lat0) & (land2d.lat <= lat1))
            if not bool(inside.any()):
                print(f"WARNING: steady region {sfx} {region} lies outside the {REG} box "
                      "-- skipped")
                continue
            steady2d = steady2d.where(inside, 0)
        elif region:
            steady2d = steady2d.where(germany_polygon_mask(land2d.lat.values,
                                                           land2d.lon.values), 0)
        steady2d = steady2d.astype("int8").load()
        to_time(steady2d, original_data).rename(var_file).to_netcdf(
            BASE / "mask" / f"cerra_dm_{var}{REG}{sfx}_steady_mask{HIGH_RES}.nc",
            encoding={var_file: MASK_ENC})
        if sfx == "" or default is None:
            default = steady2d
    _FILLED_STEADY[var] = default
    return default


# =========================================================
# Pipeline 2: filled (blocky: all HR cells of a coarse cell get the coarse value)
# =========================================================
def run_filled(var, var_file, year):
    var_path = "uv" if var in ("u", "v") else var
    path = BASE / var_path

    # ---- high resolution data ----
    original_data = open_filled_hr(var, var_file, year)
    if original_data.time.size > 2920:
        print("Days corrupt", var, year, original_data.time.size)

    # ---- low resolution data ----
    file = f"cerra_dm_{var}_{year}{ADD_SFX}{REG}{COARSE_RES}.nc"
    with xr.open_dataset(path / file) as ds:
        coarse_data = normalize_lon(ds[var_file].load())
    assert coarse_data.time.size == original_data.time.size, \
        f"time mismatch {var} {year}"

    # ---- block fill: every HR cell of a coarse cell gets the coarse value ----
    masked_data = original_data.copy()
    masked_data[:] = block_fill(coarse_data, original_data.lat.values,
                                original_data.lon.values)
    masked_data = masked_data.where(~np.isnan(original_data), other=np.nan)

    # ---- filled mask file: 1 everywhere, same time dim as the data ----
    # (MASK_FROM_DATA vars: 0 where the product is missing, e.g. over sea)
    if var in MASK_FROM_DATA:
        mask = data_mask(original_data, var_file).astype("float32")
    else:
        mask = xr.ones_like(original_data, dtype="float32").rename(var_file)
    assert mask.sizes["time"] == original_data.time.size
    (BASE / "mask").mkdir(parents=True, exist_ok=True)
    mask.to_netcdf(BASE / "mask" / f"cerra_dm_{var}_{year}{REG}_filled_mask{HIGH_RES}.nc",
                   encoding={var_file: MASK_ENC})

    # ---- steady mask (year-independent, written once per var) ----
    steady = to_time(ensure_filled_steady(var, var_file, year, original_data),
                     original_data).rename(var_file)

    # ---- ocean NaN -> 0, save blocky lowres-on-highres ----
    masked_data = xr.where(np.isnan(masked_data), 0, masked_data)
    masked_data.to_netcdf(
        BASE / var / (f"cerra_dm_{var}_{year}{REG}_lowres_values{COARSE_RES}"
                      f"_filled_highres_grid{HIGH_RES}.nc"))

    print(f"filled: var {var} year {year} done")
    return original_data, coarse_data, masked_data, mask, steady


# =========================================================
# Masks only (MODE = "masks")
# =========================================================
def write_ones_mask(template, name, path):
    """all-ones int8 mask on the grid and time axis of template"""
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.ones_like(template, dtype="int8").rename(name).to_netcdf(
        path, encoding={name: MASK_ENC})
    return path


def run_masks(var, var_file, year):
    """filled mask (0.1 and/or 2 deg) and steady masks of one CERRA (var, year)"""
    var_path = "uv" if var in ("u", "v") else var
    written = []
    if "high" in MASK_GRIDS:
        original_data = open_filled_hr(var, var_file, year)
        out = BASE / "mask" / f"cerra_dm_{var}_{year}{REG}_filled_mask{HIGH_RES}.nc"
        if var in MASK_FROM_DATA:
            out.parent.mkdir(parents=True, exist_ok=True)
            data_mask(original_data, var_file).to_netcdf(
                out, encoding={var_file: MASK_ENC})
            written.append(out)
        else:
            written.append(write_ones_mask(original_data, var_file, out))
        ensure_filled_steady(var, var_file, year, original_data)   # once per var
        del original_data
    if "coarse" in MASK_GRIDS:
        coarse_file = BASE / var_path / f"cerra_dm_{var}_{year}{ADD_SFX}{REG}{COARSE_RES}.nc"
        if coarse_file.exists():
            with xr.open_dataset(coarse_file) as ds:
                coarse = ds[var_file].load()
            out = BASE / "mask" / f"cerra_dm_{var}_{year}{REG}_filled_mask{COARSE_RES}.nc"
            if var in MASK_FROM_DATA:
                out.parent.mkdir(parents=True, exist_ok=True)
                data_mask(coarse, var_file).to_netcdf(out, encoding={var_file: MASK_ENC})
                written.append(out)
            else:
                written.append(write_ones_mask(
                    coarse, var_file, out))
        else:   # static fields have no coarse product: nothing to mask there
            print(f"masks: no coarse file {coarse_file.name}, 2 deg mask skipped")
    print(f"masks: var {var} year {year} done ({', '.join(p.name for p in written)})")


def run_masks_era5(var, year):
    """all-ones masks of one ERA5 input (var, year): on the 0.1 deg grid of the
    region (filled runs) and/or on its own 2 deg grid (native runs)"""
    e, short = era5_spec(var)
    src = era5_source_file(var, year)
    with xr.open_dataset(src) as ds:
        want = e.get("name", e["var"])
        name = want if want in ds.data_vars else next(
            v for v in ds.data_vars if {"lat", "lon"} <= set(ds[v].dims))
        coarse = ds[name].load()
    if "lev" in coarse.dims or "plev" in coarse.dims:
        coarse = coarse.squeeze(drop=True)
    written = []
    if "high" in MASK_GRIDS:
        hr = load_orog_hr()
        written.append(write_ones_mask(
            to_time(hr, coarse), short,
            BASE / "mask" / f"era5_dm_{var}_{year}{REG}_filled_mask{HIGH_RES}.nc"))
    if "coarse" in MASK_GRIDS:
        written.append(write_ones_mask(
            coarse, short,
            BASE / "mask" / f"era5_dm_{var}_{year}{REG}_filled_mask{COARSE_RES}.nc"))
    print(f"masks ERA5: var {var} year {year} done ({', '.join(p.name for p in written)})")


# =========================================================
# Pipeline 3: ERA5 inputs (ERA5_VARS), filled like pipeline 2
# =========================================================
_ERA5_SPECS = None


def era5_spec(var):
    """era5 source of var from climatereconstructionai/variables.py (loaded by
    path, no torch import): dict(var, level, tag)."""
    global _ERA5_SPECS
    if _ERA5_SPECS is None:
        import importlib.util
        try:
            root = Path(__file__).resolve().parents[1]
        except NameError:                  # notebook: run from notebooks/
            root = Path.cwd().parent
        spec = importlib.util.spec_from_file_location(
            "crai_variables", root / "climatereconstructionai" / "variables.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ERA5_SPECS = {k: mod.era5_source(k) for k in mod.VARIABLES}
        _ERA5_SPECS["_short"] = {k: v["short"] for k, v in mod.VARIABLES.items()}
    e = _ERA5_SPECS.get(var)
    if not e:
        raise ValueError(f"{var} has no era5 source in climatereconstructionai/variables.py")
    return e, _ERA5_SPECS["_short"][var]


def era5_source_file(var, year):
    e, _ = era5_spec(var)
    # level in hPa in variables.py, in Pa in the pre_process_era5.py file names
    lev = f"_lev{int(e['level']) * 100}" if e.get("level") else ""
    return (ERA5_BASE / e["var"]
            / f"era5_{e.get('prefix', 'dm')}_{e['var']}{lev}_{year}_{e['tag']}{REG}{COARSE_RES}.nc")


def run_filled_era5(var, year):
    """ERA5 2 deg product -> blocky values on the HR grid of the region (the
    grid of the static HR orography), variable renamed to the short name;
    all-ones filled mask. No land masking: ERA5 inputs are upper-air fields."""
    e, short = era5_spec(var)
    src = era5_source_file(var, year)
    with xr.open_dataset(src) as ds:
        want = e.get("name", e["var"])
        name = want if want in ds.data_vars else next(
            v for v in ds.data_vars if {"lat", "lon"} <= set(ds[v].dims))
        coarse_data = normalize_lon(ds[name].load())
    if "lev" in coarse_data.dims or "plev" in coarse_data.dims:
        coarse_data = coarse_data.squeeze(drop=True)
    if coarse_data.time.size != 365:
        print(f"WARNING: {src.name} has {coarse_data.time.size} days "
              "(CERRA products: 365, Feb 29 removed)")

    hr = load_orog_hr()
    lat_hr, lon_hr = hr.lat.values, hr.lon.values
    filled = block_fill(coarse_data, lat_hr, lon_hr)
    filled = np.where(np.isnan(filled), 0, filled).astype("float32")
    out = xr.DataArray(filled, dims=("time", "lat", "lon"),
                       coords={"time": coarse_data.time, "lat": hr.lat, "lon": hr.lon},
                       name=short, attrs=dict(coarse_data.attrs))
    out.attrs["source"] = f"ERA5 {src.name}, block-filled by 2a_grid_change_cerra_ger.py"

    (BASE / var).mkdir(parents=True, exist_ok=True)
    (BASE / "mask").mkdir(parents=True, exist_ok=True)
    xr.ones_like(out, dtype="float32").rename(short).to_netcdf(
        BASE / "mask" / f"era5_dm_{var}_{year}{REG}_filled_mask{HIGH_RES}.nc",
        encoding={short: MASK_ENC})
    out.to_netcdf(BASE / var / (f"era5_dm_{var}_{year}{REG}_lowres_values{COARSE_RES}"
                                f"_filled_highres_grid{HIGH_RES}.nc"))
    print(f"filled ERA5: var {var} year {year} done ({src.name})")


def _run_era5_in_child(var, year):
    target = run_masks_era5 if MODE == "masks" else run_filled_era5
    p = mp.get_context("fork").Process(target=target, args=(var, year))
    p.start()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError(f"ERA5 {var} {year} failed (exit code {p.exitcode})")


def run_all_era5():
    """filled ERA5 inputs of every variable in ERA5_VARS for its years"""
    if MODE not in ("filled", "both", "masks"):
        return
    for var in ERA5_VARS:
        era5_spec(var)                        # fail early on an unknown variable
        for year in years_for(var):
            if ISOLATE:
                _run_era5_in_child(var, year)
            elif MODE == "masks":
                run_masks_era5(var, year)
            else:
                run_filled_era5(var, year)
            free_memory()


# =========================================================
# Optional quick-look plots
# =========================================================
def plot_quicklook(original_data, masked_data, mask, steady_mask, var, year):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(25, 6))
    plt.rcParams.update({"font.size": 12})
    original_data.isel(time=0).plot(ax=axes[0]); axes[0].set_title("HR original")
    masked_data.isel(time=0).plot(ax=axes[1]); axes[1].set_title("masked (coarse on HR grid)")
    mask.isel(time=0).plot(ax=axes[2]); axes[2].set_title("mask")
    steady_mask.isel(time=0).plot(ax=axes[3]); axes[3].set_title("steady mask")
    fig.suptitle(f"{var} {year}")
    out = Path("2a_quicklook") / f"{var}_{year}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"plot written to {out}")


# =========================================================
# Driver
# =========================================================
def run_year(var, var_file, year):
    """single and/or filled pipeline for one (var, year); returns the results
    of the last pipeline run (for the quick-look plots)"""
    results = None
    if MODE in ("single", "both"):
        results = run_single(var, var_file, year)
    if MODE in ("filled", "both"):
        results = run_filled(var, var_file, year)
    if MODE == "masks":
        run_masks(var, var_file, year)
    return results


def _run_in_child(var, var_file, year):
    """run one (var, year) in a forked process; raises if it failed.
    fork (not spawn): the child sees the settings changed in the notebook."""
    p = mp.get_context("fork").Process(target=run_year, args=(var, var_file, year))
    p.start()
    p.join()
    if p.exitcode != 0:
        why = ("killed by SIGKILL -- most likely out of memory"
               if p.exitcode == -9 else f"exit code {p.exitcode}")
        raise RuntimeError(f"{var} {year} failed: {why}")


def run_all(keep_last=True):
    """process every variable in VAR_NAMES for its years (years_for).
    keep_last=True: the very last (var, year) runs in this process and its
    results are returned for plotting; everything else follows ISOLATE."""
    global ADD_SFX
    default_sfx = ADD_SFX
    tasks = [(v, vf, y) for v, vf in VAR_NAMES.items() for y in years_for(v)]
    last = None
    try:
        for i, task in enumerate(tasks):
            last = _run_task(i, task, len(tasks), keep_last, default_sfx) or last
    finally:
        ADD_SFX = default_sfx
    return last


def _run_task(i, task, n_tasks, keep_last, default_sfx):
    global ADD_SFX
    var, var_file, year = task
    ADD_SFX = sfx_d01(ADD_SFX_VAR.get(var, default_sfx))
    is_last = i == n_tasks - 1
    if MODE in ("filled", "both") or (MODE == "masks" and "high" in MASK_GRIDS):
        # built in the parent so forked children inherit it (written once)
        ensure_filled_steady(var, var_file, year)
    last = None
    if ISOLATE and not (keep_last and is_last):
        _run_in_child(var, var_file, year)
    else:
        res = run_year(var, var_file, year)
        if keep_last and is_last:
            last = (var, year, res)
        del res
    free_memory()
    return last


# =========================================================
# Main
# =========================================================
def main():
    run_all_era5()
    last = run_all(keep_last=PLOT)
    if PLOT and last is not None and last[2] is not None:
        var, year, (original_data, _, masked_data, mask, steady_mask) = last
        plot_quicklook(original_data, masked_data, mask, steady_mask, var, year)


if __name__ == "__main__":
    main()
