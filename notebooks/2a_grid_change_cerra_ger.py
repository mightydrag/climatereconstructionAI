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
           the steady masks mask/cerra_dm_{var}{reg}[_<region>]_steady_mask{high_res}.nc
           (STEADY_REGIONS)
           and mask/era5_dm_{var}_{year}{reg}_filled_mask{high_res}.nc -- targets,
           static fields (orography: YEARS = 2005) and the inputs of the filled runs
  "coarse" (2 deg, COARSE_RES): mask/cerra_dm_{var}_{year}{reg}_filled_mask{coarse_res}.nc
           and mask/era5_dm_{var}_{year}{reg}_filled_mask{coarse_res}.nc -- the inputs
           of the native / asymmetric runs (input_grid="native")
The filled masks are all ones on the grid and time axis of the product; the
steady masks carry the land / Germany / elevation selection.

Edit the SETTINGS block below, then run:

    python3 notebooks/2a_grid_change_cerra_ger.py
"""

import argparse
import ctypes
import gc
import importlib.util
import multiprocessing as mp
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr

# =========================================================
# SETTINGS (command-line options override them)
# =========================================================
EXPERIMENTS = ["*-ger16-*", "*-ger32-*"]  # experiment names / wildcards of the config
MODE = "masks"                  # "masks" or "filled" (masks + blocky 0.1 deg inputs)
VARS = None                     # None: all variables; e.g. ["tp"]: only tp's files
SPLITS = ("train", "val", "test")
OVERWRITE = False               # False: skip files that exist
DRY_RUN = False                 # only list what would be written
ISOLATE = True                  # each file in a forked child (memory back to the OS)
GER_SHAPEFILE = None            # None: Natural Earth admin-0 via cartopy

# int8 1 / 0, compressed
MASK_ENC = {"dtype": "int8", "_FillValue": None, "zlib": True, "complevel": 4}
DATA_ENC = {"dtype": "float32", "zlib": True, "complevel": 4}

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


# =========================================================
# experiment config + variable table
# =========================================================
def load_config(path=HERE / "cerra_experiment_config.py"):
    """cerra_experiment_config.py as a module (its main() does not run)."""
    argv, sys.argv = sys.argv, [str(path)]       # it reads selections from argv
    try:
        spec = importlib.util.spec_from_file_location("cerra_experiment_config", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


C = None    # the config module (loaded in main)
V = None    # climatereconstructionai/variables.py (C._VARTAB)


# =========================================================
# tasks
# =========================================================
@dataclass
class Task:
    out: str                    # file to write
    kind: str                   # mask | steady | filled
    short: str                  # variable name in the written file
    src: str                    # data file the output is derived from
    grid: str = None            # 0.1 deg file whose grid the output takes (block fill)
    coarse: str = None          # filled: 2 deg product
    region: str = None          # steady: STEADY_REGIONS name
    lsm: str = None             # steady: land-sea mask file
    keep_nan_of_src: bool = True   # filled: NaN where src (0.1 deg) has none
    names: tuple = ()           # variable names to look for in the source files
    origin: list = field(default_factory=list)   # experiments that need it


def _file(tpl, ctx, cfg, var, **kw):
    """C.fmt_tpl with var's own processing tag"""
    return C.fmt_tpl(tpl, ctx, cfg, var=var, **kw)


def src_path(path, var):
    """Preprocessing products of var live in V.src_folder(var) (u, v: uv/)."""
    folder = V.src_folder(var)
    if folder == var:
        return path
    return path.replace(f"/{var}/", f"/{folder}/", 1)


def cfg_with_tag(cfg, var):
    """cfg whose other_vars also hold var's own tag (variables.py other, and
    other_filled for statics on the new boxes) -- for files of variables that
    are not part of the experiment (land-sea mask of the steady masks)."""
    ov = dict(cfg.get("other_vars") or {})
    entry = V.VARIABLES.get(var, {})
    if var not in ov:
        if cfg.get("box") in C.NEW_BOXES and entry.get("other_filled"):
            ov[var] = entry["other_filled"]
        elif "other" in entry:
            ov[var] = entry["other"]
    return dict(cfg, other_vars=ov)


def cfg_input_tag(cfg, var):
    """cfg whose tag of var is its predictor tag (variables.py input_other),
    unless the experiment overrides it: the products a filled input is built from."""
    io = V.VARIABLES.get(var, {}).get("input_other")
    if not io or var in (cfg.get("other_vars") or {}):
        return cfg
    return dict(cfg, other_vars={**(cfg.get("other_vars") or {}), var: io})


def experiment_tasks(key, cfg, years):
    ctx = C.cfg_context(cfg)
    short = C.var_names
    targets = C.cfg_targets(cfg, key)
    tasks = []

    def hr_file(var, year):          # 0.1 deg product (target template, var's tag)
        return src_path(_file(C.NC_TPL["target"], ctx, cfg, var, year=year), var)

    for year in years:
        grid = hr_file(targets[0], year)     # the 0.1 deg grid of the experiment
        for t in targets:
            tasks.append(Task(_file(C.NC_TPL["mask"], ctx, cfg, t, year=year), "mask",
                              short[t], hr_file(t, year)))
        for var in cfg["input_vars"]:
            mask = C.input_mask_file(ctx, cfg, var, year)
            if C.era5_spec(var):
                src = C.era5_source_file(ctx, var, year)
                if C.is_native(cfg):
                    tasks.append(Task(mask, "mask", short[var],
                                      C.input_file(ctx, cfg, var, year)))
                else:
                    tasks.append(Task(mask, "mask", short[var], src, grid=grid))
                    tasks.append(Task(C.input_file(ctx, cfg, var, year), "filled",
                                      short[var], src, grid=grid, coarse=src,
                                      keep_nan_of_src=False))
            elif C.is_native(cfg):
                # the model reads the nearest-filled 2 deg file (make_native_inputs_*.sh)
                tasks.append(Task(mask, "mask", short[var], C.input_file(ctx, cfg, var, year)))
            else:
                ci = cfg_input_tag(cfg, var)
                hr = src_path(_file(C.NC_TPL["target"], ctx, ci, var, year=year), var)
                coarse = src_path(_file(C.NC_TPL["target"], ctx, ci, var, year=year,
                                        high_res_sfx=C.res_sfx), var)
                tasks.append(Task(mask, "mask", short[var], hr))
                tasks.append(Task(C.input_file(ctx, cfg, var, year), "filled", short[var],
                                  hr, grid=hr, coarse=coarse))
    # statics: one file of STATIC_YEAR
    for var in cfg.get("static_vars", []):
        tasks.append(Task(_file(C.NC_TPL["mask_static"], ctx, cfg, var), "mask", short[var],
                          src_path(_file(C.NC_TPL["static"], ctx, cfg, var), var)))
    # steady masks: only from the CERRA fields of variables.py (statics, tp, t2m,
    # t2max, t2min, rzwc: steady_keys()), for the box and region of the experiment;
    # a target without its own (dewpoint, tp_startday, ...) gets the mask of its
    # steady_from field under its own name
    region = cfg.get("steady_region", "")
    cl = cfg_with_tag(cfg, "land_sea_mask")
    lsm = _file(C.NC_TPL["static"], ctx, cl, "land_sea_mask")

    def steady_src(var):
        cv = cfg_with_tag(cfg, var)
        if V.is_static(var):
            return src_path(_file(C.NC_TPL["static"], ctx, cv, var), var)
        return src_path(_file(C.NC_TPL["target"], ctx, cv, var, year=years[0]), var)

    for var in V.steady_keys():
        tasks.append(Task(C.steady_mask_file(var, ctx, cfg), "steady", short[var],
                          steady_src(var), region=region, lsm=lsm))
    for t in targets:
        base = V.steady_base(t)
        if base != t:
            tasks.append(Task(C.steady_mask_file(t, ctx, cfg), "steady", short[t],
                              steady_src(base), region=region, lsm=lsm))
    for tk in tasks:
        tk.origin.append(key)
        var = V.key_of(tk.short)
        e = C.era5_spec(var)
        tk.names = (tk.short,) + ((e["name"],) if e else ())
    return tasks


def task_var(tk):
    """variables.py key of a task's variable"""
    return V.key_of(tk.short)


def check_vars(variables):
    """variables.py keys (ERA5 twins also by their CERRA key); ValueError otherwise."""
    unknown = [v for v in variables if v not in V.VARIABLES]
    if unknown:
        raise ValueError(f"unknown variable(s) {unknown}: keys of "
                         "climatereconstructionai/variables.py, e.g. tp, t2m, rzwc, orography")
    return set(variables)


def wanted(tk, variables):
    if not variables:
        return True
    key = task_var(tk)
    return key in variables or (key.endswith("_era5") and key[:-5] in variables)


def collect_tasks(patterns, mode, splits, variables=None):
    configs = C.resolve_selection(list(patterns))
    years = C._years(*splits)
    variables = check_vars(variables) if variables else None
    merged, conflicts = {}, []
    for key, cfg in configs.items():
        for tk in experiment_tasks(key, cfg, years):
            if tk.kind == "filled" and mode != "filled":
                continue
            if not wanted(tk, variables):
                continue
            old = merged.get(tk.out)
            if old is None:
                merged[tk.out] = tk
                continue
            old.origin.extend(tk.origin)
            same = (old.src, old.region, old.coarse) == (tk.src, tk.region, tk.coarse)
            if not same:
                conflicts.append((tk.out, old, tk))
    for out, a, b in conflicts:
        print(f"WARNING: {Path(out).name} is derived from different data in "
              f"{a.origin[0]} ({Path(a.src).name}) and {b.origin[-1]} ({Path(b.src).name}); "
              "the first one is used")
    return list(merged.values()), configs


# =========================================================
# reading / writing
# =========================================================
def read_field(path, prefer=()):
    """(time, lat, lon) data variable of a file: one of the preferred names,
    else the first variable on lat/lon (bounds, crs ... are skipped)."""
    with xr.open_dataset(path) as ds:
        name = next((n for n in prefer if n in ds.data_vars), None)
        if name is None:
            name = next((v for v in ds.data_vars
                         if {"lat", "lon"} <= set(ds[v].dims)), None)
        if name is None:
            raise ValueError(f"no (lat, lon) variable in {path}: {list(ds.data_vars)}")
        da = ds[name].load()
    da = da.squeeze([d for d in da.dims if d not in ("time", "lat", "lon") and da.sizes[d] == 1])
    if "time" not in da.dims:
        da = da.expand_dims(time=1)
    return da.transpose("time", "lat", "lon")


def clean(da, name):
    """Only time/lat/lon, no bounds references (CRAI cannot read bnds)."""
    da = da.rename(name).reset_coords(drop=True)
    for c in da.coords:
        da[c].attrs.pop("bounds", None)
    return da


def write(da, path, enc):
    """Atomic write: temporary file, then rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    da.to_netcdf(tmp, encoding={da.name: enc})
    os.replace(tmp, path)


def ones_or_zeros(valid):
    """1 where valid, 0 elsewhere"""
    return valid.astype("int8")


def normalize_lon(da):
    """lon in [-180, 180), ascending"""
    lon = np.where(da.lon > 180, da.lon - 360, da.lon)
    da = da.assign_coords(lon=lon)
    return da.isel(lon=np.argsort(da.lon.values))


def nearest_idx(grid_vals, target_vals):
    return np.abs(np.asarray(grid_vals, dtype="f8")[:, None]
                  - np.asarray(target_vals, dtype="f8")[None, :]).argmin(axis=0)


def block_fill(coarse, lat_hr, lon_hr):
    """Every 0.1 deg cell gets the value of the 2 deg cell it lies in (nearest
    centre within half a coarse cell), NaN outside all coarse cells."""
    coarse = normalize_lon(coarse)
    clat, clon = coarse.lat.values, coarse.lon.values
    dlat, dlon = abs(clat[1] - clat[0]), abs(clon[1] - clon[0])
    ilat, ilon = nearest_idx(clat, lat_hr), nearest_idx(clon, lon_hr)
    inside = ((np.abs(clat[ilat] - lat_hr) <= dlat / 2 + 1e-6)[:, None]
              & (np.abs(clon[ilon] - lon_hr) <= dlon / 2 + 1e-6)[None, :])
    vals = coarse.values[:, ilat[:, None], ilon[None, :]].astype("float32")
    return np.where(inside[None], vals, np.float32(np.nan))


def check_same_grid(a, b, what):
    for d in ("lat", "lon"):
        if a.sizes[d] != b.sizes[d] or not np.allclose(a[d].values, b[d].values, atol=1e-4):
            raise ValueError(f"grid mismatch {what}: '{d}' differs")


# ---- Germany border ----
_GER = {}


def germany_mask(lat, lon):
    """True for cells whose centre lies inside the German border or whose
    corners touch it."""
    key = (lat.tobytes(), lon.tobytes())
    if key in _GER:
        return _GER[key]
    import shapely
    import shapely.ops
    from cartopy.io import shapereader
    shp = GER_SHAPEFILE or shapereader.natural_earth(
        resolution="10m", category="cultural", name="admin_0_countries")
    geoms = [r.geometry for r in shapereader.Reader(shp).records()
             if "Germany" in (r.attributes.get("ADMIN"), r.attributes.get("NAME"),
                              r.attributes.get("NAME_EN"))]
    if not geoms:
        raise ValueError(f"Germany not found in {shp}")
    geom = shapely.ops.unary_union(geoms)
    if hasattr(shapely, "contains_xy"):
        contains = shapely.contains_xy
    else:
        from shapely import vectorized
        contains = vectorized.contains
    lon2d, lat2d = np.meshgrid(lon, lat)
    inside = contains(geom, lon2d, lat2d)
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    for dy, dx in ((-dlat / 2, -dlon / 2), (-dlat / 2, dlon / 2),
                   (dlat / 2, -dlon / 2), (dlat / 2, dlon / 2)):
        inside |= contains(geom, lon2d + dx, lat2d + dy)
    _GER[key] = inside
    return inside


def region_cells(region, data2d, lsm2d=None):
    """Boolean (lat, lon) cells of a steady region (variables.py STEADY_REGIONS)."""
    r = V.steady_region(region)
    lat, lon = data2d.lat.values, data2d.lon.values
    keep = np.ones(data2d.shape, dtype=bool)
    if r.get("land"):
        keep &= np.nan_to_num(lsm2d.values, nan=0.0) >= V.LAND_THRESHOLD
    if r.get("box"):
        lon0, lon1, lat0, lat1 = r["box"]
        keep &= (((lat >= lat0) & (lat <= lat1))[:, None]
                 & ((lon >= lon0) & (lon <= lon1))[None, :])
    if r.get("germany"):
        keep &= germany_mask(lat, lon)
    return keep


# =========================================================
# the three kinds of output
# =========================================================
def make_mask(tk):
    data = read_field(tk.src, prefer=tk.names)
    if tk.grid:      # 2 deg source, mask on the 0.1 deg grid of the experiment
        hr = read_field(tk.grid)
        vals = block_fill(data, hr.lat.values, hr.lon.values)
        data = xr.DataArray(vals, dims=("time", "lat", "lon"),
                            coords={"time": data.time, "lat": hr.lat, "lon": hr.lon})
    return clean(ones_or_zeros(data.notnull()), tk.short)


def make_steady(tk):
    data = read_field(tk.src)
    has_data = data.notnull().any("time")
    lsm2d = None
    if V.steady_region(tk.region).get("land"):
        lsm2d = read_field(tk.lsm, prefer=(V.VARIABLES["land_sea_mask"]["short"],)).isel(time=0)
        check_same_grid(lsm2d, has_data, f"land-sea mask {Path(tk.lsm).name} vs target")
    keep = has_data.values & region_cells(tk.region, has_data, lsm2d)
    if not keep.any():
        raise ValueError(f"steady region {tk.region!r} has no cell with data on "
                         f"{Path(tk.src).name}")
    steady = ones_or_zeros(xr.DataArray(keep, dims=("lat", "lon"),
                                      coords={"lat": has_data.lat, "lon": has_data.lon}))
    # on the time axis of the target (as the former steady masks)
    steady = steady.expand_dims(time=data.time).transpose("time", "lat", "lon")
    return clean(steady, tk.short)


def make_filled(tk):
    coarse = read_field(tk.coarse, prefer=tk.names)
    hr = read_field(tk.grid)
    if tk.keep_nan_of_src and coarse.sizes["time"] != hr.sizes["time"]:
        raise ValueError(f"time mismatch {Path(tk.coarse).name} vs {Path(tk.grid).name}")
    vals = block_fill(coarse, hr.lat.values, hr.lon.values)
    if tk.keep_nan_of_src:
        vals = np.where(np.isnan(hr.values), np.float32(np.nan), vals)
    out = xr.DataArray(vals, dims=("time", "lat", "lon"),
                       coords={"time": coarse.time, "lat": hr.lat, "lon": hr.lon},
                       attrs=dict(coarse.attrs))
    out.attrs["source"] = f"{Path(tk.coarse).name}, block-filled by 2a_grid_change_cerra_ger.py"
    return clean(out, tk.short)


MAKERS = {"mask": (make_mask, MASK_ENC), "steady": (make_steady, MASK_ENC),
          "filled": (make_filled, DATA_ENC)}


def run_task(tk):
    maker, enc = MAKERS[tk.kind]
    write(maker(tk), tk.out, enc)


# =========================================================
# driver
# =========================================================
def free_memory():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def _in_child(tk):
    p = mp.get_context("fork").Process(target=run_task, args=(tk,))
    p.start()
    p.join()
    if p.exitcode != 0:
        why = ("killed by SIGKILL -- most likely out of memory"
               if p.exitcode == -9 else f"exit code {p.exitcode}")
        raise RuntimeError(f"{Path(tk.out).name}: {why}")


def needed_inputs(tk):
    return [f for f in (tk.src, tk.grid, tk.coarse, tk.lsm) if f]


def run(patterns, mode=MODE, splits=SPLITS, overwrite=OVERWRITE, dry_run=DRY_RUN,
        isolate=ISOLATE, variables=VARS):
    global C, V
    if C is None:
        C = load_config()
        V = C._VARTAB
    if mode not in ("masks", "filled"):
        raise ValueError(f"mode must be 'masks' or 'filled', got {mode!r}")
    tasks, configs = collect_tasks(patterns, mode, splits, variables)
    if variables and not tasks:
        print(f"no files for {', '.join(variables)} in the selected experiments "
              "(the variable is in none of them)")
    order = {"filled": 0, "mask": 1, "steady": 2}
    tasks.sort(key=lambda t: (order[t.kind], t.out))
    todo = [t for t in tasks if overwrite or not os.path.isfile(t.out)]
    missing = {t.out: [f for f in needed_inputs(t) if not os.path.isfile(f)] for t in todo}
    runnable = [t for t in todo if not missing[t.out]]
    print(f"{len(configs)} experiment(s), {len(tasks)} file(s): "
          f"{len(tasks) - len(todo)} exist (skipped{'' if not overwrite else ', overwrite on'}), "
          f"{len(runnable)} to write, {len(todo) - len(runnable)} with missing input data")
    for t in todo:
        if missing[t.out]:
            print(f"  MISSING input for {Path(t.out).name}: "
                  + ", ".join(missing[t.out][:2]) + (" ..." if len(missing[t.out]) > 2 else ""))
    if dry_run:
        for t in runnable:
            print(f"  would write [{t.kind}] {t.out}")
        return runnable
    failed = []
    for i, t in enumerate(runnable, 1):
        try:
            _in_child(t) if isolate else run_task(t)
            print(f"[{i}/{len(runnable)}] {t.kind:6s} {t.out}")
        except Exception as exc:          # keep going, report at the end
            failed.append((t.out, exc))
            print(f"[{i}/{len(runnable)}] FAILED {t.out}: {exc}")
        free_memory()
    if failed:
        print(f"{len(failed)} file(s) failed")
        sys.exit(1)
    return runnable


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="*", default=None,
                    help="experiment names / wildcards (default: EXPERIMENTS)")
    ap.add_argument("--mode", choices=("masks", "filled"), default=MODE)
    ap.add_argument("--vars", default=",".join(VARS or []),
                    help="only these variables, comma separated (keys of variables.py), "
                         "e.g. --vars tp or --vars t2m,dewpoint (default: all)")
    ap.add_argument("--splits", default=",".join(SPLITS),
                    help="splits whose years are processed (default: train,val,test)")
    ap.add_argument("--overwrite", action="store_true", default=OVERWRITE,
                    help="rewrite files that exist (default: skip them)")
    ap.add_argument("--dry-run", action="store_true", default=DRY_RUN)
    ap.add_argument("--no-isolate", action="store_true", default=not ISOLATE,
                    help="run in this process instead of one forked child per file")
    a = ap.parse_args(argv)
    run(a.experiments or EXPERIMENTS, mode=a.mode, splits=a.splits.split(","),
        overwrite=a.overwrite, dry_run=a.dry_run, isolate=not a.no_isolate,
        variables=[v.strip() for v in a.vars.split(",") if v.strip()] or None)


if __name__ == "__main__":
    main()
