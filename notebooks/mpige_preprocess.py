#!/usr/bin/env python3
"""Prepare MPI-ESM1-2-LR (CMIP6 MPI-GE) daily fields for QDM and downscaling.

For every ensemble member, experiment and variable this script runs ONE cdo
chain on the DKRZ CMIP6 pool:

    pick the files of the requested years (by the date range in the file name)
    -> mergetime -> selyear -> sellevel (pressure-level variables)
    -> conservative remap onto the grid of the coarse CERRA inputs (and with it
       the cut to the region), using weights computed once
    -> unit conversion -> rename to the CERRA short name (--data-types name)

and writes

    {out}/{key}/{key}_day_{model}_{experiment}_{member}_{first}-{last}.nc

Rolling (multi-day) input variables (tp_10dsum, tp_30dsum, t2m_10dmean,
relative_humidity_10dmean; table ROLLING) are computed from the RAW daily
field on one continuous series per member -- historical and scenario joined,
plus one spin-up year before the first requested year, so the first days of a
year have a full window -- with a trailing window by default
(--rolling-align centered for a window around day t), then split into the
same per-experiment files. They are QDM-corrected like any other variable
(sums multiplicatively, see --ratio-vars of the fit). Window position and
year-start handling must match how the CERRA rolling variables were computed.

e.g. .../t2m/t2m_day_MPI-ESM1-2-LR_historical_r1i1p1f1_1985-2014.nc holding
variable "2t" in K. The folder key and variable name match the CERRA layout
(cerra_data/t2m/... holding "2t"), so the pooled QDM can be fitted with

    python -m climatereconstructionai.quantile_mapping.ensemble fit \\
        --ref "/work/.../cerra_data/*/cerra_dm_{key}_[12][0-9][0-9][0-9]_*_ger_2deg.nc" \\
        --mod "{out}/{key}/{key}_day_MPI-ESM1-2-LR_historical_*.nc" \\
        --fut-mod "{out}/{key}/{key}_day_MPI-ESM1-2-LR_ssp585_*.nc" \\
        --vars 2t,dewpoint,msl,u,v,tp --keys 2t=t2m,msl=mslp,tp=tp \\
        --period 1985-2014 --fut-period 2015-2100 --time-floor D \\
        --precip-trace 0.1 --out qdm_mpige_ssp585.npz

(the line printed at the end of a run contains the matching --vars/--keys and,
for rolling sums, --ratio-vars).

Needs only the Python standard library and cdo >= 2.0 (module load cdo on
Levante). Run --dry-run first; for all members submit it as a batch job.

Examples
--------
  # all default variables, historical overlap + SSP5-8.5, 8 cdo jobs in parallel
  python3 notebooks/mpige_preprocess.py \\
      --grid-from /work/uo1075/u244085/cerra_data/t2m/cerra_dm_t2m_1996_remapcon_land_thr0.5_ger_2deg.nc \\
      --out /work/uo1075/u244085/mpige_2deg \\
      --experiments historical:1985-2014 ssp585:2015-2100 --jobs 8

  # only a few variables / members, print the cdo commands
  python3 notebooks/mpige_preprocess.py --grid-from ... --out ... \\
      --vars t2m,tp,t850 --members 1-3 --dry-run
"""

import argparse
import glob
import os
import re
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

G = 9.80665  # m s-2

# ---------------------------------------------------------------------------
# key (folder name, as in cerra_experiment_config.VARIABLES)
#   -> CERRA short name, MPI variable, CMIP6 table, pressure level [Pa],
#      cdo conversion operators (applied after remapping), units
# ---------------------------------------------------------------------------
VARIABLES = {
    # surface
    "t2m":               dict(short="2t",       mpi="tas",     table="day"),
    "t2max":             dict(short="2tmax",    mpi="tasmax",  table="day"),
    "t2min":             dict(short="2tmin",    mpi="tasmin",  table="day"),
    "dewpoint":          dict(short="dewpoint", mpi="tdps",    table="Eday"),
    "relative_humidity": dict(short="2r",       mpi="hurs",    table="day"),
    "tp":                dict(short="tp",       mpi="pr",      table="day",
                              ops=["-mulc,86400"], units="kg m-2"),   # kg m-2 s-1 -> mm/day
    "mslp":              dict(short="msl",      mpi="psl",     table="day"),
    "u":                 dict(short="u",        mpi="uas",     table="day"),
    "v":                 dict(short="v",        mpi="vas",     table="day"),
    "wind_speed":        dict(short="10si",     mpi="sfcWind", table="day"),
    # pressure levels (day table: 1000, 850, 700, 500, 250, 100, 50, 10 hPa)
    "t850":              dict(short="t850",     mpi="ta",  table="day", level=85000),
    "u850":              dict(short="u850",     mpi="ua",  table="day", level=85000),
    "v850":              dict(short="v850",     mpi="va",  table="day", level=85000),
    "rh850":             dict(short="rh850",    mpi="hur", table="day", level=85000),
    "t700":              dict(short="t700",     mpi="ta",  table="day", level=70000),
    "u700":              dict(short="u700",     mpi="ua",  table="day", level=70000),
    "v700":              dict(short="v700",     mpi="va",  table="day", level=70000),
    "rh700":             dict(short="rh700",    mpi="hur", table="day", level=70000),
    # geopotential height [m] -> geopotential [m2 s-2] as in CERRA
    "geopot700":         dict(short="z700", mpi="zg", table="day", level=70000,
                              ops=["-mulc,{}".format(G)], units="m2 s-2"),
    "geopot500":         dict(short="z",    mpi="zg", table="day", level=50000,
                              ops=["-mulc,{}".format(G)], units="m2 s-2"),
    # derived: dew point at 850 hPa from specific humidity (Bolton 1980)
    #   e = q p / (0.622 + 0.378 q),  Td = 243.5 ln(e/611.2) / (17.67 - ln(e/611.2))
    "dewpoint850":       dict(short="dewpoint850", mpi="hus", table="day", level=85000,
                              ops=["-expr,_e=hus*85000/(0.622+0.378*hus);"
                                   "dewpoint850=273.15+243.5*ln(_e/611.2)"
                                   "/(17.67-ln(_e/611.2))"],
                              units="K", renamed_by_ops=True),
}

# ---------------------------------------------------------------------------
# Rolling (multi-day) variables, computed from the RAW (not yet QDM-corrected)
# daily MPI field and then QDM-corrected against the CERRA rolling variable
# (sums multiplicatively: pass them to the fit with --ratio-vars).
# Computed on a continuous series per member (historical + scenario joined,
# plus one spin-up year before the first requested year), with a trailing
# window by default (--rolling-align). This MUST match how the CERRA rolling
# variables were computed (window position, handling of the start of a year).
# ---------------------------------------------------------------------------
ROLLING = {
    "tp_10dsum":                 dict(short="tp_10dsum", base="tp", stat="sum", days=10),
    "tp_30dsum":                 dict(short="tp_30dsum", base="tp", stat="sum", days=30),
    "t2m_10dmean":               dict(short="2t_10dmean", base="t2m", stat="mean", days=10),
    "relative_humidity_10dmean": dict(short="relative_humidity_10dmean",
                                      base="relative_humidity", stat="mean", days=10),
}
ROLLING_SUMS = [k for k, v in ROLLING.items() if v["stat"] == "sum"]

# Not here on purpose:
#   tciwv             no daily prw in day/Eday
#   surface_pressure  no daily ps in day/Eday
#   wind_direction    circular: correct u/v, derive the direction afterwards
#   vpd               only a target in the current experiments
#   rzwc              Eday rzwc is the water mass (kg m-2) down to JSBACH's
#                     per-cell rooting depth; how it relates to the CERRA field
#                     depends on how that was built. Only a target so far.
DEFAULT_VARS = list(VARIABLES) + list(ROLLING)

ACTIVITY = {"historical": "CMIP", "piControl": "CMIP", "amip": "CMIP"}  # else ScenarioMIP
FILE_DATES = re.compile(r"_(\d{4})\d{4}-(\d{4})\d{4}\.nc$")
MEMBER_DIR = re.compile(r"^r(\d+)i(\d+)p(\d+)f(\d+)$")


# ------------------------------------------------------------------ helpers ---
def parse_experiments(items):
    out = []
    for it in items:
        name, _, years = it.partition(":")
        if not years:
            raise SystemExit("--experiments needs NAME:YYYY-YYYY, got {!r}".format(it))
        a, _, b = years.partition("-")
        out.append((name, int(a), int(b or a)))
    return out


def parse_members(spec, available):
    """'all' | '1-10,15' (realization numbers) | 'r1i1p1f1,r2i1p1f1'"""
    if spec in (None, "all"):
        return available
    wanted_r, wanted_names = set(), set()
    for item in spec.split(","):
        item = item.strip()
        if MEMBER_DIR.match(item):
            wanted_names.add(item)
        elif "-" in item:
            a, b = item.split("-")
            wanted_r.update(range(int(a), int(b) + 1))
        elif item:
            wanted_r.add(int(item))
    return [m for m in available
            if m in wanted_names or int(MEMBER_DIR.match(m).group(1)) in wanted_r]


def list_members(exp_dir):
    if not os.path.isdir(exp_dir):
        raise SystemExit("experiment directory not found: {}".format(exp_dir))
    members = [d for d in os.listdir(exp_dir) if MEMBER_DIR.match(d)]
    return sorted(members, key=lambda m: tuple(int(x) for x in MEMBER_DIR.match(m).groups()))


def find_files(exp_dir, member, table, var, first, last):
    """Files of the newest version directory that overlap first..last.

    Returns (files, version, n_versions, covered_years) or (None, ...) if missing.
    """
    var_dir = os.path.join(exp_dir, member, table, var)
    versions = sorted(glob.glob(os.path.join(var_dir, "*", "v*")))
    if not versions:
        return None, None, 0, None
    newest = versions[-1]
    files, cov = [], []
    for f in sorted(glob.glob(os.path.join(newest, "*.nc"))):
        m = FILE_DATES.search(os.path.basename(f))
        if m is None:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if b >= first and a <= last:
            files.append(f)
            cov.append((a, b))
    if not files:
        return None, os.path.basename(newest), len(versions), None
    covered = (max(first, min(a for a, _ in cov)), min(last, max(b for _, b in cov)))
    return files, os.path.basename(newest), len(versions), covered


def out_path(out, key, model, exp, member, first, last):
    return os.path.join(out, key, "{}_day_{}_{}_{}_{}-{}.nc".format(
        key, model, exp, member, first, last))


def build_cmd(spec, files, first, last, grid, weights, out_file, cdo, threads, settime):
    level = spec.get("level")
    cmd = [cdo, "-O", "-L", "-f", "nc4", "-z", "zip_4", "-P", str(threads)]
    if level is not None:
        cmd.append("--reduce_dim")
    if not spec.get("renamed_by_ops"):
        cmd.append("-setname,{}".format(spec["short"]))
    if spec.get("units"):
        cmd.append("-setattribute,{}@units={}".format(spec["short"], spec["units"]))
    cmd += list(spec.get("ops", []))
    if settime:
        cmd.append("-settime,{}".format(settime))
    cmd.append("-remap,{},{}".format(grid, weights))
    if level is not None:
        cmd.append("-sellevel,{}".format(level))
    cmd.append("-selyear,{}/{}".format(first, last))
    cmd.append("-mergetime")
    cmd += files
    cmd.append(out_file)
    return cmd


def build_rolling_cmds(roll, base, files, spin, last, splits, grid, weights, cont,
                       cdo, threads, settime, align):
    """Commands for one rolling variable of one member.

    1. continuous series spin..last from the raw daily files (all experiments
       of the chain), remapped and unit-converted like the base variable, then
       run<stat>,<days> with the time stamp at the window end (trailing) or
       middle (centered); the first days-1 steps of the spin-up year drop out.
    2. one selyear per experiment: splits = [(first, last, tmp_out), ...]
    """
    stamp = {"trailing": "last", "centered": "middle"}[align]
    cmd = [cdo, "-O", "-L", "-f", "nc4", "-z", "zip_4", "-P", str(threads),
           "--timestat_date", stamp]
    cmd.append("-setname,{}".format(roll["short"]))
    if base.get("units"):
        cmd.append("-setattribute,{}@units={}".format(roll["short"], base["units"]))
    if settime:
        cmd.append("-settime,{}".format(settime))
    cmd.append("-run{},{}".format(roll["stat"], roll["days"]))
    cmd += list(base.get("ops", []))
    cmd.append("-remap,{},{}".format(grid, weights))
    if base.get("level") is not None:
        cmd.append("-sellevel,{}".format(base["level"]))
    cmd.append("-selyear,{}/{}".format(spin, last))
    cmd.append("-mergetime")
    cmd += files
    cmd.append(cont)
    cmds = [cmd]
    for a, b, tmp in splits:
        cmds.append([cdo, "-O", "-f", "nc4", "-z", "zip_4",
                     "-selyear,{}/{}".format(a, b), cont, tmp])
    return cmds


def rolling_chains(experiments):
    """Experiments joined into continuous series: historical + each scenario."""
    hist = [e for e in experiments if ACTIVITY.get(e[0]) == "CMIP"]
    scen = [e for e in experiments if ACTIVITY.get(e[0]) != "CMIP"]
    if not scen:
        return [hist]
    return [hist + [s] for s in scen]


def run(cmd, dry_run):
    if dry_run:
        return 0, ""
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True)
    return p.returncode, p.stdout[-2000:]


# --------------------------------------------------------------------- main ---
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid-from", required=True,
                    help="one coarse CERRA input file (e.g. ..._2deg.nc); its grid "
                         "(incl. region) is the remapping target")
    ap.add_argument("--out", required=True, help="output root directory")
    ap.add_argument("--experiments", nargs="+", default=["historical:1985-2014"],
                    help="NAME:YYYY-YYYY, e.g. historical:1985-2014 ssp585:2015-2100")
    ap.add_argument("--vars", default=",".join(DEFAULT_VARS),
                    help="comma separated keys (default: all), available: "
                         + ", ".join(list(VARIABLES) + list(ROLLING)))
    ap.add_argument("--rolling-align", default="trailing",
                    choices=["trailing", "centered"],
                    help="window position of the rolling variables: trailing = "
                         "day t and the days before it (default), centered = "
                         "window around day t. Must match the CERRA files")
    ap.add_argument("--members", default="all",
                    help="'all', realization numbers '1-10,15' or variant labels")
    ap.add_argument("--pool", default="/pool/data/CMIP6/data", help="CMIP6 data root")
    ap.add_argument("--institution", default="MPI-M")
    ap.add_argument("--model", default="MPI-ESM1-2-LR")
    ap.add_argument("--settime", default=None,
                    help="set the time of day of all steps, e.g. 00:00:00 (CMIP "
                         "daily means are stamped 12:00); alternatively fit with "
                         "--time-floor D")
    ap.add_argument("--jobs", type=int, default=4, help="cdo processes in parallel")
    ap.add_argument("--cdo-threads", type=int, default=1, help="cdo -P per process")
    ap.add_argument("--cdo", default="cdo", help="cdo executable")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only print the commands")
    args = ap.parse_args(argv)

    keys = [k.strip() for k in args.vars.split(",") if k.strip()]
    unknown = [k for k in keys if k not in VARIABLES and k not in ROLLING]
    if unknown:
        raise SystemExit("unknown --vars {}; available: {}".format(
            unknown, ", ".join(list(VARIABLES) + list(ROLLING))))
    experiments = parse_experiments(args.experiments)
    if not args.dry_run and shutil.which(args.cdo) is None:
        raise SystemExit("cdo not found (module load cdo)")
    if not os.path.isfile(args.grid_from):
        raise SystemExit("--grid-from not found: {}".format(args.grid_from))

    os.makedirs(args.out, exist_ok=True)
    grid = os.path.join(args.out, "target_grid.txt")
    weights = os.path.join(args.out, "remapcon_weights_{}.nc".format(args.model))

    def exp_dir(exp):
        return os.path.join(args.pool, ACTIVITY.get(exp, "ScenarioMIP"),
                            args.institution, args.model, exp)

    def wanted(out_file):
        return args.overwrite or not os.path.exists(out_file)

    # A job: label, cdo commands run in order, (tmp, final) outputs renamed when
    # all commands succeeded, files removed afterwards, and a sample input file
    # (+ its variable) used once for the remapping weights.
    jobs, missing, notes, planned = [], [], [], set()

    def note_files(exp, mem, spec, n_versions, version, covered, first, last):
        if n_versions > 1:
            notes.append("{} {} {}: {} versions, using {}".format(
                exp, mem, spec["mpi"], n_versions, version))
        if covered != (first, last):
            notes.append("{} {} {}: files cover only {}-{}".format(
                exp, mem, spec["mpi"], *covered))

    # ---- daily variables ----
    daily = [k for k in keys if k in VARIABLES]
    for exp, first, last in experiments:
        members = parse_members(args.members, list_members(exp_dir(exp)))
        print("{}: {} members, {}-{}".format(exp, len(members), first, last))
        for key in daily:
            spec = VARIABLES[key]
            for mem in members:
                files, version, n_versions, covered = find_files(
                    exp_dir(exp), mem, spec["table"], spec["mpi"], first, last)
                if files is None:
                    missing.append("{} {} {} ({}/{})".format(
                        exp, mem, key, spec["table"], spec["mpi"]))
                    continue
                note_files(exp, mem, spec, n_versions, version, covered, first, last)
                out_file = out_path(args.out, key, args.model, exp, mem, first, last)
                if not wanted(out_file):
                    continue
                tmp = out_file + ".tmp"
                cmd = build_cmd(spec, files, first, last, grid, weights, tmp, args.cdo,
                                args.cdo_threads, args.settime)
                jobs.append(dict(label=(exp, mem, key), cmds=[cmd],
                                 outputs=[(tmp, out_file)], cleanup=[],
                                 sample=(files[0], spec["mpi"])))

    # ---- rolling variables: continuous series per member and chain ----
    rolling = [k for k in keys if k in ROLLING]
    hist_dir = exp_dir("historical")
    for chain_i, chain in enumerate(rolling_chains(experiments) if rolling else []):
        spin = min(a for _, a, _ in chain) - 1
        last = max(b for _, _, b in chain)
        scen = [e for e in chain if ACTIVITY.get(e[0]) != "CMIP"]
        dirs = [hist_dir] + [exp_dir(e[0]) for e in scen]
        avail = None
        for d in dirs:
            ms = set(list_members(d))
            avail = ms if avail is None else avail & ms
        members = parse_members(args.members, sorted(
            avail, key=lambda m: tuple(int(x) for x in MEMBER_DIR.match(m).groups())))
        print("rolling {}: spin-up {}, continuous {}-{}, {} members".format(
            "+".join(e[0] for e in chain), spin, spin + 1, last, len(members)))
        for key in rolling:
            roll = ROLLING[key]
            base = VARIABLES[roll["base"]]
            for mem in members:
                files, spans, ok = [], [], True
                for d in dirs:
                    f, version, n_versions, covered = find_files(
                        d, mem, base["table"], base["mpi"], spin, last)
                    if f is None:  # every part of the chain is needed
                        missing.append("{} {} {} ({}/{})".format(
                            os.path.basename(d), mem, key, base["table"], base["mpi"]))
                        ok = False
                        continue
                    if n_versions > 1:
                        notes.append("{} {} {}: {} versions, using {}".format(
                            os.path.basename(d), mem, base["mpi"], n_versions, version))
                    files += f
                    spans.append(covered)
                if not ok:
                    continue
                if min(a for a, _ in spans) > spin or max(b for _, b in spans) < last:
                    notes.append("rolling {} {}: raw files cover only {}-{} of {}-{} "
                                 "(the first window(s) will be short or missing)".format(
                                     key, mem, min(a for a, _ in spans),
                                     max(b for _, b in spans), spin, last))
                splits, outputs = [], []
                for exp, a, b in chain:
                    out_file = out_path(args.out, key, args.model, exp, mem, a, b)
                    if out_file in planned or not wanted(out_file):
                        continue
                    planned.add(out_file)
                    splits.append((a, b, out_file + ".tmp"))
                    outputs.append((out_file + ".tmp", out_file))
                if not splits:
                    continue
                cont = os.path.join(args.out, key, ".{}_{}_chain{}_continuous.nc.tmp"
                                    .format(key, mem, chain_i))
                cmds = build_rolling_cmds(roll, base, files, spin, last, splits, grid,
                                          weights, cont, args.cdo, args.cdo_threads,
                                          args.settime, args.rolling_align)
                jobs.append(dict(label=("rolling", mem, key), cmds=cmds,
                                 outputs=outputs, cleanup=[cont],
                                 sample=(files[0], base["mpi"])))

    # ---- remapping target and weights (once) ----
    if jobs:
        sample, sample_var = jobs[0]["sample"]
        prep = [
            ([args.cdo, "griddes", args.grid_from], grid),
            ([args.cdo, "-O", "gencon,{}".format(grid),
              "-selname,{}".format(sample_var), "-seltimestep,1", sample,
              weights], None),
        ]
        for cmd, stdout_file in prep:
            target = stdout_file or weights
            if os.path.exists(target) and not args.overwrite:
                continue
            print("$ " + " ".join(shlex.quote(c) for c in cmd)
                  + (" > " + stdout_file if stdout_file else ""))
            if args.dry_run:
                continue
            if stdout_file:
                with open(stdout_file, "w") as fh:
                    rc = subprocess.run(cmd, stdout=fh).returncode
            else:
                rc = subprocess.run(cmd).returncode
            if rc:
                raise SystemExit("failed: {}".format(" ".join(cmd)))

    # ---- run ----
    n_files = sum(len(j["outputs"]) for j in jobs)
    print("{} job(s), {} file(s) to write, {} in parallel{}".format(
        len(jobs), n_files, args.jobs, " (dry run)" if args.dry_run else ""))
    failed = []

    def work(job):
        for _, final in job["outputs"]:
            os.makedirs(os.path.dirname(final), exist_ok=True)
        rc, log = 0, ""
        for cmd in job["cmds"]:
            rc, log = run(cmd, args.dry_run)
            if rc:
                break
        if not args.dry_run:
            for tmp, final in job["outputs"]:
                if rc == 0:
                    os.replace(tmp, final)
                elif os.path.exists(tmp):
                    os.remove(tmp)
            for f in job["cleanup"]:
                if os.path.exists(f):
                    os.remove(f)
        return job, rc, log

    def show(cmd):
        return " ".join(shlex.quote(c) for c in cmd)

    if args.dry_run:
        for job in jobs:
            for cmd in job["cmds"]:
                print("$ " + show(cmd))
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(work, j) for j in jobs]
            for i, fut in enumerate(as_completed(futures), 1):
                job, rc, log = fut.result()
                status = "ok" if rc == 0 else "FAILED"
                print("[{}/{}] {} {} {} {}".format(i, len(jobs), status, *job["label"]))
                if rc:
                    failed.append((job, log))

    # ---- report ----
    for n in notes:
        print("NOTE: " + n)
    for m in missing:
        print("MISSING: " + m)
    for job, log in failed:
        print("FAILED: {} {} {}\n{}".format(*job["label"], log))

    print("\n" + fit_hint(keys))
    return 1 if failed else 0


def fit_hint(keys):
    """The --vars / --keys / --ratio-vars options matching the written files."""
    def short(k):
        return (VARIABLES.get(k) or ROLLING[k])["short"]

    shorts = [short(k) for k in keys]
    key_map = ",".join("{}={}".format(short(k), k) for k in keys if short(k) != k)
    ratio = [short(k) for k in keys if k in ROLLING_SUMS]
    hint = "for the QDM fit:  --vars {}".format(",".join(shorts))
    if key_map:
        hint += "  --keys " + key_map
    if ratio:
        hint += "  --ratio-vars " + ",".join(ratio)
    return hint

if __name__ == "__main__":
    sys.exit(main())
