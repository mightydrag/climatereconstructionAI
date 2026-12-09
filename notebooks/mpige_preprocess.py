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

e.g. .../t2m/t2m_day_MPI-ESM1-2-LR_historical_r1i1p1f1_1985-2014.nc holding
variable "2t" in K. The folder key and variable name match the CERRA layout
(cerra_data/t2m/... holding "2t"), so the pooled QDM can be fitted with

    python -m climatereconstructionai.quantile_mapping.ensemble fit \\
        --ref "/work/.../cerra_data/{key}/cerra_dm_{key}__ger*__2deg.nc" \\
        --mod "{out}/{key}/{key}_day_MPI-ESM1-2-LR_historical_*.nc" \\
        --fut-mod "{out}/{key}/{key}_day_MPI-ESM1-2-LR_ssp585_*.nc" \\
        --vars 2t,dewpoint,msl,u,v,tp --keys 2t=t2m,msl=mslp,tp=tp \\
        --period 1985-2014 --fut-period 2015-2100 --time-floor D \\
        --precip-trace 0.1 --out qdm_mpige_ssp585.npz

(the line printed at the end of a run contains the matching --vars/--keys).

Needs only the Python standard library and cdo >= 2.0 (module load cdo on
Levante). Run --dry-run first; for all members submit it as a batch job.

Examples
--------
  # all default variables, historical overlap + SSP5-8.5, 8 cdo jobs in parallel
  python3 notebooks/mpige_preprocess.py \\
      --grid-from /work/uo1075/u244085/cerra_data/t2m/cerra_dm_t2m__ger1985__2deg.nc \\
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
# Not here on purpose:
#   tciwv             no daily prw in day/Eday
#   surface_pressure  no daily ps in day/Eday
#   wind_direction    circular: correct u/v, derive the direction afterwards
#   vpd, tp_*dsum     derive from the corrected tas/tdps and pr
#   rzwc              Eday rzwc is kg m-2, CERRA vsw is m3 m-3 with a different
#                     root-zone depth: only a target in the current experiments
DEFAULT_VARS = list(VARIABLES)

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
                         + ", ".join(VARIABLES))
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
    unknown = [k for k in keys if k not in VARIABLES]
    if unknown:
        raise SystemExit("unknown --vars {}; available: {}".format(
            unknown, ", ".join(VARIABLES)))
    experiments = parse_experiments(args.experiments)
    if not args.dry_run and shutil.which(args.cdo) is None:
        raise SystemExit("cdo not found (module load cdo)")
    if not os.path.isfile(args.grid_from):
        raise SystemExit("--grid-from not found: {}".format(args.grid_from))

    os.makedirs(args.out, exist_ok=True)
    grid = os.path.join(args.out, "target_grid.txt")
    weights = os.path.join(args.out, "remapcon_weights_{}.nc".format(args.model))

    # ---- collect the jobs ----
    jobs, missing, notes = [], [], []
    for exp, first, last in experiments:
        exp_dir = os.path.join(args.pool, ACTIVITY.get(exp, "ScenarioMIP"),
                               args.institution, args.model, exp)
        members = parse_members(args.members, list_members(exp_dir))
        print("{}: {} members, {}-{}".format(exp, len(members), first, last))
        for key in keys:
            spec = VARIABLES[key]
            for mem in members:
                files, version, n_versions, covered = find_files(
                    exp_dir, mem, spec["table"], spec["mpi"], first, last)
                if files is None:
                    missing.append("{} {} {} ({}/{})".format(
                        exp, mem, key, spec["table"], spec["mpi"]))
                    continue
                if n_versions > 1:
                    notes.append("{} {} {}: {} versions, using {}".format(
                        exp, mem, spec["mpi"], n_versions, version))
                if covered != (first, last):
                    notes.append("{} {} {}: files cover only {}-{}".format(
                        exp, mem, spec["mpi"], *covered))
                out_file = out_path(args.out, key, args.model, exp, mem, first, last)
                if os.path.exists(out_file) and not args.overwrite:
                    continue
                jobs.append((exp, mem, key, spec, files, first, last, out_file))

    # ---- remapping target and weights (once) ----
    if jobs:
        sample = jobs[0][4][0]
        prep = [
            ([args.cdo, "griddes", args.grid_from], grid),
            ([args.cdo, "-O", "gencon,{}".format(grid),
              "-selname,{}".format(jobs[0][3]["mpi"]), "-seltimestep,1", sample,
              weights], None),
        ]
        for cmd, stdout_file in prep:
            if stdout_file and os.path.exists(stdout_file) and not args.overwrite:
                continue
            if stdout_file is None and os.path.exists(weights) and not args.overwrite:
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
    print("{} file(s) to write, {} job(s) in parallel{}".format(
        len(jobs), args.jobs, " (dry run)" if args.dry_run else ""))
    failed = []

    def work(job):
        exp, mem, key, spec, files, first, last, out_file = job
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        tmp = out_file + ".tmp"
        cmd = build_cmd(spec, files, first, last, grid, weights, tmp, args.cdo,
                        args.cdo_threads, args.settime)
        rc, log = run(cmd, args.dry_run)
        if rc == 0 and not args.dry_run:
            os.replace(tmp, out_file)
        elif rc and os.path.exists(tmp):
            os.remove(tmp)
        return job, cmd, rc, log

    if args.dry_run:
        for job in jobs:
            _, cmd, _, _ = work(job)
            print("$ " + " ".join(shlex.quote(c) for c in cmd[:-1])
                  + " " + cmd[-1][:-4])
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(work, j) for j in jobs]
            for i, fut in enumerate(as_completed(futures), 1):
                job, cmd, rc, log = fut.result()
                status = "ok" if rc == 0 else "FAILED"
                print("[{}/{}] {} {} {} {}".format(i, len(jobs), status, *job[:3]))
                if rc:
                    failed.append((job, log))

    # ---- report ----
    for n in notes:
        print("NOTE: " + n)
    for m in missing:
        print("MISSING: " + m)
    for job, log in failed:
        print("FAILED: {} {} {}\n{}".format(job[0], job[1], job[2], log))

    shorts = [VARIABLES[k]["short"] for k in keys]
    key_map = ",".join("{}={}".format(VARIABLES[k]["short"], k) for k in keys
                       if VARIABLES[k]["short"] != k)
    print("\nfor the QDM fit:  --vars {}{}".format(
        ",".join(shorts), "  --keys " + key_map if key_map else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
