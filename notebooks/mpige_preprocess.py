#!/usr/bin/env python3
"""Prepare MPI-ESM1-2-LR (CMIP6 MPI-GE) daily fields for QDM and downscaling.

For every ensemble member, experiment and variable this script runs ONE cdo
chain on the DKRZ CMIP6 pool:

    pick the files of the requested years (by the date range in the file name)
    -> sellevel first (pressure-level variables; all requested levels of one
       raw variable in a single pass) -> mergetime -> selyear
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

Lagged / led variables (tp_lag1, tp_lead1; table LAGGED) are the base field of
the previous (lag) or next (lead) day, on the same continuous series:
value(d) = base(d - days), via shifttime. The last |days| days of a led
series (e.g. 31 Dec 2100) have no next day; they keep the day's own value.
CERRA counterpart: pre_process_cerra_indv_years_with_sub.py --lags / --leads.

Soil columns (rzwc from Eday mrsol): the ops of the variable table sum the
JSBACH layers over 0-1 m (variables.soil_column_expr) and the vertical axis is
dropped (reduce_dim).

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
  # only rXi1p1f1 members (a range like 1-50 would also match r1i2000p1f1):
  python3 notebooks/mpige_preprocess.py --grid-from ... --out ... \\
      --vars t2m --members 'r*i1p1f1' --dry-run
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

# ---------------------------------------------------------------------------
# Variable table: climatereconstructionai/variables.py (shared with the
# experiment config and the QDM), loaded by path so this script needs only the
# standard library.
#   VARIABLES  key -> CERRA short name, MPI variable, CMIP6 table, pressure
#              level [Pa], cdo conversion operators (after remapping), units
#   ROLLING    rolling (multi-day) variables, computed from the RAW daily MPI
#              field and then QDM-corrected against the CERRA rolling variable
#              (sums multiplicatively). Computed on a continuous series per
#              member (historical + scenario joined, plus one spin-up year),
#              trailing window by default (--rolling-align). This MUST match
#              how the CERRA rolling variables were computed.
# ---------------------------------------------------------------------------
def _load_variables_table():
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                        "climatereconstructionai", "variables.py")
    spec = importlib.util.spec_from_file_location("crai_variables", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.check()
    return mod


VARIABLE_TABLE = _load_variables_table()
G = VARIABLE_TABLE.G
VARIABLES = VARIABLE_TABLE.mpi_daily()
ROLLING = VARIABLE_TABLE.mpi_rolling()
ROLLING_SUMS = [k for k, v in ROLLING.items() if v["stat"] == "sum"]
LAGGED = VARIABLE_TABLE.mpi_lagged()
# multi-day variables built on the continuous per-member series
CHAINED = dict(ROLLING, **LAGGED)

# Variables without an MPI source (tciwv, surface_pressure, wind_direction, vpd,
# static fields): see the "note" of each entry in the variable table.
DEFAULT_VARS = list(VARIABLES) + list(CHAINED)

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
    """'all' | '1-10,15' (realization numbers) | 'r1i1p1f1,r2i1p1f1'
    | glob 'r*i1p1f1' (only members whose name matches, e.g. to drop r1i2000p1f1)"""
    if spec in (None, "all"):
        return available
    wanted_r, wanted_names, patterns = set(), set(), []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "*" in item or "?" in item:
            rx = re.escape(item).replace(r"\*", ".*").replace(r"\?", ".")
            patterns.append(re.compile("^{}$".format(rx)))
        elif MEMBER_DIR.match(item):
            wanted_names.add(item)
        elif "-" in item:
            a, b = item.split("-")
            wanted_r.update(range(int(a), int(b) + 1))
        else:
            wanted_r.add(int(item))
    return [m for m in available
            if m in wanted_names or any(p.match(m) for p in patterns)
            or int(MEMBER_DIR.match(m).group(1)) in wanted_r]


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
    if level is not None or spec.get("reduce_dim"):
        cmd.append("--reduce_dim")
    if level is not None:
        # before remap: remap a single level instead of the full 3D field
        cmd.append("-sellevel,{}".format(level))
    if not spec.get("renamed_by_ops"):
        cmd.append("-setname,{}".format(spec["short"]))
    if spec.get("units"):
        cmd.append("-setattribute,{}@units={}".format(spec["short"], spec["units"]))
    cmd += list(spec.get("ops", []))
    if settime:
        cmd.append("-settime,{}".format(settime))
    cmd.append("-remap,{},{}".format(grid, weights))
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
    if base.get("level") is not None:
        # before run*/remap: operate on a single level, not the full 3D field
        cmd.append("-sellevel,{}".format(base["level"]))
    cmd.append("-setname,{}".format(roll["short"]))
    if base.get("units"):
        cmd.append("-setattribute,{}@units={}".format(roll["short"], base["units"]))
    if settime:
        cmd.append("-settime,{}".format(settime))
    cmd.append("-run{},{}".format(roll["stat"], roll["days"]))
    cmd += list(base.get("ops", []))
    cmd.append("-remap,{},{}".format(grid, weights))
    cmd.append("-selyear,{}/{}".format(spin, last))
    cmd.append("-mergetime")
    cmd += files
    cmd.append(cont)
    cmds = [cmd]
    for a, b, tmp in splits:
        cmds.append([cdo, "-O", "-f", "nc4", "-z", "zip_4",
                     "-selyear,{}/{}".format(a, b), cont, tmp])
    return cmds


def build_lag_cmds(lag, base, files, spin, last, splits, grid, weights, cont,
                   cdo, threads, settime):
    """Commands for one lagged / led variable of one member.

    1. continuous raw series spin..last (remapped, unit-converted like the
       base variable) -> cont.raw
    2. value(d) = base(d - days): shifttime by +days (lag) or -days (lead);
       a lead has no next day for the last |days| days of the series, which
       keep their own value (seldate of cont.raw)
    3. one selyear per experiment: splits = [(first, last, tmp_out), ...]
    """
    days = lag["days"]
    raw = cont + ".raw"
    cmd = [cdo, "-O", "-L", "-f", "nc4", "-z", "zip_4", "-P", str(threads)]
    if base.get("level") is not None or base.get("reduce_dim"):
        cmd.append("--reduce_dim")
    if base.get("level") is not None:
        # before remap: remap a single level instead of the full 3D field
        cmd.append("-sellevel,{}".format(base["level"]))
    cmd += list(base.get("ops", []))
    cmd.append("-remap,{},{}".format(grid, weights))
    cmd.append("-selyear,{}/{}".format(spin, last))
    cmd.append("-mergetime")
    cmd += files
    cmd.append(raw)

    shift = [cdo, "-O", "-L", "-f", "nc4", "-z", "zip_4",
             "-setname,{}".format(lag["short"])]
    if base.get("units"):
        shift.append("-setattribute,{}@units={}".format(lag["short"], base["units"]))
    if settime:
        shift.append("-settime,{}".format(settime))
    if days > 0:
        shift += ["-shifttime,{}day".format(days), raw]
    else:
        k = -days
        if k > 31:
            raise ValueError("leads of more than 31 days are not supported")
        shift += ["-mergetime", "-shifttime,-{}day".format(k), raw,
                  "-seldate,{0}-12-{1:02d},{0}-12-31T23:59:59".format(last, 32 - k), raw]
    shift.append(cont)
    cmds = [cmd, shift]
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
                         + ", ".join(list(VARIABLES) + list(CHAINED)))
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
    unknown = [k for k in keys if k not in VARIABLES and k not in CHAINED]
    if unknown:
        raise SystemExit("unknown --vars {}; available: {}".format(
            unknown, ", ".join(list(VARIABLES) + list(CHAINED))))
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
    # pressure-level keys that share one raw MPI variable (e.g. t850,t700,t500
    # all read "ta"): extract all requested levels in ONE pass over the raw
    # 3D files, then remap each level separately (cheap, 2D)
    level_groups = {}
    plain = []
    for k in daily:
        spec = VARIABLES[k]
        if spec.get("level") is not None:
            level_groups.setdefault((spec["mpi"], spec["table"]), []).append(k)
        else:
            plain.append(k)
    multi = {g: ks for g, ks in level_groups.items() if len(ks) > 1}
    grouped_keys = {k for ks in multi.values() for k in ks}
    plain = [k for k in plain if k not in grouped_keys] + \
            [k for g, ks in level_groups.items() if len(ks) == 1 for k in ks]
    for exp, first, last in experiments:
        members = parse_members(args.members, list_members(exp_dir(exp)))
        print("{}: {} members, {}-{}".format(exp, len(members), first, last))
        for key in plain:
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
                                 sample=(files[0], spec["mpi"]),
                                 inputs=list(files)))
        for (mpi_var, table), keys_g in multi.items():
            spec0 = VARIABLES[keys_g[0]]
            for mem in members:
                files, version, n_versions, covered = find_files(
                    exp_dir(exp), mem, table, mpi_var, first, last)
                if files is None:
                    missing.append("{} {} {} ({}/{})".format(
                        exp, mem, "+".join(keys_g), table, mpi_var))
                    continue
                note_files(exp, mem, spec0, n_versions, version, covered, first, last)
                outs = []
                for key in keys_g:
                    out_file = out_path(args.out, key, args.model, exp, mem, first, last)
                    if wanted(out_file):
                        outs.append((key, out_file, out_file + ".tmp"))
                if not outs:
                    continue
                # unique per job (pid) and per level set: two runs with
                # different --vars (e.g. q500 added) must not read/clobber
                # each other's combined tmp -- a stale comb made a later
                # -sellevel fail with "Level <x> not found" on data that has it
                comb = os.path.join(args.out, keys_g[0],
                                    ".{}_{}_{}_{}_{}_{}_{}_levels.nc.tmp".format(
                                        keys_g[0], args.model, exp, mem, first, last,
                                        "-".join(str(VARIABLES[k]["level"])
                                                 for k, _, _ in outs),
                                        os.getpid()))
                levels = ",".join(str(VARIABLES[k]["level"]) for k, _, _ in outs)
                # NO --reduce_dim here: when only one level of the group is
                # still missing (the others exist), the combined tmp would hold
                # a single level, --reduce_dim would drop the plev axis, and the
                # per-key -sellevel below would abort with "Level <x> not found".
                # The per-key step squeezes the axis instead.
                extract = [args.cdo, "-O", "-L", "-f", "nc4", "-z", "zip_4",
                           "-P", str(args.cdo_threads),
                           "-sellevel,{}".format(levels),
                           "-selyear,{}/{}".format(first, last), "-mergetime"]
                extract += files + [comb]
                cmds = [extract]
                for key, out_file, tmp in outs:
                    spec = VARIABLES[key]
                    c = [args.cdo, "-O", "-L", "-f", "nc4", "-z", "zip_4",
                         "-P", str(args.cdo_threads), "--reduce_dim",
                         "-sellevel,{}".format(spec["level"])]
                    if not spec.get("renamed_by_ops"):
                        c.append("-setname,{}".format(spec["short"]))
                    if spec.get("units"):
                        c.append("-setattribute,{}@units={}".format(spec["short"],
                                                                      spec["units"]))
                    c += list(spec.get("ops", []))
                    if args.settime:
                        c.append("-settime,{}".format(args.settime))
                    c.append("-remap,{},{}".format(grid, weights))
                    c += [comb, tmp]
                    cmds.append(c)
                jobs.append(dict(label=(exp, mem, "+".join(keys_g)), cmds=cmds,
                                 outputs=[(tmp, out_file) for _, out_file, tmp in outs],
                                 cleanup=[comb],
                                 sample=(files[0], mpi_var),
                                 inputs=list(files)))

    # ---- rolling and lagged variables: continuous series per member and chain ----
    rolling = [k for k in keys if k in CHAINED]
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
            roll = CHAINED[key]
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
                if key in LAGGED:
                    cmds = build_lag_cmds(roll, base, files, spin, last, splits, grid,
                                          weights, cont, args.cdo, args.cdo_threads,
                                          args.settime)
                else:
                    cmds = build_rolling_cmds(roll, base, files, spin, last, splits, grid,
                                              weights, cont, args.cdo, args.cdo_threads,
                                              args.settime, args.rolling_align)
                jobs.append(dict(label=("lag" if key in LAGGED else "rolling", mem, key),
                                 cmds=cmds, outputs=outputs,
                                 cleanup=[cont, cont + ".raw"],
                                 sample=(files[0], base["mpi"]),
                                 inputs=list(files)))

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
        rc, log, failed_cmd = 0, "", None
        for cmd in job["cmds"]:
            rc, log = run(cmd, args.dry_run)
            # cdo only warns (rc 0) when a requested level is missing from the
            # input; without this the failure surfaces later, confusingly, in a
            # downstream -sellevel on the combined tmp
            if rc == 0 and "sellevel" in log and "not found" in log:
                rc = 1
                log += "\nERROR: a requested level is missing from the input file(s)"
            if rc:
                failed_cmd = cmd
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
        return job, rc, log, failed_cmd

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
                job, rc, log, failed_cmd = fut.result()
                status = "ok" if rc == 0 else "FAILED"
                print("[{}/{}] {} {} {} {}".format(i, len(jobs), status, *job["label"]),
                      flush=True)
                if rc:
                    # the reason, the command and the input files right away
                    print("    exit code {}{}\n    {}\n    cmd: {}\n    input: {}".format(
                        rc, " (killed, e.g. out of memory)" if rc == -9 else "",
                        "\n    ".join(log.strip().splitlines()) or "no cdo message",
                        show(failed_cmd), "\n         ".join(job.get("inputs", []))),
                        flush=True)
                    failed.append((job, log, failed_cmd))

    # ---- report ----
    for n in notes:
        print("NOTE: " + n)
    for m in missing:
        print("MISSING: " + m)
    for job, log, failed_cmd in failed:
        print("FAILED: {} {} {}\n  input: {}\n  cmd: {}\n{}".format(
            *job["label"], "\n         ".join(job.get("inputs", [])),
            show(failed_cmd) if failed_cmd else "<unknown>", log))

    print("\n" + fit_hint(keys))
    return 1 if failed else 0


def fit_hint(keys):
    """The --vars / --keys / --ratio-vars options matching the written files."""
    def short(k):
        return (VARIABLES.get(k) or CHAINED[k])["short"]

    shorts = [short(k) for k in keys]
    key_map = ",".join("{}={}".format(short(k), k) for k in keys if short(k) != k)
    ratio = [short(k) for k in keys if k in ROLLING_SUMS
             or (k in LAGGED and VARIABLE_TABLE.is_multiplicative(k))]
    hint = "for the QDM fit:  --vars {}".format(",".join(shorts))
    if key_map:
        hint += "  --keys " + key_map
    if ratio:
        hint += "  --ratio-vars " + ",".join(ratio)
    return hint + ("\n(--keys and --ratio-vars are also the defaults of the fit, "
                   "'auto', taken from climatereconstructionai/variables.py)")

if __name__ == "__main__":
    sys.exit(main())
