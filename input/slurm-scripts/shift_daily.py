#!/usr/bin/env python3
"""Daily products of the previous / next day(s), per year, across year boundaries.

For per-year daily files (one step per day, e.g. the ERA5 products of
pre_process_era5.py) write files whose day d holds the value of day d-K:

    --days  1  lag:  value(d) = x(d-1)     (e.g. tp_lag1)
    --days -1  lead: value(d) = x(d+1)     (e.g. tp_lead1, q_lead1)

Steps are counted in the files' own day steps (a file without Feb 29 shifts
over it). The |K| days that cross the year boundary come from the previous
(lag) or next (lead) year's file, used only if it adjoins YEAR directly
(Dec 31 / Jan 1). Without it the first (lag) or last (lead) |K| days take the
nearest day of YEAR itself (warning). The output keeps YEAR's time axis and
every field is renamed <field>_<suffix>. Same method as the CERRA
preprocessing's --lags / --leads (pre_process_cerra_indv_years_with_sub.py).

Example (ERA5 inputs of the tp experiments; {year} in both templates):

    E=/work/uo1075/u244085/era5_data
    for reg in ger16 ger32; do
      python3 input/slurm-scripts/shift_daily.py --years 1985-2025 --days 1 \\
        --src "$E/tp/era5_day_tp_{year}_remapcon_${reg}_2deg.nc" \\
        --dst "$E/tp_lag1/era5_day_tp_lag1_{year}_remapcon_${reg}_2deg.nc"
      python3 input/slurm-scripts/shift_daily.py --years 1985-2025 --days -1 \\
        --src "$E/tp/era5_day_tp_{year}_remapcon_${reg}_2deg.nc" \\
        --dst "$E/tp_lead1/era5_day_tp_lead1_{year}_remapcon_${reg}_2deg.nc"
      # next-day predictors (q850_lead1 and the *_lead1_era5 twins)
      for v in q:85000 r:85000 u:85000 v:85000 msl:; do
        n=${v%%:*}; l=${v#*:}; lev=${l:+_lev$l}
        python3 input/slurm-scripts/shift_daily.py --years 1985-2025 --days -1 \\
          --src "$E/$n/era5_dm_$n${lev}_{year}_remapcon_${reg}_2deg.nc" \\
          --dst "$E/${n}_lead1/era5_dm_${n}_lead1${lev}_{year}_remapcon_${reg}_2deg.nc"
      done
    done

MPI-GE is corrected against these ERA5 products (qdm-mpige.sh, ERA5_VARS).

The source files of the year before the first (lag) / after the last (lead)
year are read if they exist (e.g. 1984, 2026).
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import date


def run(cmd, dry):
    print("  " + " ".join(cmd), flush=True)
    if dry:
        return True
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stderr.strip(), file=sys.stderr)
    return r.returncode == 0


def query(*args):
    r = subprocess.run(["cdo", "-s", *args], capture_output=True, text=True)
    return r.stdout.split() if r.returncode == 0 else []


def ntime(path):
    out = query("ntime", path)
    return int(out[0]) if out else 0


def edge_dates(path, n):
    """first and last date of a file, or None"""
    try:
        first = date.fromisoformat(query("showdate", "-seltimestep,1", path)[0])
        last = date.fromisoformat(query("showdate", f"-seltimestep,{n}", path)[0])
    except (IndexError, ValueError):
        return None
    return first, last


def years_arg(text):
    a, _, b = text.partition("-")
    a, b = int(a), int(b or a)
    if a > b:
        raise argparse.ArgumentTypeError(f"empty year range {text}")
    return list(range(a, b + 1))


def shift_year(y, k, src_tpl, dst_tpl, suffix, force, dry):
    cur, out = src_tpl.format(year=y), dst_tpl.format(year=y)
    n = abs(k)
    if not os.path.isfile(cur):
        print(f"[{y}] source missing: {cur}", file=sys.stderr)
        return False
    nc = ntime(cur)
    if nc < n:
        print(f"[{y}] {cur} has only {nc} day(s) -- skipped", file=sys.stderr)
        return False
    if not force and os.path.isfile(out) and ntime(out) == nc:
        print(f"[{y}] exists and complete -- skipped: {out}")
        return True
    names = query("showname", cur)
    ny = y - 1 if k > 0 else y + 1
    nb = src_tpl.format(year=ny)
    nn = ntime(nb) if os.path.isfile(nb) else 0
    ok_nb = nn >= n
    if ok_nb:
        be, ce = edge_dates(nb, nn), edge_dates(cur, nc)
        ok_nb = bool(be and ce and (
            (be[1] == date(y - 1, 12, 31) and ce[0] == date(y, 1, 1)) if k > 0 else
            (ce[1] == date(y, 12, 31) and be[0] == date(y + 1, 1, 1))))
    if ok_nb:
        edge = [f"-seltimestep,{nn - n + 1}/{nn}", nb] if k > 0 else [f"-seltimestep,1/{n}", nb]
    else:
        print(f"[{y}] WARNING: no usable {ny} file ({nb}) -- the "
              f"{'first' if k > 0 else 'last'} {n} day(s) take the nearest day of {y}",
              file=sys.stderr)
        edge = [f"-duplicate,{n}", f"-seltimestep,{1 if k > 0 else nc}", cur]
    parts = [*edge, cur] if k > 0 else [cur, *edge]
    first = 1 if k > 0 else n + 1
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="shift_daily_", dir=os.environ.get("TMPDIR"))
    try:
        cat = os.path.join(tmp, "cat.nc")
        part = out + ".part"
        ren = "-chname," + ",".join(f"{v},{v}_{suffix}" for v in names)
        ok = (run(["cdo", "-s", "-O", "cat", *parts, cat], dry)
              and run(["cdo", "-s", "-O", "-f", "nc4", "-z", "zip_4", ren, "-add", "-mulc,0", cur,
                       f"-seltimestep,{first}/{first + nc - 1}", cat, part], dry))
        if ok and not dry:
            if ntime(part) != nc:
                print(f"[{y}] {part}: wrong step count", file=sys.stderr)
                return False
            os.replace(part, out)
            print(f"[{y}] {nc} days -> {out}")
        return ok
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 epilog=__doc__.split("\n\n", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="per-year source file, with {year}")
    ap.add_argument("--dst", required=True, help="per-year output file, with {year}")
    ap.add_argument("--years", required=True, type=years_arg, help="e.g. 1985-2025")
    ap.add_argument("--days", required=True, type=int,
                    help="K: value(d) = x(d-K); 1 = previous day (lag), -1 = next day (lead)")
    ap.add_argument("--suffix", default="",
                    help="field suffix (default lag<K> / lead<K>)")
    ap.add_argument("--force", action="store_true", help="rewrite complete outputs")
    ap.add_argument("--dry-run", action="store_true", help="print the cdo commands only")
    a = ap.parse_args(argv)
    if a.days == 0:
        ap.error("--days must not be 0")
    for t in (a.src, a.dst):
        if "{year}" not in t:
            ap.error(f"template without {{year}}: {t}")
    suffix = a.suffix or (f"lag{a.days}" if a.days > 0 else f"lead{-a.days}")
    if shutil.which("cdo") is None:
        ap.error("cdo not found (module load cdo)")
    bad = [y for y in a.years
           if not shift_year(y, a.days, a.src, a.dst, suffix, a.force, a.dry_run)]
    if bad:
        print(f"FAILED years: {bad}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
