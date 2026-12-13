#!/usr/bin/env python3
"""Trailing N-day means / sums of per-year daily files, across year boundaries.

For per-year daily files (one step per day, e.g. the ERA5 products of
pre_process_era5.py) write, for every window N, files whose day d holds

    --op mean: value(d) = mean of x(d-N+1) .. x(d)
    --op sum:  value(d) = sum  of x(d-N+1) .. x(d)

Same definition as the CERRA preprocessing's --ndays / --ndays-op
(pre_process_cerra_indv_years_with_sub.py) and the MPI-GE rolling variables
(notebooks/mpige_preprocess.py, trailing window): cdo runmean/runsum with each
value stamped with the LAST day of its window. The last N-1 days of the
previous year's file are prepended, so every year keeps its own step count
(365 with Feb 29 removed) and Jan 1 has a full window, so the outputs line up
with the daily products and the CERRA targets. pre_process_era5.py --roll
N[,N...] calls this after its yearly products are done; run it by hand for
daily products that already exist.

The previous year is used only if its file ends on Dec 31 directly before
YEAR's first day (Jan 1) and holds at least N-1 days. Without it (first year
of the record) the missing N-1 days are padded with the mean of YEAR's first
N-1 days (warning): mean windows then average what is there, sum windows are
extrapolated. Process one spin-up year before the first training year (e.g.
1984 for 1985-2025) so this never applies.

Steps are counted in the files' own day steps (a file without Feb 29 rolls
over it). Every field is renamed <field>_<N>d<op> (tp -> tp_30dsum,
2t -> 2t_10dmean). --dst may contain {lab} (e.g. 30dsum) and must contain it
if several windows are given.

Example (ERA5 inputs of the rzwc experiments; {year} in both templates,
1984 = spin-up year):

    E=/work/uo1075/u244085/era5_data
    for reg in ger16 ger32; do
      sfx=remapcon_${reg}_2deg
      python3 input/slurm-scripts/roll_daily.py --years 1985-2025 --op sum \\
        --windows 7,30,90 \\
        --src "$E/tp/era5_day_tp_{year}_$sfx.nc" \\
        --dst "$E/tp_{lab}/era5_day_tp_{lab}_{year}_$sfx.nc"
      python3 input/slurm-scripts/roll_daily.py --years 1985-2025 --op mean \\
        --windows 10,30 \\
        --src "$E/t2max/era5_day_t2max_{year}_$sfx.nc" \\
        --dst "$E/t2max_{lab}/era5_day_t2max_{lab}_{year}_$sfx.nc"
      python3 input/slurm-scripts/roll_daily.py --years 1985-2025 --op mean \\
        --windows 10,30 \\
        --src "$E/2d/era5_dm_2d_{year}_$sfx.nc" \\
        --dst "$E/2d_{lab}/era5_dm_2d_{lab}_{year}_$sfx.nc"
      python3 input/slurm-scripts/roll_daily.py --years 1985-2025 --op mean \\
        --windows 10,30 \\
        --src "$E/2t/era5_dm_2t_{year}_$sfx.nc" \\
        --dst "$E/2t_{lab}/era5_dm_2t_{lab}_{year}_$sfx.nc"
    done

These are the files of the <key>_era5 rolling twins in
climatereconstructionai/variables.py (ERA5_TWINS); MPI-GE is corrected
against them (qdm-mpige.sh, ERA5_VARS).
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import date

ENV = {**os.environ, "CDO_TIMESTAT_DATE": "last"}   # stamp = last day of the window


def run(cmd, dry):
    print("  " + " ".join(cmd), flush=True)
    if dry:
        return True
    r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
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


def windows_arg(text):
    out = []
    for t in (x for x in text.replace(" ", "").split(",") if x):
        if not t.isdigit() or not 2 <= int(t) <= 366:
            raise argparse.ArgumentTypeError(f"invalid window '{t}' (whole days, 2..366)")
        if int(t) not in out:
            out.append(int(t))
    if not out:
        raise argparse.ArgumentTypeError("no window given")
    return out


def roll_year(y, n, op, src_tpl, dst_tpl, force, dry):
    lab = f"{n}d{op}"
    cur, out = src_tpl.format(year=y), dst_tpl.format(year=y, lab=lab)
    if not os.path.isfile(cur):
        print(f"[{y} {lab}] source missing: {cur}", file=sys.stderr)
        return False
    nc = ntime(cur)
    if nc < 1:
        print(f"[{y} {lab}] {cur} is empty -- skipped", file=sys.stderr)
        return False
    if not force and os.path.isfile(out) and ntime(out) == nc:
        print(f"[{y} {lab}] exists and complete -- skipped: {out}")
        return True
    names = query("showname", cur)
    k = n - 1                                   # days needed from the previous year
    prev = src_tpl.format(year=y - 1)
    np_ = ntime(prev) if os.path.isfile(prev) else 0
    ok_prev = np_ >= k
    if ok_prev:
        pe, ce = edge_dates(prev, np_), edge_dates(cur, nc)
        ok_prev = bool(pe and ce and pe[1] == date(y - 1, 12, 31) and ce[0] == date(y, 1, 1))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="roll_daily_", dir=os.environ.get("TMPDIR"))
    try:
        head = os.path.join(tmp, "head.nc")
        if ok_prev:
            ok = run(["cdo", "-s", "-O", f"-seltimestep,{np_ - k + 1}/{np_}", prev, head], dry)
        else:
            print(f"[{y} {lab}] WARNING: no usable {y - 1} file ({prev}) -- the first "
                  f"{k} window(s) are padded with the mean of {y}'s first "
                  f"{min(k, nc)} day(s)", file=sys.stderr)
            # k copies of the early-year mean, dated before Jan 1 (dates are dropped
            # with the first k steps of the running statistic anyway)
            ok = run(["cdo", "-s", "-O", f"-shifttime,-{k}days", f"-duplicate,{k}",
                      "-timmean", f"-seltimestep,1/{min(k, nc)}", cur, head], dry)
        cat = os.path.join(tmp, "cat.nc")
        part = out + ".part"
        ren = "-chname," + ",".join(f"{v},{v}_{lab}" for v in names)
        # "-add -mulc,0 YEAR": the result takes YEAR's time axis and attributes,
        # so no time_bnds / bnds dimension (CRAI cannot read those) and the
        # dates are exactly the source's; missing cells of YEAR stay missing
        ok = (ok and run(["cdo", "-s", "-O", "cat", head, cur, cat], dry)
              and run(["cdo", "-s", "-O", "-f", "nc4", "-z", "zip_4", ren, "-add",
                       "-mulc,0", cur, f"-run{op},{n}", cat, part], dry))
        if ok and not dry:
            if ntime(part) != nc:
                print(f"[{y} {lab}] {part}: {ntime(part)} steps instead of {nc}",
                      file=sys.stderr)
                return False
            ce, oe = edge_dates(cur, nc), edge_dates(part, nc)
            if not (ce and oe and ce == oe):
                print(f"[{y} {lab}] {part}: dates {oe} differ from the source {ce}",
                      file=sys.stderr)
                return False
            os.replace(part, out)
            print(f"[{y} {lab}] {nc} days -> {out}")
        return ok
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 epilog=__doc__.split("\n\n", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="per-year source file, with {year}")
    ap.add_argument("--dst", required=True,
                    help="per-year output file, with {year} (and {lab}, e.g. 30dsum)")
    ap.add_argument("--years", required=True, type=years_arg, help="e.g. 1985-2025")
    ap.add_argument("--windows", required=True, type=windows_arg,
                    help="window length(s) N in days, comma-separated, e.g. 7,30,90")
    ap.add_argument("--op", required=True, choices=("mean", "sum"),
                    help="statistic over the window")
    ap.add_argument("--force", action="store_true", help="rewrite complete outputs")
    ap.add_argument("--dry-run", action="store_true", help="print the cdo commands only")
    a = ap.parse_args(argv)
    for t in (a.src, a.dst):
        if "{year}" not in t:
            ap.error(f"template without {{year}}: {t}")
    if len(a.windows) > 1 and "{lab}" not in a.dst:
        ap.error("several --windows need {lab} in --dst")
    if shutil.which("cdo") is None:
        ap.error("cdo not found (module load cdo)")
    bad = [(y, n) for n in a.windows for y in a.years
           if not roll_year(y, n, a.op, a.src, a.dst, a.force, a.dry_run)]
    if bad:
        print(f"FAILED (year, window): {bad}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
