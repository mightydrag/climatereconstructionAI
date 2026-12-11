"""Put DWD HYRAS-DE daily grids onto the downscaling target grid.

HYRAS-DE (DWD, https://www.dwd.de/hyras) comes as yearly NetCDF files on a
projected grid (ETRS89 / LCC Europe, EPSG:3034; 5 km or 1 km), with
temperatures in degC, relative humidity in % and precipitation in mm. The
evaluation script (input/slurm-scripts/4a_analysis_script.py) compares fields
cell by cell on one lon/lat grid and converts no units, so this script

  1. remaps every HYRAS file to the target grid (cdo remapcon by default;
     --method bil / dis / nn if the files lack cell corners),
  2. converts temperatures to K (CERRA files are in K) and renames the
     variable to the CERRA name the evaluation expects (2t, 2tmax, 2tmin,
     dewpoint, tp),
  3. computes the dewpoint from daily mean temperature and relative humidity
     (the FAO-56 saturation curve used everywhere in this repository:
     ea = RH/100 * e0(T), Td = 237.3 ln(ea/0.6108) / (17.27 - ln(ea/0.6108))).
     Daily means of T and RH give an approximate daily-mean dewpoint; the
     relationship is non-linear, so expect a small extra error,
  4. drops 29 February (the CERRA daily products have 365 days).

Output: <out-dir>/<var>/hyras_dm_<var>_<year>_<region>_<res>.nc, e.g.
hyras_dm_t2m_2010_ger_01deg.nc, one variable per file with the CERRA name.

Evaluate against it with the 4a script in manual mode, e.g.
    python input/slurm-scripts/4a_analysis_script.py --var t2m --var-file 2t \\
        --path-original <out-dir>/t2m --file-pattern-ref "hyras_dm_{var}_{year}_ger_01deg.nc" \\
        --path-nn <run>/data --file-pattern-nn "cerra_dm_{var}_ger_{year}_crai_output.nc" ...

Usage
    python notebooks/prepare_hyras.py --hyras-dir /work/.../hyras \\
        --grid /work/.../cerra_data/t2m/cerra_dm_t2m_2010_remapcon_land_thr0.5_ger_01deg.nc \\
        --vars t2m,t2max,t2min,dewpoint,tp --years 1985-2020 --out-dir /work/.../hyras_01deg

HYRAS file names default to the DWD pattern '{name}_hyras_{km}_{year}_{version}_de.nc'
(e.g. tas_hyras_5_2010_v5-0_de.nc); override with --pattern. Check the
precipitation day of HYRAS against the daily window of your CERRA totals
before comparing day by day. --dry-run prints the cdo commands only.
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

# CERRA name used by the evaluation -> (HYRAS short name(s), kind)
VARS = {
    "t2m":      (("tas",), "temp"),
    "t2max":    (("tasmax",), "temp"),
    "t2min":    (("tasmin",), "temp"),
    "tp":       (("pr",), "precip"),
    "relative_humidity": (("hurs",), "plain"),
    "dewpoint": (("tas", "hurs"), "dewpoint"),
}
# NetCDF variable name of the CERRA products (4a VAR_FILE_DEFAULTS)
CERRA_NAME = {"t2m": "2t", "t2max": "2tmax", "t2min": "2tmin", "tp": "tp",
              "relative_humidity": "2r", "dewpoint": "dewpoint"}


def parse_years(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def run(cmd, dry):
    print(" ".join(shlex.quote(c) for c in cmd))
    if not dry:
        subprocess.run(cmd, check=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hyras-dir", required=True, help="Directory of the HYRAS yearly files "
                   "(may hold one sub-directory per HYRAS variable: tas/, pr/, ...)")
    p.add_argument("--pattern", default="{name}_hyras_{km}_{year}_{version}_de.nc",
                   help="HYRAS file name pattern (tokens {name} {km} {year} {version})")
    p.add_argument("--km", default="5", help="HYRAS resolution token (5 or 1)")
    p.add_argument("--version", default="v5-0", help="HYRAS version token")
    p.add_argument("--hyras-var", default="",
                   help="name=var pairs if the variable inside a file differs from "
                        "its short name, e.g. 'pr=pr,tas=tas'")
    p.add_argument("--grid", required=True,
                   help="Target grid: a NetCDF file on it (e.g. a CERRA 0.1 deg product) "
                        "or a cdo grid description")
    p.add_argument("--vars", default="t2m,t2max,t2min,dewpoint,tp",
                   help="CERRA names to produce: " + ", ".join(VARS))
    p.add_argument("--years", required=True, help="e.g. 1985-2020 or 2006,2007")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--region", default="ger", help="region token of the output names")
    p.add_argument("--res", default="01deg", help="grid token of the output names")
    p.add_argument("--method", default="con", choices=("con", "bil", "dis", "nn"),
                   help="cdo remap method (con needs cell corners in the HYRAS files)")
    p.add_argument("--keep-feb29", action="store_true", help="keep 29 February")
    p.add_argument("--cdo", default="cdo")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    inner = dict(kv.split("=", 1) for kv in a.hyras_var.split(",") if "=" in kv)
    years = parse_years(a.years)
    hdir = Path(a.hyras_dir)
    out = Path(a.out_dir)

    def hyras_file(name, year):
        fn = a.pattern.format(name=name, km=a.km, year=year, version=a.version)
        for cand in (hdir / name / fn, hdir / fn):
            if cand.exists():
                return cand
        return hdir / name / fn          # reported as missing

    missing = []
    for var in [v.strip() for v in a.vars.split(",") if v.strip()]:
        if var not in VARS:
            sys.exit(f"unknown variable {var!r}; known: {', '.join(VARS)}")
        names, kind = VARS[var]
        (out / var).mkdir(parents=True, exist_ok=True)
        for year in years:
            srcs = [hyras_file(n, year) for n in names]
            lost = [str(s) for s in srcs if not s.exists()]
            if lost and not a.dry_run:
                missing += lost
                continue
            dst = out / var / f"hyras_dm_{var}_{year}_{a.region}_{a.res}.nc"
            remap = f"-remap{a.method},{a.grid}"
            feb = [] if a.keep_feb29 else ["-del29feb"]
            name = CERRA_NAME[var]
            if kind == "temp":
                v_in = inner.get(names[0], names[0])
                cmd = [a.cdo, "-s", "-O", f"-setattribute,{name}@units=K",
                       f"-chname,{v_in},{name}", "-addc,273.15", *feb,
                       f"-selname,{v_in}", remap, str(srcs[0]), str(dst)]
            elif kind == "precip":
                v_in = inner.get(names[0], names[0])
                cmd = [a.cdo, "-s", "-O", f"-setattribute,{name}@units=kg m-2",
                       f"-chname,{v_in},{name}", *feb, f"-selname,{v_in}",
                       remap, str(srcs[0]), str(dst)]
            elif kind == "plain":
                v_in = inner.get(names[0], names[0])
                cmd = [a.cdo, "-s", "-O", f"-chname,{v_in},{name}", *feb,
                       f"-selname,{v_in}", remap, str(srcs[0]), str(dst)]
            else:   # dewpoint from daily mean T (degC) and RH (%), FAO-56 curve
                t_in = inner.get("tas", "tas")
                h_in = inner.get("hurs", "hurs")
                expr = ("_ea=max(" + h_in + ",0.1)/100*0.6108*exp(17.27*" + t_in
                        + "/(" + t_in + "+237.3));_l=log(_ea/0.6108);"
                        + name + "=237.3*_l/(17.27-_l)+273.15;")
                cmd = [a.cdo, "-s", "-O", f"-setattribute,{name}@units=K",
                       f"-expr,{expr}", *feb, "-merge",
                       f"-selname,{t_in}", remap, str(srcs[0]),
                       f"-selname,{h_in}", remap, str(srcs[1]), str(dst)]
            run(cmd, a.dry_run)
    if missing:
        print("\nMissing HYRAS files (skipped):\n  " + "\n  ".join(missing[:20])
              + ("\n  ..." if len(missing) > 20 else ""))
        sys.exit(1)


if __name__ == "__main__":
    main()
