#!/usr/bin/env python3
"""Step 6: apply the QDM-corrected MPI-GE files to an experiment.

Takes the output of the QDM pipeline (qdm-mpige.sh apply, submitted with
submit-qdm-mpige.sh --experiment ...) and drives a trained CERRA experiment
with it, one inference job per MPI-GE member:

  1. split every needed corrected member file into per-year files
     (cdo splityear) under <qdm-dir>/years/<key>/, so the eval job's
     per-year data-file-template can point at them;
  2. write a per-member eval config next to the experiment's own
     input/levante/eval-cnn-cerra-<tag>.txt: same model, masks, targets and
     steady masks, but --run-name <run>-mpi-<exp>-<member> (so each member's
     output lands in its own evaluations/<config>/<run>-mpi-.../ directory)
     and --data-file-template pointing at the per-year QDM files;
  3. submit one slurm-eval-crai.sh job per member (or print them, --dry-run).

Only native-input experiments (input_grid="native", predictors on their 2 deg
grid) are supported: the QDM files are 2 deg, exactly what those models read.

Usage:
  python3 input/slurm-scripts/6_apply_mpi_qdm.py EXPERIMENT [options]

  EXPERIMENT      experiment key of notebooks/cerra_experiment_config.py
                  (wildcards allowed if all matches share one box)
  --ssp SSP       scenario experiment of the MPI files (default: ssp370)
  --historical    use the historical run instead of a scenario
                  (default years 1985-2014; scenario default 2015-2100)
  --years Y1-Y2   years to run (default: the whole experiment period)
  --members M     member list: "1-30" (with --member-format, default r{}i1p1f1)
                  or explicit tags "r1i1p1f1,r2i1p1f1"; default: all members
                  found in the QDM folders
  --member-format FMT   printf-style member tag for numeric --members
  --qdm-dir DIR   corrected MPI files (default: $WORK/mpige_2deg_qdm_<reg>,
                  per-region folders as in submit-qdm-mpige.sh --experiment)
  --eval-config F eval config of the experiment (default: derived from the
                  experiment name in input/levante/)
  --dependency JID  sbatch --dependency=afterok:JID (e.g. the QDM apply job)
  --dry-run       print the split commands, configs and sbatch calls only

Example:
  python3 input/slurm-scripts/6_apply_mpi_qdm.py tp-ger32-startday-hurdle-asym-leads-localnorm-boxland-era5 \
      --ssp ssp370 --members 1-30 --years 2071-2100 \
      --dependency 12345678
"""
import argparse
import fnmatch
import glob
import os
import re
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "notebooks"))
import cerra_experiment_config as cfg_mod          # noqa: E402
from experiment_mpi_inputs import mpi_inputs         # noqa: E402

MODEL = "MPI-ESM1-2-LR"          # as in qdm-mpige.sh
WORK = "/work/uo1075/u244085"
LEVANTE = os.path.join(REPO, "input", "levante")


def parse_years(spec):
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def parse_members(spec, fmt):
    """Numeric spec ("1-30") -> tags via fmt; else explicit comma list."""
    if spec is None:
        return None
    if re.fullmatch(r"[0-9,\-\s]+", spec):
        return [fmt.format(m) for m in parse_years(spec)]
    return [m.strip() for m in spec.split(",") if m.strip()]


def find_members(qdm_dir, keys, exp, model):
    """Member tags present in the corrected files of the needed variables."""
    members = None
    for key in keys:
        hits = glob.glob(os.path.join(
            qdm_dir, key, "{}_day_{}_{}_*_*_qdm.nc".format(key, model, exp)))
        tags = {re.search(r"_({})_(r\d+i\d+p\d+f\d)_\d{{4}}".format(exp), h).group(1)
                for h in hits}
        members = tags if members is None else members & tags
    return sorted(members or [])


def replace_line(text, flag, value):
    pat = re.compile(r"^--{}[ \t]+.*$".format(re.escape(flag)), re.M)
    if not pat.search(text):
        raise ValueError("config has no --{} line".format(flag))
    return pat.sub("--{} {}".format(flag, value), text, count=1)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment")
    p.add_argument("--ssp", default="ssp370")
    p.add_argument("--historical", action="store_true",
                   help="use the historical MPI run (default years 1985-2014)")
    p.add_argument("--years", default=None, help="Y1-Y2 (default: whole period)")
    p.add_argument("--members", default=None)
    p.add_argument("--member-format", default="r{}i1p1f1")
    p.add_argument("--qdm-dir", default=None)
    p.add_argument("--eval-config", default=None)
    p.add_argument("--dependency", default=None, help="afterok job id")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    exp = "historical" if a.historical else a.ssp
    region, keys = mpi_inputs([a.experiment])
    hits = fnmatch.filter(list(cfg_mod.EXPERIMENTS), a.experiment)
    if len(hits) != 1:
        sys.exit("ERROR: {!r} matches {} experiments ({}); name exactly one -- the eval "
                 "config is per experiment".format(a.experiment, len(hits), ", ".join(hits)))
    key = hits[0]
    ecfg = cfg_mod.EXPERIMENTS[key]
    if not cfg_mod.is_native(ecfg):
        sys.exit("ERROR: {} is not a native-input experiment; the QDM files are 2 deg, "
                 "only input_grid=\"native\" models read them directly".format(key))
    config_name, run_name = cfg_mod.experiment_names(key, ecfg)
    tag = run_name[len("cerra-"):]

    qdm_dir = a.qdm_dir or os.path.join(WORK, "mpige_2deg_qdm_{}".format(region))
    years_dir = os.path.join(qdm_dir, "years")
    years = parse_years(a.years) if a.years else \
        (list(range(1985, 2015)) if a.historical else list(range(2015, 2101)))
    members = parse_members(a.members, a.member_format) or find_members(qdm_dir, keys, exp, MODEL)
    if not members:
        sys.exit("ERROR: no member files found under {}/<key>/{}_day_{}_{}_*".format(
            qdm_dir, "<key>", MODEL, exp))

    eval_config = a.eval_config or os.path.join(LEVANTE, "eval-cnn-cerra-{}.txt".format(tag))
    if not os.path.isfile(eval_config):
        sys.exit("ERROR: eval config not found: {}\n(run notebooks/cerra_experiment_config.py "
                 "{} first)".format(eval_config, key))
    with open(eval_config) as fh:
        base_cfg = fh.read()

    print("experiment : {} (target {}, box {})".format(key, config_name, region))
    print("mpi run    : {}   years {}-{}".format(exp, years[0], years[-1]))
    print("qdm dir    : {}".format(qdm_dir))
    print("members    : {}".format(", ".join(members)))
    print("eval config: {}".format(eval_config))

    job_ids = []
    for member in members:
        # ---- 1. per-year split of the corrected files ----------------------
        for k in keys:
            srcs = glob.glob(os.path.join(
                qdm_dir, k, "{}_day_{}_{}_{}_*_qdm.nc".format(k, MODEL, exp, member)))
            if not srcs:
                sys.exit("ERROR: no corrected file for member {} variable {}: "
                         "{}/{}/*_day_{}_{}_{}_*_qdm.nc".format(member, k, qdm_dir, k, MODEL, exp, member))
            out_key_dir = os.path.join(years_dir, k)
            prefix = os.path.join(out_key_dir,
                                  "{}_day_{}_{}_{}_qdm_".format(k, MODEL, exp, member))
            missing = [y for y in years if not os.path.isfile("{}{}.nc".format(prefix, y))]
            if missing:
                cmd = ["cdo", "-s", "splityear", srcs[0], prefix]
                print("split {} -> {}<{year}>.nc ({} year(s) missing)".format(srcs[0], prefix,
                                                                              len(missing)))
                if not a.dry_run:
                    os.makedirs(out_key_dir, exist_ok=True)
                    subprocess.run(cmd, check=True, cwd=REPO)

        # ---- 2. per-member eval config -------------------------------------
        data_tpl = os.path.join(years_dir, "{var}",
                                "{{var}}_day_{}_{}_{}_qdm_{{year}}.nc".format(MODEL, exp, member))
        cfg = replace_line(base_cfg, "run-name", "{}-mpi-{}-{}".format(run_name, exp, member))
        cfg = replace_line(cfg, "data-file-template", data_tpl)
        cfg = replace_line(cfg, "start-year", str(years[0]))
        cfg = replace_line(cfg, "end-year", str(years[-1]))
        out_name = "eval-cnn-cerra-{}-mpi-{}-{}.txt".format(tag, exp, member)
        out_path = os.path.join(LEVANTE, out_name)
        print("config     : {} (run-name {}-mpi-{}-{})".format(out_name, run_name, exp, member))
        if not a.dry_run:
            with open(out_path, "w") as fh:
                fh.write(cfg)

        # ---- 3. submit one inference job per member -------------------------
        cmd = ["sbatch", "-J", "crai-eval-{}".format(out_name[:-4]),
               "--output=eval_slurm_output/%x.o%j", "--error=eval_slurm_output/%x.e%j",
               "--export=ALL,CONFIG_FILE={}".format(out_name)]
        if a.dependency:
            cmd += ["--dependency=afterok:{}".format(a.dependency)]
        cmd.append(os.path.join(REPO, "input", "slurm-scripts", "slurm-eval-crai.sh"))
        print("submit     : " + " ".join(cmd))
        if not a.dry_run:
            os.makedirs(os.path.join(REPO, "eval_slurm_output"), exist_ok=True)
            jid = subprocess.run(cmd, check=True, cwd=REPO,
                                 capture_output=True, text=True).stdout.strip()
            job_ids.append(jid)
            print("  job id   : {}".format(jid))

    if a.dry_run:
        print("\nDRY RUN -- nothing split, written or submitted")
    else:
        print("\nsubmitted {} inference job(s); evaluate them with "
              "7_evaluate_mpi.sh {} --ssp {}".format(len(job_ids), key, exp))


if __name__ == "__main__":
    main()
