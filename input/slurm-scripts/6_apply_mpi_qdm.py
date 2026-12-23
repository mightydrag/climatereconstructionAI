#!/usr/bin/env python3
"""Step 6: apply the QDM-corrected MPI-GE files to an experiment.

Takes the output of the QDM pipeline (qdm-mpige.sh apply, submitted with
submit-qdm-mpige.sh --experiment ...) and drives a trained CERRA experiment
with it, one inference job per MPI-GE member:

  1. split every needed corrected member file into per-year files
     (cdo del29feb + splityear) under <qdm-dir>/years/<key>/, so the eval
     job's per-year data-file-template can point at them. 29 February is
     dropped: MPI-ESM1-2-LR has a proleptic Gregorian calendar, while the
     CERRA targets and masks the eval job loads next to it have 365 days;
  1b. build the per-year target and mask files the eval job needs next to the
     inputs under <qdm-dir>/years/_frame/: links to the experiment's own files
     where they exist, otherwise copies of a reference year with the year
     changed (cdo setyear) -- scenario years have no CERRA targets or input
     masks. The targets only give the output grid and time axis; the "gt"
     the eval job writes for such years is a placeholder, not an observation;
  2. write a per-member eval config next to the experiment's own
     input/levante/eval-cnn-cerra-<tag>.txt: same model, masks, targets and
     steady masks, but --run-name <run>-mpi-<exp>-<member> (so each member's
     output lands in its own evaluations/<config>/<run>-mpi-.../ directory)
     and --data-file-template pointing at the per-year QDM files;
  3. submit one slurm-eval-crai.sh job per member (or print them, --dry-run).

Only native-input experiments (input_grid="native", predictors on their 2 deg
grid) are supported: the QDM files are 2 deg, exactly what those models read.

Usage:
  python3 input/slurm-scripts/6_apply_mpi_qdm.py EVAL_CONFIG [options]
  python3 input/slurm-scripts/6_apply_mpi_qdm.py EXPERIMENT  [options]

  EVAL_CONFIG     eval config of the trained run,
                  input/levante/eval-cnn-cerra-<run>.txt (recommended). Model,
                  predictors, box and names all come from this file, so later
                  changes of cerra_experiment_config.py do not matter
  EXPERIMENT      experiment key of notebooks/cerra_experiment_config.py
                  (exactly one match): the eval config is the one of its
                  current definition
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
  --eval-config F same as giving EVAL_CONFIG as first argument (an EXPERIMENT
                  next to it is not needed and ignored)
  --dependency JID  sbatch --dependency=afterok:JID (e.g. the QDM apply job)
  --dry-run       print the split commands, configs and sbatch calls only

Example:
  python3 input/slurm-scripts/6_apply_mpi_qdm.py eval-cnn-cerra-<run>.txt --historical --dry-run

All steps with commands: input/slurm-scripts/WORKFLOW_mpi_ge.md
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
import experiment_mpi_inputs as emi                  # noqa: E402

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
        tags = set()
        for h in hits:
            m = re.search(r"_{}_(r\d+i\d+p\d+f\d+)_\d{{4}}".format(re.escape(exp)),
                          os.path.basename(h))
            if m:
                tags.add(m.group(1))
        members = tags if members is None else members & tags
    return sorted(members or [])


def get_cfg(text, flag, default=None):
    """Value of "--<flag> <value>" in an eval config (as slurm-eval-crai.sh)."""
    m = re.search(r"^--{}[ \t]+(\S+)".format(re.escape(flag)), text, re.M)
    if m:
        return m.group(1)
    if default is None:
        raise ValueError("config has no --{} line".format(flag))
    return default


def subst(tpl, year, var, reg):
    return tpl.replace("{year}", str(year)).replace("{var}", var).replace("{reg}", reg)


def var_keys(names):
    """CERRA short names -> folder keys, as map_types in slurm-eval-crai.sh."""
    if not names:
        return []
    out = subprocess.run([sys.executable, os.path.join(REPO, "climatereconstructionai",
                                                       "variables.py"), "keys", names],
                         check=True, capture_output=True, text=True).stdout.strip()
    return [k for k in out.split(",") if k]


def config_inputs(base_cfg):
    """Dynamic inputs of an eval config (data types minus statics and targets),
    as folder keys, plus its targets."""
    vars_ = var_keys(get_cfg(base_cfg, "data-types"))
    n_target = int(get_cfg(base_cfg, "n-target-data", "1"))
    statics = set(var_keys(get_cfg(base_cfg, "static-vars", "")))
    inputs = [v for v in vars_[:len(vars_) - n_target] if v not in statics]
    return inputs, vars_[len(vars_) - n_target:]


def build_frame(base_cfg, years, years_dir, input_keys, dry_run):
    """Per-year target and mask files for the eval job (see step 1b).
    Returns (target template, mask template) of the frame directory."""
    reg = get_cfg(base_cfg, "region", "ger")
    inputs, targets = config_inputs(base_cfg)
    mask_vars = inputs + targets
    missing_in = sorted(set(input_keys) - set(mask_vars))
    if missing_in:
        raise ValueError("QDM inputs not among the eval config's data types: {}".format(
            ", ".join(missing_in)))
    frame = os.path.join(years_dir, "_frame")
    out_tpl = {"target": os.path.join(frame, "target", "{var}", "{var}_{reg}_{year}.nc"),
               "mask": os.path.join(frame, "mask", "{var}", "{var}_{reg}_{year}_mask.nc")}
    src_tpl = {"target": get_cfg(base_cfg, "target-file-template"),
               "mask": get_cfg(base_cfg, "mask-file-template")}
    # reference years: the experiment's test period first, then the CERRA years
    ref_years = list(range(int(get_cfg(base_cfg, "start-year")),
                           int(get_cfg(base_cfg, "end-year")) + 1)) + list(range(1985, 2026))
    n_link = n_copy = 0
    for kind, names in (("target", targets), ("mask", mask_vars)):
        for v in names:
            ref = next((subst(src_tpl[kind], y, v, reg) for y in ref_years
                        if os.path.isfile(subst(src_tpl[kind], y, v, reg))), None)
            for y in years:
                dst = subst(out_tpl[kind], y, v, reg)
                if os.path.lexists(dst):
                    continue
                real = subst(src_tpl[kind], y, v, reg)
                if os.path.isfile(real):
                    n_link += 1
                    if not dry_run:
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        os.symlink(real, dst)
                    continue
                if ref is None:
                    raise ValueError("no {} file of {} for any reference year: {}".format(
                        kind, v, src_tpl[kind]))
                n_copy += 1
                if not dry_run:
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    subprocess.run(["cdo", "-s", "setyear,{}".format(y), ref, dst],
                                   check=True, cwd=REPO)
    print("frame      : {} ({} link(s), {} placeholder(s) via cdo setyear)".format(
        frame, n_link, n_copy))
    # {var}, {year}, {reg} stay in the templates: slurm-eval-crai.sh fills them
    return out_tpl["target"], out_tpl["mask"]


def replace_line(text, flag, value):
    pat = re.compile(r"^--{}[ \t]+.*$".format(re.escape(flag)), re.M)
    if not pat.search(text):
        raise ValueError("config has no --{} line".format(flag))
    return pat.sub("--{} {}".format(flag, value), text, count=1)


def config_of_experiment(name):
    """Eval config path of the current definition of one experiment."""
    import cerra_experiment_config as cfg_mod
    hits = fnmatch.filter(list(cfg_mod.EXPERIMENTS), name)
    if len(hits) != 1:
        raise ValueError("{!r} matches {} experiments ({}); name exactly one, or pass the "
                         "eval config of the trained run".format(name, len(hits), ", ".join(hits)))
    run_name = cfg_mod.experiment_names(hits[0], cfg_mod.EXPERIMENTS[hits[0]])[1]
    path = os.path.join(LEVANTE, "eval-cnn-cerra-{}.txt".format(run_name[len("cerra-"):]))
    if not os.path.isfile(path):
        raise ValueError("eval config not found: {}\nThe definition of {} changed since training, "
                         "or its config files were never written. Pass the eval config of the "
                         "trained run instead of the experiment name.".format(path, hits[0]))
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", nargs="?", metavar="EVAL_CONFIG|EXPERIMENT")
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
    try:
        if a.eval_config:
            source = a.eval_config
        elif a.experiment is None:
            p.error("give the eval config of the trained run (or an experiment name)")
        elif emi.is_config(a.experiment):
            source = a.experiment
        else:
            source = config_of_experiment(a.experiment)
        run = emi.read_eval_config(source)
    except ValueError as err:
        sys.exit("ERROR: {}".format(err))
    # everything about the trained model comes from its eval config
    eval_config, base_cfg = run["path"], run["text"]
    region, keys = run["region"], run["inputs"]
    config_name, run_name = run["config_name"], run["run_name"]
    tag = run_name[len("cerra-"):] if run_name.startswith("cerra-") else run_name

    qdm_dir = a.qdm_dir or os.path.join(WORK, "mpige_2deg_qdm_{}".format(region))
    years_dir = os.path.join(qdm_dir, "years")
    years = parse_years(a.years) if a.years else \
        (list(range(1985, 2015)) if a.historical else list(range(2015, 2101)))

    members = parse_members(a.members, a.member_format) or find_members(qdm_dir, keys, exp, MODEL)
    if not members:
        sys.exit("ERROR: no member files found under {}/<key>/{}_day_{}_{}_*".format(
            qdm_dir, "<key>", MODEL, exp))

    print("trained run: {} (target {}, box {})".format(run_name, config_name, region))
    print("inputs     : {}".format(", ".join(keys)))
    print("mpi run    : {}   years {}-{}".format(exp, years[0], years[-1]))
    print("qdm dir    : {}".format(qdm_dir))
    print("members    : {}".format(", ".join(members)))
    print("eval config: {}".format(eval_config))

    target_tpl, mask_tpl = build_frame(base_cfg, years, years_dir, keys, a.dry_run)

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
                cmd = ["cdo", "-s", "splityear", "-del29feb", srcs[0], prefix]
                print("split {} -> {}<year>.nc ({} year(s) missing)".format(srcs[0], prefix,
                                                                              len(missing)))
                if not a.dry_run:
                    os.makedirs(out_key_dir, exist_ok=True)
                    subprocess.run(cmd, check=True, cwd=REPO)

        # ---- 2. per-member eval config -------------------------------------
        data_tpl = os.path.join(years_dir, "{var}",
                                "{{var}}_day_{}_{}_{}_qdm_{{year}}.nc".format(MODEL, exp, member))
        cfg = replace_line(base_cfg, "run-name", "{}-mpi-{}-{}".format(run_name, exp, member))
        cfg = replace_line(cfg, "data-file-template", data_tpl)
        cfg = replace_line(cfg, "target-file-template", target_tpl)
        cfg = replace_line(cfg, "mask-file-template", mask_tpl)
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
               "--export=ALL,CONFIG_FILE={},REPO_DIR={}".format(out_name, REPO)]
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
              "7_evaluate_mpi.sh {} {}".format(
                  len(job_ids), os.path.basename(eval_config),
                  "--historical" if a.historical else "--ssp {} --ref-years Y1-Y2".format(exp)))


if __name__ == "__main__":
    main()
