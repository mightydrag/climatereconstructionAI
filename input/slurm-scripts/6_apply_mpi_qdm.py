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
     The file names come from the run's eval_files.json (written by
     cerra_experiment_config.py), which has the real name of every file
     (ERA5 masks are era5_dm_..., CERRA ones cerra_dm_...); the file
     templates of the eval config are only the fallback;
  2. write a per-member eval config next to the experiment's own
     input/levante/eval-cnn-cerra-<tag>.txt: same model, masks, targets and
     steady masks, but --run-name <run>/mpi-<exp>/<member> (so each member's
     output lands in evaluations/<config>/<run>/mpi-<exp>/<member>/, inside the
     evaluation folder of the trained run),
     --model-run-name <run> (the trained model), --use-train-stats (training
     mean / std instead of those of each MPI year)
     and --data-file-template pointing at the per-year QDM files, plus an
     eval_files.json with the exact files of every year in that directory;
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
  --jobs N        parallel cdo processes (default: the CPUs of the Slurm job, else 4)
  --overwrite     repeat years that are already finished (default: leave them out)
  --dry-run       print the split commands, configs and sbatch calls only

Needs cdo and the crai environment: 6_srun_apply_mpi.sh loads both and runs this
script on a compute node (same arguments).

Example:
  python3 input/slurm-scripts/6_apply_mpi_qdm.py eval-cnn-cerra-<run>.txt --historical --dry-run

All steps with commands: input/slurm-scripts/WORKFLOW_mpi_ge.md
"""
import argparse
import fnmatch
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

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


def run_cdo(args):
    """Run cdo without LD_LIBRARY_PATH: cdo is a spack binary and fails to start
    with the conda lib dir on it (see qdm-mpige.sh). Shows cdo's own message."""
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    res = subprocess.run(["cdo", "-s"] + args, cwd=REPO, env=env,
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError("cdo failed: cdo -s {}\n{}".format(
            " ".join(args), (res.stderr or res.stdout).strip()))


def set_year(ref, dst, year):
    """Copy of ref with the year changed; dst only appears once it is complete."""
    tmp = dst + ".tmp"
    run_cdo(["setyear,{}".format(year), ref, tmp])
    os.replace(tmp, dst)


def split_years(src, prefix):
    """<prefix><year>.nc for every year of src, without 29 February."""
    folder, name = os.path.split(prefix)
    os.makedirs(folder, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".split_", dir=folder)
    try:
        run_cdo(["splityear", "-del29feb", src, os.path.join(tmp, name)])
        for f in os.listdir(tmp):
            os.replace(os.path.join(tmp, f), os.path.join(folder, f))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_parallel(func, tasks, jobs):
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for fut in [pool.submit(func, *t) for t in tasks]:
            fut.result()


def run_dir(base_cfg, run_name):
    """Directory of a run as slurm-eval-crai.sh derives it from the config."""
    return os.path.join(REPO, get_cfg(base_cfg, "evaluation-dirs", "./evaluations/"),
                        get_cfg(base_cfg, "config-name"), run_name)


def with_year(path, old, new):
    """path with the year in the file name changed; None if it has no such year."""
    folder, name = os.path.split(path)
    name, n = re.subn(r"(?<!\d){}(?!\d)".format(old), str(new), name)
    return os.path.join(folder, name) if n else None


class RunFiles:
    """Files of the trained run: eval_files.json, else the config's templates."""

    def __init__(self, base_cfg, eval_config):
        self.cfg = base_cfg
        self.reg = get_cfg(base_cfg, "region", "ger")
        self.keys = var_keys(get_cfg(base_cfg, "data-types"))
        self.n_in = len(self.keys) - int(get_cfg(base_cfg, "n-target-data", "1"))
        self.statics = set(var_keys(get_cfg(base_cfg, "static-vars", "")))
        self.list_path, self.lists = None, {}
        for path in (os.path.join(run_dir(base_cfg, get_cfg(base_cfg, "run-name")), "eval_files.json"),
                     os.path.join(os.path.dirname(eval_config), "eval_files.json"),
                     eval_config[:-len(".txt")] + ".files.json"):
            if os.path.isfile(path):
                with open(path) as fh:
                    lists = json.load(fh)
                if lists and all(len(e["data"]) == len(e["masks"]) == len(self.keys)
                                 for e in lists.values()):
                    self.list_path, self.lists = path, lists
                    break
        self.first = min(self.lists) if self.lists else None      # a test year

    def candidates(self, kind, i, year):
        """Possible files of channel i (kind: data / masks) in a year."""
        key, static = self.keys[i], self.keys[i] in self.statics
        out = []
        if str(year) in self.lists:
            out.append(self.lists[str(year)][kind][i])
        elif self.first:
            path = self.lists[self.first][kind][i]
            out.append(path if static else with_year(path, self.first, year))
        if kind == "masks":
            flag = "static-mask-template" if static else "mask-file-template"
        else:
            flag = ("static-file-template" if static else
                    "data-file-template" if i < self.n_in else "target-file-template")
        tpl = get_cfg(self.cfg, flag, " ").strip()
        if tpl:
            path = subst(tpl, "" if static else year, key, self.reg)
            out.append(path)
            if kind == "masks" and not static and i < self.n_in:      # ERA5 inputs
                folder, name = os.path.split(path)
                out.append(os.path.join(folder, name.replace("cerra_dm_", "era5_dm_", 1)))
            elif kind == "masks" and not static:                      # target grid
                res = re.search(r"_[^_]*deg\.nc$", get_cfg(self.cfg, "target-file-template"))
                if res:
                    out.append(re.sub(r"_[^_]*deg\.nc$", res.group(0), path))
        return [p for p in dict.fromkeys(out) if p]

    def find(self, kind, i, year):
        return next((p for p in self.candidates(kind, i, year) if os.path.isfile(p)), None)

    def steady_masks(self):
        if self.first:
            return self.lists[self.first]["steady_masks"]
        tpl = get_cfg(self.cfg, "steady-mask-file")
        return [subst(tpl, "", k, self.reg) for k in self.keys[self.n_in:]]


def build_frame(files, years, years_dir, input_keys, dry_run, jobs=4):
    """Static, target and mask files of every year for the eval job (step 1b).
    Returns {year: {data, masks, targets, steady_masks}} in --data-types order,
    with None in place of the MPI inputs."""
    missing_in = sorted(set(input_keys) - set(files.keys))
    if missing_in:
        raise ValueError("QDM inputs not among the eval config's data types: {}".format(
            ", ".join(missing_in)))
    frame = os.path.join(years_dir, "_frame")
    dst_tpl = {"data": os.path.join(frame, "target", "{var}", "{var}_{reg}_{year}.nc"),
               "masks": os.path.join(frame, "mask", "{var}", "{var}_{reg}_{year}_mask.nc")}
    # reference for years without files: the run's test period first, then the
    # CERRA years; years of 365 days before leap years
    y1, y2 = int(get_cfg(files.cfg, "start-year")), int(get_cfg(files.cfg, "end-year"))
    ref_years = sorted(range(y1, y2 + 1), key=lambda y: y % 4 == 0) + list(range(1985, 2026))
    out = {y: {"data": [], "masks": [], "targets": [], "steady_masks": files.steady_masks()}
           for y in years}
    problems, links, copies = [], [], []

    def add(kind, i):
        key = files.keys[i]
        if key in files.statics:
            path = files.find(kind, i, ref_years[0])
            if path is None:
                problems.append((kind, key, files.candidates(kind, i, ref_years[0])))
            for y in years:
                out[y][kind].append(path)
            return
        ref = next((p for p in (files.find(kind, i, y) for y in ref_years) if p), None)
        if ref is None:
            problems.append((kind, key, files.candidates(kind, i, ref_years[0])))
        for y in years:
            dst = subst(dst_tpl[kind], y, key, files.reg)
            out[y][kind].append(dst)
            if os.path.isfile(dst) and os.path.getsize(dst) > 0:
                continue
            real = files.find(kind, i, y)
            if real:
                links.append((real, dst))
            elif ref:
                copies.append((ref, dst, y))

    for i, key in enumerate(files.keys):
        if i < files.n_in and key not in files.statics:
            for y in years:
                out[y]["data"].append(None)          # the MPI file, per member
        else:
            add("data", i)
        add("masks", i)
    problems += [("steady mask", files.keys[files.n_in + j], [p])
                 for j, p in enumerate(files.steady_masks()) if not os.path.isfile(p)]
    if problems:
        raise ValueError("files of the trained run not found:\n" + "\n".join(
            "  {:11s} {}: {}".format(kind, key, "  or  ".join(tried))
            for kind, key, tried in problems)
            + "\n(masks: notebooks/2a_grid_change_cerra_ger.py <experiment> --mode masks)")
    for y in years:
        out[y]["targets"] = out[y]["data"][files.n_in:]
    if not dry_run:
        for path in {os.path.dirname(t[1]) for t in links + copies}:
            os.makedirs(path, exist_ok=True)
        for real, dst in links:
            if os.path.lexists(dst):
                os.remove(dst)                       # broken link or empty file
            os.symlink(os.path.abspath(real), dst)
        run_parallel(set_year, copies, jobs)
    print("frame      : {} ({} new link(s), {} new placeholder(s) via cdo setyear)".format(
        frame, len(links), len(copies)))
    return out


def write_member_list(path, frame, mpi_files):
    """eval_files.json of one member: the frame with its MPI files filled in.
    Years already listed (an earlier call with other --years) are kept."""
    lists = {}
    if os.path.isfile(path):
        with open(path) as fh:
            lists = json.load(fh)
    for y, entry in frame.items():
        mpi = iter(mpi_files[y])
        data = [next(mpi) if p is None else p for p in entry["data"]]
        lists[str(y)] = dict(entry, data=data)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(lists, fh, indent=2)


def replace_line(text, flag, value):
    pat = re.compile(r"^--{}[ \t]+.*$".format(re.escape(flag)), re.M)
    if not pat.search(text):
        raise ValueError("config has no --{} line".format(flag))
    return pat.sub("--{} {}".format(flag, value), text, count=1)


def set_flag(text, line):
    """Add "--flag [value]" to a config, replacing an existing line of that flag."""
    flag = line.split()[0]
    text = re.sub(r"^{}(?=\s|$).*\n?".format(re.escape(flag)), "", text, flags=re.M)
    return text.rstrip("\n") + "\n" + line + "\n"


def member_config(base_cfg, run_name, member_run, data_tpl, years):
    """Eval config of one member: its own output directory (--run-name), the
    trained run's model (--model-run-name) and the training mean / std
    (--use-train-stats). Without the latter every year would be normalised with
    its own mean, which removes the climate change signal from the predictors."""
    cfg = replace_line(base_cfg, "run-name", member_run)
    cfg = replace_line(cfg, "data-file-template", data_tpl)
    cfg = replace_line(cfg, "start-year", str(years[0]))
    cfg = replace_line(cfg, "end-year", str(years[-1]))
    cfg = set_flag(cfg, "--model-run-name {}".format(run_name))
    return set_flag(cfg, "--use-train-stats")


def find_checkpoint(base_cfg, run_name):
    """(ckpt directory, name) the inference will use, as evaluate resolves it."""
    folder = os.path.join(REPO, get_cfg(base_cfg, "model-dir", "./snapshots/"),
                          get_cfg(base_cfg, "config-name"), run_name, "ckpt")
    want = os.environ.get("MODEL_NAMES") or get_cfg(base_cfg, "model-names", "best")
    names = [f[:-len(".pth")] for f in os.listdir(folder) if f.endswith(".pth")] \
        if os.path.isdir(folder) else []
    numbers = [n for n in names if n.isdigit()]
    if want in names:
        return folder, want
    if want in ("best", "latest", "final") and numbers:
        return folder, max(numbers, key=int)
    raise ValueError("no trained model '{}' in {}".format(want, folder))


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
    p.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 4))
    p.add_argument("--overwrite", action="store_true",
                   help="repeat years that are already finished")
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

    if not a.dry_run and shutil.which("cdo") is None:
        sys.exit("ERROR: cdo not found -- module load cdo, or use 6_srun_apply_mpi.sh")
    try:
        print("model      : {}/{}.pth".format(*find_checkpoint(base_cfg, run_name)))
    except ValueError as err:
        sys.exit("ERROR: {}".format(err))
    files = RunFiles(base_cfg, eval_config)
    print("file names : {}".format(files.list_path or "templates of the eval config "
                                   "(no eval_files.json of the run)"))
    try:
        frame = build_frame(files, years, years_dir, keys, a.dry_run, a.jobs)
    except (ValueError, RuntimeError) as err:
        sys.exit("ERROR: {}".format(err))

    # MPI inputs in --data-types order (a variable may be listed twice)
    mpi_order = [k for k in files.keys[:files.n_in] if k not in files.statics]
    # inside a Slurm job (6_srun_apply_mpi.sh) its SLURM_* settings must not
    # reach the inference jobs
    sbatch_env = {k: v for k, v in os.environ.items()
                  if not k.startswith("SLURM_") or k == "SLURM_CONF"}

    job_ids = []
    for member in members:
        # ---- 1. per-year split of the corrected files ----------------------
        splits, prefixes = [], {}
        for k in keys:
            srcs = glob.glob(os.path.join(
                qdm_dir, k, "{}_day_{}_{}_{}_*_qdm.nc".format(k, MODEL, exp, member)))
            if not srcs:
                sys.exit("ERROR: no corrected file for member {} variable {}: "
                         "{}/{}/*_day_{}_{}_{}_*_qdm.nc".format(member, k, qdm_dir, k, MODEL, exp, member))
            out_key_dir = os.path.join(years_dir, k)
            prefix = os.path.join(out_key_dir,
                                  "{}_day_{}_{}_{}_qdm_".format(k, MODEL, exp, member))
            prefixes[k] = prefix
            missing = [y for y in years if not os.path.isfile("{}{}.nc".format(prefix, y))]
            if missing:
                print("split {} -> {}<year>.nc ({} year(s) missing)".format(srcs[0], prefix,
                                                                              len(missing)))
                splits.append((srcs[0], prefix))
        if not a.dry_run:
            try:
                run_parallel(split_years, splits, a.jobs)
            except RuntimeError as err:
                sys.exit("ERROR: {}".format(err))
            gone = [f for f in ("{}{}.nc".format(prefixes[k], y) for k in keys for y in years)
                    if not os.path.isfile(f)]
            if gone:
                sys.exit("ERROR: {} yearly file(s) missing after the split, e.g. {} -- are all "
                         "--years in the corrected files?".format(len(gone), gone[0]))

        # ---- 2. per-member eval config -------------------------------------
        data_tpl = os.path.join(years_dir, "{var}",
                                "{{var}}_day_{}_{}_{}_qdm_{{year}}.nc".format(MODEL, exp, member))
        member_run = "{}/mpi-{}/{}".format(run_name, exp, member)
        cfg = member_config(base_cfg, run_name, member_run, data_tpl, years)
        out_name = "eval-cnn-cerra-{}-mpi-{}-{}.txt".format(tag, exp, member)
        out_path = os.path.join(LEVANTE, out_name)
        print("config     : {}".format(out_name))
        print("output     : {}/data/".format(run_dir(base_cfg, member_run)))
        if not a.dry_run:
            with open(out_path, "w") as fh:
                fh.write(cfg)
            write_member_list(
                os.path.join(run_dir(base_cfg, member_run),
                             "eval_files.json"),
                frame, {y: ["{}{}.nc".format(prefixes[k], y) for k in mpi_order] for y in years})

        # ---- 3. submit one inference job per member -------------------------
        cmd = ["sbatch", "-J", "crai-eval-{}".format(out_name[:-4]),
               "--output=eval_slurm_output/%x.o%j", "--error=eval_slurm_output/%x.e%j",
               "--export=ALL,CONFIG_FILE={},REPO_DIR={},SKIP_EXISTING={}".format(
                   out_name, REPO, 0 if a.overwrite else 1)]
        if a.dependency:
            cmd += ["--dependency=afterok:{}".format(a.dependency)]
        cmd.append(os.path.join(REPO, "input", "slurm-scripts", "slurm-eval-crai.sh"))
        print("submit     : " + " ".join(cmd))
        if not a.dry_run:
            os.makedirs(os.path.join(REPO, "eval_slurm_output"), exist_ok=True)
            jid = subprocess.run(cmd, check=True, cwd=REPO, env=sbatch_env,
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
