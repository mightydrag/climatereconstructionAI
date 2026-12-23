#!/usr/bin/env python3
"""MPI-GE variables a trained run or an experiment needs.

    python3 notebooks/experiment_mpi_inputs.py EVAL_CONFIG
    python3 notebooks/experiment_mpi_inputs.py EXPERIMENT[,EXPERIMENT...]
    -> one line "REGION KEY[,KEY...]" (for --reg and --era5-vars of
       input/slurm-scripts/submit-qdm-mpige.sh, which calls this for
       --eval-config / --experiment)

    python3 notebooks/experiment_mpi_inputs.py --run EVAL_CONFIG
    -> one line "REGION CONFIG_NAME RUN_NAME TARGET PATH" (7_evaluate_mpi.sh)

EVAL_CONFIG (a name or path ending in .txt) is input/levante/eval-cnn-cerra-<run>.txt
of a trained run. It holds the inputs the model was trained with, so later
changes of cerra_experiment_config.py do not matter; that file is not read.
A bare file name is looked up in input/levante, and the training config
(train-cnn-...) of the same run is accepted in place of the eval config.

EXPERIMENT is a key of EXPERIMENTS in its CURRENT definition, wildcards allowed
(quote them); several experiments are merged and must share one box.

Only the dynamic inputs are listed: statics and targets do not come from MPI-GE.
"""
import fnmatch
import importlib.util
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LEVANTE = os.path.join(REPO, "input", "levante")


def _load_table():
    """climatereconstructionai/variables.py without importing the package."""
    spec = importlib.util.spec_from_file_location(
        "crai_variables", os.path.join(REPO, "climatereconstructionai", "variables.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_usable(keys, table):
    usable = set(table.era5_keys())
    bad = [k for k in keys if k not in usable]
    if bad:
        raise ValueError("inputs without an ERA5 reference and MPI source: {} (use the "
                         "-era5 version of the experiment)".format(", ".join(bad)))


# ---- from the current experiment definition ----------------------------------
def mpi_inputs(patterns, experiments=None, table=None):
    """(region, [keys]) of the experiments matching the names / wildcards."""
    if experiments is None or table is None:
        sys.path.insert(0, HERE)
        import cerra_experiment_config as cfg
        experiments = cfg.EXPERIMENTS if experiments is None else experiments
        table = cfg._VARTAB if table is None else table
        default_reg = cfg.reg
    else:
        default_reg = None
    names = []
    for p in patterns:
        hits = [k for k in experiments if fnmatch.fnmatchcase(k, p)]
        if not hits:
            raise ValueError("no experiment matches {!r}; available:\n  {}".format(
                p, "\n  ".join(experiments)))
        names += hits
    regs = sorted({experiments[n].get("reg", default_reg) for n in names})
    if len(regs) != 1:
        raise ValueError("experiments on different boxes ({}): submit one box at a "
                         "time".format(", ".join(regs)))
    keys = [k for k in dict.fromkeys(v for n in names for v in experiments[n]["input_vars"])
            if not table.is_static(k)]
    _check_usable(keys, table)
    return regs[0], keys


# ---- from the eval config of a trained run -----------------------------------
def is_config(name):
    """True if a command line argument is a config file, not an experiment name."""
    return str(name).endswith(".txt")


def find_eval_config(name):
    """Path of an eval config given as path, bare file name or training config."""
    folder, base = os.path.split(str(name))
    bases = [base]
    if base.startswith("train-"):
        bases = ["eval-" + base[len("train-"):]]
    tried = []
    for b in bases:
        for d in dict.fromkeys([folder or ".", LEVANTE]):
            path = os.path.join(d, b)
            if os.path.isfile(path):
                return os.path.abspath(path)
            tried.append(path)
    raise ValueError("eval config not found: {}".format(", ".join(tried)))


def get_flag(text, flag, default=None):
    """Value of "--<flag> <value>" in a config text."""
    m = re.search(r"^--{}[ \t]+(\S+)".format(re.escape(flag)), text, re.M)
    if m:
        return m.group(1)
    if default is None:
        raise ValueError("config has no --{} line (is it an eval config?)".format(flag))
    return default


def read_eval_config(name, table=None):
    """What steps 5-7 need to know about a trained run, from its eval config:
    dict(path, text, region, inputs, targets, config_name, run_name)."""
    table = _load_table() if table is None else table
    path = find_eval_config(name)
    with open(path) as fh:
        text = fh.read()
    run_name = get_flag(text, "run-name")
    if "/mpi-" in run_name or "-mpi-" in run_name:
        raise ValueError("{} is a per-member config written by step 6; pass the eval "
                         "config of the trained run".format(path))
    if not re.search(r"^--n-highres-inputs[ \t]", text, re.M):
        raise ValueError("{} is not a native-input run: the QDM files are 2 deg, only "
                         "input_grid=\"native\" models read them directly".format(path))

    def keys(names):
        return [table.key_of(v) for v in names.split(",") if v]

    data = keys(get_flag(text, "data-types"))
    n_target = int(get_flag(text, "n-target-data", "1"))
    statics = set(keys(get_flag(text, "static-vars", ","))) - {""}
    inputs = [k for k in dict.fromkeys(data[:len(data) - n_target])
              if k not in statics and not table.is_static(k)]
    _check_usable(inputs, table)
    return dict(path=path, text=text, region=get_flag(text, "region"), inputs=inputs,
                targets=data[len(data) - n_target:],
                config_name=get_flag(text, "config-name"), run_name=run_name)


if __name__ == "__main__":
    args = sys.argv[1:]
    run_mode = args[:1] == ["--run"]
    args = args[1:] if run_mode else args
    if len(args) != 1 or args[0] in ("-h", "--help"):
        sys.exit(__doc__)
    try:
        if run_mode:
            r = read_eval_config(args[0])
            print(r["region"], r["config_name"], r["run_name"], r["targets"][0], r["path"])
        elif is_config(args[0]):
            r = read_eval_config(args[0])
            print(r["region"], ",".join(r["inputs"]))
        else:
            region, found = mpi_inputs([p for p in args[0].split(",") if p])
            print(region, ",".join(found))
    except ValueError as err:
        sys.exit("ERROR: {}".format(err))
