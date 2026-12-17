#!/usr/bin/env python3
"""MPI-GE variables an experiment of cerra_experiment_config.py needs.

    python3 notebooks/experiment_mpi_inputs.py EXPERIMENT[,EXPERIMENT...]
    -> one line "REGION KEY[,KEY...]" (for --reg and --era5-vars of
       input/slurm-scripts/submit-qdm-mpige.sh, which calls this for --experiment)

EXPERIMENT is a key of EXPERIMENTS, wildcards allowed (quote them); several
experiments are merged and must share one box. Only the dynamic inputs are
listed: statics and targets do not come from MPI-GE.
"""
import fnmatch
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cerra_experiment_config as cfg  # noqa: E402


def mpi_inputs(patterns, experiments=None, table=None):
    """(region, [keys]) of the experiments matching the names / wildcards."""
    experiments = cfg.EXPERIMENTS if experiments is None else experiments
    table = cfg._VARTAB if table is None else table
    names = []
    for p in patterns:
        hits = [k for k in experiments if fnmatch.fnmatchcase(k, p)]
        if not hits:
            raise ValueError("no experiment matches {!r}; available:\n  {}".format(
                p, "\n  ".join(experiments)))
        names += hits
    regs = sorted({experiments[n].get("reg", cfg.reg) for n in names})
    if len(regs) != 1:
        raise ValueError("experiments on different boxes ({}): submit one box at a "
                         "time".format(", ".join(regs)))
    keys = [k for k in dict.fromkeys(v for n in names for v in experiments[n]["input_vars"])
            if not table.is_static(k)]
    usable = set(table.era5_keys())
    bad = [k for k in keys if k not in usable]
    if bad:
        raise ValueError("inputs without an ERA5 reference and MPI source: {} (use the "
                         "-era5 version of the experiment)".format(", ".join(bad)))
    return regs[0], keys


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    try:
        region, found = mpi_inputs([p for p in sys.argv[1].split(",") if p])
    except ValueError as err:
        sys.exit("ERROR: {}".format(err))
    print(region, ",".join(found))
