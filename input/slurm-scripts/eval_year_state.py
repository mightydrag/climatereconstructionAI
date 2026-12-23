#!/usr/bin/env python3
"""Which years of an evaluation run are finished (used by slurm-eval-crai.sh).

    eval_year_state.py state CONFIG MODEL_NAMES FILES   -> print the state of the inputs
    eval_year_state.py check CONFIG YEAR STATE          -> exit 0 if YEAR is finished
    eval_year_state.py mark  CONFIG YEAR STATE          -> remember YEAR as finished
    eval_year_state.py clear CONFIG YEAR                -> forget it

After a year has been evaluated, <evaluation dir>/finished/<year>.json stores its
output files (name, size) and the state it was made from: the eval config, the
checkpoint and the input files (size and time of change). A year is finished if
all output files are still there and the state is the same, so a retrained model,
new inputs or a changed setting are evaluated again.
"""
import hashlib
import json
import os
import re
import sys

# settings that do not change the result
IGNORED = ("start-year", "end-year", "partitions", "maxmem", "eval-batch-mode")


def get_cfg(text, flag, default=None):
    m = re.search(r"^--{}[ \t]+(\S+)".format(re.escape(flag)), text, re.M)
    return m.group(1) if m else default


def read(config):
    with open(config) as fh:
        return fh.read()


def file_state(path):
    st = os.stat(path)
    return [path, st.st_size, st.st_mtime_ns]


def checkpoints(text, names):
    """Checkpoint files as evaluate resolves them (best -> last number)."""
    folder = os.path.join(get_cfg(text, "model-dir", "snapshots/ckpt/"), get_cfg(text, "config-name", ""),
                          get_cfg(text, "model-run-name") or get_cfg(text, "run-name", ""), "ckpt")
    found = []
    for name in names.split(","):
        path = os.path.join(folder, name + ".pth")
        if not os.path.isfile(path) and name in ("best", "latest", "final"):
            numbers = [f[:-4] for f in os.listdir(folder) if f.endswith(".pth") and f[:-4].isdigit()]
            path = os.path.join(folder, max(numbers, key=int) + ".pth")
        found.append(path)
    return found


def input_state(config, names, files):
    text = read(config)
    lines = sorted(x.strip() for x in text.splitlines()
                   if x.strip().startswith("--") and x.split()[0][2:] not in IGNORED)
    paths = checkpoints(text, names) + [f for f in files.split(",") if f]
    content = json.dumps([lines, [file_state(p) for p in paths]])
    return hashlib.md5(content.encode()).hexdigest()


def run_dir(config):
    text = read(config)
    return os.path.join(get_cfg(text, "evaluation-dirs", "./evaluations/"),
                        get_cfg(text, "config-name", ""), get_cfg(text, "run-name", ""))


def marker(config, year):
    return os.path.join(run_dir(config), "finished", "{}.json".format(year))


def outputs(config, year):
    """Final output files of a year (without the temporary ..._output.1-216.nc)."""
    folder = os.path.join(run_dir(config), "data")
    pat = re.compile(r".*_{}_crai_[A-Za-z_]+\.nc$".format(year))
    return {f: os.path.getsize(os.path.join(folder, f))
            for f in sorted(os.listdir(folder)) if pat.match(f)}


def is_finished(config, year, state):
    try:
        with open(marker(config, year)) as fh:
            old = json.load(fh)
        now = outputs(config, year)
    except (OSError, ValueError):
        return False
    return bool(old["files"]) and old["state"] == state and \
        all(now.get(f) == size for f, size in old["files"].items())


def mark(config, year, state):
    path = marker(config, year)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump({"state": state, "files": outputs(config, year)}, fh, indent=1)
    os.replace(path + ".tmp", path)


def main(argv):
    action, config = argv[0], argv[1]
    if action == "state":
        print(input_state(config, argv[2], argv[3]))
    elif action == "check":
        return 0 if is_finished(config, argv[2], argv[3]) else 1
    elif action == "mark":
        mark(config, argv[2], argv[3])
    elif action == "clear":
        if os.path.isfile(marker(config, argv[2])):
            os.remove(marker(config, argv[2]))
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
