import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))
import experiment_mpi_inputs as M  # noqa: E402


def test_tp_startday_inputs():
    reg, keys = M.mpi_inputs(["tp-ger32-startday-*"])
    assert reg == "ger32"
    assert {"q850_era5", "z500_era5", "q850_lead1", "mslp_lead1_era5"} <= set(keys)
    assert "orography" not in keys and len(keys) == len(set(keys))


def test_errors():
    with pytest.raises(ValueError, match="different boxes"):
        M.mpi_inputs(["tp-*", "rzwc-*"])
    with pytest.raises(ValueError, match="no experiment"):
        M.mpi_inputs(["nope"])


def _write_eval_config(folder, key, drop=()):
    """Eval config of a current experiment as the generator renders it; `drop`:
    data types removed afterwards (= a run trained before they were added)."""
    import contextlib
    import io
    import cerra_experiment_config as cfg
    c = cfg.EXPERIMENTS[key]
    names = cfg.experiment_names(key, c)
    old, cfg._dump = cfg._dump, lambda *a, **k: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            flags = cfg.write_json_lists(key, c)[0]
    finally:
        cfg._dump = old
    text = cfg.render_eval_config(key, c, flags, names)
    line = next(x for x in text.splitlines() if x.startswith("--data-types "))
    kept = [v for v in line.split()[1].split(",") if v not in drop]
    text = text.replace(line, "--data-types " + ",".join(kept))
    path = os.path.join(str(folder), "eval-cnn-cerra-{}.txt".format(names[1][len("cerra-"):]))
    with open(path, "w") as fh:
        fh.write(text)
    return path, names


def test_eval_config_equals_experiment(tmp_path):
    import cerra_experiment_config as cfg
    for key, c in cfg.EXPERIMENTS.items():
        path, names = _write_eval_config(tmp_path, key)
        run = M.read_eval_config(path)
        reg, keys = M.mpi_inputs([key])
        assert (run["region"], run["inputs"]) == (reg, keys), key
        assert (run["config_name"], run["run_name"]) == tuple(names)
        assert run["targets"] == cfg.cfg_targets(c, key)


def test_eval_config_of_older_run(tmp_path):
    key = "tp-ger32-startday-hurdle-asym-localnorm-gerbox-era5"
    path, _ = _write_eval_config(tmp_path, key, drop=("q500_era5", "t500_era5"))
    inputs = M.read_eval_config(path)["inputs"]
    assert "q500_era5" not in inputs and "z500_era5" in inputs
    # the training config of the same run is accepted instead
    train = os.path.join(str(tmp_path), os.path.basename(path).replace("eval-", "train-", 1))
    assert M.read_eval_config(train)["path"] == path


def test_eval_config_errors(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        M.read_eval_config("eval-cnn-cerra-nope.txt")
    path, names = _write_eval_config(tmp_path, "tp-ger32-startday-hurdle-asym-localnorm-gerbox-era5")
    text = open(path).read().replace(names[1], names[1] + "/mpi-historical/r1i1p1f1")
    member = tmp_path / "eval-cnn-cerra-member.txt"
    member.write_text(text)
    with pytest.raises(ValueError, match="per-member"):
        M.read_eval_config(str(member))
