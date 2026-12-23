"""MPI-GE member runs: own output directory, model and statistics of the trained run."""
import importlib.util
import os
import re

import numpy as np
import pytest

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location(
    "apply_mpi_model", os.path.join(REPO, "input", "slurm-scripts", "6_apply_mpi_qdm.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

BASE = """--run-name cerra-x
--config-name tp_startday
--model-dir ./snapshots/
--model-names best
--data-file-template a_{year}.nc
--start-year 2020
--end-year 2025
--normalize-data
"""


def _lines(text, flag):
    return re.findall(r"^{}(?:[ \t].*)?$".format(flag), text, flags=re.M)


def test_member_config_uses_trained_model_and_stats():
    cfg = A.member_config(BASE, "cerra-x", "cerra-x/mpi-historical/r1i1p1f1",
                          "m_{year}.nc", [1985, 2014])
    assert _lines(cfg, "--run-name") == ["--run-name cerra-x/mpi-historical/r1i1p1f1"]
    assert _lines(cfg, "--model-run-name") == ["--model-run-name cerra-x"]
    assert _lines(cfg, "--use-train-stats") == ["--use-train-stats"]
    assert _lines(cfg, "--start-year") == ["--start-year 1985"]
    # writing it twice does not duplicate flags
    again = A.set_flag(A.set_flag(cfg, "--use-train-stats"), "--model-run-name cerra-x")
    assert sorted(again.split("\n")) == sorted(cfg.split("\n"))


def test_find_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "REPO", str(tmp_path))
    monkeypatch.delenv("MODEL_NAMES", raising=False)
    with pytest.raises(ValueError, match="no trained model"):
        A.find_checkpoint(BASE, "cerra-x")
    ckpt = tmp_path / "snapshots" / "tp_startday" / "cerra-x" / "ckpt"
    ckpt.mkdir(parents=True)
    (ckpt / "5000.pth").write_text("")
    (ckpt / "10000.pth").write_text("")
    assert A.find_checkpoint(BASE, "cerra-x")[1] == "10000"
    (ckpt / "best.pth").write_text("")
    assert A.find_checkpoint(BASE, "cerra-x")[1] == "best"


@pytest.mark.parametrize("extra,expected", [
    ("", "cerra-x/mpi-historical/r1"), ("--model-run-name cerra-x\n", "cerra-x")])
def test_model_dir_follows_model_run_name(tmp_path, extra, expected):
    from climatereconstructionai import config as cfg
    conf = tmp_path / "eval.txt"
    conf.write_text("--run-name cerra-x/mpi-historical/r1\n--config-name tp_startday\n"
                    "--model-dir snapshots\n--data-types tp_startday\n"
                    "--evaluation-dirs {}\n{}".format(tmp_path / "evaluations", extra))
    cfg.set_evaluate_args(str(conf))
    assert os.path.normpath(cfg.model_dir) == os.path.join(
        "snapshots", "tp_startday", expected, "ckpt")
    assert cfg.evaluation_dirs[0].endswith(os.path.join("tp_startday", "cerra-x/mpi-historical/r1"))


def test_evaluate_has_no_undefined_batch_function():
    with open(os.path.join(REPO, "climatereconstructionai", "evaluate.py")) as fh:
        src = fh.read()
    assert not re.search(r"(?<!\w)get_batch_size\(", src)
