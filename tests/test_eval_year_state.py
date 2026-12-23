"""slurm-eval-crai.sh leaves out years that are finished with the same model,
inputs and settings."""
import importlib.util
import os

import pytest

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location(
    "eval_year_state", os.path.join(REPO, "input", "slurm-scripts", "eval_year_state.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
OUT = "cerra_dm_tp_2015_crai_{}.nc"


@pytest.fixture
def run(tmp_path):
    ckpt = tmp_path / "snapshots" / "tp" / "x" / "ckpt"
    ckpt.mkdir(parents=True)
    (ckpt / "best.pth").write_text("model")
    data = tmp_path / "evaluations" / "tp" / "x" / "mpi-ssp370" / "r1" / "data"
    data.mkdir(parents=True)
    (tmp_path / "in.nc").write_text("input")
    conf = tmp_path / "eval.txt"
    conf.write_text("--run-name x/mpi-ssp370/r1\n--model-run-name x\n--config-name tp\n"
                    "--model-dir {0}/snapshots\n--evaluation-dirs {0}/evaluations\n"
                    "--start-year 2015\n".format(tmp_path))

    def state():
        return S.input_state(str(conf), "best", str(tmp_path / "in.nc"))
    for kind in ("output", "sample"):
        (data / OUT.format(kind)).write_text(kind)
    S.mark(str(conf), 2015, state())
    return str(conf), state, data, ckpt, tmp_path


def test_finished_year(run):
    conf, state, data, ckpt, root = run
    assert S.is_finished(conf, 2015, state())
    assert not S.is_finished(conf, 2016, state())
    # another period or batch size gives the same result
    with open(conf, "a") as fh:
        fh.write("--partitions 2\n--end-year 2030\n")
    assert S.is_finished(conf, 2015, state())
    S.main(["clear", conf, "2015"])
    assert not S.is_finished(conf, 2015, state())


@pytest.mark.parametrize("change", ["model", "input", "setting", "missing", "truncated"])
def test_changes_repeat_the_year(run, change):
    conf, state, data, ckpt, root = run
    if change == "model":
        (ckpt / "best.pth").write_text("retrained")
    elif change == "input":
        (root / "in.nc").write_text("new bias correction")
    elif change == "setting":
        with open(conf, "a") as fh:
            fh.write("--use-train-stats\n")
    elif change == "missing":
        (data / OUT.format("sample")).unlink()
    else:
        (data / OUT.format("output")).write_text("")
    assert not S.is_finished(conf, 2015, state())


def test_temporary_files_do_not_count(run):
    conf, state, data, ckpt, root = run
    (data / "cerra_dm_tp_2016_crai_output.1-216.nc").write_text("x")
    S.mark(conf, 2016, state())
    assert not S.is_finished(conf, 2016, state())
