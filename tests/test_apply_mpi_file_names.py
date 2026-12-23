"""Step 6 finds the files of a trained run under their real names (ERA5 masks are
era5_dm_*, not cerra_dm_*) and writes an exact file list for every member."""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys

import pytest

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(REPO, "notebooks"))
spec = importlib.util.spec_from_file_location(
    "apply_mpi", os.path.join(REPO, "input", "slurm-scripts", "6_apply_mpi_qdm.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
KEY = "tp-ger32-startday-hurdle-asym-localnorm-gerbox-era5"


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A trained run as the generator writes it, all files (empty) under tmp_path."""
    import cerra_experiment_config as cfg
    c = cfg.EXPERIMENTS[KEY]
    names = cfg.experiment_names(KEY, c)
    monkeypatch.setattr(cfg, "_dump", lambda *a, **k: None)
    with contextlib.redirect_stdout(io.StringIO()):
        flags = cfg.write_json_lists(KEY, c)[0]
    root = str(tmp_path / "work")

    def local(text):
        return text.replace("/work/uo1075/u244085", root)
    text = local(cfg.render_eval_config(KEY, c, flags, names))
    lists = json.loads(local(json.dumps(cfg.eval_file_lists(KEY, c))))
    conf = tmp_path / "eval-cnn-cerra-{}.txt".format(names[1][len("cerra-"):])
    conf.write_text(text)
    monkeypatch.setattr(A, "REPO", str(tmp_path))
    monkeypatch.setattr(A, "var_keys", lambda n: [cfg._VARTAB.key_of(v) for v in n.split(",") if v])
    monkeypatch.setattr(A, "run_cdo", lambda args: shutil.copy(args[-2], args[-1]))
    for y, entry in lists.items():
        for path in (p for files in entry.values() for p in files):
            for year in (y, 1990):
                p = A.with_year(path, y, year) or path
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "w") as fh:
                    fh.write("x")
    return text, str(conf), lists, names


def _frame(run, tmp_path, years, with_list):
    text, conf, lists, names = run
    if with_list:
        path = os.path.join(A.run_dir(text, names[1]), "eval_files.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(lists, fh)
    files = A.RunFiles(text, conf)
    assert bool(files.list_path) == with_list
    inputs = [k for k in files.keys[:files.n_in] if k not in files.statics]
    return files, inputs, A.build_frame(files, years, str(tmp_path / "years"), inputs, False, 2)


@pytest.mark.parametrize("with_list", [True, False])
def test_frame(run, tmp_path, with_list):
    files, inputs, frame = _frame(run, tmp_path, [1990, 2021, 2050], with_list)
    masks = dict(zip(files.keys, frame[1990]["masks"]))
    assert "era5_dm_q850_era5_1990" in os.path.realpath(masks["q850_era5"])
    for y, entry in frame.items():
        assert entry["data"].count(None) == len(inputs)
        for p in entry["masks"] + entry["targets"] + entry["steady_masks"] + entry["data"]:
            assert p is None or os.path.isfile(p)
    assert not os.path.islink(frame[2050]["targets"][0])       # placeholder
    # statics: the same files as in the trained run
    ref = run[2]["2020"]
    for i, k in enumerate(files.keys):
        if k in files.statics:
            assert frame[2050]["data"][i] == ref["data"][i]
            assert frame[2050]["masks"][i] == ref["masks"][i]


def test_member_list_order_and_merge(run, tmp_path):
    files, inputs, frame = _frame(run, tmp_path, [1990], True)
    path = str(tmp_path / "m" / "eval_files.json")
    A.write_member_list(path, frame, {1990: ["mpi_" + k for k in inputs]})
    A.write_member_list(path, {2050: frame[1990]}, {2050: ["mpi_" + k for k in inputs]})
    with open(path) as fh:
        out = json.load(fh)
    assert sorted(out) == ["1990", "2050"]
    data = dict(zip(files.keys, out["1990"]["data"]))
    assert all(data[k] == "mpi_" + k for k in inputs) and None not in out["1990"]["data"]


def test_missing_mask_is_named(run, tmp_path):
    for d, _, names in os.walk(str(tmp_path / "work")):
        for n in names:
            if "mask" in n and "_q850_era5_" in n:
                os.remove(os.path.join(d, n))
    with pytest.raises(ValueError, match="q850_era5.*era5_dm_"):
        _frame(run, tmp_path, [2050], False)
