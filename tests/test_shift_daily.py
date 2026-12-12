"""Lag / lead / start-day products across year boundaries (needs cdo)."""
import importlib.util
import shutil
import subprocess
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "input" / "slurm-scripts"
pytestmark = pytest.mark.skipif(shutil.which("cdo") is None, reason="cdo not installed")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _year_file(tmp, y, drop29=False):
    """daily file of year y, value = step number + 1000*(y-2000)"""
    (tmp / "g.txt").write_text("gridtype=lonlat\nxsize=2\nysize=2\nxfirst=0\nxinc=1\n"
                               "yfirst=50\nyinc=1\n")
    n = 366 if y % 4 == 0 else 365
    out = tmp / f"src_{y}.nc"
    ops = ["-del29feb"] if drop29 else []
    subprocess.run(["cdo", "-s", "-O", "-f", "nc4", *ops,
                    f"-expr,tp=const+ctimestep()+{(y - 2000) * 1000}",
                    f"-settaxis,{y}-01-01,06:00:00,1day", f"-duplicate,{n}",
                    f"-const,0,{tmp / 'g.txt'}", str(out)], check=True)
    return out


def _vals(path):
    out = subprocess.run(["cdo", "-s", "outputf,%g,1", "-fldmean", str(path)],
                         capture_output=True, text=True, check=True).stdout.split()
    return [float(x) for x in out]


def test_shift_daily_lag_lead(tmp_path):
    sd = _load("shift_daily", "shift_daily.py")
    for y in (2000, 2001):
        _year_file(tmp_path, y)
    src = str(tmp_path / "src_{year}.nc")
    assert sd.main(["--src", src, "--dst", str(tmp_path / "lag_{year}.nc"),
                    "--years", "2000-2001", "--days", "1"]) == 0
    assert sd.main(["--src", src, "--dst", str(tmp_path / "lead_{year}.nc"),
                    "--years", "2000-2001", "--days", "-1"]) == 0
    lag01, lead00 = _vals(tmp_path / "lag_2001.nc"), _vals(tmp_path / "lead_2000.nc")
    assert len(lag01) == 365 and lag01[0] == 366 and lag01[1] == 1001   # Dec 31 2000
    assert len(lead00) == 366 and lead00[0] == 2 and lead00[-1] == 1001  # Jan 1 2001
    assert _vals(tmp_path / "lag_2000.nc")[0] == 1      # no 1999: own value
    assert _vals(tmp_path / "lead_2001.nc")[-1] == 1365  # no 2002: own value
    names = subprocess.run(["cdo", "-s", "showname", str(tmp_path / "lead_2000.nc")],
                           capture_output=True, text=True).stdout.split()
    assert names == ["tp_lead1"]


def test_cerra_relabel_start(tmp_path):
    pc = _load("pc_cerra", "pre_process_cerra_indv_years_with_sub.py")
    pc.clean_axes = lambda *a, **k: None
    cur, nxt = _year_file(tmp_path, 2000, drop29=True), _year_file(tmp_path, 2001, drop29=True)
    cfg = pc.Cfg.__new__(pc.Cfg)
    object.__setattr__(cfg, "lags", ())
    object.__setattr__(cfg, "leads", ())
    object.__setattr__(cfg, "relabel_start", True)
    assert pc.Cfg.shift_specs.fget(cfg) == [("startday", -1)]
    issues = []
    job = types.SimpleNamespace(
        c=types.SimpleNamespace(force_data=True, years=(2000, 2001), tmp_dir=tmp_path),
        year=2000, pre="", field_names=lambda src: ["tp"], log=lambda m: None,
        issue=issues.append)
    out = tmp_path / "startday_2000.nc"
    assert pc.YearJob.shift_one(job, -1, "startday", cur, nxt, out)
    v = _vals(out)
    # dm(d+1): Feb 28 (step 59) gets Mar 1 (= 61 before Feb 29 was dropped),
    # Dec 31 gets the first 2001 value (window 31 Dec 06 -> 1 Jan 06 UTC)
    assert len(v) == 365 and v[0] == 2 and v[58] == 61 and v[-1] == 1001
    assert not issues
