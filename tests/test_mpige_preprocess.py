"""Tests of notebooks/mpige_preprocess.py (dry runs on a mock CMIP6 pool)."""
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "notebooks", "mpige_preprocess.py")


@pytest.fixture(scope="module")
def mp():
    spec = importlib.util.spec_from_file_location("mpige_preprocess", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()


@pytest.fixture
def pool(tmp_path):
    """historical 1990-2014 and ssp585/ssp126 2015-2100 for r1/r2, day/pr and day/tas."""
    root = tmp_path / "CMIP6" / "data"
    for mem in ("r1i1p1f1", "r2i1p1f1"):
        for var in ("pr", "tas"):
            for y in range(1990, 2015, 5):
                _touch(str(root / "CMIP/MPI-M/MPI-ESM1-2-LR/historical" / mem / "day"
                           / var / "gn/v20190710"
                           / "{}_day_MPI-ESM1-2-LR_historical_{}_gn_{}0101-{}1231.nc"
                           .format(var, mem, y, y + 4)))
            for scen in ("ssp585", "ssp126"):
                for a, b in ((2015, 2034), (2035, 2100)):
                    _touch(str(root / "ScenarioMIP/MPI-M/MPI-ESM1-2-LR" / scen / mem
                               / "day" / var / "gn/v20190710"
                               / "{}_day_MPI-ESM1-2-LR_{}_{}_gn_{}0101-{}1231.nc"
                               .format(var, scen, mem, a, b)))
        _touch(str(root / "CMIP/MPI-M/MPI-ESM1-2-LR/historical" / mem / "Eday"
                   / "mrsol" / "gn/v20190710"
                   / "mrsol_Eday_MPI-ESM1-2-LR_historical_{}_gn_19900101-20141231.nc"
                   .format(mem)))
    grid = tmp_path / "cerra_2deg.nc"
    grid.touch()
    return root, grid, tmp_path / "out"


def _run(mp, pool, capsys, *extra):
    root, grid, out = pool
    rc = mp.main(["--grid-from", str(grid), "--out", str(out), "--pool", str(root),
                  "--dry-run", *extra])
    assert rc == 0
    return capsys.readouterr().out


def _cmds(stdout):
    return [line[2:] for line in stdout.splitlines() if line.startswith("$ ")]


def test_rolling_chains(mp):
    ex = [("historical", 1996, 2014), ("ssp585", 2015, 2100), ("ssp126", 2015, 2100)]
    assert mp.rolling_chains(ex) == [ex[:2], [ex[0], ex[2]]]
    assert mp.rolling_chains(ex[:1]) == [ex[:1]]
    assert mp.rolling_chains(ex[1:2]) == [[ex[1]]]


def test_build_rolling_cmds_trailing_and_centered(mp):
    roll, base = mp.ROLLING["tp_30dsum"], mp.VARIABLES["tp"]
    cmds = mp.build_rolling_cmds(roll, base, ["a.nc", "b.nc"], 1995, 2100,
                                 [(1996, 2014, "h.tmp"), (2015, 2100, "s.tmp")],
                                 "g.txt", "w.nc", "cont.nc", "cdo", 1, None, "trailing")
    main = cmds[0]
    assert main[main.index("--timestat_date") + 1] == "last"
    # cdo applies operators right to left: unit conversion, then the running sum
    assert main.index("-runsum,30") < main.index("-mulc,86400")
    assert "-setname,tp_30dsum" in main and "-selyear,1995/2100" in main
    assert main[-3:] == ["a.nc", "b.nc", "cont.nc"]
    assert cmds[1][-3:] == ["-selyear,1996/2014", "cont.nc", "h.tmp"]
    assert cmds[2][-3:] == ["-selyear,2015/2100", "cont.nc", "s.tmp"]
    centered = mp.build_rolling_cmds(roll, base, ["a.nc"], 1995, 2000, [], "g", "w",
                                     "c", "cdo", 1, None, "centered")[0]
    assert centered[centered.index("--timestat_date") + 1] == "middle"
    mean = mp.build_rolling_cmds(mp.ROLLING["t2m_10dmean"], mp.VARIABLES["t2m"],
                                 ["a.nc"], 1995, 2000, [], "g", "w", "c", "cdo", 1,
                                 None, "trailing")[0]
    assert "-runmean,10" in mean and "-setname,2t_10dmean" in mean


def test_dry_run_rolling_continuous_with_spin_up(mp, pool, capsys):
    out = _run(mp, pool, capsys, "--experiments", "historical:1996-2014",
               "ssp585:2015-2100", "--vars", "t2m,tp_30dsum", "--members", "1")
    cmds = _cmds(out)
    rolling = [c for c in cmds if "-runsum,30" in c]
    assert len(rolling) == 1
    c = rolling[0]
    assert "-selyear,1995/2100" in c  # one spin-up year
    assert "historical_r1i1p1f1_gn_19950101-19991231.nc" in c
    assert "historical_r1i1p1f1_gn_19900101-19941231.nc" not in c
    assert "ssp585_r1i1p1f1_gn_20150101-20341231.nc" in c
    assert "r2i1p1f1" not in c
    splits = [x for x in cmds if "continuous.nc.tmp" in x and "-runsum" not in x]
    assert any("-selyear,1996/2014" in x and
               "tp_30dsum_day_MPI-ESM1-2-LR_historical_r1i1p1f1_1996-2014.nc.tmp" in x
               for x in splits)
    assert any("-selyear,2015/2100" in x and
               "tp_30dsum_day_MPI-ESM1-2-LR_ssp585_r1i1p1f1_2015-2100.nc.tmp" in x
               for x in splits)
    assert "--vars 2t,tp_30dsum  --keys 2t=t2m  --ratio-vars tp_30dsum" in out


def test_dry_run_two_scenarios_write_historical_once(mp, pool, capsys):
    out = _run(mp, pool, capsys, "--experiments", "historical:1996-2014",
               "ssp585:2015-2100", "ssp126:2015-2100", "--vars", "tp_10dsum",
               "--members", "1-2")
    cmds = _cmds(out)
    assert sum("-runsum,10" in c for c in cmds) == 4  # 2 chains x 2 members
    hist = [c for c in cmds if c.endswith("historical_r1i1p1f1_1996-2014.nc.tmp")]
    assert len(hist) == 1
    assert any(c.endswith("ssp126_r2i1p1f1_2015-2100.nc.tmp") for c in cmds)


def test_dry_run_scenario_only_uses_historical_spin_up(mp, pool, capsys):
    out = _run(mp, pool, capsys, "--experiments", "ssp585:2015-2100",
               "--vars", "tp_10dsum", "--members", "1")
    c = [x for x in _cmds(out) if "-runsum,10" in x][0]
    assert "-selyear,2014/2100" in c
    assert "historical_r1i1p1f1_gn_20100101-20141231.nc" in c
    assert not any("_historical_r1i1p1f1_" in x and x.endswith(".nc.tmp")
                   and "tp_10dsum_day" in x for x in _cmds(out))


def test_unknown_var_rejected(mp, pool, capsys):
    root, grid, out = pool
    with pytest.raises(SystemExit):
        mp.main(["--grid-from", str(grid), "--out", str(out), "--pool", str(root),
                 "--dry-run", "--vars", "tp_60dsum"])


def test_build_lag_cmds_lag_and_lead(mp):
    base = mp.VARIABLES["tp"]
    lag = mp.build_lag_cmds(mp.LAGGED["tp_era5_lag1"], base, ["a.nc", "b.nc"], 1995, 2100,
                            [(1996, 2014, "h.tmp"), (2015, 2100, "s.tmp")],
                            "g.txt", "w.nc", "cont.nc", "cdo", 1, None)
    raw = lag[0]
    assert "-mulc,86400" in raw and "-selyear,1995/2100" in raw
    assert raw[-3:] == ["a.nc", "b.nc", "cont.nc.raw"]
    shift = lag[1]
    assert "-setname,tp_era5_lag1" in shift
    assert shift[-3:] == ["-shifttime,1day", "cont.nc.raw", "cont.nc"]
    assert lag[2][-3:] == ["-selyear,1996/2014", "cont.nc", "h.tmp"]
    lead = mp.build_lag_cmds(mp.LAGGED["tp_era5_lead1"], base, ["a.nc"], 1995, 2100, [],
                             "g", "w", "c", "cdo", 1, None)[1]
    # the last day of the series has no next day: it keeps its own value
    assert lead[-6:] == ["-mergetime", "-shifttime,-1day", "c.raw",
                         "-seldate,2100-12-31,2100-12-31T23:59:59", "c.raw", "c"]


def test_dry_run_lag_and_soil_column(mp, pool, capsys):
    out = _run(mp, pool, capsys, "--experiments", "historical:1996-2014",
               "--vars", "tp_era5_lag1,rzwc", "--members", "1")
    cmds = _cmds(out)
    assert any("-shifttime,1day" in c and c.endswith("continuous.nc.tmp") for c in cmds)
    rz = [c for c in cmds if "mrsol" in c and "-expr," in c]
    assert len(rz) == 1 and "--reduce_dim" in rz[0]
    assert "sellevidx(mrsol,3)" in rz[0]
    assert "--ratio-vars tp_era5_lag1" in out and "--keys vsw=rzwc" in out


def test_dry_run_grouped_levels_combined_tmp(mp, tmp_path, capsys):
    """q850_era5+q700_era5+q500_era5 share one raw hus variable: one extract pass
    with all levels into a per-job unique combined tmp, then one -sellevel per
    key. The tmp name must carry the level set and the pid, so overlapping runs
    with different --vars cannot clobber each other's tmp."""
    root = tmp_path / "CMIP6" / "data"
    mem = "r1i1p1f1"
    for y in range(1990, 2015, 5):
        _touch(str(root / "CMIP/MPI-M/MPI-ESM1-2-LR/historical" / mem / "day" / "hus"
                   / "gn/v20210901"
                   / "hus_day_MPI-ESM1-2-LR_historical_{}_gn_{}0101-{}1231.nc"
                   .format(mem, y, y + 4)))
    grid = tmp_path / "cerra_2deg.nc"
    grid.touch()
    out_dir = tmp_path / "out"
    rc = mp.main(["--grid-from", str(grid), "--out", str(out_dir), "--pool", str(root),
                  "--dry-run", "--experiments", "historical:1996-2014",
                  "--vars", "q850_era5,q700_era5,q500_era5", "--members", mem])
    assert rc == 0
    cmds = _cmds(capsys.readouterr().out)
    extract = [c for c in cmds if "-sellevel,85000,70000,50000" in c]
    assert len(extract) == 1
    comb = extract[0].split()[-1]
    assert comb.endswith("_levels.nc.tmp")
    assert "85000-70000-50000" in comb          # level set in the tmp name
    assert comb.startswith(str(out_dir / "q850_era5" / ".q850_era5_"))
    for lev in ("85000", "70000", "50000"):
        per = [c for c in cmds if "-sellevel,{} ".format(lev) in c + " "]
        assert len(per) == 1 and per[0].split()[-2] == comb


def test_grouped_levels_extract_keeps_level_axis(mp, tmp_path, capsys):
    """Only one key of a level group still missing (q850/q700 exist, q500 new):
    the combined tmp then holds ONE level. The extract must not use
    --reduce_dim, or the plev axis is dropped and the per-key -sellevel aborts
    with 'Level 50000 not found'."""
    root = tmp_path / "CMIP6" / "data"
    mem = "r1i1p1f1"
    for y in range(1990, 2015, 5):
        _touch(str(root / "CMIP/MPI-M/MPI-ESM1-2-LR/historical" / mem / "day" / "hus"
                   / "gn/v20210901"
                   / "hus_day_MPI-ESM1-2-LR_historical_{}_gn_{}0101-{}1231.nc"
                   .format(mem, y, y + 4)))
    grid = tmp_path / "cerra_2deg.nc"
    grid.touch()
    out_dir = tmp_path / "out"
    for key in ("q850_era5", "q700_era5"):
        _touch(mp.out_path(str(out_dir), key, "MPI-ESM1-2-LR", "historical", mem,
                           1996, 2014))
    rc = mp.main(["--grid-from", str(grid), "--out", str(out_dir), "--pool", str(root),
                  "--dry-run", "--experiments", "historical:1996-2014",
                  "--vars", "q850_era5,q700_era5,q500_era5", "--members", mem])
    assert rc == 0
    cmds = _cmds(capsys.readouterr().out)
    extract = [c for c in cmds if "-mergetime" in c and "-sellevel,50000" in c]
    assert len(extract) == 1 and "--reduce_dim" not in extract[0]
    per = [c for c in cmds if "-remap," in c and "-sellevel,50000" in c]
    assert len(per) == 1 and "--reduce_dim" in per[0]
