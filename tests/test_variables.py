"""Tests of the shared variable table climatereconstructionai/variables.py."""
import json
import os
import runpy
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "climatereconstructionai"))
import variables as V  # noqa: E402  (loaded without the package / torch)

# cerra_experiment_config.VARIABLES as it was before the shared table: entries
# must not change, or run names (hash of the config) of existing experiments do
CONFIG_BEFORE = json.loads(
        '''{"dewpoint": {"short": "dewpoint"}, "dewpoint850": {"other": "remapcon_d01", '''
        '''"short": "dewpoint850"}, "z500": {"short": "z500"}, "z700": {"short": "z700"}, '''
        '''"land_sea_mask": {"short": "lsm"}, "mslp": {"short": "msl"}, '''
        '''"orography": {"short": "orog"}, "relative_humidity": {"short": "2r"}, '''
        '''"rh700": {"other": "remapcon_d01", "short": "rh700"}, "rh850": {"short": "rh850"}, '''
        '''"rzwc": {"as_target": {"min_bounds": [0]}, "other": "remapcon_s1bil_land_thr0.5", '''
        '''"short": "vsw"}, "surface_pressure": {"short": "sp"}, "t2m": {"short": "2t"}, '''
        '''"t2max": {"short": "2tmax"}, "t2min": {"short": "2tmin"}, '''
        '''"t700": {"other": "remapcon_d01", "short": "t700"}, "t850": {"short": "t850"}, '''
        '''"tciwv": {"short": "tciwv"}, "tp": {"as_target": {"conv_factor": 512, "lr": 5e-05, '''
        '''"min_bounds": [0]}, "short": "tp"}, "tp_10dsum": {"short": "tp_10dsum"}, '''
        '''"tp_30dsum": {"short": "tp_30dsum"}, "u": {"short": "u"}, '''
        '''"u700": {"other": "remapcon_d01", "short": "u700"}, "u850": {"short": "u850"}, '''
        '''"v": {"short": "v"}, "v700": {"other": "remapcon_d01", "short": "v700"}, '''
        '''"v850": {"short": "v850"}, "vpd": {"short": "vpd"}, "vtso": {"short": "voltso"}, '''
        '''"vwp": {"short": "vwiltm"}, "wind_direction": {"short": "10wdir"}, '''
        '''"wind_speed": {"short": "10si"}}'''
    )
# notebooks/mpige_preprocess.py tables before the shared table
PREPROCESS_BEFORE = json.loads(
        '''{"ROLLING": {"relative_humidity_10dmean": {"base": "relative_humidity", "days": 10, '''
        '''"short": "relative_humidity_10dmean", "stat": "mean"}, "t2m_10dmean": {"base": "t2m", '''
        '''"days": 10, "short": "2t_10dmean", "stat": "mean"}, "tp_10dsum": {"base": "tp", '''
        '''"days": 10, "short": "tp_10dsum", "stat": "sum"}, "tp_30dsum": {"base": "tp", "days": 30, '''
        '''"short": "tp_30dsum", "stat": "sum"}}, "VARIABLES": {"dewpoint": {"mpi": "tdps", '''
        '''"short": "dewpoint", "table": "Eday"}, "dewpoint850": {"level": 85000, "mpi": "hus", '''
        '''"ops": ["-expr,_e=hus*85000/(0.622+0.378*hus);'''
        '''dewpoint850=273.15+243.5*ln(_e/611.2)/(17.67-ln(_e/611.2))"], '''
        '''"renamed_by_ops": true, "short": "dewpoint850", "table": "day", "units": "K"}, '''
        '''"z500": {"level": 50000, "mpi": "zg", "ops": ["-mulc,9.80665"], "short": "z500", '''
        '''"table": "day", "units": "m2 s-2"}, "z700": {"level": 70000, "mpi": "zg", '''
        '''"ops": ["-mulc,9.80665"], "short": "z700", "table": "day", "units": "m2 s-2"}, '''
        '''"mslp": {"mpi": "psl", "short": "msl", "table": "day"}, '''
        '''"relative_humidity": {"mpi": "hurs", "short": "2r", "table": "day"}, '''
        '''"rh700": {"level": 70000, "mpi": "hur", "short": "rh700", "table": "day"}, '''
        '''"rh850": {"level": 85000, "mpi": "hur", "short": "rh850", "table": "day"}, '''
        '''"t2m": {"mpi": "tas", "short": "2t", "table": "day"}, "t2max": {"mpi": "tasmax", '''
        '''"short": "2tmax", "table": "day"}, "t2min": {"mpi": "tasmin", "short": "2tmin", '''
        '''"table": "day"}, "t700": {"level": 70000, "mpi": "ta", "short": "t700", "table": "day"}, '''
        '''"t850": {"level": 85000, "mpi": "ta", "short": "t850", "table": "day"}, '''
        '''"tp": {"mpi": "pr", "ops": ["-mulc,86400"], "short": "tp", "table": "day", '''
        '''"units": "kg m-2"}, "u": {"mpi": "uas", "short": "u", "table": "day"}, '''
        '''"u700": {"level": 70000, "mpi": "ua", "short": "u700", "table": "day"}, '''
        '''"u850": {"level": 85000, "mpi": "ua", "short": "u850", "table": "day"}, '''
        '''"v": {"mpi": "vas", "short": "v", "table": "day"}, "v700": {"level": 70000, "mpi": "va", '''
        '''"short": "v700", "table": "day"}, "v850": {"level": 85000, "mpi": "va", "short": "v850", '''
        '''"table": "day"}, "wind_speed": {"mpi": "sfcWind", "short": "10si", "table": "day"}}}'''
    )


def _plain(x):
    return json.loads(json.dumps(x))


def test_table_consistent():
    V.check()


# entries changed on purpose since CONFIG_BEFORE (new run names for experiments
# using them): land fraction over the whole box, processed without --land-only
CONFIG_CHANGED = {"land_sea_mask": {"short": "lsm", "other": "remapcon"},
                  # rzwc products of the direct native -> 0.1 deg route, no land tag
                  "rzwc": {"short": "vsw", "other": "remapcon_s1bil_d01",
                           "as_target": {"min_bounds": [0]}}}


def test_config_entries_unchanged():
    now = _plain(V.cerra_config())
    for key, entry in CONFIG_BEFORE.items():
        assert now[key] == CONFIG_CHANGED.get(key, entry), key
    # the two rolling means used by an experiment but missing before
    assert now["t2m_10dmean"] == {"short": "2t_10dmean"}
    assert now["relative_humidity_10dmean"] == {"short": "relative_humidity_10dmean"}


def test_preprocessing_tables_unchanged():
    """Existing MPI sources keep their definition (new keys may be added)."""
    daily, rolling = _plain(V.mpi_daily()), _plain(V.mpi_rolling())
    for key, entry in PREPROCESS_BEFORE["VARIABLES"].items():
        assert daily[key] == entry, key
    for key, entry in PREPROCESS_BEFORE["ROLLING"].items():
        assert rolling[key] == entry, key


def test_soil_column_expr():
    # JSBACH 0-1 m: layers 1-2 in full, (1.0-0.319)/(1.232-0.319) of layer 3
    assert V.soil_column_expr("mrsol", "vsw", 1.0) == (
        "vsw=(sellevidx(mrsol,1)+sellevidx(mrsol,2)+0.7459*sellevidx(mrsol,3))/1000")
    assert V.soil_column_expr("mrsol", "vsw", 0.9).endswith("0.6364*sellevidx(mrsol,3))/900")
    # a column ending on a layer bound takes whole layers only
    assert V.soil_column_expr("m", "x", 0.319) == "x=(sellevidx(m,1)+sellevidx(m,2))/319"
    with pytest.raises(ValueError):
        V.soil_column_expr("m", "x", 0.0)
    rz = V.mpi_daily()["rzwc"]
    assert rz["mpi"] == "mrsol" and rz["table"] == "Eday" and rz["reduce_dim"]
    assert rz["ops"] == ["-expr," + V.soil_column_expr("mrsol", "vsw", 1.0)]
    assert rz["renamed_by_ops"] and rz["units"] == "m3 m-3"
    assert V.VARIABLES["rzwc"]["qdm"] == "add"


def test_lagged_and_new_rolling_variables():
    lag = _plain(V.mpi_lagged())
    assert lag["tp_era5_lag1"] == {"short": "tp_era5_lag1", "base": "tp", "days": 1}
    assert lag["tp_era5_lead1"] == {"short": "tp_era5_lead1", "base": "tp", "days": -1}
    assert lag["mslp_lead1"] == {"short": "msl_lead1", "base": "mslp", "days": -1}
    assert lag["q850_lead1"]["base"] == "q850"
    assert V.is_multiplicative("tp_era5_lag1") and not V.is_multiplicative("rh850_lead1")
    # ERA5-trained lags: files of input/slurm-scripts/shift_daily.py
    assert V.era5_source("tp_era5_lead1") == {"var": "tp_lead1", "prefix": "day",
                                              "tag": "remapcon", "name": "tp_lead1"}
    assert V.era5_source("q850_lead1")["var"] == "q_lead1"
    assert V.era5_source("q850_lead1")["level"] == 850
    # start-day precipitation target: target only, same training defaults as tp
    sd = V.VARIABLES["tp_startday"]
    assert sd["as_target"] == V.VARIABLES["tp"]["as_target"] and not sd.get("mpi")
    assert V.cerra_config()["tp_startday"]["other"] == "remapcon"
    roll = _plain(V.mpi_rolling())
    assert roll["tp_90dsum"] == {"short": "tp_90dsum", "base": "tp", "stat": "sum", "days": 90}
    assert roll["t2m_30dmean"]["short"] == "2t_30dmean"
    assert V.era5_source("q500")["level"] == 500


def test_check_rejects_bad_lag(monkeypatch):
    bad = dict(V.VARIABLES, tp_lag0=dict(short="tp_lag0", qdm="mul",
                                         lag=dict(base="tp", days=0)))
    monkeypatch.setattr(V, "VARIABLES", bad)
    with pytest.raises(ValueError):
        V.check()


def test_lookups():
    assert V.short_of("t2m") == "2t" and V.short_of("z500") == "z500"
    assert V.key_of("2t") == "t2m" and V.key_of("msl") == "mslp"
    assert V.key_of("t2m") == "t2m"          # keys map to themselves
    assert V.key_of("u") == "u" and V.key_of("foo") == "foo"
    assert V.key_of("2t_10dmean") == "t2m_10dmean"
    assert [s for s in ("2t", "tp", "tp_10dsum", "tp_30dsum", "msl")
            if V.is_multiplicative(s)] == ["tp", "tp_10dsum", "tp_30dsum"]
    with pytest.raises(KeyError):
        V.short_of("2t")


def test_command_line(capsys):
    assert V.main(["shorts", "t2m,mslp,tp_30dsum"]) == 0
    assert V.main(["keys", "2t,msl,u"]) == 0
    assert V.main(["ratio", "2t,tp,tp_10dsum"]) == 0
    out = capsys.readouterr().out.split()
    assert out == ["2t,msl,tp_30dsum", "t2m,mslp,u", "tp,tp_10dsum"]
    assert V.main(["table"]) == 0
    assert "tp_30dsum" in capsys.readouterr().out


def test_check_catches_errors(monkeypatch):
    bad = dict(V.VARIABLES, t2m_copy=dict(short="2t", qdm="add",
                                          mpi=dict(var="tas", table="day")))
    monkeypatch.setattr(V, "VARIABLES", bad)
    with pytest.raises(ValueError):
        V.check()


def test_experiment_config_loads_with_shared_table(monkeypatch, capsys):
    """All experiments of notebooks/cerra_experiment_config.py are valid."""
    monkeypatch.setattr(sys, "argv", ["cerra_experiment_config.py", "all"])
    monkeypatch.delenv("CERRA_SELECTED", raising=False)
    ns = runpy.run_path(os.path.join(ROOT, "notebooks", "cerra_experiment_config.py"),
                        run_name="cerra_experiment_config")
    assert _plain(ns["VARIABLES"]) == _plain(V.cerra_config())
    for key, cfg in ns["EXPERIMENTS"].items():
        for v in list(cfg["input_vars"]) + list(cfg.get("static_vars", [])):
            assert v in V.VARIABLES, (key, v)


def test_experiment_config_default_is_the_working_set(monkeypatch):
    """Without CERRA_OLD_EXPERIMENTS the config holds the working-set
    experiments (ERA5 predictors) and their smoke tests only."""
    monkeypatch.setattr(sys, "argv", ["cerra_experiment_config.py", "all"])
    monkeypatch.delenv("CERRA_SELECTED", raising=False)
    monkeypatch.setenv("CERRA_OLD_EXPERIMENTS", "0")
    ns = runpy.run_path(os.path.join(ROOT, "notebooks", "cerra_experiment_config.py"),
                        run_name="cerra_experiment_config")
    main = {"vpd-ger16-daily-joint-asym-q-vpdloss-boxland-era5",
            "t2m-td-ger16-daily-joint-asym-q-vpdloss-boxland-era5",
            "tp-ger32-startday-hurdle-asym-leads-localnorm-boxland-era5",
            "rzwc-ger16-daily-aggtd-asym-boxland-era5"}
    assert set(ns["EXPERIMENTS"]) == main | {f"{k}-smoke" for k in main}


def test_era5_qdm_references():
    keys = V.era5_keys()
    assert {"q850", "q850_lead1", "tp_era5", "tp_era5_lead1", "mslp_lead1_era5"} <= set(keys)
    assert "t2m" not in keys and "tp_startday" not in keys
    name, pat = V.era5_ref("q850_lead1", "/E", "ger16")
    assert name == "q_lead1"
    assert pat == "/E/q_lead1/era5_dm_q_lead1_lev85000_[12][0-9][0-9][0-9]_remapcon_ger16_2deg.nc"
    name, pat = V.era5_ref("tp_era5", "/E", "ger")
    assert (name, pat) == ("tp", "/E/tp/era5_day_tp_[12][0-9][0-9][0-9]_remapcon_ger_2deg.nc")
    # lead twins: ERA5 training file, MPI built as a lag of the base variable
    tw = V.VARIABLES["rh850_lead1_era5"]
    assert tw["lag"] == {"base": "rh850", "days": -1} and tw["era5"]["var"] == "r_lead1"
    assert V.era5_twin(["rh850_lead1", "q850"]) == ["rh850_lead1_era5", "q850_era5"]


def test_statics_of_the_new_boxes():
    """ger16/ger32 runs use the 0.1 deg products processed without land mask
    (tag remapcon); older runs keep theirs (global remapcon_land_thr0.5)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    g = runpy.run_path(os.path.join(root, "notebooks",
                                    "cerra_experiment_config.py"), run_name="cfg")
    d01 = g["d01_other"]
    assert [d01(o) for o in ("remapcon", "remapcon_land_thr0.5",
                             "remapcon_s1bil_land_thr0.5", "remapcon_nnfill")] == [
        "remapcon_d01", "remapcon_d01_land_thr0.5", "remapcon_s1bil_d01_land_thr0.5",
        "remapcon_d01_nnfill"]
    E = g["EXPERIMENTS"]
    rz = E["rzwc-ger16-daily-agg-boxland"]
    assert rz["static_vars"] == ["orography", "vwp", "vtso", "land_sea_mask"]
    assert {k: rz["other_vars"][k] for k in ("orography", "vwp", "vtso", "land_sea_mask")} == {
        "orography": "remapcon", "vwp": "remapcon", "vtso": "remapcon",
        "land_sea_mask": "remapcon"}
    assert E["tp-ger32-startday-hurdle-asym-localnorm-boxland"]["other_vars"]["dz"] == "remapcon"
    old = E["tp-ger-daily-hurdle-asym"]
    assert "orography" not in old.get("other_vars", {}) and "dz" not in old.get("other_vars", {})
    # new boxes: the 0.1 deg products are processed without --land-only, so the
    # non-static variables get plain "remapcon" (-> remapcon_d01) instead of the
    # global land_thr0.5 default -- incl. the steady bases of the targets
    # (tp_startday -> tp, dewpoint -> t2m); variables with their own tag in
    # variables.py (rzwc, tp_startday) keep it; the old ger run keeps the global tag
    tp32 = E["tp-ger32-startday-hurdle-asym-leads-localnorm-boxland-era5"]["other_vars"]
    assert tp32["tp"] == "remapcon" and tp32["tp_startday"] == "remapcon"
    vpd = E["vpd-ger16-daily-joint-asym-q-vpdloss-boxland-era5"]["other_vars"]
    assert vpd["t2max"] == "remapcon" and vpd["t2m"] == "remapcon"
    assert "tp" not in old.get("other_vars", {})


def test_statics_steady_regions_and_tags_from_the_table(monkeypatch):
    """Statics, steady regions and file tags live in variables.py; the experiment
    config derives its tables from there (same values as before)."""
    assert V.STATIC_YEAR == 2005
    assert {"orography", "land_sea_mask", "vwp", "vtso", "dz", "tpi"} <= set(V.static_keys())
    assert not V.is_static("t2m") and V.src_folder("u") == "uv" and V.src_folder("tp") == "tp"
    assert V.steady_region("") == V.steady_region(None)
    assert V.steady_region("ger16")["box"] == (2.0, 18.0, 43.0, 59.0)
    with pytest.raises(KeyError):
        V.steady_region("nowhere")
    monkeypatch.setattr(sys, "argv", ["cerra_experiment_config.py"])
    ns = runpy.run_path(os.path.join(ROOT, "notebooks", "cerra_experiment_config.py"),
                        run_name="cerra_experiment_config")
    assert ns["static_year"] == V.STATIC_YEAR
    assert ns["STATIC_OTHER_NEW_BOXES"] == {
        "orography": "remapcon", "vwp": "remapcon", "vtso": "remapcon",
        **{k: "remapcon" for k in ("dz", "slope", "aspect_sin", "aspect_cos", "tpi",
                                   "coast_dist")}}
    assert ns["NATIVE_OTHER"] == {v: "remapcon" for v in (
        "rh850", "v850", "u850", "t850", "rh700", "v700", "u700", "t700", "z500", "z700")}
    exp = ns["exp"]
    with pytest.raises(ValueError):
        exp("t2m", ["t2m"], static=["t2m"])            # not a static field
    with pytest.raises(ValueError):
        exp("t2m", ["orography"])                      # static as an input
    with pytest.raises(KeyError):
        exp("t2m", ["t2m"], steady_region="nowhere")
    assert exp("t2m", ["t2m"], box="ger32", steady_region="ger16")["steady_region"] == "ger16"
