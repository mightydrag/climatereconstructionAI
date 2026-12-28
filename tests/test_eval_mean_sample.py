import os
import shutil
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "notebooks"))
KEY = "tp-ger32-startday-hurdle-sym-localnorm-gerbox-era5"


def test_eval_flags_only_in_eval_config():
    import cerra_experiment_config as cfg
    c = cfg.EXPERIMENTS[KEY]
    assert "--n-ensemble-members 10" in cfg.model_block(cfg.model_params(c))
    assert "--n-ensemble-members 1" in cfg.model_block(cfg.eval_model_params(c), for_eval=True)
    # run name of the trained model
    assert cfg.experiment_names(KEY, c)[1].endswith("-d0e2d5b6")
    # flags that a run does not have are not added
    vpd = next(k for k in cfg.EXPERIMENTS if k.startswith("vpd-"))
    assert "n_ensemble_members" not in cfg.eval_model_params(cfg.EXPERIMENTS[vpd])


def _run(tmp_path, *args, fail=False):
    """The launcher in a copy of the scripts, with a fake sbatch that logs its call."""
    repo = tmp_path / "repo"
    if not repo.exists():
        (repo / "input" / "levante").mkdir(parents=True)
        (repo / "input" / "slurm-scripts").mkdir()
        for f in ("submit-eval-mean-sample.sh", "submit-eval-cerra.sh", "4a_submit_evaluation.sh"):
            shutil.copy(os.path.join(ROOT, "input", "slurm-scripts", f), repo / "input" / "slurm-scripts")
        (repo / "input" / "levante" / "eval-x.txt").write_text(
            "--config-name tp_startday\n--run-name x\n--start-year 2020\n--end-year 2025\n"
            "--test-names a.json\n--data-types tp_startday\n--hurdle-data-types tp_startday\n"
            "--write-sample\n--n-ensemble-members 10\n")
        (tmp_path / "bin").mkdir()
    sbatch = tmp_path / "bin" / "sbatch"
    log = tmp_path / "log"
    log.write_text("")
    sbatch.write_text("#!/bin/bash\n" + ("exit 1\n" if fail else
                      'echo "$NN_SUFFIX|$OUTPUT_SUBDIR|$QQ_STRIDE|$*" >> "%s"\n'
                      'echo "Submitted batch job 77"\n' % log))
    sbatch.chmod(0o755)
    env = {k: v for k, v in os.environ.items()
           if k not in ("REPO_DIR", "QQ_STRIDE", "NN_SUFFIX", "OUTPUT_SUBDIR", "DEPENDENCY")}
    env["PATH"] = "%s:%s" % (tmp_path / "bin", env["PATH"])
    res = subprocess.run(["bash", str(repo / "input/slurm-scripts/submit-eval-mean-sample.sh"),
                          *args, "eval-x.txt"], env=env, capture_output=True, text=True)
    return res, log.read_text().splitlines(), (repo / "input/levante/eval-x.txt").read_text()


def test_launcher(tmp_path):
    res, calls, config = _run(tmp_path)
    assert res.returncode == 0, res.stderr
    assert "--n-ensemble-members 1\n" in config and "members 10" not in config
    assert len(calls) == 3 and "slurm-eval-crai.sh" in calls[0]
    assert calls[1].startswith("output|analysis_mean|1|") and "--dependency=afterok:77" in calls[1]
    assert calls[2].startswith("sample|analysis_sample|1|") and "--dependency=afterok:77" in calls[2]


def test_launcher_no_inference(tmp_path):
    res, calls, config = _run(tmp_path, "--no-inference")
    assert res.returncode == 0, res.stderr
    assert "--n-ensemble-members 10" in config
    assert len(calls) == 2 and not any("--dependency" in c for c in calls)


def test_launcher_stops_if_inference_is_not_submitted(tmp_path):
    res, calls, _ = _run(tmp_path, fail=True)
    assert res.returncode != 0 and calls == []
