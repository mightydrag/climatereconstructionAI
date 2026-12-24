"""The job script of 7_evaluate_mpi.sh survives a bashrc that reads unset
variables (/etc/bashrc: BASHRCSOURCED: unbound variable)."""
import os
import re
import subprocess

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                      "input", "slurm-scripts", "7_evaluate_mpi.sh")


def test_bashrc_with_unset_variables(tmp_path):
    with open(SCRIPT) as fh:
        job = re.search(r'cat > "\$JOB" <<EOF\n(.*?)\nEOF\n', fh.read(), re.S).group(1)
    job = job.replace("$REPO", str(tmp_path)).replace("$CMDLINE", "echo evaluation started")
    (tmp_path / ".bashrc").write_text(
        'if [ -z "$BASHRCSOURCED" ]; then BASHRCSOURCED=Y; fi\n'
        'mamba() { : "$CONDA_UNSET_VARIABLE"; }\n')
    env = {k: v for k, v in os.environ.items() if k != "BASHRCSOURCED"}
    res = subprocess.run(["bash", "-c", job], env=dict(env, HOME=str(tmp_path)),
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "evaluation started" in res.stdout


def test_foreign_work_variable_and_missing_files(tmp_path):
    """WORK set in the shell (e.g. .../trees_in_the_city) must not change the paths;
    missing files are reported before anything is submitted."""
    repo = tmp_path / "repo"
    (repo / "input" / "slurm-scripts").mkdir(parents=True)
    (repo / "input" / "levante").mkdir()
    root = os.path.join(os.path.dirname(SCRIPT), "..", "..")
    for d in ("notebooks", "climatereconstructionai"):
        os.symlink(os.path.abspath(os.path.join(root, d)), repo / d)
    script = repo / "input" / "slurm-scripts" / "7_evaluate_mpi.sh"
    script.write_text(open(SCRIPT).read())
    conf = repo / "input" / "levante" / "eval-cnn-cerra-x-ger32.txt"
    conf.write_text("--run-name cerra-x-ger32\n--config-name tp_startday\n"
                    "--data-types q850_era5,tp_startday\n--n-target-data 1\n--region ger32\n"
                    "--n-highres-inputs 0\n--write-sample\n--start-year 2020\n"
                    "--target-file-template {}/ref/r_{{year}}_ger32.nc\n"
                    "--steady-mask-file m_ger32.nc\n".format(tmp_path))
    (tmp_path / "ref").mkdir()
    (tmp_path / "ref" / "r_2020_ger32.nc").write_text("")

    def run():
        env = {k: v for k, v in os.environ.items() if k != "ML_PATH"}
        return subprocess.run(
            ["bash", str(script), str(conf), "--ssp", "ssp370", "--years", "2020-2020", "--ref",
             "cerra", "--ref-years", "2020-2020", "--members", "1", "--dry-run"],
            env=dict(env, WORK="/somewhere/else"), capture_output=True, text=True)

    res = run()
    assert "/somewhere/else" not in res.stdout
    assert "  nn " in res.stdout, res.stderr
    nn = [x.split(" : ")[1] for x in res.stdout.splitlines() if x.strip().startswith("nn ")][0]
    assert nn.startswith(str(repo / "evaluations")), res.stdout + res.stderr
    assert res.returncode == 1 and "1 of 2 files are missing" in res.stderr
    path = nn.format(member="r1i1p1f1", year=2020)
    os.makedirs(os.path.dirname(path))
    open(path, "w").close()
    res = run()
    assert res.returncode == 0 and "DRY RUN" in res.stdout, res.stderr
