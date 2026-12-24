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
