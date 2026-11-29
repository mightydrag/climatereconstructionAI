import pytest

from climatereconstructionai import config as cfg


def test_latest_snapshot_iter(tmp_path):
    from climatereconstructionai.config import latest_snapshot_iter

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    for name in ("100.pth", "2500.pth", "best.pth", "final.pth", "notes.txt"):
        (ckpt_dir / name).write_bytes(b"")
    assert latest_snapshot_iter(str(ckpt_dir)) == 2500
    assert latest_snapshot_iter(str(tmp_path / "missing")) is None
    empty = tmp_path / "empty"
    empty.mkdir()
    assert latest_snapshot_iter(str(empty)) is None


def write_arg_file(path, snapshot_dir, log_dir, extra=""):
    path.write_text(
        "\n".join(
            [
                "--device cpu",
                "--batch-size 2",
                "--n-threads 1",
                "--data-root-dir data/",
                "--mask-dir data/",
                "--log-dir {}".format(log_dir),
                "--snapshot-dir {}".format(snapshot_dir),
                "--config-name testcfg",
                "--run-name testrun",
                "--data-names 20cr-1ens.nc",
                "--mask-names hadcrut_missmask_1.nc",
                "--max-iter 10",
                "--loss-criterion 0",
                extra,
                "",
            ]
        )
    )


def test_continue_training_selects_highest_snapshot(tmp_path):
    ckpt_dir = tmp_path / "snap" / "testcfg" / "testrun" / "ckpt"
    ckpt_dir.mkdir(parents=True)
    for name in ("500.pth", "7500.pth", "best.pth"):
        (ckpt_dir / name).write_bytes(b"")
    arg_file = tmp_path / "continue.inp"
    write_arg_file(arg_file, tmp_path / "snap", tmp_path / "logs", "--continue-training")
    cfg.set_train_args(str(arg_file))
    assert cfg.resume_iter == 7500


def test_continue_training_without_snapshots_starts_from_scratch(tmp_path):
    arg_file = tmp_path / "fresh.inp"
    write_arg_file(arg_file, tmp_path / "snap2", tmp_path / "logs2", "--continue-training")
    cfg.set_train_args(str(arg_file))
    assert cfg.resume_iter is None


def test_continue_training_rejects_resume_iter(tmp_path):
    arg_file = tmp_path / "both.inp"
    write_arg_file(
        arg_file,
        tmp_path / "snap3",
        tmp_path / "logs3",
        "--continue-training --resume-iter 100",
    )
    with pytest.raises(AssertionError):
        cfg.set_train_args(str(arg_file))
