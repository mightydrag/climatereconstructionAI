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


def test_time_encoding_sets_n_time_channels(tmp_path):
    arg_file = tmp_path / "timeenc.inp"
    write_arg_file(
        arg_file, tmp_path / "snap4", tmp_path / "logs4", "--time-encoding"
    )
    cfg.set_train_args(str(arg_file))
    assert cfg.time_encoding is True
    # appended once after all inputs: the per-variable channel count is unchanged
    assert cfg.n_channel_steps == 1
    assert cfg.n_time_channels == 2


def test_time_encoding_harmonics_set_n_time_channels(tmp_path):
    arg_file = tmp_path / "timeenc2.inp"
    write_arg_file(
        arg_file,
        tmp_path / "snap5",
        tmp_path / "logs5",
        "--time-encoding --time-encoding-harmonics 2",
    )
    cfg.set_train_args(str(arg_file))
    assert cfg.n_channel_steps == 1
    assert cfg.n_time_channels == 4


def test_time_encoding_rejects_channel_steps(tmp_path):
    arg_file = tmp_path / "timeenc_cs.inp"
    write_arg_file(
        arg_file,
        tmp_path / "snap6",
        tmp_path / "logs6",
        "--time-encoding --channel-steps 1,1",
    )
    with pytest.raises(AssertionError):
        cfg.set_train_args(str(arg_file))


def test_time_encoding_default_off(tmp_path):
    arg_file = tmp_path / "notimeenc.inp"
    write_arg_file(arg_file, tmp_path / "snap7", tmp_path / "logs7")
    cfg.set_train_args(str(arg_file))
    assert cfg.time_encoding is False
    assert cfg.n_channel_steps == 1
    assert cfg.n_time_channels == 0
