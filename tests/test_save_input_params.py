import json
import os
import types

from climatereconstructionai import config as cfg
from climatereconstructionai.utils.save_input_params import save_input_params


def test_save_input_params_writes_full_config(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "file_list.json").write_text(json.dumps(["a.nc", "b.nc"]))

    class FakeDevice:
        def __str__(self):
            return "cpu"

    fake_cfg = types.SimpleNamespace(
        lr=0.001,
        batch_size=4,
        data_names=["file_list.json"],
        val_names=["file_list.json"],
        mask_names=["mask.nc"],
        data_root_dir=str(root),
        mask_dir=str(root),
        passed_args={"batch_size": 4},
        device=FakeDevice(),
        json_module=json,
        callback=lambda: None,
    )
    out = tmp_path / "out"
    out.mkdir()
    save_input_params(fake_cfg, dir=str(out))
    saved = json.loads((out / "config.json").read_text())
    assert saved["lr"] == 0.001
    assert saved["batch_size"] == 4
    assert saved["passed_args"] == {"batch_size": 4}
    assert saved["device"] == "cpu"
    assert saved["json_files"] == {"file_list.json": ["a.nc", "b.nc"]}
    assert "json_module" not in saved
    assert "callback" not in saved


def test_save_input_params_with_real_config(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "train_list.json").write_text(json.dumps(["x.nc", "y.nc"]))
    arg_file = tmp_path / "run.inp"
    arg_file.write_text(
        "\n".join(
            [
                "--device cpu",
                "--batch-size 2",
                "--n-threads 1",
                "--data-root-dir {}".format(root),
                "--mask-dir {}".format(root),
                "--log-dir {}".format(tmp_path / "logs"),
                "--snapshot-dir {}".format(tmp_path / "snap"),
                "--config-name testcfg",
                "--run-name testrun",
                "--data-names train_list.json",
                "--mask-names hadcrut_missmask_1.nc",
                "--max-iter 10",
                "--loss-criterion 0",
                "",
            ]
        )
    )
    cfg.set_train_args(str(arg_file))
    out = tmp_path / "out"
    out.mkdir()
    save_input_params(cfg, dir=str(out))
    saved = json.loads((out / "config.json").read_text())
    assert saved["batch_size"] == 2
    assert saved["max_iter"] == 10
    assert saved["loss_criterion"] == 0
    assert saved["lambda_dict"]["valid"] == 1.0
    assert isinstance(saved["passed_args"], dict)
    assert saved["data_names"] == ["train_list.json"]
    assert saved["val_names"] == ["train_list.json"]
    assert saved["snapshot_dir"].endswith(os.path.join("testcfg", "testrun"))
    assert saved["json_files"] == {"train_list.json": ["x.nc", "y.nc"]}
    assert "argparse" not in saved
    assert "json" not in saved
