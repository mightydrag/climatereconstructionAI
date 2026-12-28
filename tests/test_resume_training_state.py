"""A job stopped by its time limit continues with the best model, the early stopping
count and the lowered learning rate."""
import torch
import pytest
from torch.optim.lr_scheduler import ReduceLROnPlateau

from climatereconstructionai import config as cfg
from climatereconstructionai.train import restore_training_state
from climatereconstructionai.utils.early_stopping import early_stopping
from climatereconstructionai.utils.io import load_ckpt, load_model, save_ckpt


@pytest.fixture
def setup(tmp_path, monkeypatch):
    (tmp_path / "ckpt").mkdir()
    for k, v in dict(early_stopping_delta=1e-5, early_stopping_patience=5, early_stopping_mode="best",
                     snapshot_dir=str(tmp_path), device="cpu").items():
        monkeypatch.setattr(cfg, k, v, raising=False)

    def make():
        model = torch.nn.Linear(1, 1, bias=False)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        return model, opt, early_stopping(), ReduceLROnPlateau(opt, "min", patience=2)
    return tmp_path / "ckpt", make


def run(ckpt, parts, losses, start=0):
    """One validation check per iteration; the weight is the iteration number."""
    model, opt, stop, sched = parts
    for n, loss in enumerate(losses, start + 1):
        torch.nn.init.constant_(model.weight, n)
        stop.update(loss, n, model_save=model)
        if stop.best_loss:
            save_ckpt(f"{ckpt}/best.pth", None, [(str(n), n, model, opt)],
                      training_state={"early_stop": stop.state_dict()})
        sched.step(loss)
        save_ckpt(f"{ckpt}/{n}.pth", None, [(str(n), n, model, opt)],
                  training_state={"early_stop": stop.state_dict(), "lr_scheduler": sched.state_dict(),
                                  "lr": opt.param_groups[0]["lr"]})
        if stop.terminate:
            break
    return n


LOSSES = [3.0, 2.0, 2.5, 2.4, 2.3, 2.2, 2.1, 2.05]


@pytest.mark.parametrize("cut", [3, 5, 6])
def test_continued_equals_uninterrupted(setup, cut):
    ckpt, make = setup
    full = make()
    n_full = run(ckpt, full, LOSSES)
    for f in ckpt.iterdir():
        f.unlink()

    run(ckpt, make(), LOSSES[:cut])
    model, opt, stop, sched = new = make()
    state = load_ckpt(f"{ckpt}/{cut}.pth", "cpu")
    load_model(state, model, opt)
    opt.param_groups[0]["lr"] = 1e-4        # as train.py does
    restore_training_state(state, model, opt, stop, sched)
    assert run(ckpt, new, LOSSES[cut:], start=cut) == n_full == 7      # 5 checks after the best
    assert opt.param_groups[0]["lr"] == full[1].param_groups[0]["lr"] == pytest.approx(1e-5)
    assert stop.best_model.weight.item() == 2 and stop.global_iter_best == 2
    assert load_ckpt(f"{ckpt}/best.pth", "cpu")["labels"] == ["2"]


def test_old_checkpoint_starts_anew(setup, capsys):
    ckpt, make = setup
    model, opt, stop, sched = make()
    save_ckpt(f"{ckpt}/1.pth", None, [("1", 1, model, opt)])
    restore_training_state(load_ckpt(f"{ckpt}/1.pth", "cpu"), model, opt, stop, sched)
    assert stop.lowest_loss == 1e10 and stop.best_model is None
    assert "start anew" in capsys.readouterr().out
