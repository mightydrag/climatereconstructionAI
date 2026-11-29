import matplotlib

matplotlib.use("Agg")

import torch

from climatereconstructionai import config as cfg
from climatereconstructionai.utils.evaluation import create_snapshot_image


class DummyDataset:
    def __init__(self, n_samples=4, time_steps=8, channels=1, height=6, width=8):
        self.n_samples = n_samples
        self.time_steps = time_steps
        self.channels = channels
        self.height = height
        self.width = width

    def __getitem__(self, index):
        g = torch.Generator().manual_seed(index)
        image = torch.rand(
            self.time_steps, self.channels, self.height, self.width, generator=g
        )
        mask = (
            torch.rand(
                self.time_steps, self.channels, self.height, self.width, generator=g
            )
            > 0.3
        ).float()
        gt = torch.rand(
            self.time_steps, self.channels, self.height, self.width, generator=g
        )
        return image, mask, gt, index

    def __len__(self):
        return self.n_samples


class PooledModel(torch.nn.Module):
    """Mimics a net with time pooling: collapses the time window to one step."""

    def forward(self, image, mask):
        return image.mean(dim=1, keepdim=True)


class RecurrentModel(torch.nn.Module):
    """Mimics a net without time pooling: keeps the full time window."""

    def forward(self, image, mask):
        return image.clone()


def setup_cfg(**overrides):
    cfg.device = torch.device("cpu")
    cfg.eval_timesteps = [0, 1]
    cfg.normalize_data = False
    cfg.n_target_data = 0
    cfg.out_channels = 1
    cfg.vlim = None
    cfg.recurrent_steps = 7
    cfg.n_recurrent_steps = 8
    cfg.target_aggregation = "sum"
    cfg.time_pooling = "mean"
    for key, value in overrides.items():
        setattr(cfg, key, value)


def test_snapshot_image_time_pooled(tmp_path):
    setup_cfg()
    dataset = DummyDataset(time_steps=cfg.n_recurrent_steps)
    out = tmp_path / "snap_pooled"
    create_snapshot_image(PooledModel(), dataset, str(out))
    assert (tmp_path / "snap_pooled.jpg").exists()


def test_snapshot_image_time_pooled_mean_aggregation(tmp_path):
    setup_cfg(target_aggregation="mean")
    dataset = DummyDataset(time_steps=cfg.n_recurrent_steps)
    out = tmp_path / "snap_pooled_mean"
    create_snapshot_image(PooledModel(), dataset, str(out))
    assert (tmp_path / "snap_pooled_mean.jpg").exists()


def test_snapshot_image_recurrent_no_pooling(tmp_path):
    setup_cfg(recurrent_steps=1, n_recurrent_steps=3, target_aggregation="none",
              time_pooling="none")
    dataset = DummyDataset(time_steps=cfg.n_recurrent_steps)
    out = tmp_path / "snap_recurrent"
    create_snapshot_image(RecurrentModel(), dataset, str(out))
    assert (tmp_path / "snap_recurrent.jpg").exists()
