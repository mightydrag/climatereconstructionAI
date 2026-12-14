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


# ---- scores and native-grid display (downscaling setup) ----
from climatereconstructionai.utils.evaluation import snapshot_scores, _native_extent


def test_snapshot_scores_masked_rmse_bias_mae():
    gt = torch.zeros(1, 1, 2, 4, 4)
    out = torch.zeros(1, 1, 2, 4, 4)
    out[0, 0, 0] = 2.0                    # channel 0: error +2 everywhere
    out[0, 0, 1, :2] = -1.0               # channel 1: error -1 in the top half
    out[0, 0, 1, 2:] = 100.0              # ...and huge outside the steady mask
    steady = torch.zeros(2, 4, 4)
    steady[:, :2] = 1.0                   # loss region: top half
    cfg.recurrent_steps = 0
    s = snapshot_scores(out, gt, steady)
    assert abs(s[(0, 0)]["rmse"] - 2.0) < 1e-6 and abs(s[(0, 0)]["bias"] - 2.0) < 1e-6
    assert abs(s[(0, 1)]["rmse"] - 1.0) < 1e-6 and abs(s[(0, 1)]["bias"] + 1.0) < 1e-6
    assert abs(s[(0, 1)]["mae"] - 1.0) < 1e-6


def test_snapshot_scores_skip_nan_targets_and_channel_mismatch():
    gt = torch.zeros(1, 1, 1, 2, 2)
    gt[0, 0, 0, 0, 0] = float("nan")
    out = torch.ones(1, 1, 1, 2, 2)
    s = snapshot_scores(out, gt)
    assert abs(s[(0, 0)]["rmse"] - 1.0) < 1e-6
    assert snapshot_scores(torch.ones(1, 1, 3, 2, 2), gt) == {}


class FusionDataset(DummyDataset):
    fusion_size = (2, 2)
    n_highres = 1


def test_native_extent_only_for_coarse_inputs():
    cfg.data_types = ["orog", "t2m", "t2max"]
    cfg.n_target_data = 1
    ds = FusionDataset()
    assert _native_extent(ds, "image", 0) is None       # static, target grid
    assert _native_extent(ds, "image", 1) == (2, 2)     # coarse predictor
    assert _native_extent(ds, "image", 2) is None       # e.g. time encoding
    assert _native_extent(ds, "gt", 0) is None


def test_snapshot_image_downscaling_with_scores(tmp_path):
    setup_cfg(n_target_data=1, out_channels=1, recurrent_steps=0, n_recurrent_steps=1,
              target_aggregation="none", time_pooling="none")
    cfg.data_types = ["orog", "t2m", "t2max"]

    class DS(FusionDataset):
        def __getitem__(self, index):
            g = torch.Generator().manual_seed(index)
            image = torch.zeros(1, 2, 6, 8)
            image[:, 0] = torch.rand(6, 8, generator=g)
            image[:, 1, :2, :2] = torch.rand(2, 2, generator=g)   # padded coarse input
            mask = torch.ones(1, 2, 6, 8)
            gt = torch.rand(1, 1, 6, 8, generator=g)
            return image, mask, gt, index

    class M(torch.nn.Module):
        def forward(self, image, mask):
            return image[:, :, :1] * 0.5

    create_snapshot_image(M(), DS(), str(tmp_path / "snap_ds"),
                          steady_mask=torch.ones(6, 8))
    assert (tmp_path / "snap_ds.jpg").exists()
