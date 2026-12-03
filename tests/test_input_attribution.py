import pytest
import torch
from torch import nn

from climatereconstructionai.utils.input_attribution import (
    capture_attention,
    input_channel_slices,
    permutation_importance,
)


class OnlyUsesChannel(nn.Module):
    """Predicts the target from input channel `used` only."""

    def __init__(self, used):
        super().__init__()
        self.used = used

    def forward(self, image, mask):
        return 2.0 * image[:, :, self.used:self.used + 1]


def make_batches(n_batches=4, batch_size=8, n_inputs=3, used=1):
    torch.manual_seed(0)
    batches = []
    for _ in range(n_batches):
        image = torch.randn(batch_size, 1, n_inputs, 6, 5)
        mask = torch.ones_like(image)
        gt = 2.0 * image[:, :, used:used + 1]
        batches.append((image, mask, gt, None))
    return batches


def test_channel_slices():
    s = input_channel_slices(["a", "b"], 3)
    assert s == {"a": slice(0, 3), "b": slice(3, 6)}


def test_permutation_importance_finds_used_input():
    batches = make_batches(used=1)
    names = ["t2m", "rh", "orog"]
    base, imp = permutation_importance(OnlyUsesChannel(1), batches, names, 1, verbose=False)
    assert base == pytest.approx(0.0, abs=1e-10)
    assert imp["rh"]["delta"] > 1.0
    assert imp["t2m"]["delta"] == pytest.approx(0.0, abs=1e-10)
    assert imp["orog"]["delta"] == pytest.approx(0.0, abs=1e-10)


def test_permutation_importance_groups_and_validation():
    batches = make_batches(used=0)
    names = ["a", "b", "c"]
    _, imp = permutation_importance(OnlyUsesChannel(0), batches, names, 1,
                                    groups={"ab": ["a", "b"]}, verbose=False)
    assert imp["ab"]["delta"] > 1.0
    with pytest.raises(ValueError):
        permutation_importance(OnlyUsesChannel(0), batches, ["a", "b"], 1, verbose=False)
    with pytest.raises(ValueError):
        permutation_importance(OnlyUsesChannel(0), batches, names, 1, groups={"x": ["zz"]}, verbose=False)


class FakeAttentionBlock(nn.Module):
    """Mimics the attributes of AttentionEncoderBlock that capture_attention uses."""

    def __init__(self, channels=4):
        super().__init__()
        self.channel_attention_block = nn.Sequential(nn.Flatten(), nn.Linear(channels, channels))
        self.spatial_attention_block = nn.Sequential(nn.Conv2d(2, 1, 3, padding=1), nn.Sigmoid())
        self.conv = nn.Conv2d(1, channels, 1)

    def forward_channel_attention(self, x):
        w = torch.sigmoid(self.channel_attention_block(nn.functional.adaptive_avg_pool2d(x, 1)))
        return x * w[:, :, None, None]

    def forward(self, h):
        b, t = h.shape[:2]
        x = h.reshape(b * t, *h.shape[2:])
        feats = self.conv(x[:, :1])
        ch = self.forward_channel_attention(feats)
        sp = self.spatial_attention_block(torch.cat([x.max(1, keepdim=True)[0], x.mean(1, keepdim=True)], 1))
        return (ch * sp).reshape(b, t, *ch.shape[1:])


class FakeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_module = nn.ModuleList([FakeAttentionBlock()])

    def forward(self, image, mask):
        return self.attention_module[0](image)


def test_capture_attention_shapes_and_restore():
    torch.manual_seed(0)
    net = FakeNet()
    batches = [(torch.randn(3, 2, 2, 6, 5), torch.ones(3, 2, 2, 6, 5), None),
               (torch.randn(2, 2, 2, 6, 5), torch.ones(2, 2, 2, 6, 5), None)]
    att = capture_attention(net, batches)
    assert len(att) == 1
    assert att[0]["spatial"].shape == (6, 5)
    assert att[0]["channel"].shape == (4,)
    assert att[0]["spatial_samples"].shape == (5, 6, 5)
    assert ((att[0]["spatial"] >= 0) & (att[0]["spatial"] <= 1)).all()
    # the wrapper is removed again
    assert "forward_channel_attention" not in vars(net.attention_module[0])


def test_capture_attention_requires_attention():
    with pytest.raises(RuntimeError):
        capture_attention(OnlyUsesChannel(0), make_batches())
