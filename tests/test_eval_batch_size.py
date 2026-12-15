"""At evaluation, samples are processed one by one unless batching was
explicitly requested via --partitions > 1 or --maxmem (samples are
independent, so batch size 1 is exact and keeps the forward pass small)."""
import pytest
import torch

from climatereconstructionai import config as cfg


def _params():
    return [torch.nn.Parameter(torch.zeros(10))]


def test_default_is_sample_by_sample(monkeypatch):
    from climatereconstructionai.utils.evaluation import eval_batch_size
    monkeypatch.setattr(cfg, "maxmem", None, raising=False)
    monkeypatch.setattr(cfg, "partitions", 1, raising=False)
    assert eval_batch_size(_params(), n_samples=366, image_sizes=[(3, 8, 8)]) == 1


def test_explicit_partitions_are_respected(monkeypatch):
    from climatereconstructionai.utils.evaluation import eval_batch_size
    monkeypatch.setattr(cfg, "maxmem", None, raising=False)
    monkeypatch.setattr(cfg, "partitions", 4, raising=False)
    assert eval_batch_size(_params(), n_samples=10, image_sizes=[(3, 8, 8)]) == 3


def test_maxmem_uses_memory_estimate(monkeypatch):
    from climatereconstructionai.utils.evaluation import eval_batch_size
    monkeypatch.setattr(cfg, "maxmem", 1, raising=False)      # 1 MB: many partitions
    monkeypatch.setattr(cfg, "partitions", 1, raising=False)
    big = [(3, 800, 800)]
    assert eval_batch_size(_params(), n_samples=10, image_sizes=big) == 1
