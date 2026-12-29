"""_model_forward splits the time axis when a single forward pass runs out of
GPU memory (the nets fold time into the batch, so one long window can exceed
the VRAM even at batch size 1)."""
import pytest
import torch

from climatereconstructionai import config as cfg


class _OomAbove(torch.nn.Module):
    """Identity-per-time-step model that OOMs when the time axis exceeds max_t."""

    def __init__(self, max_t):
        super().__init__()
        self.max_t = max_t

    def forward(self, image, mask):
        if image.shape[1] > self.max_t:
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        return image * mask


def _setup_cfg(monkeypatch):
    monkeypatch.setattr(cfg, "recurrent_steps", 0, raising=False)
    monkeypatch.setattr(cfg, "n_recurrent_steps", 0, raising=False)
    monkeypatch.setattr(cfg, "time_pooling", "none", raising=False)


def test_time_axis_is_split_on_oom(monkeypatch):
    from climatereconstructionai.utils.evaluation import _model_forward
    _setup_cfg(monkeypatch)
    model = _OomAbove(max_t=2)
    image = torch.arange(32, dtype=torch.float32).reshape(1, 8, 1, 2, 2)
    mask = torch.ones_like(image)
    out = _model_forward(model, image, mask)
    assert out.shape == image.shape
    assert torch.equal(out, image)


def test_time_axis_is_split_on_cpu_oom(monkeypatch):
    # CPU-only eval nodes: torch raises RuntimeError "out of memory" (a hard
    # cgroup kill cannot be caught, but the allocator error can); n_recurrent_steps
    # is 1 even without a recurrent layer and must not block the split
    from climatereconstructionai.utils.evaluation import _model_forward
    _setup_cfg(monkeypatch)
    monkeypatch.setattr(cfg, "n_recurrent_steps", 1, raising=False)

    class _CpuOomAbove(_OomAbove):
        def forward(self, image, mask):
            if image.shape[1] > self.max_t:
                raise RuntimeError("DefaultCPUAllocator: out of memory")
            return image * mask

    model = _CpuOomAbove(max_t=2)
    image = torch.arange(32, dtype=torch.float32).reshape(1, 8, 1, 2, 2)
    mask = torch.ones_like(image)
    out = _model_forward(model, image, mask)
    assert out.shape == image.shape
    assert torch.equal(out, image)


def test_non_oom_runtime_error_reraises(monkeypatch):
    from climatereconstructionai.utils.evaluation import _model_forward
    _setup_cfg(monkeypatch)

    class _Broken(torch.nn.Module):
        def forward(self, image, mask):
            raise RuntimeError("some unrelated error")

    with pytest.raises(RuntimeError, match="unrelated"):
        _model_forward(_Broken(), torch.ones(1, 4, 1, 2, 2), torch.ones(1, 4, 1, 2, 2))


def test_recurrent_models_are_not_chunked(monkeypatch):
    from climatereconstructionai.utils.evaluation import _model_forward
    _setup_cfg(monkeypatch)
    monkeypatch.setattr(cfg, "recurrent_steps", 1, raising=False)
    model = _OomAbove(max_t=1)
    image = torch.ones(1, 4, 1, 2, 2)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        _model_forward(model, image, torch.ones_like(image))


def test_single_time_step_reraises(monkeypatch):
    from climatereconstructionai.utils.evaluation import _model_forward
    _setup_cfg(monkeypatch)
    model = _OomAbove(max_t=0)
    image = torch.ones(1, 1, 1, 2, 2)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        _model_forward(model, image, torch.ones_like(image))
