"""Evaluation tries the whole year in one forward pass and halves the block
size when it does not fit into the GPU memory."""
import pytest
import torch

from climatereconstructionai.utils.evaluation import forward_in_blocks


class _Limited(torch.nn.Module):
    """x + sample mean; blocks of more than `limit` samples run out of memory."""

    def __init__(self, limit, message="CUDA out of memory"):
        super().__init__()
        self.limit, self.message, self.sizes = limit, message, []

    def forward(self, image, mask):
        self.sizes.append(image.shape[0])
        if image.shape[0] > self.limit:
            if "memory" in self.message:
                raise torch.cuda.OutOfMemoryError(self.message)
            raise RuntimeError(self.message)
        return image * mask + image.mean(dim=(1, 2, 3, 4), keepdim=True)


def _batch(n):
    x = torch.randn(n, 1, 2, 3, 3)
    return x, torch.ones_like(x)


@pytest.mark.parametrize("n,limit,sizes", [
    (365, 365, [365]),
    (365, 200, [365, 183, 182]),
    (366, 100, [366, 183, 92, 92, 92, 90]),
])
def test_year_then_halves(n, limit, sizes):
    x, m = _batch(n)
    model = _Limited(limit)
    out = forward_in_blocks(model, x, m, torch.device("cpu"))
    assert model.sizes == sizes
    assert torch.equal(out, _Limited(n)(x, m))


def test_int_max_error_is_split_too():
    x, m = _batch(8)
    model = _Limited(4, "upsample only supports output tensors with less than INT_MAX elements")
    assert forward_in_blocks(model, x, m, torch.device("cpu")).shape == x.shape
    assert model.sizes == [8, 4, 4]


def test_other_errors_are_raised():
    x, m = _batch(8)
    model = _Limited(4, "shape mismatch")
    with pytest.raises(RuntimeError, match="shape mismatch"):
        forward_in_blocks(model, x, m, torch.device("cpu"))
    assert model.sizes == [8]


def test_single_sample_too_large():
    x, m = _batch(2)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        forward_in_blocks(_Limited(0), x, m, torch.device("cpu"))
