"""Inspect which inputs a trained CRAINet relies on.

Two tools:

* :func:`permutation_importance` - per input *variable*: shuffle one input's
  channels across samples and measure how much the error increases. Works with
  and without ``--attention``.
* :func:`capture_attention` - per attention level of a model trained with
  ``--attention``: the spatial map (where the fusion stream is let through) and
  the channel weights. The channel weights belong to *hidden* features of the
  fusion encoder, which already mix all fusion inputs, so they are not
  per-input-variable importances.

Input channel layout (see ``NetCDFLoader.__getitem__`` and ``CRAINet.forward``):
in ``image[B, T, C, H, W]`` the non-target data types are concatenated along C
in the order of ``--data-types``, each taking ``cfg.n_channel_steps`` channels.
The first data type is the main stream, the others are the fusion stream.
With ``--time-encoding``, ``cfg.n_time_channels`` time-of-year channels follow
after all input variables; pass ``n_time_channels`` to test them as the
pseudo-input ``"time"``.
"""
import torch
import torch.nn.functional as F


def input_channel_slices(input_names, n_channel_steps):
    """{input name: slice of its channels in image[:, :, C]}."""
    return {
        name: slice(k * n_channel_steps, (k + 1) * n_channel_steps)
        for k, name in enumerate(input_names)
    }


def mse_metric(output, gt, mask=None):
    """Plain MSE on the leading gt channels. Only meaningful for plain
    (non-hurdle, non-gamma) targets; use :func:`loss_metric` otherwise."""
    c = gt.shape[2]
    return torch.mean((output[:, :, :c] - gt) ** 2).item()


def loss_metric(loss_comp, steady_mask=None, key="total"):
    """Metric from the training loss (``get_loss.LossComputation``), so hurdle,
    gamma, Bernoulli, VPD ... targets are scored exactly as during training."""

    def metric(output, gt, mask):
        value = loss_comp(mask, steady_mask, output, gt)[key]
        return value.item() if torch.is_tensor(value) else float(value)

    return metric


def _stack_batches(batches):
    images = torch.cat([b[0] for b in batches])
    masks = torch.cat([b[1] for b in batches])
    gts = torch.cat([b[2] for b in batches])
    return images, masks, gts


@torch.no_grad()
def _score(model, images, masks, gts, metric, batch_size, device):
    errs, weights = [], []
    for s in range(0, images.shape[0], batch_size):
        img = images[s:s + batch_size].to(device)
        msk = masks[s:s + batch_size].to(device)
        gt = gts[s:s + batch_size].to(device)
        out = model(img, msk)
        errs.append(metric(out, gt, msk))
        weights.append(img.shape[0])
    return sum(e * w for e, w in zip(errs, weights)) / sum(weights)


@torch.no_grad()
def permutation_importance(model, batches, input_names, n_channel_steps, metric=mse_metric,
                           groups=None, n_repeats=3, device="cpu", seed=0, verbose=True,
                           n_time_channels=0):
    """Increase in error when one input (or a group of inputs) is shuffled across samples.

    Args:
        model: trained CRAINet (or any module called as ``model(image, mask)``).
        batches: list of ``(image, mask, gt, ...)`` tuples as returned by the
            NetCDFLoader DataLoader. All batches are stacked and shuffled
            jointly, so use enough samples (a few hundred days) and the same
            batches for every call you want to compare.
        input_names: names of the non-target data types, in ``--data-types`` order.
        n_channel_steps: ``cfg.n_channel_steps``.
        metric: ``metric(output, gt, mask) -> float``, lower is better.
        groups: optional ``{group name: [input names]}`` to shuffle correlated
            inputs together (with the same permutation).
        n_repeats: number of random permutations averaged per input.
        n_time_channels: ``cfg.n_time_channels`` (``--time-encoding``); the
            trailing time-of-year channels are then tested as input ``"time"``.

    Returns:
        (baseline error, {name: {"delta": mean increase, "std": spread over repeats,
        "rel": delta / baseline}})
    """
    model.eval()
    images, masks, gts = _stack_batches(batches)
    batch_size = batches[0][0].shape[0]
    slices = input_channel_slices(input_names, n_channel_steps)
    n_var_channels = len(input_names) * n_channel_steps
    if images.shape[2] != n_var_channels + n_time_channels:
        raise ValueError(
            f"image has {images.shape[2]} channels, expected {len(input_names)} inputs x "
            f"{n_channel_steps} channel steps + {n_time_channels} time channels; "
            "check input_names / n_time_channels"
        )
    if n_time_channels:
        input_names = list(input_names) + ["time"]
        slices["time"] = slice(n_var_channels, n_var_channels + n_time_channels)

    to_test = {name: [name] for name in input_names}
    if groups:
        for gname, members in groups.items():
            unknown = set(members) - set(input_names)
            if unknown:
                raise ValueError(f"group {gname!r} has unknown inputs {sorted(unknown)}")
            to_test[gname] = list(members)

    base = _score(model, images, masks, gts, metric, batch_size, device)
    gen = torch.Generator().manual_seed(seed)
    result = {}
    for name, members in to_test.items():
        deltas = []
        for _ in range(n_repeats):
            perm = torch.randperm(images.shape[0], generator=gen)
            img_s, msk_s = images.clone(), masks.clone()
            for m in members:
                sl = slices[m]
                img_s[:, :, sl] = images[perm][:, :, sl]
                msk_s[:, :, sl] = masks[perm][:, :, sl]
            deltas.append(_score(model, img_s, msk_s, gts, metric, batch_size, device) - base)
        d = torch.tensor(deltas)
        result[name] = {
            "delta": d.mean().item(),
            "std": d.std().item() if n_repeats > 1 else 0.0,
            "rel": d.mean().item() / base if base != 0 else float("nan"),
        }

    if verbose:
        print(f"baseline error: {base:.4g}")
        for name, r in sorted(result.items(), key=lambda kv: -kv[1]["delta"]):
            print(f"{name:>24s}: +{r['delta']:.4g} (+/- {r['std']:.2g}, {100 * r['rel']:.1f}%)")
    return base, result


def _attention_blocks(model):
    # duck-typed so it also matches AttentionEncoderBlock subclasses / wrappers
    return [
        m for m in model.modules()
        if hasattr(m, "spatial_attention_block") and hasattr(m, "forward_channel_attention")
        and hasattr(m, "channel_attention_block")
    ]


@torch.no_grad()
def capture_attention(model, batches, device="cpu"):
    """Mean attention of every AttentionEncoderBlock over the given batches.

    Returns a list (one entry per attention level, shallowest first) of dicts:
        "spatial": [H, W] mean spatial gate (0..1), computed from the main stream;
                   high = the fusion features are let through there.
        "channel": [C_hidden] mean channel weights (0..1) of the fusion encoder's
                   hidden features (not input variables).
        "spatial_samples": [N, H, W] per-sample spatial gate (averaged over time steps),
                   e.g. for seasonal composites.
    """
    blocks = _attention_blocks(model)
    if not blocks:
        raise RuntimeError("model has no attention blocks (was it trained with --attention?)")
    model.eval()

    store = [{"spatial": [], "channel": []} for _ in blocks]
    handles, originals = [], []
    for i, blk in enumerate(blocks):
        def spatial_hook(module, inp, out, i=i):
            store[i]["spatial"].append(out.detach().cpu())
        handles.append(blk.spatial_attention_block.register_forward_hook(spatial_hook))

        orig = blk.forward_channel_attention
        originals.append((blk, orig))

        def channel_wrapped(x, blk=blk, orig=orig, i=i):
            w = torch.sigmoid(
                blk.channel_attention_block(F.adaptive_max_pool2d(x, 1))
                + blk.channel_attention_block(F.adaptive_avg_pool2d(x, 1))
            )
            store[i]["channel"].append(w.detach().cpu())
            return orig(x)

        blk.forward_channel_attention = channel_wrapped

    n_samples = []
    try:
        for b in batches:
            image, mask = b[0], b[1]
            n_samples.append(image.shape[0])
            model(image.to(device), mask.to(device))
    finally:
        for h in handles:
            h.remove()
        for blk, _ in originals:
            # drop the instance attribute so the class method is used again
            del blk.forward_channel_attention

    result = []
    for d in store:
        # attention blocks run on (batch * time) samples; regroup per sample
        spatial = []
        for s, n in zip(d["spatial"], n_samples):
            s = s[:, 0]
            spatial.append(s.reshape(n, -1, *s.shape[-2:]).mean(dim=1))
        spatial = torch.cat(spatial)
        channel = torch.cat(d["channel"])
        result.append({
            "spatial": spatial.mean(dim=0),
            "channel": channel.mean(dim=0),
            "spatial_samples": spatial,
        })
    return result
