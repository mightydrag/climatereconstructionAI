import os.path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from tensorboardX import SummaryWriter
import xarray as xr
import cartopy.crs as ccrs
import properscoring as ps

from .netcdfchecker import reformat_dataset
from .netcdfloader import load_steadymask, input_month_mask
from .normalizer import renormalize, precip_log_inverse, is_precip_data_type, target_data_types, precip_forward
from .sampling import sample_members, sample_gaussian, project_constraints, correlated_noise
from .plotdata import plot_data
from ..model.bounds_scaler import dewpoint_temperature_pairs
from .. import config as cfg
from tqdm import tqdm

plt.rcParams.update({"font.size": 16})


def _snapshot_weights(gt, steady_mask):
    """Per-pixel weights (N, C, H, W) for the snapshot scores: 1 inside the
    steady mask (loss region) where the target is finite, else 0."""
    n, _, c, h, w = gt.shape
    weight = torch.isfinite(gt[:, 0]).float()
    if steady_mask is not None:
        sm = torch.as_tensor(steady_mask, dtype=torch.float32).cpu()
        if sm.dim() == 2:                      # (H, W): one mask for all targets
            sm = sm.expand(c, h, w)
        elif sm.dim() == 3 and sm.shape[0] != c:
            # (time, H, W) of a single target: the step that is scored
            sm = sm[min(cfg.recurrent_steps, sm.shape[0] - 1)].expand(c, h, w)
        elif sm.dim() == 4:                    # (C, time, H, W)
            sm = sm[:, min(cfg.recurrent_steps, sm.shape[1] - 1)]
        if tuple(sm.shape) == (c, h, w):
            weight = weight * torch.nan_to_num(sm, nan=0.0).unsqueeze(0)
    return weight


def snapshot_scores(output, gt, steady_mask=None):
    """RMSE, bias (output - target) and MAE per sample and target channel in
    the units of the plotted fields, over the steady-mask region.

    output, gt: (N, 1, C, H, W). Returns {(sample, channel): dict} or {} when
    output and target do not have the same channels (e.g. the raw parameters
    of a hurdle head)."""
    if output.shape != gt.shape:
        return {}
    weight = _snapshot_weights(gt, steady_mask)
    diff = torch.nan_to_num(output[:, 0] - gt[:, 0], nan=0.0)
    scores = {}
    for j in range(diff.shape[0]):
        for c in range(diff.shape[1]):
            w = weight[j, c]
            n = w.sum()
            if n < 1:
                continue
            d = diff[j, c]
            scores[(j, c)] = {
                "rmse": float(torch.sqrt((w * d ** 2).sum() / n)),
                "bias": float((w * d).sum() / n),
                "mae": float((w * d.abs()).sum() / n),
            }
    return scores


def _native_extent(dataset, key, c):
    """(H, W) to show of input channel c: the native coarse grid for the
    fusion (e.g. 2 deg) inputs, which the loader zero-pads to the target grid
    only to stack them; None for every other entry."""
    if key not in ("image", "mask") or getattr(dataset, "fusion_size", None) is None:
        return None
    n_inputs = len(cfg.data_types) - cfg.n_target_data
    if getattr(dataset, "n_highres", 1) <= c < n_inputs:
        return tuple(dataset.fusion_size)
    return None


def create_snapshot_image(model, dataset, filename, data_stats=None, steady_mask=None):
    """Snapshot of cfg.eval_timesteps: inputs, masks, targets and outputs.
    Coarse (native-grid) inputs are shown on their own grid, not padded; each
    output panel carries RMSE / bias / MAE against the target in physical
    units over the steady-mask region (steady_mask as passed to the loss)."""
    data_dict = {}
    data_dict["image"], data_dict["mask"], data_dict["gt"], index = zip(
        *[dataset[int(i)] for i in cfg.eval_timesteps]
    )

    for key in data_dict.keys():
        data_dict[key] = torch.stack(data_dict[key]).to(cfg.device)

    with torch.no_grad():
        data_dict["output"] = model(data_dict["image"], data_dict["mask"])

    # Collapse the recurrent dimension to the target step, mirroring infill():
    # with target aggregation the (possibly time-pooled) output is reduced over
    # the recurrent window, otherwise the step recurrent_steps is selected.
    # Inputs are always taken at recurrent_steps, so every entry ends up with a
    # single time step.
    aggregation = getattr(cfg, "target_aggregation", "none")
    if aggregation == "sum":
        data_dict["output"] = data_dict["output"].sum(dim=1, keepdim=True)
    elif aggregation == "mean":
        data_dict["output"] = data_dict["output"].mean(dim=1, keepdim=True)
    else:
        data_dict["output"] = data_dict["output"][
            :, cfg.recurrent_steps: cfg.recurrent_steps + 1, :, :, :
        ]
    for key in ("image", "mask", "gt"):
        data_dict[key] = data_dict[key][
            :, cfg.recurrent_steps: cfg.recurrent_steps + 1, :, :, :
        ]
    n_gauss = len(getattr(model, "gauss_channels", None) or [])
    if n_gauss:   # Gaussian head: the trailing sigma channels are not plotted
        data_dict["output"] = data_dict["output"][:, :, :-n_gauss]

    # Blending is only meaningful for infilling, where inputs and targets share
    # the same channels. With --n-target-data > 0 (downscaling) image/mask hold
    # the input variables and gt/output the target variables, which generally
    # differ in number (e.g. 8 inputs vs. 3 targets), so there is nothing to
    # blend -- mirrors infill()/create_outputs(), which only write gt/output.
    if cfg.n_target_data == 0:
        data_dict["infilled"] = (
            data_dict["mask"] * data_dict["image"]
            + (1 - data_dict["mask"]) * data_dict["output"]
        )
    # === DENORMALIZE AFTER blending ===
    if cfg.normalize_data and data_stats is not None:
        if cfg.n_target_data == 0:
            start_idx = 0
            n_out_channels = cfg.out_channels
            denorm_keys = ("output", "infilled")
        else:
            start_idx = len(data_stats["mean"]) - cfg.n_target_data
            n_out_channels = cfg.n_target_data
            # gt holds the (normalized) targets: denormalize it as well so
            # gt and output are plotted on the same physical scale
            denorm_keys = ("output", "gt")

        for key in denorm_keys:
            for c in range(min(n_out_channels, data_dict[key].shape[2])):
                mean_val = data_stats["mean"][start_idx + c]
                std_val = data_stats["std"][start_idx + c]
                data_dict[key][:, :, c, :, :] = renormalize(
                    data_dict[key][:, :, c, :, :],
                    mean_val,
                    std_val,
                )

    keys = list(data_dict.keys())
    for key in keys:
        data_dict[key] = data_dict[key].to(torch.device("cpu"))

    scores = snapshot_scores(
        data_dict["output"], data_dict["gt"],
        steady_mask.cpu() if torch.is_tensor(steady_mask) else steady_mask,
    ) if cfg.n_target_data > 0 else {}

    # set mask
    data_dict["mask"] = 1 - data_dict["mask"]
    data_dict["image"] = np.ma.masked_array(data_dict["image"], data_dict["mask"])
    data_dict["mask"] = np.ma.masked_array(data_dict["mask"], data_dict["mask"])

    n_rows = sum([data_dict[key].shape[2] for key in keys])
    n_cols = data_dict["image"].shape[0]

    # plot and save data
    fig, axes = plt.subplots(
        nrows=n_rows, ncols=n_cols, figsize=(4 * n_cols, 4 * n_rows)
    )
    fig.patch.set_facecolor("black")

    for j in range(n_cols):
        axes[0, j].text(
            0.4, 1, index[j], size=24, transform=axes[0, j].transAxes, color="white"
        )

    k = 0
    for key in keys:
        for c in range(data_dict[key].shape[2]):

            extent = _native_extent(dataset, key, c)
            hh, ww = extent if extent else data_dict[key].shape[-2:]
            if cfg.vlim is None:
                vmin = data_dict[key][:, :, c, :hh, :ww].min().item()
                vmax = data_dict[key][:, :, c, :hh, :ww].max().item()
            else:
                vmin = cfg.vlim[0]
                vmax = cfg.vlim[1]

            axes[k, 0].text(
                -0.8,
                0.5,
                key
                + " "
                + str(c)
                + "\n"
                + "{:.3e}".format(vmin)
                + "\n"
                + "{:.3e}".format(vmax),
                size=24,
                va="center",
                transform=axes[k, 0].transAxes,
                color="white",
            )

            for j in range(n_cols):
                axes[k, j].axis("off")
                axes[k, j].imshow(
                    np.squeeze(data_dict[key][j][0, c, :hh, :ww]),
                    vmin=vmin,
                    vmax=vmax,
                )
                sc = scores.get((j, c)) if key == "output" else None
                if sc is not None:
                    axes[k, j].text(
                        0.02, 0.02,
                        "RMSE {rmse:.3g}\nbias {bias:+.3g}\nMAE {mae:.3g}".format(**sc),
                        size=14, color="white", va="bottom", ha="left",
                        transform=axes[k, j].transAxes,
                        bbox=dict(facecolor="black", alpha=0.6, edgecolor="none"),
                    )

            k += 1

    plt.subplots_adjust(wspace=0.012, hspace=0.012)
    plt.savefig(filename + ".jpg", bbox_inches="tight", pad_inches=0)
    plt.clf()
    plt.close("all")


def get_xr_dss(xr_dss_paths, data_types):
    # get xrdss
    # xr_dss entries align with the LAST len(xr_dss_paths) data types (the
    # targets); create_outputs indexes them as xr_dss[-n_target_data + j]
    offset = len(data_types) - len(xr_dss_paths)
    xr_dss = []
    for i, path in enumerate(xr_dss_paths):
        data_type = data_types[offset + i]
        print("Loading xarray dataset from {:s}".format(path))
        ds = xr.load_dataset(path, decode_times=True)

        # Adjust the depth dimension for both ds and ds1
        if type(cfg.depth) is int:
            print("depth: ", cfg.depth)
            ds = ds.isel(depth=slice(cfg.depth, cfg.depth + 1))
        elif 'depth' in ds.dims:
            print("out_channels: ", cfg.out_channels)
            ds = ds.isel(depth=slice(0, cfg.out_channels))
        else:
            print("No depth dimension for xrdss!")

        input_months = getattr(cfg, "input_months", None)
        if input_months is not None:
            if "time" not in ds.dims:
                raise ValueError(
                    "--input-months requires a 'time' dimension in {:s}".format(path)
                )
            ds = ds.isel(time=input_month_mask(ds["time"], input_months, path))
        if data_type not in ds.data_vars:
            # same convention as nc_loadchecker: a reference file whose only
            # gridded field carries its own name (e.g. rzwc instead of the
            # channel name vsw) is renamed to the channel name
            fields = [v for v in ds.data_vars if ds[v].ndim >= 2]
            if len(fields) == 1:
                ds = ds.rename({fields[0]: data_type})

        ds1 = ds.copy()

        # ds = ds.drop_vars(data_type)
        dims = ds1[data_type].dims
        coords = {
            key: ds1[data_type].coords[key]
            for key in ds1[data_type].coords
            if key != "time"
        }
        ds1 = ds1.drop_vars(ds1.keys())
        ds1 = ds1.drop_dims("time")
        ds1 = ds1.drop_dims("depth") if "depth" in ds1.dims else ds1
        ds1 = ds1.drop_dims("height") if "height" in ds1.dims else ds1
        xr_dss.append([ds, ds1, dims, coords])
    return xr_dss


def get_batch_size(parameters, n_samples, image_sizes):
    if cfg.maxmem is None:
        partitions = cfg.partitions
    else:
        model_size = 0
        for parameter in parameters:
            model_size += sys.getsizeof(parameter.storage())
        model_size = 3.5 * n_samples * model_size / 1e6
        data_size = (
            4 * n_samples * np.sum([np.prod(size) for size in image_sizes]) * 5 / 1e6
        )
        partitions = int(np.ceil((model_size + data_size) / cfg.maxmem))

    if partitions > n_samples:
        partitions = n_samples

    if partitions != 1:
        print("The data will be split in {} partitions...".format(partitions))

    return int(np.ceil(n_samples / partitions))


def eval_batch_size(parameters, n_samples, image_sizes):
    # Evaluate sample by sample unless batching was explicitly requested
    # (--partitions > 1 or --maxmem): samples are independent, so batch size 1
    # is exact and keeps each forward pass small enough to fit the GPU.
    if cfg.maxmem is not None or cfg.partitions > 1:
        return get_batch_size(parameters, n_samples, image_sizes)
    return 1


def _too_large_for_gpu(err):
    """True for errors that a smaller batch avoids: GPU memory, or a layer whose
    tensor would have more than INT_MAX elements."""
    text = str(err)
    return isinstance(err, torch.cuda.OutOfMemoryError) or "INT_MAX" in text \
        or "out of memory" in text


def forward_in_blocks(model, image, mask, device):
    """Forward pass of one batch (e.g. a whole year), result on the CPU.

    The whole batch is tried first; when it does not fit into the GPU memory the
    block size is halved (year, half year, quarter, ...) until it does. The size
    that fits is kept for the rest of the batch. Samples are independent, so the
    result does not depend on the block size. A single sample that does not fit
    is left to the time split of _model_forward.
    """
    n = image.shape[0]
    size, start, outputs = n, 0, []
    while start < n:
        block = slice(start, start + size)
        try:
            forward = _model_forward if size == 1 else (lambda m, x, y: m(x, y))
            outputs.append(forward(model, image[block].to(device),
                                   mask[block].to(device)).to(torch.device("cpu")))
        except RuntimeError as err:
            if size == 1 or not _too_large_for_gpu(err):
                raise
        else:
            start += size
            continue
        # outside of the except block: the traceback would keep the tensors alive
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("{} time steps at once do not fit into the GPU memory, trying {}".format(
            size, (size + 1) // 2), flush=True)
        size = (size + 1) // 2
    if n > 1:
        print("{} time steps processed in blocks of {}".format(n, size), flush=True)
    return torch.cat(outputs, dim=0)


def _model_forward(model, image, mask):
    """Forward pass that splits the time axis on CUDA OOM.

    The nets fold the time dimension into the batch (sequence_to_batch), so
    a long window can exhaust the GPU even with batch size 1. Time steps are
    independent unless a recurrent layer or time pooling is used; in those
    cases (or when no time steps are left to split) the error is re-raised.
    """
    try:
        return model(image, mask)
    except RuntimeError as err:
        # CUDA OOM is a RuntimeError subclass; on CPU-only nodes the same
        # split helps when torch's allocator reports "out of memory"
        if not _too_large_for_gpu(err):
            raise
        # n_recurrent_steps is sum(time_steps)+1, i.e. 1 even without a
        # recurrent layer; only recurrent_steps > 0 means time-dependent
        recurrent = getattr(cfg, "recurrent_steps", 0)
        pooling = getattr(cfg, "time_pooling", "none")
        if image.shape[1] <= 1 or recurrent or pooling not in (None, "none"):
            raise
        if image.is_cuda:
            torch.cuda.empty_cache()
        half = image.shape[1] // 2
        out1 = _model_forward(model, image[:, :half], mask[:, :half])
        out2 = _model_forward(model, image[:, half:], mask[:, half:])
        return torch.cat([out1, out2], dim=1)


def physical_constraint_scores(output, names):
    """Physical consistency checks on the denormalized model output.

    output: (N, C, H, W) tensor in physical units; names: target data types
    (index -> name). Returns a dict with the fraction of valid grid cells
    violating each constraint:
      tmin_gt_tmax   fraction where Tmin > Tmax
      td_gt_tmid     fraction where Td > (Tmax + Tmin) / 2
      td_gt_t        fraction where Td > T, worst over all dewpoint/temperature
                     target pairs (the same pairs constrain_bounds clamps, so
                     this also covers t2m/tas + dewpoint runs without
                     t2max/t2min, where td_gt_tmid is not computed)
    Only computed when the required channels are present among the targets.
    """
    idx = {str(n).strip().lower(): i for i, n in enumerate(names)}
    scores = {}
    tmax_c, tmin_c = idx.get("t2max"), idx.get("t2min")
    td_c = idx.get("dewpoint")
    if tmax_c is not None and tmin_c is not None:
        tmax, tmin = output[:, tmax_c], output[:, tmin_c]
        valid = torch.isfinite(tmax) & torch.isfinite(tmin)
        if valid.any():
            frac = ((tmin > tmax) & valid).sum().float() / valid.sum().float()
            scores["tmin_gt_tmax"] = float(frac)
    if td_c is not None and tmax_c is not None and tmin_c is not None:
        td = output[:, td_c]
        tmax, tmin = output[:, tmax_c], output[:, tmin_c]
        tmid = 0.5 * (tmax + tmin)
        valid = torch.isfinite(td) & torch.isfinite(tmid)
        if valid.any():
            frac = ((td > tmid) & valid).sum().float() / valid.sum().float()
            scores["td_gt_tmid"] = float(frac)
    td_gt_t = None
    for td_i, t_i in dewpoint_temperature_pairs(names):
        td, t = output[:, td_i], output[:, t_i]
        valid = torch.isfinite(td) & torch.isfinite(t)
        if valid.any():
            frac = float(((td > t) & valid).sum().float() / valid.sum().float())
            td_gt_t = frac if td_gt_t is None else max(td_gt_t, frac)
    if td_gt_t is not None:
        scores["td_gt_t"] = td_gt_t
    return scores


def infill(model, dataset, eval_path, output_names, data_stats, xr_dss, i_model):
    if not os.path.exists(cfg.evaluation_dirs[0]):
        os.makedirs("{:s}".format(cfg.evaluation_dirs[0]))

    steady_mask = load_steadymask(
        cfg.mask_dir, cfg.steady_masks, cfg.data_types, cfg.device
    )
    # one steady mask per target channel (several targets) is applied per
    # channel below; the single-mask path keeps its previous behavior
    channel_masks = None
    if (
        steady_mask is not None
        and cfg.out_channels > 1
        and steady_mask.shape[0] == cfg.out_channels
    ):
        channel_masks = steady_mask if steady_mask.dim() == 3 else steady_mask[:, 0]
        channel_masks = (channel_masks == 0).cpu()
        steady_mask = None

    data_dict = {"image": [], "mask": [], "gt": [], "output": [], "infilled": []}

    for split in tqdm(range(dataset.__len__())):
        # TODO: implement evaluation for multiple data paths
        data_dict["image"], data_dict["mask"], data_dict["gt"], index = next(dataset)

        if split == 0 and cfg.create_graph:
            writer = SummaryWriter(log_dir=cfg.log_dir)
            writer.add_graph(model, [data_dict["image"], data_dict["mask"]])
            writer.close()

        # get results from trained network (smaller blocks on CUDA OOM)
        with torch.no_grad():
            data_dict["output"] = forward_in_blocks(
                model, data_dict["image"], data_dict["mask"], cfg.device
            )

        # Choose time step, if lstm applied?
        aggregation = getattr(cfg, "target_aggregation", "none")
        if aggregation == "sum":
            data_dict["output"] = data_dict["output"].sum(dim=1).to(
                torch.device("cpu")
            )
        elif aggregation == "mean":
            data_dict["output"] = data_dict["output"].mean(dim=1).to(
                torch.device("cpu")
            )
        else:
            data_dict["output"] = data_dict["output"][:, cfg.recurrent_steps, :, :, :].to(
                torch.device("cpu")
            )

        # hurdle head active: collapse the 3 output channels per hurdle
        # variable to one channel per target again, so blending, denormalization,
        # metrics and saving all work unchanged. The point forecast is p * mu
        # (raw units); with --n-ensemble-members > 1 the mean of a copula-sampled
        # ensemble is used instead, which also gives the two sampling flags a
        # live code path at eval time.
        # Gaussian head (--gauss-data-types): split the trailing sigma
        # channels off (normalized units); converted to physical units and
        # written by create_outputs after the output is denormalized
        data_dict["gauss_params"] = None
        gauss_channels = list(getattr(model, "gauss_channels", None) or [])
        sigma_norm = None
        if gauss_channels:
            sigma_norm = data_dict["output"][:, -len(gauss_channels):].to(torch.device("cpu"))
            data_dict["output"] = data_dict["output"][:, :-len(gauss_channels)]

        # --write-sample: one random draw per target in physical units
        data_dict["sample"] = {} if getattr(cfg, "write_sample", False) else None

        data_dict["hurdle_params"] = None
        if getattr(model, "hurdle_head", None) is not None:
            layout = model.hurdle_layout
            target_types = target_data_types()
            out = data_dict["output"]
            n_members = getattr(cfg, "n_ensemble_members", 1)
            point = out.new_zeros(out.shape[0], len(layout), *out.shape[-2:])
            # raw distribution parameters per hurdle target, written next to
            # the output (see create_outputs): wet probability p, gamma shape
            # k and wet-day mean mu, each (B, H, W) -> stacked (B, 3, H, W)
            data_dict["hurdle_params"] = {}
            for c, is_hurdle, start, n in layout:
                if not is_hurdle:
                    point[:, c] = out[:, start]
                    continue
                logit_p, k, mu = out[:, start], out[:, start + 1], out[:, start + 2]
                data_dict["hurdle_params"][c] = torch.stack(
                    [torch.sigmoid(logit_p), k, mu], dim=1
                ).float().cpu().clone()
                if data_dict["sample"] is not None:
                    data_dict["sample"][c] = sample_members(
                        logit_p.unsqueeze(1), k.unsqueeze(1), mu.unsqueeze(1), n_members=1,
                        sigma_px=getattr(cfg, "hurdle_sigma_px", 6.0),
                    )[0, :, 0].float().cpu().clone()
                if n_members > 1:
                    members = sample_members(
                        logit_p.unsqueeze(1), k.unsqueeze(1), mu.unsqueeze(1),
                        n_members=n_members,
                        sigma_px=getattr(cfg, "hurdle_sigma_px", 6.0),
                    )
                    point[:, c] = members.mean(dim=0).squeeze(1)
                else:
                    # with --hurdle-shift the gamma models the excess over the
                    # threshold, so the wet-day mean is mu + threshold
                    wet_mean = mu + float(getattr(cfg, "hurdle_threshold", 0.1)) \
                        if getattr(cfg, "hurdle_shift", False) else mu
                    point[:, c] = torch.sigmoid(logit_p) * wet_mean
            # hurdle point forecasts are raw; express them in the normalized
            # space of the other channels (log1p + z-norm for precip types)
            if cfg.normalize_data and data_stats is not None:
                start_idx = len(data_stats["mean"]) - len(layout)
                for c, is_hurdle, start, n in layout:
                    if not is_hurdle:
                        continue
                    v = point[:, c]
                    if is_precip_data_type(target_types[c]):
                        v = precip_forward(v)
                    point[:, c] = (v - data_stats["mean"][start_idx + c]) / data_stats["std"][start_idx + c]
            data_dict["output"] = point

        for key in ("image", "mask", "gt"):
            data_dict[key] = data_dict[key][:, cfg.recurrent_steps, :, :, :].to(
                torch.device("cpu")
            )

        # Question: If different data types/depth levels are used --> same channel everywhere?
        for key in ("image", "mask", "gt"):
            data_dict[key] = data_dict[key][:, cfg.gt_channels, :, :]

        if channel_masks is not None:
            for key in ("image", "gt", "output"):
                for c in range(cfg.out_channels):
                    data_dict[key][:, c, channel_masks[c]] = np.nan

        if steady_mask is not None:

            for key in ("image", "gt", "output"):
                # Identify and drop the time dimension (size 365)
                if steady_mask.dim() == 3:
                    if steady_mask.shape[0] == 365:
                        spatial_mask = steady_mask[0]  # time first
                    elif steady_mask.shape[1] == 365:
                        spatial_mask = steady_mask[:, 0, :]  # time middle
                    elif steady_mask.shape[2] == 365:
                        spatial_mask = steady_mask[:, :, 0]  # time last
                    else:
                        spatial_mask = steady_mask
                else:
                    spatial_mask = steady_mask

                data_dict[key][:, cfg.gt_channels, (spatial_mask == 0).type(torch.bool)] = np.nan

        # same masking for the hurdle distribution parameters
        if data_dict["hurdle_params"]:
            for c, prm in data_dict["hurdle_params"].items():
                if channel_masks is not None:
                    prm[:, :, channel_masks[c]] = np.nan
                elif steady_mask is not None:
                    prm[:, :, (spatial_mask == 0).type(torch.bool).cpu()] = np.nan

        if sigma_norm is not None:
            data_dict["gauss_params"] = {}
            if cfg.normalize_data and data_stats is not None:
                s_idx = len(data_stats["mean"]) - cfg.n_target_data
            # one shared noise field per batch: with --gauss-sample-corr rho > 0
            # the drawn errors of all Gaussian targets have correlation rho
            rho = float(getattr(cfg, "gauss_sample_corr", 0.0) or 0.0)
            shared = None
            if data_dict["sample"] is not None and rho > 0:
                b_, _, h_, w_ = sigma_norm.shape
                shared = correlated_noise((b_, 1, h_, w_),
                                          getattr(cfg, "hurdle_sigma_px", 6.0), "cpu")
            for k, c in enumerate(gauss_channels):
                s = sigma_norm[:, k].float().clone()
                if cfg.normalize_data and data_stats is not None:
                    s = s * float(data_stats["std"][s_idx + c])
                if channel_masks is not None:
                    s[:, channel_masks[c]] = np.nan
                elif steady_mask is not None:
                    s[:, (spatial_mask == 0).type(torch.bool).cpu()] = np.nan
                data_dict["gauss_params"][c] = s
                if data_dict["sample"] is not None:
                    # draw in normalized units around the (constrained) mean;
                    # denormalized below together with the output
                    mu_n = data_dict["output"][:, c].float().cpu()
                    data_dict["sample"][c] = sample_gaussian(
                        mu_n.unsqueeze(1), sigma_norm[:, k].float().unsqueeze(1),
                        sigma_px=getattr(cfg, "hurdle_sigma_px", 6.0),
                        shared=shared, rho=rho)[:, 0].clone()
                    data_dict["sample"][c] = (
                        data_dict["sample"][c] * float(data_stats["std"][s_idx + c])
                        + float(data_stats["mean"][s_idx + c])
                        if cfg.normalize_data and data_stats is not None
                        else data_dict["sample"][c])
        if data_dict["sample"] and sigma_norm is not None:
            # the mean obeys Tmin <= Tmax and Td <= T by construction; a draw
            # does not, so project the drawn Gaussian targets onto the
            # constraints (raw units, before masking)
            project_constraints(data_dict["sample"], target_data_types(),
                                getattr(cfg, "temperature_range", None),
                                getattr(cfg, "dewpoint_depression", None))
        if data_dict["sample"]:
            for c, smp in data_dict["sample"].items():
                if channel_masks is not None:
                    smp[:, channel_masks[c]] = np.nan
                elif steady_mask is not None:
                    smp[:, (spatial_mask == 0).type(torch.bool).cpu()] = np.nan

        # === CORRECTED: Blend FIRST in normalized space, THEN denormalize ===
        data_dict["infilled"] = 1 - data_dict["mask"]
        data_dict["infilled"] *= data_dict["output"]
        data_dict["infilled"] += data_dict["mask"] * data_dict["image"]

        data_dict["image"] = torch.where(
            data_dict["mask"] == 1,
            data_dict["image"],
            torch.full_like(data_dict["image"], float("nan")),
        )

        # === DENORMALIZE AFTER blending ===
        if cfg.normalize_data and data_stats is not None:
            # Determine output channels
            if cfg.n_target_data == 0:
                start_idx = 0
                n_out_channels = cfg.out_channels
            else:
                start_idx = len(data_stats["mean"]) - cfg.n_target_data
                n_out_channels = cfg.n_target_data

            # Denormalize output
            for c in range(min(n_out_channels, data_dict["output"].shape[1])):
                mean_val = data_stats["mean"][start_idx + c]
                std_val = data_stats["std"][start_idx + c]
                data_dict["output"][:, c, :, :] = renormalize(
                    data_dict["output"][:, c, :, :],
                    mean_val,
                    std_val,
                )

            # Denormalize infilled (already blended correctly in normalized space)
            for c in range(min(n_out_channels, data_dict["infilled"].shape[1])):
                mean_val = data_stats["mean"][start_idx + c]
                std_val = data_stats["std"][start_idx + c]
                data_dict["infilled"][:, c, :, :] = renormalize(
                    data_dict["infilled"][:, c, :, :],
                    mean_val,
                    std_val,
                )

        # Physical constraint checks on the denormalized output (physical units)
        tgt_types = target_data_types()
        if cfg.n_target_data > 0:
            constraint_scores = physical_constraint_scores(
                data_dict["output"], tgt_types
            )
            if constraint_scores:
                msg = "  ".join(
                    "{}={:.4f}".format(k, v) for k, v in constraint_scores.items()
                )
                print("Physical constraints (split {}): {}".format(split, msg))

        create_outputs(
            data_dict,
            eval_path,
            output_names,
            data_stats,
            xr_dss,
            i_model,
            split,
            index,
        )

        if cfg.progress_fwd is not None:
            cfg.progress_fwd[0](
                "Infilling...",
                int(
                    cfg.progress_fwd[2]
                    * (cfg.progress_fwd[1] + (split + 1) / dataset.__len__())
                ),
            )

    return output_names


def create_outputs(
    data_dict,
    eval_path,
    output_names,
    data_stats,
    xr_dss,
    i_model,
    split,
    index,
    ds_index=0,
):

    m_label = "." + str(i_model)
    suffix = m_label + "-" + str(split + 1)
    # time steps of this batch: one (daily) or all of the file (--eval-batch-mode file)
    time_index = np.atleast_1d(np.asarray(index)).astype(int)

    if cfg.n_target_data == 0:
        cnames = ["gt", "mask", "image", "output", "infilled"]
        pnames = ["image", "infilled"]
    else:
        cnames = ["gt", "output"]
        pnames = ["gt", "output"]

    for j in range(len(eval_path)):

        i_data = -cfg.n_target_data + j
        data_type = cfg.data_types[i_data]

        for cname in cnames:
            rootname = "{}_{}".format(eval_path[j], cname)
            if rootname not in output_names:
                output_names[rootname] = {}

            if i_model not in output_names[rootname]:
                output_names[rootname][i_model] = []

            output_names[rootname][i_model] += [rootname + suffix + ".nc"]

            arr = data_dict[cname].to(torch.device("cpu")).detach().numpy()[:, j, :, :]
            # "output" and "infilled" were already denormalized in infill()
            if (
                cfg.normalize_data
                and data_stats is not None
                and cname not in ("output", "infilled")
            ):
                arr = renormalize(
                    arr, data_stats["mean"][i_data], data_stats["std"][i_data]
                )
            arr = precip_log_inverse(arr, data_type)

            ds = xr_dss[i_data][1].copy()
            ds[data_type] = xr.DataArray(
                arr,
                dims=xr_dss[i_data][2],
                coords=xr_dss[i_data][3],
            )
            # assign a 1-element coordinate along the existing 'time' dim;
            # a plain scalar assignment is rejected by current xarray
            # ("dimension 'time' already exists as a scalar variable")
            ds["time"] = ("time", xr_dss[i_data][0]["time"].values[time_index])

            ds = reformat_dataset(
                xr_dss[i_data][0], ds, data_type, format_name=cfg.eval_format
            )

            # for var in xr_dss[i_data][0].keys():
            #     if "time" in xr_dss[i_data][0][var].dims:
            #         ds[var] = xr_dss[i_data][0][var].isel(time=index)
            #     else:
            #         ds[var] = xr_dss[i_data][0][var]

            ds.attrs["history"] = (
                "Infilled using CRAI (Climate Reconstruction AI: "
                "https://github.com/FREVA-CLINT/climatereconstructionAI)\n"
                # + ds.attrs["history"] only if history already exists
            )
            ds.to_netcdf(output_names[rootname][i_model][-1])

        # hurdle targets: the predictive distribution behind the output, in
        # raw units -> <eval_path>_hurdle_params.nc (merged over the splits
        # like the output files). p_wet = P(value > --hurdle-threshold),
        # wet_mean = gamma mean (of the excess over the threshold with
        # --hurdle-shift, attr hurdle_shift = 1), so the point forecast is
        # p_wet * (wet_mean + shift * threshold)
        params = data_dict.get("hurdle_params")
        if params and j in params:
            rootname = "{}_hurdle_params".format(eval_path[j])
            output_names.setdefault(rootname, {}).setdefault(i_model, [])
            output_names[rootname][i_model] += [rootname + suffix + ".nc"]
            prm = params[j].numpy()
            units = str(xr_dss[i_data][0][data_type].attrs.get("units", ""))
            ds = xr_dss[i_data][1].copy()
            for p_idx, (name, long_name, p_units) in enumerate((
                ("p_wet", f"probability of {data_type} above the hurdle threshold", "1"),
                ("gamma_shape", f"gamma shape of the wet-day {data_type} amount", "1"),
                ("wet_mean", (f"gamma mean of the wet-day {data_type} excess over "
                              "the hurdle threshold (wet-day mean = wet_mean + "
                              "hurdle_threshold)") if getattr(cfg, "hurdle_shift", False)
                 else f"mean {data_type} on wet days", units),
            )):
                ds[name] = xr.DataArray(
                    prm[:, p_idx], dims=xr_dss[i_data][2], coords=xr_dss[i_data][3],
                    attrs={"long_name": long_name, "units": p_units},
                )
            # assign a 1-element coordinate along the existing 'time' dim;
            # a plain scalar assignment is rejected by current xarray
            # ("dimension 'time' already exists as a scalar variable")
            ds["time"] = ("time", xr_dss[i_data][0]["time"].values[time_index])
            ds.attrs["hurdle_threshold"] = float(getattr(cfg, "hurdle_threshold", 0.1))
            # 1: wet amounts = hurdle_threshold + Gamma(gamma_shape, wet_mean)
            # 0: wet amounts = Gamma(gamma_shape, wet_mean)
            ds.attrs["hurdle_shift"] = int(bool(getattr(cfg, "hurdle_shift", False)))
            ds.attrs["history"] = (
                "Hurdle-gamma parameters from CRAI (Climate Reconstruction AI: "
                "https://github.com/FREVA-CLINT/climatereconstructionAI)\n"
            )
            ds.to_netcdf(output_names[rootname][i_model][-1])

        # --write-sample: one draw per target, same variable name as the output
        # so it can be evaluated like an output file -> <eval_path>_sample.nc
        samples = data_dict.get("sample")
        if samples and j in samples:
            rootname = "{}_sample".format(eval_path[j])
            output_names.setdefault(rootname, {}).setdefault(i_model, [])
            output_names[rootname][i_model] += [rootname + suffix + ".nc"]
            ds = xr_dss[i_data][1].copy()
            ds[data_type] = xr.DataArray(samples[j].numpy(), dims=xr_dss[i_data][2],
                                         coords=xr_dss[i_data][3])
            # assign a 1-element coordinate along the existing 'time' dim;
            # a plain scalar assignment is rejected by current xarray
            # ("dimension 'time' already exists as a scalar variable")
            ds["time"] = ("time", xr_dss[i_data][0]["time"].values[time_index])
            ds = reformat_dataset(xr_dss[i_data][0], ds, data_type, format_name=cfg.eval_format)
            ds.attrs["history"] = ("One random draw from the CRAI predictive "
                                   "distribution (--write-sample)\n")
            ds.to_netcdf(output_names[rootname][i_model][-1])

        # Gaussian targets: sigma of the predictive distribution (the mean is
        # the output file) -> <eval_path>_gauss_params.nc
        gparams = data_dict.get("gauss_params")
        if gparams and j in gparams:
            rootname = "{}_gauss_params".format(eval_path[j])
            output_names.setdefault(rootname, {}).setdefault(i_model, [])
            output_names[rootname][i_model] += [rootname + suffix + ".nc"]
            units = str(xr_dss[i_data][0][data_type].attrs.get("units", ""))
            ds = xr_dss[i_data][1].copy()
            ds["sigma"] = xr.DataArray(
                gparams[j].numpy(), dims=xr_dss[i_data][2], coords=xr_dss[i_data][3],
                attrs={"long_name": f"predictive standard deviation of {data_type} "
                       "(Gaussian head); the mean is the output file",
                       "units": units},
            )
            # assign a 1-element coordinate along the existing 'time' dim;
            # a plain scalar assignment is rejected by current xarray
            # ("dimension 'time' already exists as a scalar variable")
            ds["time"] = ("time", xr_dss[i_data][0]["time"].values[time_index])
            ds.attrs["history"] = (
                "Gaussian head sigma from CRAI (Climate Reconstruction AI: "
                "https://github.com/FREVA-CLINT/climatereconstructionAI)\n"
            )
            ds.to_netcdf(output_names[rootname][i_model][-1])

        for time_step in cfg.plot_results:
            if time_step in index:
                output_name = "{}_{}{}_{}.png".format(
                    eval_path[j], "combined", m_label, time_step
                )
                plot_data(
                    xr_dss[i_data][1].coords,
                    [
                        data_dict[p][time_step - index[0], j, :, :].squeeze()
                        for p in pnames
                    ],
                    ["Original", "Reconstructed"],
                    output_name,
                    data_type,
                    str(xr_dss[i_data][0]["time"][time_step].values),
                    *cfg.dataset_format["scale"],
                )


def crps_ensemble_grid(ensemble, reference):
    """
    Compute CRPS at each grid point for an ensemble vs. a reference time-series.

    Assumes `ensemble` shape (TIME, ENSEMBLE, LAT, LON) and `reference` shape (TIME, LAT, LON).

    Args:
        ensemble: np.ndarray or torch.Tensor, shape (time, ensemble, lat, lon)
        reference: np.ndarray or torch.Tensor, shape (time, lat, lon)

    Returns:
        np.ndarray of CRPS values with shape (time, lat, lon) or (lat, lon) if collapse_time.
    """
    # convert torch tensors to numpy
    if hasattr(ensemble, "detach"):
        ensemble = ensemble.detach().cpu().numpy()
    if hasattr(reference, "detach"):
        reference = reference.detach().cpu().numpy()
    ensemble = np.asarray(ensemble)
    reference = np.asarray(reference)

    if ensemble.ndim != 4:
        raise ValueError("ensemble must have shape (time, ensemble, lat, lon)")
    if reference.ndim != 3:
        raise ValueError("reference must have shape (time, lat, lon)")

    # reorder to properscoring expected shape (ensemble, time, lat, lon)
    forecasts = np.transpose(ensemble, (1, 0, 2, 3))

    # check shapes match
    if reference.shape != forecasts.shape[1:]:
        raise ValueError(
            f"reference shape {reference.shape} does not match forecasts time/spatial shape {forecasts.shape[1:]}"
        )

    # compute CRPS (axis=0 is ensemble axis in forecasts)
    crps = ps.crps_ensemble(reference, forecasts, axis=0)  # returns (time, lat, lon)

    return crps


def mae_per_member_grid(ensemble, reference):
    """
    Compute MAE per ensemble member and grid cell.

    Expects:
      - ensemble: shape (time, ensemble, lat, lon)
      - reference: shape (time, lat, lon)

    Returns:
      - np.ndarray shape (ensemble, lat, lon) with mean absolute error over time.
    """
    # convert torch tensors to numpy
    if hasattr(ensemble, "detach"):
        ensemble = ensemble.detach().cpu().numpy()
    if hasattr(reference, "detach"):
        reference = reference.detach().cpu().numpy()
    ensemble = np.asarray(ensemble)
    reference = np.asarray(reference)

    if ensemble.ndim != 4:
        raise ValueError("ensemble must have shape (time, ensemble, lat, lon)")
    if reference.ndim != 3:
        raise ValueError("reference must have shape (time, lat, lon)")

    ntime, nmem, nlat, nlon = ensemble.shape
    if reference.shape != (ntime, nlat, nlon):
        raise ValueError(
            f"reference shape {reference.shape} does not match ensemble time/spatial shape {(ntime, nlat, nlon)}"
        )

    # Broadcast reference to (time, ensemble, lat, lon) and compute abs error
    abs_err = np.abs(ensemble - reference[:, None, :, :])  # shape (time, mem, lat, lon)

    # Mean over time, ignoring NaNs
    mae = np.nanmean(abs_err, axis=0)  # shape (mem, lat, lon)

    return mae


def brier_skill_score_between_ensembles(
    ens_a,
    ens_b,
    reference,
    std_multiplier=1.0,
):
    """
    Compute Brier Skill Score (BSS) per grid cell comparing two ensembles.

    Assumes shapes:
      - ens_a, ens_b: (time, ensemble, lat, lon)
      - reference: (time, lat, lon)

    Returns:
      - bss: np.ndarray shape (lat, lon)
      - bs_a: np.ndarray shape (lat, lon)
      - bs_b: np.ndarray shape (lat, lon)
    """
    # convert torch tensors to numpy if necessary
    if hasattr(ens_a, "detach"):
        ens_a = ens_a.detach().cpu().numpy()
    if hasattr(ens_b, "detach"):
        ens_b = ens_b.detach().cpu().numpy()
    if hasattr(reference, "detach"):
        reference = reference.detach().cpu().numpy()

    ens_a = np.asarray(ens_a)
    ens_b = np.asarray(ens_b)
    reference = np.asarray(reference)

    # basic shape checks
    if ens_a.ndim != 4 or ens_b.ndim != 4:
        raise ValueError("ens_a and ens_b must have shape (time, ensemble, lat, lon)")
    if reference.ndim != 3:
        raise ValueError("reference must have shape (time, lat, lon)")
    if ens_a.shape[0] != reference.shape[0] or ens_b.shape[0] != reference.shape[0]:
        raise ValueError("time dimension must match between ensembles and reference")
    if ens_a.shape[2:] != ens_b.shape[2:] or ens_a.shape[2:] != reference.shape[1:]:
        raise ValueError("spatial dimensions (lat, lon) must match for all inputs")

    # compute a threshold per grid cell from reference climatology
    # here: mean + std_multiplier * std (e.g., std_multiplier=1 => > mean+1*std)
    ref_mean = np.nanmean(reference, axis=0)  # (lat, lon)
    ref_std = np.nanstd(reference, axis=0)
    threshold = ref_mean + std_multiplier * ref_std  # (lat, lon)

    # observed binary time series: 1 when reference exceeds threshold, else 0
    obs = (reference > threshold[None, :, :]).astype(float)  # (time, lat, lon)

    # probabilistic forecasts: fraction of ensemble members exceeding threshold
    # broadcasting: threshold[None, None, :, :] matches (time, ensemble, lat, lon)
    p_a = np.mean(ens_a > threshold[None, None, :, :], axis=1)  # (time, lat, lon)
    p_b = np.mean(ens_b > threshold[None, None, :, :], axis=1)  # (time, lat, lon)

    # Brier Score (BS) per grid cell: mean over time of (p - o)^2
    # Lower BS is better (0 = perfect).
    bs_a = np.nanmean((p_a - obs) ** 2, axis=0)  # (lat, lon)
    bs_b = np.nanmean((p_b - obs) ** 2, axis=0)  # (lat, lon)

    # Brier Skill Score (BSS) comparing A to B:
    # BSS = 1 - BS_A / BS_B
    # - BSS > 0: ensemble A better than B
    # - BSS = 0: equal performance
    # - BSS < 0: ensemble A worse than B
    with np.errstate(divide="ignore", invalid="ignore"):
        bss = 1.0 - (bs_a / bs_b)
        # if baseline BS_b is effectively zero, the ratio is undefined — mark as NaN
        bss[np.isclose(bs_b, 0.0)] = np.nan

    return bss, bs_a, bs_b


def standardize_longitude(data, lons, lats=None):
    """
    Standardize longitude to -180-180 range and latitude to -90-90 range, reordering data accordingly.

    Args:
        data: np.ndarray with longitude as last dimension and latitude as second-to-last
        lons: 1D array of longitude values
        lats: 1D array of latitude values (optional)

    Returns:
        data_reordered: data with longitudes reordered to -180-180 and latitudes to -90-90
        lons_reordered: longitude array in -180 - 180 range
        lats_reordered: latitude array in -90-90 range (if lats provided)
    """
    # Convert lons to -180-180 range
    lons_180 = np.where(lons > 180, lons - 360, lons)

    # Get sorting indices for longitude
    lon_sort_idx = np.argsort(lons_180)

    # Reorder lons
    lons_reordered = lons_180[lon_sort_idx]

    # Reorder data along longitude axis (last axis)
    data_reordered = np.take(data, lon_sort_idx, axis=-1)

    # Handle latitude reordering if provided
    if lats is not None:
        # Convert lats to -90 to 90 range
        lats_90 = np.where(lats > 90, lats - 180, lats)

        # Get sorting indices for latitude
        lat_sort_idx = np.argsort(lats_90)

        # Reorder lats
        lats_reordered = lats_90[lat_sort_idx]

        # Reorder data along latitude axis (second-to-last axis)
        data_reordered = np.take(data_reordered, lat_sort_idx, axis=-2)

        return data_reordered, lons_reordered, lats_reordered

    return data_reordered, lons_reordered


def plot_gridwise_correlation(
    tensor1,
    tensor2,
    save_path,
    mask=None,
    lat=None,
    lon=None,
    title="Gridwise Correlation",
    plot=True,
):
    """
    Calculate and plot gridwise correlation between two tensors of shape (time, lat, lon).

    Args:
        tensor1: np.ndarray or torch.Tensor, shape (time, lat, lon)
        tensor2: np.ndarray or torch.Tensor, shape (time, lat, lon)
        mask: np.ndarray or torch.Tensor, shape (lat, lon), binary mask (optional)
        lat: 1D array of latitude values (optional, for axis labeling)
        lon: 1D array of longitude values (optional, for axis labeling)
        title: Title for the plot
        save_path: If provided, saves the figure to this path
    """
    # Convert to numpy if torch tensor
    if hasattr(tensor1, "detach"):
        tensor1 = tensor1.detach().cpu().numpy()
    if hasattr(tensor2, "detach"):
        tensor2 = tensor2.detach().cpu().numpy()
    if mask is not None and hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()

    time, nlat, nlon = tensor1.shape

    # Reshape to (time, lat*lon)
    t1_flat = np.nan_to_num(tensor1.reshape(time, nlat * nlon), 0)
    t2_flat = np.nan_to_num(tensor2.reshape(time, nlat * nlon), 0)

    # Calculate correlation for each grid cell
    corr = np.array(
        [np.corrcoef(t1_flat[:, i], t2_flat[:, i])[0, 1] for i in range(nlat * nlon)]
    )
    corr_grid = corr.reshape(nlat, nlon)

    # Plot
    if plot:
        plt.figure(figsize=(8, 6))
        im = plt.imshow(corr_grid, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)

        # Add mask overlay with small dots
        if mask is not None:
            y_coords = np.where(mask == 1)[1]
            x_coords = np.where(mask == 1)[2]
            plt.scatter(
                x_coords,
                y_coords,
                s=0.003,
                c="black",
                alpha=0.8,
                marker="o",
                linewidths=0.1,
            )

        plt.colorbar(im, label="Correlation")
        plt.title(title)
        plt.xlabel("Longitude" if lon is not None else "Grid X")
        plt.ylabel("Latitude" if lat is not None else "Grid Y")
        if lat is not None and lon is not None:
            plt.xticks(np.arange(len(lon)), np.round(lon, 2), rotation=90)
            plt.yticks(np.arange(len(lat)), np.round(lat, 2))
        plt.tight_layout()
        plt.savefig(f"{save_path}/images/{title}.png", bbox_inches="tight")
        plt.close()

    return corr_grid


def plot_gridwise_rmse(
    tensor1,
    tensor2,
    save_path,
    mask=None,
    lat=None,
    lon=None,
    title="Gridwise RMSE",
    plot=True,
):
    """
    Calculate and plot gridwise RMSE between two tensors of shape (time, lat, lon).

    Args:
        tensor1: np.ndarray or torch.Tensor, shape (time, lat, lon)
        tensor2: np.ndarray or torch.Tensor, shape (time, lat, lon)
        mask: np.ndarray or torch.Tensor, shape (lat, lon), binary mask (optional)
        lat: 1D array of latitude values (optional, for axis labeling)
        lon: 1D array of longitude values (optional, for axis labeling)
        title: Title for the plot
        save_path: If provided, saves the figure to this path
        plot: If True, creates and saves the plot

    Returns:
        rmse_grid: np.ndarray, shape (lat, lon) - RMSE values for each grid cell
    """
    # Convert to numpy if torch tensor
    if hasattr(tensor1, "detach"):
        tensor1 = tensor1.detach().cpu().numpy()
    if hasattr(tensor2, "detach"):
        tensor2 = tensor2.detach().cpu().numpy()
    if mask is not None and hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()

    time, nlat, nlon = tensor1.shape

    # Calculate squared differences
    squared_diff = (tensor1 - tensor2) ** 2

    # Calculate RMSE for each grid cell (mean over time axis)
    rmse_grid = np.sqrt(np.nanmean(squared_diff, axis=0))  # shape: (nlat, nlon)

    # Plot
    if plot:
        plt.figure(figsize=(8, 6))
        im = plt.imshow(rmse_grid, origin="lower", cmap="YlOrRd")

        # Add mask overlay with small dots
        if mask is not None:
            y_coords, x_coords = np.where(mask == 1)
            plt.scatter(
                x_coords,
                y_coords,
                s=0.003,
                c="black",
                alpha=0.8,
                marker="o",
                linewidths=0.1,
            )

        plt.colorbar(im, label="RMSE")
        plt.title(title)
        plt.xlabel("Longitude" if lon is not None else "Grid X")
        plt.ylabel("Latitude" if lat is not None else "Grid Y")
        if lat is not None and lon is not None:
            plt.xticks(np.arange(len(lon)), np.round(lon, 2), rotation=90)
            plt.yticks(np.arange(len(lat)), np.round(lat, 2))
        plt.tight_layout()
        plt.savefig(f"{save_path}/images/{title}.png", bbox_inches="tight", dpi=300)
        plt.close()

    return rmse_grid


def plot_ensemble_correlation_maps(
    corr_array, lat=None, lon=None, save_path=None, title="Ensemble Correlation Maps"
):
    """
    Plots an array of correlation maps with shape (n_ens_members, 3 or 4, nlat, nlon).
    The 3 maps per member are: gt_correlation, output_correlation, differences.
    If 4 maps provided, the 4th is used as a binary mask for stippling.

    Args:
        corr_array: np.ndarray, shape (n_ens_members, 3 or 4, nlat, nlon)
        lat: 1D array of latitude values (optional)
        lon: 1D array of longitude values (optional)
        save_path: Directory to save the figure (optional)
        title: Title for the figure
    """
    n_ens, n_maps, nlat, nlon = corr_array.shape

    # Keep only first 3 members and last member
    indices = list(range(3)) + [-1]
    corr_array = corr_array[indices]
    n_ens = len(indices)

    # Extract mask if n_maps == 4
    mask = None
    if n_maps == 4:
        mask = corr_array[:, 3, :, :]  # shape: (n_ens, nlat, nlon)
        corr_array = corr_array[:, :3, :, :]  # Only plot first 3 maps
        n_maps = 3

    map_titles = ["GT Correlation", "Output Correlation", "Diff: Out - GT"]

    # Create figure
    fig = plt.figure(figsize=(6 * n_maps, 3 * n_ens))
    fig.suptitle(title, fontsize=18)

    for i in range(n_ens):
        for j in range(n_maps):
            # Create subplot with cartopy projection
            ax = fig.add_subplot(
                n_ens, n_maps, i * n_maps + j + 1, projection=ccrs.PlateCarree()
            )

            im = ax.imshow(
                corr_array[i, j],
                origin="lower",
                cmap="RdBu_r",
                vmin=-1,
                vmax=1,
                extent=[min(lon), max(lon), min(lat), max(lat)],
                transform=ccrs.PlateCarree(),
            )

            # Add coastlines
            ax.coastlines(linewidth=0.5, color="black")
            ax.set_extent(
                [min(lon), max(lon), min(lat), max(lat)], crs=ccrs.PlateCarree()
            )

            # Add mask overlay with small dots (use ensemble-specific mask)
            if mask is not None:
                y_coords, x_coords = np.where(mask[i] == 1)
                ax.scatter(
                    x_coords * 360 / nlon + min(lon),
                    y_coords * 180 / nlat + min(lat),
                    s=0.1,
                    c="black",
                    alpha=0.5,
                    marker=".",
                    transform=ccrs.PlateCarree(),
                )

            # Set title - use "Ensemble Mean" for last member
            member_label = "Ensemble Mean" if i == n_ens - 1 else f"Member {i + 1}"
            ax.set_title(f"{member_label}: {map_titles[j]}")

            # Add colorbar
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Correlation")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(
        f"{save_path}/images/{title.replace(' ', '_')}.png",
        bbox_inches="tight",
        dpi=300,
    )
    plt.close(fig)


def plot_ensemble_rmse_maps(
    rmse_array, lat=None, lon=None, save_path=None, title="Ensemble RMSE Maps"
):
    """
    Plots an array of RMSE maps with shape (n_ens_members, 3 or 4, nlat, nlon).
    The 3 maps per member are: gt_rmse, output_rmse, differences.
    If 4 maps provided, the 4th is used as a binary mask for stippling.

    Args:
        rmse_array: np.ndarray, shape (n_ens_members, 3 or 4, nlat, nlon)
        lat: 1D array of latitude values (optional)
        lon: 1D array of longitude values (optional)
        save_path: Directory to save the figure (optional)
        title: Title for the figure
    """
    n_ens, n_maps, nlat, nlon = rmse_array.shape

    # Keep only first 3 members and last member
    indices = list(range(3)) + [-1]
    rmse_array = rmse_array[indices]
    n_ens = len(indices)

    # Extract mask if n_maps == 4
    mask = None
    if n_maps == 4:
        mask = rmse_array[:, 3, :, :]  # shape: (n_ens, nlat, nlon)
        rmse_array = rmse_array[:, :3, :, :]  # Only plot first 3 maps
        n_maps = 3

    map_titles = ["GT RMSE", "Output RMSE", "RMSE Diff: Out - GT"]

    # Create figure
    fig = plt.figure(figsize=(6 * n_maps, 3 * n_ens))
    fig.suptitle(title, fontsize=18)

    # Compute global vmin/vmax for consistent color scale
    vmin = np.nanmin(rmse_array[-1, :2])
    vmax = np.nanmax(rmse_array[-1, :2])
    vmin_diff = np.nanmin(rmse_array[-1, 2])
    vmax_diff = np.nanmax(rmse_array[-1, 2])

    for i in range(n_ens):
        for j in range(n_maps):
            # Create subplot with cartopy projection
            ax = fig.add_subplot(
                n_ens, n_maps, i * n_maps + j + 1, projection=ccrs.PlateCarree()
            )

            if j != 2:
                im = ax.imshow(
                    rmse_array[i, j],
                    origin="lower",
                    cmap="YlOrRd",
                    vmin=vmin,
                    vmax=vmax,
                    extent=[min(lon), max(lon), min(lat), max(lat)],
                    transform=ccrs.PlateCarree(),
                )
            elif j == 2:
                im = ax.imshow(
                    rmse_array[i, j],
                    origin="lower",
                    cmap="coolwarm",
                    vmin=vmin_diff,
                    vmax=vmax_diff,
                    extent=[min(lon), max(lon), min(lat), max(lat)],
                    transform=ccrs.PlateCarree(),
                )

            # Add coastlines
            ax.coastlines(linewidth=0.5, color="black")
            ax.set_extent(
                [min(lon), max(lon), min(lat), max(lat)], crs=ccrs.PlateCarree()
            )

            # Add mask overlay with small dots (use ensemble-specific mask)
            if mask is not None:
                y_coords, x_coords = np.where(mask[i] == 1)
                ax.scatter(
                    x_coords * 360 / nlon + min(lon),
                    y_coords * 180 / nlat + min(lat),
                    s=0.1,
                    c="black",
                    alpha=0.5,
                    marker=".",
                    transform=ccrs.PlateCarree(),
                )

            # Set title - use "Ensemble Mean" for last member
            member_label = "Ensemble Mean" if i == n_ens - 1 else f"Member {i + 1}"
            ax.set_title(f"{member_label}: {map_titles[j]}")

            # Add colorbar
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="RMSE")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(
        f"{save_path}/images/{title.replace(' ', '_')}.png",
        bbox_inches="tight",
        dpi=300,
    )
    plt.close(fig)
