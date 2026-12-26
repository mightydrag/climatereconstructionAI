import numpy as np
from torchvision import transforms
from .. import config as cfg


def precip_transform_name():
    # --precip-transform none|log1p|sqrt; --precip-log-transform is log1p
    name = getattr(cfg, "precip_transform", None)
    if name in (None, "", "none"):
        return "log1p" if getattr(cfg, "precip_log_transform", False) else "none"
    return name


def is_precip_data_type(data_type):
    return precip_transform_name() != "none" and data_type in getattr(
        cfg, "precip_log_names", []
    )


def precip_forward(x):
    """Transform of a precipitation field (numpy or torch) before the
    z-normalization: log1p or sqrt (--precip-transform)."""
    name = precip_transform_name()
    is_torch = hasattr(x, "clamp_min")
    if name == "log1p":
        return x.clamp_min(0.0).log1p() if is_torch else np.log1p(np.maximum(x, 0.0))
    if name == "sqrt":
        return x.clamp_min(0.0).sqrt() if is_torch else np.sqrt(np.maximum(x, 0.0))
    return x


def precip_inverse(x):
    """Inverse of precip_forward (numpy or torch)."""
    name = precip_transform_name()
    is_torch = hasattr(x, "clamp_min")
    if name == "log1p":
        return x.expm1() if is_torch else np.expm1(x)
    if name == "sqrt":
        return x.clamp_min(0.0) ** 2 if is_torch else np.square(np.maximum(x, 0.0))
    return x


def precip_log_transform(img_data, data_type):
    if is_precip_data_type(data_type):
        return precip_forward(img_data)
    return img_data


def precip_log_inverse(img_data, data_type):
    if is_precip_data_type(data_type):
        return precip_inverse(img_data)
    return img_data


def img_normalization(img_data, train_stats):
    img_std, img_mean, img_znorm = [], [], []
    if cfg.normalize_data:
        for i in range(len(img_data)):
            if train_stats is None:
                img_mean.append(np.nanmean(precip_log_transform(np.array(img_data[i]), cfg.data_types[i])))
                img_std.append(np.nanstd(precip_log_transform(np.array(img_data[i]), cfg.data_types[i])))
            else:
                img_mean.append(train_stats["mean"][i])
                img_std.append(train_stats["std"][i])
            if not np.isfinite(img_std[-1]) or np.float32(img_std[-1]) == 0.0:
                print(
                    "WARNING: '{}' has a zero or non-finite standard deviation; "
                    "the z-normalization std is set to 1.0. The field is the same "
                    "everywhere (or has no valid values): the network gets NO "
                    "information from it".format(cfg.data_types[i])
                )
                img_std[-1] = 1.0
            img_znorm.append(transforms.Normalize(mean=[img_mean[-1]], std=[img_std[-1]]))

    return img_mean, img_std, img_znorm


def renormalize(img_data, img_mean, img_std):
    return img_std * img_data + img_mean


def target_data_types():
    # the target data types (last --data-types entries) in one place, so the
    # model (bounds scaling, hurdle head) and the losses agree on them
    if getattr(cfg, "n_target_data", 0) > 0:
        return list(cfg.data_types[-cfg.n_target_data:])
    return list(cfg.data_types[: cfg.out_channels])


def bnd_normalization(img_mean, img_std):

    bounds = np.ones((cfg.out_channels, 2)) * np.inf

    if cfg.n_target_data == 0:
        mean_val, std_val = img_mean[:cfg.out_channels], img_std[:cfg.out_channels]
    else:
        mean_val, std_val = img_mean[-cfg.n_target_data:], img_std[-cfg.n_target_data:]

    target_types = target_data_types()

    k = 0
    for bound in (cfg.min_bounds, cfg.max_bounds):
        bounds[:, k] = bound

        for row, data_type in enumerate(target_types):
            if is_precip_data_type(data_type) and np.isfinite(bounds[row, k]):
                bounds[row, k] = float(precip_forward(np.asarray(bounds[row, k], dtype="f8")))

        if cfg.normalize_data:
            bounds[:, k] = (bounds[:, k] - mean_val) / std_val

        k += 1

    return bounds
