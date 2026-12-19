import numpy as np
import torch

from .feature_loss import FeatureLoss
from .hole_loss import HoleLoss
from .total_variation_loss import TotalVariationLoss, TotalVariationLossValid
from .valid_loss import ValidLoss
from .bernoulli_loss import BernoulliLoss, BernoulliLossValid
from .precip_loss import PrecipLoss, PrecipLossValid
from .gamma_loss import GammaLoss, GammaLossValid
from .bern_gamma_loss import BernoulliGammaLoss, BernoulliGammaLossValid
from .hurdle_loss import HurdleGammaLoss, HurdleGammaLossValid
from .gauss_loss import GaussianNLLLoss
from .mse_loss import MSELossRegion
from .asym_loss import AsymLoss
from .derived_losses import DTRLoss, VPDLoss
from .. import config as cfg
from ..utils.featurizer import VGG16FeatureExtractor
from ..utils.normalizer import is_precip_data_type, precip_forward, precip_transform_name


def select_channels(data_type_names):
    # map data type names to output channel indices; None selects all channels
    if not data_type_names:
        return None
    target_types = cfg.data_types[-cfg.out_channels:]
    return [c for c in range(len(target_types)) if target_types[c] in data_type_names]


def channel_thresholds(threshold, train_stats=None):
    # per-output-channel thresholds. For precipitation types with
    # --precip-log-transform + --normalize-data the CLI value is interpreted
    # in raw units and converted through log1p + z-normalization with the
    # training statistics, so e.g. 0.0 means "dry" in raw units
    target_types = cfg.data_types[-cfg.out_channels:]
    n = len(cfg.data_types)
    convert = precip_transform_name() != "none" and getattr(
        cfg, "normalize_data", False
    ) and train_stats is not None
    thresholds = []
    for c in range(cfg.out_channels):
        t = threshold
        if convert and is_precip_data_type(target_types[c]):
            idx = n - cfg.out_channels + c
            t = (float(precip_forward(np.asarray(max(float(threshold), 0.0))))
                 - train_stats["mean"][idx]) / train_stats["std"][idx]
        thresholds.append(t)
    return thresholds


_target_mask_note_shown = False


def target_mask_sources(n_targets):
    """Input entry whose mask the loss applies to each target channel.

    The losses mask target channel c with input-mask channel c, i.e. with the
    mask of the c-th input entry (each entry spans n_channel_steps channels).
    With the inputs in the same order as the targets (infilling) that is the
    target's own mask; with statics first (--n-highres-inputs > 1, e.g. the
    asymmetric net) it is the mask of a static field such as orography.
    Returns [(target name, input entry name), ...].
    """
    n_targets_total = cfg.n_target_data or 0
    names = list(cfg.data_types)
    inputs = names[:len(names) - n_targets_total] if n_targets_total else names
    targets = names[len(names) - n_targets_total:] if n_targets_total else names
    steps = max(1, int(getattr(cfg, "n_channel_steps", 1) or 1))
    # gt keeps one channel per target entry (cfg.gt_channels), in order
    return [(targets[c], inputs[c // steps] if c // steps < len(inputs) else None)
            for c in range(min(n_targets, len(targets)))]


def check_target_masks(n_mask_channels, n_targets):
    """Fail clearly if there are fewer input-mask channels than targets, and
    say once which input masks the per-target losses use when they are not
    the targets' own (e.g. statics first in the native/asymmetric layout).
    Behaviour is unchanged: this only checks and reports."""
    global _target_mask_note_shown
    if n_mask_channels < n_targets:
        raise ValueError(
            "the losses mask target channel c with input-mask channel c, but "
            "there are {} input-mask channels for {} targets".format(
                n_mask_channels, n_targets))
    if _target_mask_note_shown:
        return
    _target_mask_note_shown = True
    try:
        pairs = target_mask_sources(n_targets)
    except (AttributeError, TypeError, IndexError):
        return
    foreign = [(t, s) for t, s in pairs if s != t]
    if foreign:
        print("Note: the losses mask each target with the mask of an input "
              "entry, not the target's own: "
              + ", ".join("{} <- {}".format(t, s) for t, s in foreign)
              + ". This is harmless where those inputs are valid on the whole "
              "loss region (e.g. terrain fields NaN only where the land "
              "steady mask is 0).")


def prepare_data_dict(img_mask, loss_mask, output, gt, tensor_keys):
    data_dict = dict(zip(list(tensor_keys), [None] * len(tensor_keys)))

    mask = img_mask
    #     mask = mask * loss_mask
    #     mask[mask < 0] = 0
    #     mask[mask > 1] = 1
    #     assert ((mask == 0) | (mask == 1)).all(), "Not all values in mask are zeros or ones!"
    aggregation = getattr(cfg, "target_aggregation", "none")
    if aggregation == "sum":
        # sub-daily outputs are aggregated (e.g. daily precipitation sum)
        output = output.sum(dim=1)
    elif aggregation == "mean":
        output = output.mean(dim=1)
    else:
        output = output[:, cfg.recurrent_steps, :, :, :]
    mask = mask[:, cfg.recurrent_steps, :, :, :]
    gt = gt[:, cfg.recurrent_steps, cfg.gt_channels, :, :]
    # Gaussian head: the trailing sigma channels are not target values; keep
    # them apart so the per-channel losses see one channel per target
    gauss_channels = select_channels(getattr(cfg, "gauss_data_types", None)) or []
    data_dict["sigma"] = None
    if gauss_channels:
        data_dict["sigma"] = output[:, -len(gauss_channels):]
        output = output[:, :-len(gauss_channels)]
    # the per-channel losses use mask[:, c] for target channel c; drop the
    # remaining input-mask channels so mask broadcasts against gt
    check_target_masks(mask.shape[1], gt.shape[1])
    if mask.shape[1] > gt.shape[1]:
        mask = mask[:, :gt.shape[1]]

    if loss_mask is not None:
        if cfg.out_channels > 1 and loss_mask.shape[0] == cfg.out_channels:
            # one steady mask per target channel: (C[, time], H, W) -> (1, C, H, W)
            if loss_mask.dim() == 4:
                loss_mask = loss_mask[:, min(cfg.recurrent_steps, loss_mask.shape[1] - 1)]
            loss_mask = loss_mask.unsqueeze(0)
        else:
            # Add batch and channels dimensions to loss_mask
            # Shape: (1, time, 1, latitude, longitude)
            loss_mask = loss_mask.unsqueeze(0).unsqueeze(2)
            loss_mask = loss_mask[:, cfg.recurrent_steps, :, :, :]
        data_dict['loss_mask'] = loss_mask
        if getattr(cfg, "hurdle_data_types", None):
            # hurdle head: the output channels are distribution parameters
            # (logit_p, k, mu), not values; multiplying them by the mask sets
            # k = 0 outside the steady mask, which is an invalid gamma shape.
            # The hurdle losses apply loss_mask themselves.
            pass
        elif loss_mask.shape[1] in (1, output.shape[1]):
            output = output * loss_mask
        else:
            output = output * loss_mask.amin(dim=1, keepdim=True)
        gt = gt * loss_mask
    else:
        data_dict['loss_mask'] = None

    data_dict['mask'] = mask
    data_dict['output'] = output
    data_dict['gt'] = gt
    if 'comp' in tensor_keys:
        if loss_mask is not None:
            data_dict['comp'] = mask * loss_mask * gt + (1 - mask) * loss_mask * output
        else:
            data_dict['comp'] = mask * gt + (1 - mask) * output

    return data_dict


class loss_criterion(torch.nn.Module):
    def __init__(self, lambda_dict, train_stats=None):
        super().__init__()

        self.criterions = torch.nn.ModuleList()
        self.tensors = ['output', 'gt', 'mask']
        style_added = False

        bern_thresholds = channel_thresholds(getattr(cfg, 'bern_threshold', 0.0), train_stats)
        gamma_thresholds = channel_thresholds(getattr(cfg, 'gamma_threshold', 0.0), train_stats)

        for loss, lambda_ in lambda_dict.items():
            if lambda_ > 0:
                if (loss == 'style' or loss == 'prc') and not style_added:
                    self.criterions.append(FeatureLoss(VGG16FeatureExtractor()).to(cfg.device))
                    self.tensors.append('comp')
                    style_added = True

                elif loss == 'valid':
                    self.criterions.append(ValidLoss().to(cfg.device))
                    self.tensors.append('valid')

                elif loss == 'hole':
                    self.criterions.append(HoleLoss().to(cfg.device))
                    self.tensors.append('hole')

                elif loss == 'tv':
                    self.criterions.append(TotalVariationLoss().to(cfg.device))
                    if 'comp' not in self.tensors:
                        self.tensors.append('comp')

                elif loss == 'tv_valid':
                    self.criterions.append(TotalVariationLossValid().to(cfg.device))

                elif loss == 'bern':
                    self.criterions.append(BernoulliLoss(getattr(cfg, 'bern_pos_weight', 1.0),
                                                         bern_thresholds).to(cfg.device))
                    self.tensors.append('bern')

                elif loss == 'bern_valid':
                    self.criterions.append(BernoulliLossValid(getattr(cfg, 'bern_pos_weight', 1.0),
                                                              bern_thresholds).to(cfg.device))

                elif loss == 'precip':
                    self.criterions.append(PrecipLoss(getattr(cfg, 'precip_loss_alpha', 1.0)).to(cfg.device))
                    self.tensors.append('precip')

                elif loss == 'precip_valid':
                    self.criterions.append(PrecipLossValid(getattr(cfg, 'precip_loss_alpha', 1.0)).to(cfg.device))

                elif loss == 'gamma':
                    gamma_channels = select_channels(getattr(cfg, 'gamma_data_types', None))
                    self.criterions.append(GammaLoss(gamma_thresholds,
                                                     getattr(cfg, 'gamma_shape', 1.0),
                                                     gamma_channels).to(cfg.device))
                    self.tensors.append('gamma')

                elif loss == 'gamma_valid':
                    gamma_channels = select_channels(getattr(cfg, 'gamma_data_types', None))
                    self.criterions.append(GammaLossValid(gamma_thresholds,
                                                          getattr(cfg, 'gamma_shape', 1.0),
                                                          gamma_channels).to(cfg.device))

                elif loss == 'bern_gamma':
                    gamma_channels = select_channels(getattr(cfg, 'gamma_data_types', None))
                    self.criterions.append(BernoulliGammaLoss(getattr(cfg, 'bern_pos_weight', 1.0),
                                                              bern_thresholds,
                                                              getattr(cfg, 'gamma_shape', 1.0),
                                                              gamma_channels).to(cfg.device))
                    self.tensors.append('bern_gamma')

                elif loss == 'bern_gamma_valid':
                    gamma_channels = select_channels(getattr(cfg, 'gamma_data_types', None))
                    self.criterions.append(BernoulliGammaLossValid(getattr(cfg, 'bern_pos_weight', 1.0),
                                                                   bern_thresholds,
                                                                   getattr(cfg, 'gamma_shape', 1.0),
                                                                   gamma_channels).to(cfg.device))

                elif loss == 'hurdle_gamma' and getattr(cfg, 'hurdle_data_types', None):
                    self.criterions.append(HurdleGammaLoss(getattr(cfg, 'hurdle_threshold', 0.1),
                                                           select_channels(cfg.hurdle_data_types),
                                                           train_stats).to(cfg.device))
                    self.tensors.append('hurdle_gamma')

                elif loss == 'hurdle_gamma_valid' and getattr(cfg, 'hurdle_data_types', None):
                    self.criterions.append(HurdleGammaLossValid(getattr(cfg, 'hurdle_threshold', 0.1),
                                                                select_channels(cfg.hurdle_data_types),
                                                                train_stats).to(cfg.device))
                    self.tensors.append('hurdle_gamma_valid')

                elif loss in ('mse', 'mse_valid'):
                    self.criterions.append(MSELossRegion(valid=(loss == 'mse_valid')).to(cfg.device))

                elif loss in ('asym', 'asym_valid'):
                    assert getattr(cfg, 'asym_params', None), (
                        "the '{}' loss requires --asym-params <npz> (notebooks/fit_asym_gamma.py)".format(loss)
                    )
                    self.criterions.append(AsymLoss(cfg.asym_params,
                                                    select_channels(getattr(cfg, 'asym_data_types', None)),
                                                    train_stats, valid=(loss == 'asym_valid')).to(cfg.device))

                elif loss in ('gauss', 'gauss_valid'):
                    gauss_channels = select_channels(getattr(cfg, 'gauss_data_types', None))
                    assert gauss_channels, (
                        "the '{}' loss requires --gauss-data-types".format(loss)
                    )
                    self.criterions.append(GaussianNLLLoss(gauss_channels,
                                                           valid=(loss == 'gauss_valid')).to(cfg.device))

                elif loss in ('vpd', 'vpd_valid'):
                    assert getattr(cfg, 'vpd_data_types', None), (
                        "the '{}' loss requires --vpd-data-types".format(loss)
                    )
                    self.criterions.append(VPDLoss(train_stats,
                                                   valid=(loss == 'vpd_valid')).to(cfg.device))

                elif loss in ('dtr', 'dtr_valid'):
                    assert getattr(cfg, 'temperature_range', None), (
                        "the '{}' loss requires --temperature-range".format(loss)
                    )
                    self.criterions.append(DTRLoss(train_stats,
                                                   valid=(loss == 'dtr_valid')).to(cfg.device))

    def forward(self, img_mask, loss_mask, output, gt):

        data_dict = prepare_data_dict(img_mask, loss_mask, output, gt, self.tensors)

        loss_dict = {}
        for criterion in self.criterions:
            loss_dict.update(criterion(data_dict))

        loss_dict["total"] = 0
        for loss, lambda_value in cfg.lambda_dict.items():
            if lambda_value > 0 and loss in loss_dict.keys():
                loss_w_lambda = loss_dict[loss] * lambda_value
                loss_dict["total"] += loss_w_lambda
                loss_dict[loss] = loss_w_lambda.item()

        return loss_dict


class LossComputation(torch.nn.Module):
    def __init__(self, lambda_dict, train_stats=None):
        super().__init__()
        self.criterion = loss_criterion(lambda_dict, train_stats)

    def forward(self, img_mask, loss_mask, output, gt):
        loss_dict = self.criterion(img_mask, loss_mask, output, gt)
        return loss_dict
