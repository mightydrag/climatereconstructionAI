from .coarse_to_fine import CoarseToFineNet
from .net import CRAINet
from .. import config as cfg


def fusion_layer_count(layers):
    # encoder depth of the fusion stream: the second --encoding-layers /
    # --pooling-layers entry if given, otherwise the first. Training and
    # evaluation both use this, so a checkpoint is always rebuilt with the
    # fusion depth it was trained with
    return layers[1] if len(layers) > 1 else layers[0]


def build_model(image_sizes, bounds, target_stats=None):
    """Network for the configured run, shared by training and evaluation.

    image_sizes: spatial size of every --data-names entry (targets last).
    """
    n_inputs = len(image_sizes) - cfg.n_target_data

    if getattr(cfg, "coarse_to_fine", False):
        # the output lives on the target grid (the last data-names entry)
        return CoarseToFineNet(
            fine_size=image_sizes[-1],
            n_input_streams=n_inputs,
            out_channels=cfg.out_channels,
            bounds=bounds,
            target_stats=target_stats,
        ).to(cfg.device)

    if n_inputs > 1:
        return CRAINet(
            img_size=image_sizes[0],
            enc_dec_layers=cfg.encoding_layers[0],
            pool_layers=cfg.pooling_layers[0],
            in_channels=cfg.n_channel_steps,
            out_channels=cfg.out_channels,
            fusion_img_size=image_sizes[1],
            fusion_enc_layers=fusion_layer_count(cfg.encoding_layers),
            fusion_pool_layers=fusion_layer_count(cfg.pooling_layers),
            fusion_in_channels=(len(image_sizes) - 1 - cfg.n_target_data)
            * cfg.n_channel_steps,
            bounds=bounds,
            target_stats=target_stats,
        ).to(cfg.device)

    return CRAINet(
        img_size=image_sizes[0],
        enc_dec_layers=cfg.encoding_layers[0],
        pool_layers=cfg.pooling_layers[0],
        in_channels=cfg.n_channel_steps,
        out_channels=cfg.out_channels,
        bounds=bounds,
        target_stats=target_stats,
    ).to(cfg.device)
