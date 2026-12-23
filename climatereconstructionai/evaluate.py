import os

import torch

from .model.net import CRAINet
from .model.asymmetric_net import AsymmetricNet
from .model.paper_unet import PaperUNet
from .utils.evaluation import (
    infill,
    eval_batch_size,
    get_xr_dss,
)
from .utils.io import load_ckpt, load_model
from torch.utils.data import DataLoader
from .utils.netcdfloader import NetCDFLoader, FiniteSampler, n_highres_inputs
from .evaluate_pp_skill import evaluate_pp_skill
from .spei_calculation.spei_calc import compute_spei_from_surplus
import xarray as xr
from . import config as cfg
from tqdm import tqdm


def store_encoding(ds):
    global encoding
    encoding = ds["time"].encoding
    return ds


def resolve_model_name(model_dir, name):
    if name in ("best", "latest", "final") and not os.path.exists(
        f"{model_dir}/{name}.pth"
    ):
        candidates = [
            f[:-4]
            for f in os.listdir(model_dir)
            if f.endswith(".pth") and f[:-4].isdigit()
        ]
        if candidates:
            name = max(candidates, key=int)
    print("Using model:", name)
    return name


def _to_cpu(obj):
    # move every tensor in a (possibly nested) checkpoint entry to the CPU
    if isinstance(obj, torch.Tensor):
        return obj.cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def evaluate(arg_file=None, prog_func=None):
    cfg.set_evaluate_args(arg_file, prog_func)

    if not os.path.exists(cfg.log_dir):
        os.makedirs(cfg.log_dir)
    if not os.path.exists(f"{cfg.evaluation_dirs[0]}/images"):
        os.makedirs(f"{cfg.evaluation_dirs[0]}/images")
    if not os.path.exists(f"{cfg.evaluation_dirs[0]}/data"):
        os.makedirs(f"{cfg.evaluation_dirs[0]}/data")

    n_models = len(cfg.model_names)
    cfg.model_names = [resolve_model_name(cfg.model_dir, name) for name in cfg.model_names]

    eval_path = [f"{cfg.evaluation_dirs[0]}/data/{name}" for name in cfg.eval_names]
    output_names = {}
    count = 0
    for i_model in range(n_models):

        ckpt_dict = load_ckpt(
            f"{cfg.model_dir}/{cfg.model_names[i_model]}.pth",
            cfg.device,
        )

        if cfg.decoder_upsample is None:
            has_up_conv = any(
                ".up_conv." in key
                for label in ckpt_dict["labels"]
                for key in ckpt_dict[label]["model"]
            )
            cfg.decoder_upsample = "bilinear" if has_up_conv else "nearest"
            print(
                f"Auto-detected --decoder-upsample {cfg.decoder_upsample} "
                f"from checkpoint {cfg.model_names[i_model]}.pth"
            )

        if getattr(cfg, "hurdle_data_types", None) and cfg.hurdle_head is None:
            # checkpoints trained before --hurdle-head existed have the 1x1
            # conv head (hurdle_head.conv.*); the direct head has no weights
            # 'features' has hurdle_head.p_conv.* (its width gives N)
            keys = {
                key: ckpt_dict[label]["model"][key]
                for label in ckpt_dict["labels"]
                for key in ckpt_dict[label]["model"]
            }
            if any("hurdle_head.conv." in key for key in keys):
                cfg.hurdle_head = "conv1"
            else:
                p_conv = [w for key, w in keys.items() if "hurdle_head.p_conv.weight" in key]
                cfg.hurdle_head = "features" if p_conv else "direct"
                if p_conv and cfg.hurdle_head_features is None:
                    cfg.hurdle_head_features = int(p_conv[0].shape[1])
            print(
                f"Auto-detected --hurdle-head {cfg.hurdle_head} "
                f"from checkpoint {cfg.model_names[i_model]}.pth"
            )

        if cfg.use_train_stats:
            data_stats = ckpt_dict["train_stats"]
        else:
            data_stats = None
        # --local-norm: the inputs are always standardised with the training
        # climatology stored in the checkpoint (independent of --use-train-stats)
        local_stats = (ckpt_dict.get("train_stats") or {}).get("local")
        if getattr(cfg, "local_norm", "none") not in (None, "none") and local_stats is None:
            raise ValueError(
                "--local-norm {} is set, but checkpoint {} has no local "
                "statistics (trained without --local-norm?)".format(
                    cfg.local_norm, cfg.model_names[i_model])
            )

        print(cfg.data_root_dir, cfg.data_names)
        dataset_val = NetCDFLoader(
            cfg.data_root_dir,
            cfg.data_names,
            cfg.mask_dir,
            cfg.mask_names,
            "infill",
            cfg.data_types,
            cfg.time_steps,
            data_stats,
            local_stats=local_stats,
        )
        xrdss = get_xr_dss(cfg.xrdss_paths, cfg.data_types)

        n_samples = len(dataset_val)
        print(n_samples)
        print(f"Shape of sample input: {dataset_val[0][0].shape}")

        if data_stats is None:
            if cfg.normalize_data:
                print("* Warning! Using mean and std from current data.")
                if cfg.n_target_data != 0:
                    print(
                        "* Warning! Mean and std from target data will be used to renormalize output."
                        " Mean and std from training data can be used with use_train_stats option."
                    )
            data_stats = {"mean": dataset_val.img_mean, "std": dataset_val.img_std}

        image_sizes = dataset_val.img_sizes
        if cfg.conv_factor is None:
            cfg.conv_factor = max(image_sizes[0])

        print(cfg.n_channel_steps)
        # the first --n-highres-inputs entries form the primary stream (level 0),
        # the remaining inputs the fusion stream (possibly on a coarser grid)
        n_highres = n_highres_inputs()
        n_fusion = len(image_sizes) - cfg.n_target_data - n_highres
        if getattr(cfg, "asymmetric", False) or getattr(cfg, "paper_unet", False):
            # asymmetric U-Net (encoder on the coarse predictor grid, static
            # high-resolution fields as the decoder's skip pyramid) or the
            # reference U-Net of the Spain intercomparison; same constructor
            assert n_fusion > 0, "--asymmetric/--paper-unet need coarse predictors after the statics"
            assert not (getattr(cfg, "asymmetric", False) and getattr(cfg, "paper_unet", False)), (
                "--asymmetric and --paper-unet are mutually exclusive")
            net_cls = PaperUNet if getattr(cfg, "paper_unet", False) else AsymmetricNet
            model = net_cls(
                img_size=image_sizes[0],
                coarse_img_size=image_sizes[n_highres],
                in_channels_static=n_highres * cfg.n_channel_steps,
                in_channels_coarse=n_fusion * cfg.n_channel_steps
                + getattr(cfg, "n_time_channels", 0),
                out_channels=cfg.out_channels,
                bounds=dataset_val.bounds,
                target_stats=data_stats,
            ).to(cfg.device)
        elif n_fusion > 0:
            model = CRAINet(
                img_size=image_sizes[0],
                enc_dec_layers=cfg.encoding_layers[0],
                pool_layers=cfg.pooling_layers[0],
                in_channels=n_highres * cfg.n_channel_steps,
                out_channels=cfg.out_channels,
                fusion_img_size=image_sizes[n_highres],
                fusion_enc_layers=cfg.encoding_layers[1],
                fusion_pool_layers=cfg.pooling_layers[1],
                fusion_in_channels=n_fusion
                * cfg.n_channel_steps
                + getattr(cfg, "n_time_channels", 0),  # time-of-year channels
                bounds=dataset_val.bounds,
                target_stats=data_stats,
            ).to(cfg.device)
        else:
            model = CRAINet(
                img_size=image_sizes[0],
                enc_dec_layers=cfg.encoding_layers[0],
                pool_layers=cfg.pooling_layers[0],
                in_channels=n_highres * cfg.n_channel_steps
                + getattr(cfg, "n_time_channels", 0),
                out_channels=cfg.out_channels,
                bounds=dataset_val.bounds,
                target_stats=data_stats,
            ).to(cfg.device)

        for k in range(len(ckpt_dict["labels"])):
            count += 1
            label = ckpt_dict["labels"][k]
            load_model(ckpt_dict, model, label=label)
            # the checkpoint was loaded onto cfg.device; its weights and
            # optimizer states are no longer needed once copied into the
            # model, so move them back to the CPU to free GPU memory for
            # the forward pass (train_stats etc. are kept)
            for lab in ckpt_dict["labels"]:
                for key in ("model", "optimizer"):
                    if key in ckpt_dict[lab]:
                        ckpt_dict[lab][key] = _to_cpu(ckpt_dict[lab][key])
            if "cuda" in str(cfg.device):
                torch.cuda.empty_cache()
            model.eval()
            batch_size = eval_batch_size(model.parameters(), n_samples, image_sizes)
            # --eval-batch-mode: file = whole test file in one batch (single
            # forward pass); daily = day-by-day batches; auto = daily for
            # precipitation targets (large experiments like tp), file else
            mode = getattr(cfg, "eval_batch_mode", "auto")
            if mode == "auto":
                n_tgt = getattr(cfg, "n_target_data", 0) or 0
                targets = cfg.data_types[-n_tgt:] if n_tgt > 0 else cfg.data_types
                precip = {"tp", "pr", "precip", "precipitation", "rr",
                          "tot_prec", "total_precipitation"}
                # also derived names such as tp_startday
                mode = "daily" if any(str(t).lower().split("_")[0] in precip or str(t).lower() in precip
                                      for t in targets) else "file"
            if mode == "file":
                batch_size = len(dataset_val)
                print(f"eval-batch-mode=file: whole test file in one batch "
                      f"({batch_size} samples)")
            iterator_val = iter(
                DataLoader(
                    dataset_val,
                    batch_size=batch_size,
                    sampler=FiniteSampler(len(dataset_val)),
                    num_workers=0,
                )
            )
            infill(
                model,
                iterator_val,
                eval_path,
                output_names,
                data_stats,
                xrdss,
                count,
            )

    for name in output_names:
        if len(output_names[name]) == 1 and len(output_names[name][1]) == 1:
            os.rename(output_names[name][1][0], name + ".nc")
        elif not cfg.split_outputs:
            dss = []
            for i_model in output_names[name]:
                dss.append(
                    xr.open_mfdataset(
                        output_names[name][i_model],
                        preprocess=store_encoding,
                        autoclose=True,
                        combine="nested",
                        data_vars="minimal",
                        concat_dim="time",
                        chunks={},
                    )
                )
                dss[-1] = dss[-1].assign_coords({"member": i_model})

            if len(dss) == 1:
                ds = dss[-1].drop_vars("member")
            else:
                ds = xr.concat(dss, dim="member")

            ds["time"].encoding = encoding
            ds["time"].encoding["original_shape"] = len(ds["time"])
            ds = ds.transpose("time", ...).reset_coords(drop=True)
            ds.to_netcdf(f"{name}.nc")

            for i_model in output_names[name]:
                for output_name in output_names[name][i_model]:
                    os.remove(output_name)
        # with --split-outputs the per-model/per-split files are kept as written

    # --- SPEI post-processing for CWB outputs (editable in-file) ---
    # Edit the following tuple to change the 1-based inclusive month range used per year
    spei_month_range = (1, 3)

    if cfg.data_types[0] == "CWB":
        names_to_process = [n for n in output_names if "output" in n.lower()]
        for name in tqdm(names_to_process, desc="Computing SPEI for outputs"):
            out_file = f"{name}.nc"
            if not os.path.exists(out_file):
                continue
            ds = xr.open_dataset(out_file)
            var = cfg.data_types[0]
            surplus = ds[var].squeeze()
            spei_da = compute_spei_from_surplus(surplus, month_range=spei_month_range)
            # Save SPEI under the variable name 'spei'
            out_ds = spei_da.to_dataset(name="spei")
            out_ds.to_netcdf(f"{name}_spei.nc")
            ds.close()

    if cfg.hindcast_eval:
        evaluate_pp_skill()


if __name__ == "__main__":
    evaluate()
