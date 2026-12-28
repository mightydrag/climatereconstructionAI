import copy
import os

import numpy as np
import torch
import torch.multiprocessing
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm
import logging

from . import config as cfg
from .loss import get_loss
from .metrics.get_metrics import get_metrics
from .model.net import CRAINet
from .model.asymmetric_net import AsymmetricNet
from .model.paper_unet import PaperUNet
from .utils import twriter, early_stopping
from .utils.evaluation import create_snapshot_image
from .utils.io import load_ckpt, load_model, save_ckpt
from .utils.save_input_params import save_input_params
from .utils.netcdfloader import (
    NetCDFLoader,
    InfiniteSampler,
    load_steadymask,
    n_highres_inputs,
)
from .utils.profiler import load_profiler

# TODOS: Implement run_name und depth_level configs for argument filss


def restore_training_state(ckpt_dict, model, optimizer, early_stop, lr_scheduler):
    """Continue early stopping, the best model and the lr scheduler of a stopped job.
    Checkpoints written before this state was saved start anew, as they did before."""
    state = ckpt_dict.get("training_state")
    if state is None:
        print("No training state in the checkpoint: early stopping and learning rate start anew")
        return
    early_stop.load_state_dict(state["early_stop"])

    best_file = "{:s}/ckpt/best.pth".format(cfg.snapshot_dir)
    if os.path.isfile(best_file):
        best = load_ckpt(best_file, cfg.device)
        best_state = best.get("training_state")
        if best_state is not None:
            # best.pth can be newer than the checkpoint that is continued
            if best_state["early_stop"]["lowest_loss"] <= early_stop.lowest_loss:
                early_stop.lowest_loss = best_state["early_stop"]["lowest_loss"]
                early_stop.global_iter_best = best_state["early_stop"]["global_iter_best"]
            early_stop.best_model = copy.deepcopy(model)
            load_model(best, early_stop.best_model)

    if lr_scheduler is not None and state.get("lr_scheduler"):
        # the patience of the command line counts, not the saved one
        patience = lr_scheduler.patience
        lr_scheduler.load_state_dict(state["lr_scheduler"])
        lr_scheduler.patience = patience
        for param_group in optimizer.param_groups:
            param_group["lr"] = state["lr"]
    print("Continuing: best validation loss {:.4f} at iter {}, {} checks ago, lr = {:.1e}".format(
        early_stop.lowest_loss, early_stop.global_iter_best, early_stop.checks_since_best,
        optimizer.param_groups[0]["lr"]))


def train(arg_file=None):
    # Configure logging
    # INFO, not DEBUG: DEBUG also prints the internals of other packages (matplotlib font search)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Log messages
    logging.debug("This is a debug message (verbose)")
    logging.info("This is an info message")
    logging.warning("This is a warning message")

    cfg.set_train_args(arg_file)

    print("* Number of GPUs: ", torch.cuda.device_count())
    print(f"Depth level: {cfg.snapshot_dir}")

    torch.multiprocessing.set_sharing_strategy("file_system")

    # wandb.init(
    #     project="crai-hindcast-pp",
    #     name=cfg.run_name,
    #     config=cfg.passed_args,
    #     dir=cfg.snapshot_dir,
    # )

    print(cfg.snapshot_dir, cfg.log_dir)

    np.random.seed(cfg.loop_random_seed)
    if cfg.cuda_random_seed is not None:
        torch.manual_seed(cfg.cuda_random_seed)

    if cfg.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    for subdir in ("", "/images", "/ckpt"):
        outdir = cfg.snapshot_dir + subdir
        if not os.path.exists(outdir):
            os.makedirs(outdir)

    writer = twriter.writer()
    writer.set_hparams(cfg.passed_args)

    # Save input parameters to a summary file
    save_input_params(cfg, dir=cfg.snapshot_dir)
    print("data root dir", cfg.data_root_dir)
    # create data sets
    dataset_train = NetCDFLoader(
        cfg.data_root_dir,
        cfg.data_names,
        cfg.mask_dir,
        cfg.mask_names,
        "train",
        cfg.data_types,
        cfg.time_steps,
    )

    dataset_val = NetCDFLoader(
        cfg.data_root_dir,
        cfg.val_names,
        cfg.mask_dir,
        cfg.mask_names,
        "val",
        cfg.data_types,
        cfg.time_steps,
        local_stats=dataset_train.local_stats,
    )
    iterator_train = iter(
        DataLoader(
            dataset_train,
            batch_size=cfg.batch_size,
            sampler=InfiniteSampler(len(dataset_train)),
            num_workers=cfg.n_threads,
        )
    )
    iterator_val = iter(
        DataLoader(
            dataset_val,
            batch_size=cfg.batch_size,
            sampler=InfiniteSampler(len(dataset_val)),
            num_workers=cfg.n_threads,
        )
    )

    steady_mask = load_steadymask(
        cfg.mask_dir, cfg.steady_masks, cfg.data_types, cfg.device
    )

    image_sizes = dataset_train.img_sizes
    if cfg.conv_factor is None:
        cfg.conv_factor = max(image_sizes[0])

    train_stats = {"mean": dataset_train.img_mean, "std": dataset_train.img_std}
    if dataset_train.local_stats is not None:
        # --local-norm climatology of the training inputs, reused at evaluation
        train_stats["local"] = dataset_train.local_stats

    # define network model
    # Temporarily disabled fusion channels for input streams with depth channels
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
            bounds=dataset_train.bounds,
            target_stats=train_stats,
        ).to(cfg.device)
    elif n_fusion > 0:
        model = CRAINet(
            img_size=image_sizes[0],
            enc_dec_layers=cfg.encoding_layers[0],
            pool_layers=cfg.pooling_layers[0],
            in_channels=n_highres * cfg.n_channel_steps,
            out_channels=cfg.out_channels,
            fusion_img_size=image_sizes[n_highres],
            fusion_enc_layers=cfg.encoding_layers[0],
            fusion_pool_layers=cfg.pooling_layers[0],
            fusion_in_channels=n_fusion
            * cfg.n_channel_steps
            + getattr(cfg, "n_time_channels", 0),  # time-of-year channels
            bounds=dataset_train.bounds,
            target_stats=train_stats,
        ).to(cfg.device)
    else:
        model = CRAINet(
            img_size=image_sizes[0],
            enc_dec_layers=cfg.encoding_layers[0],
            pool_layers=cfg.pooling_layers[0],
            in_channels=n_highres * cfg.n_channel_steps
            + getattr(cfg, "n_time_channels", 0),
            out_channels=cfg.out_channels,
            bounds=dataset_train.bounds,
            target_stats=train_stats,
        ).to(cfg.device)

    # define learning rate
    if cfg.finetune:
        lr = cfg.lr_finetune
        model.freeze_enc_bn = True
    else:
        lr = cfg.lr

    early_stop = early_stopping.early_stopping()
    loss_comp = get_loss.LossComputation(cfg.lambda_dict, train_stats)

    # define optimizer and loss functions
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )

    lr_scheduler = None
    if cfg.lr_scheduler_patience is not None:
        lr_scheduler = ReduceLROnPlateau(
            optimizer, "min", patience=cfg.lr_scheduler_patience
        )

    # define start point
    start_iter = 0
    if cfg.resume_iter:
        ckpt_dict = load_ckpt(
            "{}/ckpt/{}.pth".format(cfg.snapshot_dir, cfg.resume_iter), cfg.device
        )
        start_iter = load_model(ckpt_dict, model, optimizer)

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        print("Starting from iter ", start_iter)

        if not cfg.finetune:
            restore_training_state(ckpt_dict, model, optimizer, early_stop, lr_scheduler)

    prof = load_profiler(start_iter)

    if cfg.multi_gpus:
        model = torch.nn.DataParallel(model)

    i = cfg.max_iter - (cfg.n_final_models - 1) * cfg.final_models_interval
    final_models = range(i, cfg.max_iter + 1, cfg.final_models_interval)

    savelist = []
    pbar = tqdm(range(start_iter, cfg.max_iter))
    prof.start()
    for i in pbar:

        n_iter = i + 1
        lr_val = optimizer.param_groups[0]["lr"]
        pbar.set_description("lr = {:.1e}".format(lr_val))

        # train model
        model.train()
        image, mask, gt = [x.to(cfg.device) for x in next(iterator_train)[:3]]
        output = model(image, mask)

        train_loss = loss_comp(mask, steady_mask, output, gt)

        optimizer.zero_grad()
        train_loss["total"].backward()
        optimizer.step()

        if cfg.log_interval and n_iter % cfg.log_interval == 0:
            writer.update_scalars(train_loss, n_iter, "train")

            model.eval()
            val_losses = []
            for _ in range(cfg.n_iters_val):
                image, mask, gt = [x.to(cfg.device) for x in next(iterator_val)[:3]]
                with torch.no_grad():
                    output = model(image, mask)
                val_losses.append(
                    list(loss_comp(mask, steady_mask, output, gt).values())
                )

            val_loss = torch.tensor(val_losses).mean(dim=0)
            val_loss = dict(zip(train_loss.keys(), val_loss))

            early_stop.update(val_loss["total"].item(), n_iter, model_save=model)
            if early_stop.best_loss:
                # write every new best at once: a job that hits its time limit
                # never reaches the end of this function
                save_ckpt(
                    "{:s}/ckpt/best.pth".format(cfg.snapshot_dir),
                    train_stats,
                    [(str(n_iter), n_iter, model, optimizer)],
                    training_state={"early_stop": early_stop.state_dict()},
                )

            writer.update_scalars(val_loss, n_iter, "val")

            # Log on to wandb
            # wandb.log({f"train/{k}": v for k, v in train_loss.items()}, step=n_iter)
            # wandb.log({f"val/{k}": v for k, v in val_loss.items()}, step=n_iter)
            # wandb.log({"lr": lr_val}, step=n_iter)

            if cfg.early_stopping:
                writer.update_scalar(
                    "val", "loss_gradient", early_stop.criterion_diff, n_iter
                )

            if cfg.eval_timesteps:
                model.eval()
                create_snapshot_image(
                    model,
                    dataset_val,
                    "{:s}/images/iter_{:d}".format(cfg.snapshot_dir, n_iter),
                    train_stats,
                    steady_mask=steady_mask,
                )

            if cfg.lr_scheduler_patience is not None:
                lr_scheduler.step(val_loss["total"])

        if n_iter % cfg.save_model_interval == 0:
            save_ckpt(
                "{:s}/ckpt/{:d}.pth".format(cfg.snapshot_dir, n_iter),
                train_stats,
                [(str(n_iter), n_iter, model, optimizer)],
                training_state={
                    "early_stop": early_stop.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict() if lr_scheduler else None,
                    "lr": optimizer.param_groups[0]["lr"],
                },
            )

        if n_iter in final_models:
            savelist.append(
                (str(n_iter), n_iter, copy.deepcopy(model), copy.deepcopy(optimizer))
            )

        prof.step()

        if cfg.early_stopping and early_stop.terminate:
            prof.stop()
            model = early_stop.best_model
            break

    prof.stop()

    best_model = early_stop.best_model if early_stop.best_model is not None else model

    save_ckpt(
        "{:s}/ckpt/best.pth".format(cfg.snapshot_dir),
        train_stats,
        [(str(n_iter), n_iter, best_model, optimizer)],
        training_state={"early_stop": early_stop.state_dict()},
    )

    save_ckpt("{:s}/ckpt/final.pth".format(cfg.snapshot_dir), train_stats, savelist)

    # run final validation over n_iters_val
    if cfg.val_metrics is not None:
        val_metrics = []
        metric_dict = {}
        for _ in range(cfg.n_iters_val):
            image, mask, gt = [x.to(cfg.device) for x in next(iterator_val)[:3]]
            with torch.no_grad():
                output = model(image, mask)
            metric_dict = get_metrics(mask, steady_mask, output, gt, "val")
            val_metrics.append(list(metric_dict.values()))

        if val_metrics:
            val_metrics = torch.tensor(val_metrics).mean(dim=0)
            metric_dict = dict(zip(metric_dict.keys(), val_metrics))
        if cfg.early_stopping:
            metric_dict.update(
                {
                    "iterations": n_iter,
                    "iterations_best_model": early_stop.global_iter_best,
                }
            )
        writer.update_hparams(metric_dict, n_iter)

    writer.add_visualizations(mask, steady_mask, output, gt, n_iter, "val")

    writer.close()
    # wandb.finish()


if __name__ == "__main__":
    train()
