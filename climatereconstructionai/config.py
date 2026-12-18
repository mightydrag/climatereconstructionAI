import argparse
import json
import os
import os.path
import pkgutil


def get_format(dataset_name):
    json_data = pkgutil.get_data(__name__, "static/dataset_format.json")
    dataset_format = json.loads(json_data)

    return dataset_format[str(dataset_name)]


def get_passed_arguments(args, parser):
    sentinel = object()
    ns = argparse.Namespace(**{key: sentinel for key in vars(args)})
    parser.parse_known_args(namespace=ns)
    return {key: val for key, val in vars(ns).items() if val is not sentinel}


class LoadFromFile(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        parser.parse_known_args(open(values).read().split(), namespace)


def str_list(arg):
    return arg.split(",")


def int_list(arg):
    return list(map(int, arg.split(",")))


def float_list(arg):
    return list(map(float, arg.split(",")))


def lim_list(arg):
    lim = list(map(float, arg.split(",")))
    assert len(lim) == 2
    return lim


def key_value_list(arg):
    args = arg.split(",")
    keys = [arg for arg in args if not str.isnumeric(arg[0])]
    values = [float(arg) for arg in args if str.isnumeric(arg[0])]
    return dict(zip(keys, values))


def set_lambdas():
    global lambda_dict

    lambda_dict = {}

    if loss_criterion == 0:
        lambda_dict["valid"] = 1.0
        lambda_dict["hole"] = 6.0
        lambda_dict["tv"] = 0.1
        lambda_dict["prc"] = 0.05
        lambda_dict["style"] = 120.0

    elif loss_criterion == 1:
        lambda_dict["hole"] = 1.0

    elif loss_criterion == 2:
        lambda_dict["valid"] = 7.0
        lambda_dict["hole"] = 0.0
        lambda_dict["tv_valid"] = 0.1
        lambda_dict["prc"] = 0.05
        lambda_dict["style"] = 10.0
    elif loss_criterion == 3:
        lambda_dict["valid"] = 20.0

    elif loss_criterion == 4:
        # lambda_dict["valid"] = 7.0
        lambda_dict["hole"] = 7.0
        lambda_dict["tv"] = 0.1
        lambda_dict["prc"] = 0.05
        lambda_dict["style"] = 120.0

    elif loss_criterion == 5:
        lambda_dict["valid"] = 1.0
        lambda_dict["precip"] = 6.0
        lambda_dict["bern"] = 1.0
        lambda_dict["tv"] = 0.1
        lambda_dict["prc"] = 0.05
        lambda_dict["style"] = 120.0

    if loss_criterion == 6:
        lambda_dict["valid"] = 6.0
        lambda_dict["tv"] = 0.1
        lambda_dict["prc"] = 0.05
        lambda_dict["style"] = 120.0

    if loss_criterion == 7:
        lambda_dict["valid"] = 6.0
        lambda_dict["tv_valid"] = 0.1
        lambda_dict["prc"] = 0.05
        lambda_dict["style"] = 30.0

    if loss_criterion == 8:
        lambda_dict["valid"] = 6.0
        lambda_dict["precip_valid"] = 6.0
        lambda_dict["bern_valid"] = 1.0
        lambda_dict["tv_valid"] = 0.1
        lambda_dict["prc"] = 0.05
        lambda_dict["style"] = 30.0

    elif loss_criterion == 9:
        # two-stage Bernoulli-Gamma loss on the hole region (e.g. precipitation)
        lambda_dict["valid"] = 1.0
        lambda_dict["bern_gamma"] = 6.0
        lambda_dict["tv"] = 0.1
        lambda_dict["prc"] = 0.05
        lambda_dict["style"] = 120.0

    elif loss_criterion == 10:
        # for precipitation
        # two-stage Bernoulli-Gamma loss on the valid region
        # valid and style terms deliberately off (3b2010c)
        # lambda_dict["valid"] = 1.0
        lambda_dict["bern_gamma_valid"] = 6.0
        lambda_dict["tv_valid"] = 0.1
        lambda_dict["prc"] = 0.05
        # lambda_dict["style"] = 10.0

    elif loss_criterion == 11:
        # gamma loss on the hole region (e.g. wind speed, humidity)
        lambda_dict["valid"] = 1.0
        lambda_dict["gamma"] = 6.0
        lambda_dict["tv"] = 0.1
        lambda_dict["prc"] = 0.05
        lambda_dict["style"] = 10.0

    elif loss_criterion == 12:
        # gamma loss on the valid region (e.g. wind speed, humidity)
        lambda_dict["valid"] = 1.0
        lambda_dict["gamma_valid"] = 6.0
        lambda_dict["tv"] = 0.1
        lambda_dict["prc"] = 0.05
        lambda_dict["style"] = 10.0

    elif loss_criterion == 13:
        # hurdle-gamma distributional head on the hole region
        # (requires --hurdle-data-types; the scalar per-channel losses are not
        # compatible with the multi-channel hurdle output, so this preset
        # contains only the hurdle term)
        lambda_dict["hurdle_gamma"] = 6.0

    elif loss_criterion == 14:
        # hurdle-gamma distributional head on the valid region
        # (requires --hurdle-data-types)
        lambda_dict["hurdle_gamma_valid"] = 6.0

    elif loss_criterion == 15:
        # joint temperature/dewpoint targets: L1 on the valid region plus the
        # FAO-56 vapour pressure deficit derived from them
        # (requires --vpd-data-types)
        lambda_dict["valid"] = 20.0
        lambda_dict["vpd_valid"] = 20.0

    elif loss_criterion == 16:
        # Gaussian head on the valid region (requires --gauss-data-types):
        # NLL of mean + sigma; combine with e.g. --lambda-loss vpd_valid,1.0
        lambda_dict["gauss_valid"] = 1.0

    elif loss_criterion == 17:
        # Gaussian head on the hole region
        lambda_dict["gauss"] = 1.0

    elif loss_criterion == 18:
        # MSE on the valid region (the MSE / SQR setups of the Spain
        # intercomparison; SQR = this with --precip-transform sqrt)
        lambda_dict["mse_valid"] = 1.0

    elif loss_criterion == 19:
        # ASYM loss of Doury et al. (2024) on the valid region (requires
        # --asym-params)
        lambda_dict["asym_valid"] = 1.0

    if lambda_loss is not None:
        lambda_dict.update(lambda_loss)


def eval_args(parser, arg_file=None, prog_func=None):

    if arg_file is None:
        import sys

        argv = sys.argv[1:]
    else:
        argv = ["--load-from-file", arg_file]

    global progress_fwd
    progress_fwd = prog_func
    args, unknown = parser.parse_known_args(argv)

    args_dict = vars(args)
    for arg in args_dict:
        globals()[arg] = args_dict[arg]

    global model_dir

    evaluation_dirs[0] = os.path.join(evaluation_dirs[0], config_name, run_name)
    model_dir = f"{model_dir}/{config_name}/{run_name}/ckpt"  # this needs to commented out to make the demo work

    if not os.path.exists(evaluation_dirs[0]):
        os.makedirs(evaluation_dirs[0])

    return args


def global_args(parser, arg_file=None, prog_func=None):
    import torch

    if arg_file is None:
        import sys

        argv = sys.argv[1:]
    else:
        argv = ["--load-from-file", arg_file]

    global progress_fwd
    progress_fwd = prog_func
    args, unknown = parser.parse_known_args(argv)

    args_dict = vars(args)
    for arg in args_dict:
        globals()[arg] = args_dict[arg]

    torch.backends.cudnn.benchmark = True
    globals()[device] = torch.device(device)

    globals()["dataset_format"] = get_format(args.dataset_name)
    # format of the coarse (fusion-stream) inputs of mixed-resolution runs, e.g.
    # native 2 deg predictors next to 0.1 deg statics; files on its grid spacing
    # are checked against it instead of being regridded to dataset_format
    lowres_name = getattr(args, "lowres_dataset_name", None)
    globals()["lowres_dataset_format"] = get_format(lowres_name) if lowres_name else None

    global skip_layers

    if disable_skip_layers:
        skip_layers = 0
    else:
        skip_layers = 1

    global recurrent_steps
    global n_recurrent_steps
    global time_steps
    time_steps = [0, 0]
    if lstm_steps:
        recurrent_steps = lstm_steps[0]
        time_steps = lstm_steps
    elif gru_steps:
        recurrent_steps = gru_steps[0]
        time_steps = gru_steps
    else:
        recurrent_steps = 0

    n_recurrent_steps = sum(time_steps) + 1

    global time_pooling_channel_modes
    if time_pooling_channel_modes is not None:
        assert time_pooling != "none", (
            "--time-pooling-channel-modes requires --time-pooling"
        )
        time_pooling_channel_modes = [
            m.strip() for m in time_pooling_channel_modes.split(",") if m.strip()
        ]

    global input_months
    if input_months is not None:
        assert all(1 <= m <= 12 for m in input_months), (
            "--input-months entries must be calendar months in 1..12, "
            "got {}".format(input_months)
        )
        input_months = sorted(set(input_months))

    if time_encoding:
        assert time_encoding_harmonics >= 1, (
            "--time-encoding-harmonics must be >= 1, got {}".format(
                time_encoding_harmonics
            )
        )
        assert not channel_steps, (
            "--time-encoding cannot be combined with --channel-steps"
        )

    if time_pooling != "none":
        assert target_aggregation != "none", (
            "--time-pooling requires --target-aggregation (daily target indexing)"
        )
        assert lstm_steps or gru_steps, (
            "--time-pooling requires --lstm-steps or --gru-steps"
        )

    if dewpoint_depression is not None:
        assert len(dewpoint_depression) >= 2, (
            "--dewpoint-depression needs 'dewpoint,temperature[,temperature]', "
            "got {}".format(dewpoint_depression)
        )
    if temperature_range is not None:
        assert len(temperature_range) == 2, (
            "--temperature-range needs 'tmax,tmin', got {}".format(temperature_range)
        )

    global n_channel_steps
    global gt_channels

    n_channel_steps = 1
    # one ground-truth channel per output channel (the targets are
    # concatenated along the channel axis); [0] * out_channels compared every
    # output channel with the first target
    gt_channels = list(range(out_channels))
    if channel_steps:
        time_steps = channel_steps
        print("channel steps: ", time_steps)
        n_channel_steps = sum(channel_steps) + 1
        for i in range(out_channels):
            gt_channels[i] = (i + 1) * channel_steps[0] + i * (channel_steps[1] + 1)
            print("gt channels", gt_channels)

    # time-of-year channels are appended once after all input variables
    # (not per variable), so the variable channels keep their indices and
    # n_channel_steps stays the per-variable channel count
    global n_time_channels
    n_time_channels = 2 * time_encoding_harmonics if time_encoding else 0

    assert len(time_steps) == 2

    if all(".json" in data_name for data_name in data_names) and (
        lstm_steps or channel_steps
    ):
        print(
            'Warning: Each input file defined in your ".json" files will be considered individually.'
            " This means the defined timesteps will not go beyond each files' boundary."
        )

    # Adapt paths
    global log_dir
    global snapshot_dir

    log_dir = os.path.join(log_dir, f"{config_name}/{run_name}")
    snapshot_dir = os.path.join(snapshot_dir, f"{config_name}/{run_name}")

    if not os.path.exists(snapshot_dir):
        os.makedirs(snapshot_dir)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    return args


def set_common_args():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "--data-root-dir",
        type=str,
        default="../data/",
        help="Root directory containing the climate datasets",
    )
    arg_parser.add_argument(
        "--mask-dir",
        type=str,
        default="masks/",
        help="Directory containing the mask datasets",
    )
    arg_parser.add_argument(
        "--log-dir",
        type=str,
        default="logs/",
        help="Directory where the log files will be stored",
    )
    arg_parser.add_argument(
        "--xrdss-paths",
        type=str_list,
        default="../data/input-goratz/original_files/anomalies-thetao/"
                "thetao_Omon_MPI-ESM-LR_asSEIKERAf_r10i8p4_195801-202010_anomalies.nc",
        help="File with dimensions for the output files",
    )
    arg_parser.add_argument(
        "--run-name",
        type=str,
        default="None",
        help="name for this general run",
    )
    arg_parser.add_argument(
        "--config-name",
        type=str,
        default="None",
        help="name for this specific set of configs",
    )
    arg_parser.add_argument(
        "--data-names",
        type=str_list,
        default="train.nc",
        help="Comma separated list of netCDF files (climate dataset) or JSON files"
        " containing a list of paths to netCDF files for training/infilling",
    )
    arg_parser.add_argument(
        "--mask-names",
        type=str_list,
        default=None,
        help="Comma separated list of netCDF files (mask dataset). "
        "If None, it extracts the masks from the climate dataset",
    )
    arg_parser.add_argument(
        "--data-types",
        type=str_list,
        default="tas",
        help="Comma separated list of variable types, "
        "in the same order as data-names and mask-names",
    )
    arg_parser.add_argument(
        "--n-target-data",
        type=int,
        default=0,
        help="Number of data-names (from last) to be used as target data",
    )
    arg_parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device used by PyTorch (cuda or cpu)",
    )
    arg_parser.add_argument(
        "--shuffle-masks", action="store_true", help="Select mask indices randomly"
    )
    arg_parser.add_argument(
        "--channel-steps",
        type=int_list,
        default=None,
        help="Comma separated number of considered sequences for channeled memory:"
        "past_steps,future_steps",
    )
    arg_parser.add_argument(
        "--lstm-steps",
        type=int_list,
        default=None,
        help="Comma separated number of considered sequences for lstm: past_steps,future_steps",
    )
    arg_parser.add_argument(
        "--gru-steps",
        type=int_list,
        default=None,
        help="Comma separated number of considered sequences for gru: past_steps,future_steps",
    )
    arg_parser.add_argument(
        "--encoding-layers",
        type=int_list,
        default="3",
        help="Number of encoding layers in the CNN",
    )
    arg_parser.add_argument(
        "--pooling-layers",
        type=int_list,
        default="0",
        help="Number of pooling layers in the CNN",
    )
    arg_parser.add_argument(
        "--conv-factor",
        type=int,
        default=None,
        help="Number of channels in the deepest layer",
    )
    arg_parser.add_argument(
        "--weights", type=str, default=None, help="Initialization weight"
    )
    arg_parser.add_argument(
        "--steady-masks",
        type=str_list,
        default=None,
        help="Comma separated list of netCDF files containing a single mask to be "
        "applied to all timesteps. The number of steady-masks must be the same "
        "as out-channels",
    )
    arg_parser.add_argument(
        "--loop-random-seed",
        type=int,
        default=None,
        help="Random seed for iteration loop",
    )
    arg_parser.add_argument(
        "--cuda-random-seed", type=int, default=None, help="Random seed for CUDA"
    )
    arg_parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Disable cudnn backends for reproducibility",
    )
    arg_parser.add_argument(
        "--attention", action="store_true", help="Enable the attention module"
    )
    arg_parser.add_argument(
        "--channel-reduction-rate",
        type=int,
        default=1,
        help="Channel reduction rate for the attention module",
    )
    arg_parser.add_argument(
        "--disable-skip-layers", action="store_true", help="Disable the skip layers"
    )
    arg_parser.add_argument(
        "--disable-first-bn",
        action="store_true",
        help="Disable the batch normalization on the first layer",
    )
    arg_parser.add_argument(
        "--pconv-scaling",
        choices=("mask-sum", "window"),
        default="mask-sum",
        help="Normalisation of the partial convolutions. 'mask-sum' (default, "
        "unchanged behaviour): divide by the number of valid inputs in the "
        "window, which shrinks the signal by ~1/(channels x 3 x 3) per layer; "
        "BatchNorm (eps 1e-5) cannot undo that once the variance falls below "
        "eps, so deep or doubled stacks start with vanishing signal and "
        "gradients. 'window': multiply by window size / valid inputs (Liu et al. "
        "2018), i.e. a plain convolution where the window is fully valid. "
        "Changes the trained function: evaluate a checkpoint with the value it "
        "was trained with",
    )
    arg_parser.add_argument(
        "--masked-bn",
        action="store_true",
        help="Use masked batch normalization instead of standard BN",
    )
    arg_parser.add_argument(
        "--lazy-load", action="store_true", help="Use lazy loading for large datasets"
    )
    arg_parser.add_argument(
        "--global-padding",
        action="store_true",
        help="Use a custom padding for global dataset",
    )
    arg_parser.add_argument(
        "--target-aggregation",
        choices=("none", "sum", "mean"),
        default="none",
        help="Aggregate the model output over the input time window before the "
        "loss/evaluation ('sum' or 'mean'), for sub-daily inputs with an "
        "aggregated (e.g. daily) target. Requires --n-target-data > 0 and "
        "recurrent steps (--lstm-steps/--gru-steps). Default 'none' keeps the "
        "center-timestep behavior",
    )
    arg_parser.add_argument(
        "--time-pooling",
        choices=("none", "mean", "last", "sum", "attention", "attention_sum"),
        default="none",
        help="Collapse the input time window to a single (aggregated, e.g. "
        "daily) output field inside the model, instead of producing one output "
        "per input step. 'attention' learns per-step, per-channel, per-pixel "
        "weights (softmax over time); 'attention_sum' uses positive "
        "unnormalized weights so accumulated variables are not forced to a "
        "mean. Requires --target-aggregation and "
        "--lstm-steps/--gru-steps. Default 'none'",
    )
    arg_parser.add_argument(
        "--time-pooling-channel-modes",
        type=str,
        default=None,
        help="Comma-separated per-channel pooling modes aligned with the input "
        "channels of the first encoder level, e.g. "
        "'attention,attention_sum' for a mean-like and an accumulated "
        "variable; tiled to the feature channels of the deeper levels. "
        "Entries: mean, sum, last, attention, attention_sum. "
        "Requires --time-pooling",
    )
    arg_parser.add_argument(
        "--target-time-offset",
        type=int,
        default=0,
        help="Offset (in input time steps) of each aggregated target sample "
        "within the input files, used with --target-aggregation. Example: 2 for "
        "3-hourly inputs starting at 00 UTC when the daily target is a "
        "06UTC-06UTC accumulation",
    )
    arg_parser.add_argument(
        "--input-months",
        type=int_list,
        default=None,
        help="Comma separated list of calendar months (1-12) whose time steps "
        "are kept when the netCDF files are loaded, e.g. '5,6,7,8,9' for "
        "May-September. Applies to input and mask files of all splits. "
        "Default: keep all time steps",
    )
    arg_parser.add_argument(
        "--time-encoding",
        action="store_true",
        help="Append cyclic time-of-year channels (sin/cos harmonics of the "
        "day-of-year) once after all input variables, so the model knows the "
        "season of each time step. They go into the fusion stream (or the "
        "primary input with a single input variable) and are never part of "
        "the ground truth. Requires a decodable calendar 'time' coordinate "
        "in all input files. Cannot be combined with --channel-steps",
    )
    arg_parser.add_argument(
        "--time-encoding-entry",
        type=int,
        default=0,
        help="Index of the --data-types entry whose time axis defines the "
        "time-of-year channels of --time-encoding (default 0, the first entry). "
        "Set it to the first time-dependent input when static fields such as "
        "orography lead the list (native coarse-grid inputs)",
    )
    arg_parser.add_argument(
        "--time-encoding-harmonics",
        type=int,
        default=1,
        help="Number of sin/cos harmonic pairs appended (once, after all input "
        "variables) per time step with --time-encoding (default: 1, i.e. 2 "
        "channels encoding the annual cycle)",
    )
    arg_parser.add_argument(
        "--gnn-layers",
        type=int,
        default=0,
        help="Number of graph convolution (GNN) layers applied at the bottleneck "
        "of the U-Net, treating grid cells as nodes (0 disables the GNN)",
    )
    arg_parser.add_argument(
        "--gnn-neighbors",
        type=int,
        choices=(4, 8),
        default=8,
        help="Number of grid neighbours per node used for message passing in "
        "the GNN layers (4 or 8)",
    )
    arg_parser.add_argument(
        "--decoder-upsample",
        choices=("bilinear", "nearest"),
        default=None,
        help="Decoder upsampling mode: 'bilinear' applies bilinear upsampling "
        "followed by a conv (resize-convolution, avoids checkerboard "
        "artifacts); 'nearest' reproduces the old nearest-neighbor behavior. "
        "Default: bilinear for training; during evaluation, auto-detected "
        "from the checkpoint (nearest if it has no decoder up_conv keys)",
    )
    arg_parser.add_argument(
        "--n-highres-inputs",
        type=int,
        default=1,
        help="Number of leading --data-types input entries on the high-resolution "
        "(output) grid that form the primary stream and enter the U-Net at level "
        "0 (e.g. orography, land-sea mask). The remaining inputs form the fusion "
        "stream and may be stored on one common coarser grid. Default: 1",
    )
    arg_parser.add_argument(
        "--fusion-level",
        type=int,
        default=None,
        help="Encoder level at which input variables on a coarser grid than the "
        "first (primary) input join the U-Net (0 = with the primary input). "
        "Default: the deepest level whose grid is at least as large as the "
        "coarse grid. Only used when the fusion inputs (all --data-types "
        "inputs after the first) are stored on their native coarse grid",
    )
    arg_parser.add_argument(
        "--asymmetric",
        action="store_true",
        help="Asymmetric U-Net (model/asymmetric_net.py): the encoder works on "
        "the native coarse grid of the predictors (inputs after the first "
        "--n-highres-inputs entries), the decoder only upsamples to the target "
        "grid, and the static high-resolution fields (first --n-highres-inputs "
        "entries, e.g. orography) are average-pooled to every upsampling stage "
        "and used as its skip input. Requires the predictors on a coarser grid "
        "than the statics; not combinable with --attention or --time-pooling; "
        "--gnn-layers (default 0 = off) adds graph convolutions at the coarse "
        "bottleneck",
    )
    arg_parser.add_argument(
        "--paper-unet",
        action="store_true",
        help="Reference U-Net of the Spain downscaling intercomparison "
        "(model/paper_unet.py: UnitConv/maxpool encoder, transposed-conv "
        "decoder, super-resolution tail without skips) on the same data layout "
        "as --asymmetric (statics first, predictors on their coarse grid). "
        "Baseline; plain convolutions, no time window (the --recurrent-steps "
        "step of the window is used)",
    )
    arg_parser.add_argument(
        "--paper-unet-statics",
        action="store_true",
        help="--paper-unet: use the high-resolution statics (pooled at the coarse "
        "grid and concatenated before the output layer); off = the reference "
        "model, predictors only",
    )
    arg_parser.add_argument("--paper-unet-base", type=int, default=64,
                            help="--paper-unet: channels of the first level (default 64)")
    arg_parser.add_argument("--paper-unet-levels", type=int, default=3,
                            help="--paper-unet: number of max-pooling levels (default 3)")
    arg_parser.add_argument("--paper-unet-kernel", type=int, default=3,
                            help="--paper-unet: kernel size of UnitConv (default 3)")
    arg_parser.add_argument("--paper-unet-no-batch-norm", action="store_true",
                            help="--paper-unet: UnitConv without BatchNorm")
    arg_parser.add_argument("--paper-unet-upsample-conv", action="store_true",
                            help="--paper-unet: nearest upsampling + 3x3 conv instead of "
                                 "transposed convolutions")
    arg_parser.add_argument(
        "--asym-encoder-layers",
        type=int,
        default=1,
        help="--asymmetric: number of encoder blocks on the coarse grid (the "
        "first has stride 1, the others stride 2; default 1)",
    )
    arg_parser.add_argument(
        "--asym-bottleneck-blocks",
        type=int,
        default=1,
        help="--asymmetric: number of stride-1 3x3 blocks at the coarse "
        "bottleneck (after the encoder, before any upsampling); --gnn-layers "
        "graph convolutions are applied there too (default 1)",
    )
    arg_parser.add_argument(
        "--asym-coarse-factor",
        type=int,
        default=None,
        help="--asymmetric: channels at the coarse bottleneck (encoder, "
        "bottleneck and coarse decoder scale from it). The coarse grid is "
        "small, so this can exceed --conv-factor cheaply. Default: --conv-factor",
    )
    arg_parser.add_argument(
        "--asym-min-channels",
        type=int,
        default=64,
        help="--asymmetric: minimum channel width of the upsampling stages "
        "(channels halve per stage down to this; default 64)",
    )
    arg_parser.add_argument(
        "--asym-double-conv",
        action="store_true",
        help="--asymmetric: a second stride-1 3x3 block after every decoder "
        "stage (two convolutions per stage as in the reference U-Net)",
    )
    arg_parser.add_argument(
        "--asym-pad-pow2",
        action="store_true",
        help="--asymmetric: zero-pad the coarse grid to the next powers of two "
        "for the encoder (mask 0, ignored by the partial convolutions), so small "
        "boxes can use more encoder levels; cropped back before upsampling",
    )
    arg_parser.add_argument(
        "--asym-static-features",
        type=int,
        default=0,
        help="--asymmetric: number of learned feature maps (one 3x3 conv + "
        "LeakyReLU per level) computed from the pooled statics and used as the "
        "decoder skip input instead of the raw pooled fields (0 = raw fields)",
    )
    arg_parser.add_argument(
        "--asym-head-features",
        type=int,
        default=0,
        help="--asymmetric: the last upsampling stage outputs N feature maps "
        "(LeakyReLU) on the target grid, mixing the upsampled weather features "
        "with the full-resolution statics nonlinearly, and a 1x1 conv maps them "
        "to the output channels. Without it (0, default) the last stage is "
        "linear, so sub-coarse-cell terrain detail adds the same pattern every "
        "day. Not with --hurdle-head features (which already does this)",
    )
    arg_parser.add_argument(
        "--asym-up-layers",
        type=int,
        default=4,
        help="--asymmetric: number of upsampling decoder stages from the coarse "
        "to the target grid; stage s ends on ceil(target / 2**(n-1-s)) cells "
        "(default 4, i.e. 16x plus the remaining ratio in the first stage)",
    )
    arg_parser.add_argument(
        "--fusion-resize",
        choices=("nearest", "bilinear"),
        default="nearest",
        help="How coarse fusion inputs are brought to the grid of the encoder "
        "level they join when the sizes differ: 'nearest' (default) keeps the "
        "coarse cell values, 'bilinear' interpolates them",
    )
    arg_parser.add_argument(
        "--precip-transform",
        choices=("none", "log1p", "sqrt"),
        default=None,
        help="Transform applied to the precipitation data types (--precip-log-names) "
        "before the z-normalization and inverted at evaluation: 'log1p' (same as "
        "--precip-log-transform) or 'sqrt' (the SQR setup of the Spain "
        "intercomparison: MSE on the square root of precipitation)",
    )
    arg_parser.add_argument(
        "--precip-log-transform",
        action="store_true",
        help="Apply log1p to precipitation data types before normalization "
        "(reduces skewness of the precipitation distribution)",
    )
    arg_parser.add_argument(
        "--precip-log-names",
        type=str_list,
        default="tp,precip,pr,prate",
        help="Comma separated data type names treated as precipitation for "
        "--precip-log-transform",
    )
    arg_parser.add_argument(
        "--normalize-data",
        action="store_true",
        help="Normalize the input climate data to 0 mean and 1 std",
    )
    arg_parser.add_argument(
        "--local-norm",
        choices=("none", "gridpoint", "monthly"),
        default="none",
        help="Standardise the time-varying input entries locally before the "
        "global --normalize-data z-score: 'gridpoint' subtracts a per-cell mean "
        "and divides by a per-cell std, 'monthly' uses per-cell statistics of "
        "each calendar month (needs a decodable time axis). Computed on the "
        "training data only, stored in the checkpoint and reused for validation "
        "and evaluation (also for MPI-GE). Static entries (constant in time) "
        "and the targets keep the global statistics. Requires "
        "--n-target-data > 0. Default: none",
    )
    arg_parser.add_argument(
        "--local-norm-types",
        type=str_list,
        default=None,
        help="Comma separated input data types --local-norm applies to "
        "(default: all time-varying inputs)",
    )
    arg_parser.add_argument(
        "--n-filters",
        type=int,
        default=None,
        help="Number of filters for the first/last layer",
    )
    arg_parser.add_argument(
        "--out-channels",
        type=int,
        default=1,
        help="Number of channels for the output data",
    )
    arg_parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Name of the dataset for format checking",
    )
    arg_parser.add_argument(
        "--lowres-dataset-name",
        type=str,
        default=None,
        help="Name of the dataset format of the coarse inputs of a mixed-resolution "
        "run (e.g. native 2 deg predictors with 0.1 deg statics, input_grid native): "
        "files whose grid spacing matches it are checked against this format and "
        "kept on their grid instead of being regridded to --dataset-name",
    )
    arg_parser.add_argument(
        "--min-bounds",
        type=float_list,
        default="-inf",
        help="Comma separated list of values defining the permitted lower-bound of output values",
    )
    arg_parser.add_argument(
        "--max-bounds",
        type=float_list,
        default="inf",
        help="Comma separated list of values defining the permitted upper-bound of output values",
    )
    arg_parser.add_argument(
        "--qdm-input-file",
        type=str,
        default=None,
        help="Path to a fitted quantile delta mapping file (.npz, see "
        "climatereconstructionai.quantile_mapping) used to bias-correct the input "
        "fields (e.g. MPI-GE) into the reference space the model was trained on "
        "(e.g. CERRA) when the input data is loaded. Fit it with "
        "'python -m climatereconstructionai.quantile_mapping fit'",
    )
    arg_parser.add_argument(
        "--dewpoint-depression",
        type=str_list,
        default=None,
        help="Comma separated target data types 'dewpoint,temperature[,temperature]'. "
        "The dewpoint output is parameterized as the reference temperature minus "
        "a non-negative depression (softplus), so Td <= T holds by construction. "
        "The reference is the mean of the listed temperature targets, e.g. "
        "'dewpoint,tmax,tmin'. The target normalization statistics are stored "
        "in the checkpoint. Default None: disabled",
    )
    arg_parser.add_argument(
        "--depression-scale",
        type=float,
        default=5.0,
        help="Scale (temperature units) of the softplus dewpoint depression used "
        "with --dewpoint-depression (initial depression ~0.69 * scale)",
    )
    arg_parser.add_argument(
        "--temperature-range",
        type=str_list,
        default=None,
        help="Comma separated target data types 'tmax,tmin'. The two outputs are "
        "parameterized as midpoint c and diurnal range r >= 0 (softplus): "
        "Tmax = c + r/2, Tmin = c - r/2, so Tmin <= Tmax holds by construction. "
        "Applied before --dewpoint-depression. Keep both targets unbounded "
        "(no --min-bounds/--max-bounds). Default None: disabled",
    )
    arg_parser.add_argument(
        "--dtr-scale",
        type=float,
        default=5.0,
        help="Scale (temperature units) of the softplus diurnal temperature range "
        "used with --temperature-range",
    )
    arg_parser.add_argument(
        "--temperature-unit",
        choices=("K", "C"),
        default="K",
        help="Unit of the temperature/dewpoint targets, used to compute the "
        "vapour pressure deficit (FAO-56 formulas use degrees Celsius)",
    )
    arg_parser.add_argument(
        "--snapshot-dir",
        type=str,
        default="snapshots/",
        help="Parent directory of the training checkpoints and the snapshot images",
    )
    arg_parser.add_argument(
        "--profile", action="store_true", help="Profile code using tensorboard profiler"
    )
    # data-type selectors that also define the model architecture / eval-time
    # behaviour, so they must be known to the evaluate parser as well (the
    # training-only parser would silently drop them via parse_known_args and
    # checkpoints could not be loaded, e.g. missing hurdle_head)
    arg_parser.add_argument(
        "--gamma-data-types",
        type=str_list,
        default=None,
        help="Comma separated data type names to which the gamma/Bernoulli-Gamma "
        "loss is applied (default: all output channels)",
    )
    arg_parser.add_argument(
        "--hurdle-data-types",
        type=str_list,
        default=None,
        help="Comma separated target data type names that use the hurdle-gamma "
        "distributional head (3 output channels each: occurrence logit, gamma "
        "shape, conditional mean). Default None: disabled, each variable keeps "
        "its single bounds-scaled output channel as before",
    )
    arg_parser.add_argument(
        "--hurdle-head",
        choices=("direct", "features", "conv1"),
        default=None,
        help="Structure of the hurdle-gamma head. 'direct' (default for "
        "training): the last decoder layer outputs the three parameters "
        "(occurrence logit, gamma shape, mean) of each hurdle variable, so they "
        "vary independently. 'features': the last decoder layer outputs "
        "--hurdle-head-features feature maps (LeakyReLU) and three separate 1x1 "
        "convs map them to the parameters (all targets must be hurdle "
        "variables). 'conv1': the original head, a 1x1 conv from ONE "
        "decoder channel per target to the three parameters (p, k and mu are "
        "then tied to the same single value per cell); only needed to evaluate "
        "or continue checkpoints trained with it. During evaluation the mode is "
        "auto-detected from the checkpoint when the flag is not given",
    )
    arg_parser.add_argument(
        "--hurdle-head-features",
        type=int,
        default=None,
        help="Number of full-resolution feature maps before the 1x1 parameter "
        "convs with --hurdle-head features (default 64; auto-detected from the "
        "checkpoint during evaluation)",
    )
    arg_parser.add_argument(
        "--asym-params",
        type=str,
        default=None,
        help="npz with the per-cell gamma parameters (shape, loc, scale on the "
        "target grid, from notebooks/fit_asym_gamma.py) for the ASYM loss "
        "(loss-criterion 19 / terms asym, asym_valid)",
    )
    arg_parser.add_argument(
        "--asym-data-types",
        type=str_list,
        default=None,
        help="Target data types the ASYM loss applies to (default: all targets)",
    )
    arg_parser.add_argument(
        "--gauss-data-types",
        type=str_list,
        default=None,
        help="Comma separated target data type names that get a Gaussian "
        "distributional head: the regular output channel is the mean (bounds "
        "scaling and the Tmin<=Tmax / Td<=T parameterisations apply to it as "
        "usual) and one extra sigma channel per variable is appended after all "
        "regular output channels. Train with loss-criterion 16/17 (Gaussian NLL) "
        "or the gauss_valid/gauss terms of --lambda-loss. Not combinable with "
        "--hurdle-data-types on the same variable or --hurdle-head features",
    )
    arg_parser.add_argument(
        "--gauss-sample-corr",
        type=float,
        default=0.0,
        help="Gaussian head, --write-sample: correlation of the drawn errors "
        "across the Gaussian targets (0 = independent draws per target, 1 = "
        "one shared noise field). Estimate it from a validation evaluation "
        "with notebooks/estimate_gauss_corr.py. Independently of this, drawn "
        "Tmax/Tmin/Td are projected onto --temperature-range / "
        "--dewpoint-depression (Tmin <= Tmax, Td <= mean T)",
    )
    arg_parser.add_argument(
        "--gauss-sigma-min",
        type=float,
        default=1e-3,
        help="Lower bound of sigma in normalized units (Gaussian head)",
    )
    arg_parser.add_argument(
        "--hurdle-loss-weighting",
        choices=("joint", "balanced"),
        default="joint",
        help="Hurdle-gamma loss: 'joint' (default) is the exact joint NLL, the "
        "mean over all pixels of Bernoulli term + wet * gamma term (as in the "
        "Bernoulli-gamma reference implementations); 'balanced' averages the "
        "Bernoulli term over all pixels and the gamma term over the wet pixels "
        "only (the previous behaviour, upweights the amount term by ~1/wet fraction)",
    )
    arg_parser.add_argument(
        "--hurdle-shift",
        action="store_true",
        help="Hurdle-gamma: fit the gamma to the excess over --hurdle-threshold "
        "(amount - threshold) and add the threshold back when sampling, so the "
        "amount distribution starts at the wet threshold",
    )
    arg_parser.add_argument(
        "--hurdle-k-min",
        type=float,
        default=0.5,
        help="Floor of the gamma shape k of the hurdle head (softplus + k_min). "
        "0.5 keeps the Wilson-Hilferty sampler accurate; use a lower value (e.g. "
        "0.05) with --hurdle-sampler exact for very skewed amounts",
    )
    arg_parser.add_argument(
        "--hurdle-sampler",
        choices=("wh", "exact"),
        default="wh",
        help="Amount sampler of the hurdle head: 'wh' (default) Wilson-Hilferty "
        "quantile of a spatially correlated Gaussian copula; 'exact' independent "
        "exact gamma draws per cell (any k, no spatial correlation of the amounts)",
    )
    arg_parser.add_argument(
        "--write-sample",
        action="store_true",
        help="Evaluation: also write ONE random draw from the predictive "
        "distribution per target (<name>_sample.nc): hurdle head -> one "
        "copula member, Gaussian head -> mu + sigma * correlated noise. Use it "
        "for variance, quantiles and extremes; the output file holds the mean",
    )
    arg_parser.add_argument(
        "--hurdle-threshold",
        type=float,
        default=0.1,
        help="Raw-unit threshold above which a pixel counts as wet in the "
        "hurdle-gamma loss",
    )
    arg_parser.add_argument(
        "--hurdle-sigma-px",
        type=float,
        default=6.0,
        help="Decorrelation length in pixels of the correlated Gaussian noise "
        "used for spatially coherent sampling from the hurdle-gamma head "
        "(used at evaluation when --n-ensemble-members > 1)",
    )
    arg_parser.add_argument(
        "--n-ensemble-members",
        type=int,
        default=1,
        help="Number of ensemble members drawn with the copula sampler; at "
        "evaluation of a hurdle-head model (>1) the output is the mean of "
        "that many sampled members, 1 (default) uses the point forecast p*mu",
    )
    arg_parser.add_argument(
        "--vpd-data-types",
        type=str_list,
        default=None,
        help="Comma separated target data types for the vapour pressure deficit "
        "loss ('vpd'/'vpd_valid', loss-criterion 15), dewpoint last: "
        "'T,Td' -> VPD = e0(T) - e0(Td), or 'Tmax,Tmin,Td' -> "
        "VPD = (e0(Tmax) + e0(Tmin)) / 2 - e0(Td) "
        "(FAO-56, Allen et al. 1998, Eqs. 11, 12, 14)",
    )
    arg_parser.add_argument(
        "--dtype-warnings",
        choices=("all", "large", "none"),
        default="all",
        help="When to warn about the 'Incorrect data type ... converted to "
        "float32' messages of the netCDF loader: 'all' (default, current "
        "behaviour) warns for every file, 'large' only when the loaded "
        "variable is bigger than --dtype-warning-min-mb (for large input "
        "datasets), 'none' silences them (the conversion itself always "
        "happens)",
    )
    arg_parser.add_argument(
        "--dtype-warning-min-mb",
        type=float,
        default=100.0,
        help="Size threshold in MB for --dtype-warnings large: warn only "
        "when the loaded variable exceeds this in-memory size",
    )
    return arg_parser


def latest_snapshot_iter(ckpt_dir):
    # highest numeric checkpoint iteration saved in ckpt_dir (None if there is none)
    if not os.path.isdir(ckpt_dir):
        return None
    iters = [
        int(name[: -len(".pth")])
        for name in os.listdir(ckpt_dir)
        if name.endswith(".pth") and name[: -len(".pth")].isdigit()
    ]
    return max(iters) if iters else None


def set_train_args(arg_file=None):
    arg_parser = set_common_args()
    arg_parser.add_argument(
        "--val-names",
        type=str_list,
        default=None,
        help="Comma separated list of netCDF files (climate dataset) for validation",
    )
    # arg_parser.add_argument(
    #     "--snapshot-dir",
    #     type=str,
    #     default="snapshots/",
    #     help="Parent directory of the training checkpoints and the snapshot images",
    # )
    arg_parser.add_argument(
        "--resume-iter",
        type=int,
        help="Iteration step from which the training will be resumed",
    )
    arg_parser.add_argument(
        "--continue-training",
        action="store_true",
        help="Resume training from the highest numbered snapshot in "
        "--snapshot-dir (cannot be combined with --resume-iter)",
    )
    arg_parser.add_argument("--batch-size", type=int, default=18, help="Batch size")
    arg_parser.add_argument(
        "--n-threads",
        type=int,
        default=64,
        help="Number of workers used in the data loader",
    )
    arg_parser.add_argument(
        "--multi-gpus", action="store_true", help="Use multiple GPUs, if any"
    )
    arg_parser.add_argument(
        "--finetune",
        action="store_true",
        help="Enable the fine tuning mode (use fine tuning parameterization "
        "and disable batch normalization",
    )
    arg_parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    arg_parser.add_argument(
        "--lr-finetune", type=float, default=5e-5, help="Learning rate for fine tuning"
    )
    arg_parser.add_argument(
        "--max-iter", type=int, default=1000000, help="Maximum number of iterations"
    )
    arg_parser.add_argument(
        "--log-interval",
        type=int,
        default=None,
        help="Iteration step interval at which a tensorboard summary log should be written",
    )
    arg_parser.add_argument(
        "--lr-scheduler-patience",
        type=int,
        default=None,
        help="Patience for the lr scheduler",
    )
    arg_parser.add_argument(
        "--save-model-interval",
        type=int,
        default=50000,
        help="Iteration step interval at which the model should be saved",
    )
    arg_parser.add_argument(
        "--n-final-models",
        type=int,
        default=1,
        help="Number of final models to be saved",
    )
    arg_parser.add_argument(
        "--final-models-interval",
        type=int,
        default=1000,
        help="Iteration step interval at which the final models should be saved",
    )
    arg_parser.add_argument(
        "--loss-criterion",
        type=int,
        default=0,
        help="Index defining the loss function "
        "(0=original from Liu et al., 1=MAE of the hole region, "
        "4=precipitation-weighted hole loss, 5/8=precipitation-weighted + Bernoulli, "
        "9/10=two-stage Bernoulli-Gamma, 11/12=gamma, 13/14=hurdle-gamma "
        "distributional head, 15=L1 + FAO-56 vapour pressure deficit for joint "
        "temperature/dewpoint targets, 16/17=Gaussian head NLL (valid/hole, "
        "--gauss-data-types), 18=MSE (valid), 19=ASYM of Doury et al. 2024 (valid, "
        "--asym-params); individual loss terms (e.g. vpd_valid, "
        "dtr_valid for the diurnal temperature range) can also be "
        "set via --lambda-loss)",
    )
    arg_parser.add_argument(
        "--eval-timesteps",
        type=int_list,
        default=None,
        help="Sample indices for which a snapshot is created at each iter defined by log-interval",
    )
    arg_parser.add_argument(
        "-f",
        "--load-from-file",
        type=str,
        action=LoadFromFile,
        help="Load all the arguments from a text file",
    )
    arg_parser.add_argument(
        "--vlim",
        type=lim_list,
        default=None,
        help="Comma separated list of vmin,vmax values for the color scale of the snapshot images",
    )
    arg_parser.add_argument(
        "--lambda-loss",
        type=key_value_list,
        default=None,
        help="Comma separated list of lambda factors (key) followed by their corresponding values."
        "Overrides the loss_criterion pre-setting",
    )
    arg_parser.add_argument(
        "--precip-loss-alpha",
        type=float,
        default=1.0,
        help="Weight boost factor for wet pixels in the precipitation loss "
        "(used with loss-criterion 4)",
    )
    arg_parser.add_argument(
        "--bern-pos-weight",
        type=float,
        default=1.0,
        help="Weight for wet pixels in the Bernoulli (rain occurrence) loss",
    )
    arg_parser.add_argument(
        "--bern-threshold",
        type=float,
        default=0.0,
        help="Threshold above which a pixel counts as wet in the Bernoulli/"
        "Bernoulli-Gamma loss. On the (normalized) target; for precipitation "
        "types with --precip-log-transform + --normalize-data the value is "
        "interpreted in raw units and converted via log1p + z-norm (so 0.0 "
        "means dry)",
    )
    arg_parser.add_argument(
        "--gamma-shape",
        type=float,
        default=1.0,
        help="Shape parameter of the gamma distribution used in the gamma and "
        "Bernoulli-Gamma losses",
    )
    arg_parser.add_argument(
        "--gamma-threshold",
        type=float,
        default=0.0,
        help="Threshold above which a pixel contributes to the gamma (amount) "
        "loss. On the (normalized) target; for precipitation types with "
        "--precip-log-transform + --normalize-data the value is interpreted in "
        "raw units and converted via log1p + z-norm (so 0.0 means dry)",
    )
    arg_parser.add_argument(
        "--val-metrics",
        type=str_list,
        default=None,
        help="Comma separated list of metrics that are evaluated on the validation dataset "
        "at each log-interval iteration",
    )
    arg_parser.add_argument(
        "--tensor-plots",
        type=str_list,
        default="",
        help="Comma separated list of 2D plots to be added to tensorboard "
        "(error, distribution, correlation)",
    )
    arg_parser.add_argument(
        "--early-stopping-delta",
        type=float,
        default=1e-5,
        help="Mean relative delta of the val loss used for the termination criterion",
    )
    arg_parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=10,
        help="Number of log-interval iterations used for the termination criterion",
    )
    arg_parser.add_argument(
        "--early-stopping-mode",
        choices=("plateau", "best"),
        default="plateau",
        help="Early stopping criterion (active when --early-stopping-patience or "
        "--early-stopping-delta is given): 'plateau' stops when the mean relative "
        "improvement of the last patience validation losses falls below delta; "
        "'best' stops when there was no new lowest validation loss for patience "
        "checks (one check per --log-interval iterations)",
    )
    arg_parser.add_argument(
        "--n-iters-val",
        type=int,
        default=1,
        help="Number of batch iterations used to average the validation loss",
    )

    args = global_args(arg_parser, arg_file)

    global resume_iter
    if continue_training:
        assert resume_iter is None, (
            "--continue-training cannot be combined with --resume-iter"
        )
        resume_iter = latest_snapshot_iter(os.path.join(snapshot_dir, "ckpt"))
        if resume_iter is not None:
            print("Continuing training from snapshot iter", resume_iter)
        else:
            print(
                "No snapshots found in",
                os.path.join(snapshot_dir, "ckpt"),
                "- starting from scratch",
            )

    global passed_args
    passed_args = get_passed_arguments(args, arg_parser)

    global early_stopping
    if ("early_stopping_delta" in passed_args.keys()) or (
        "early_stopping_patience" in passed_args.keys()
    ):
        early_stopping = True
    else:
        early_stopping = False

    if globals()["val_names"] is None:
        globals()["val_names"] = globals()["data_names"].copy()

    set_lambdas()


def set_evaluate_args(arg_file=None, prog_func=None):
    arg_parser = set_common_args()
    arg_parser.add_argument(
        "--model-dir",
        type=str,
        default="snapshots/ckpt/",
        help="Directory of the trained models",
    )
    arg_parser.add_argument(
        "--model-names", type=str_list, default="1000000.pth", help="Model names"
    )
    arg_parser.add_argument(
        "--hindcast-eval",
        type=bool,
        default=False,
        help="should hindcast postprocessing be evaluated",
    )
    arg_parser.add_argument(
        "--reference-data",
        type=str,
        default=None,
        help="path to reference data for correlation hindcast eval",
    )
    arg_parser.add_argument(
        "--lead-year",
        type=int,
        default=None,
        help="Leadyear used for hindcast postprocessing infilling",
    )
    arg_parser.add_argument(
        "--eval-time-aggregation",
        choices=("auto", "daily", "yearly"),
        default="auto",
        help="Time aggregation of the reference data in the skill "
        "evaluations (evaluate_pp_skill / evaluate_spei_skill): 'yearly' "
        "resamples the reference to annual means, 'daily' keeps the "
        "day-by-day values, 'auto' (default) = yearly for tas, daily for "
        "every other target variable",
    )
    arg_parser.add_argument(
        "--eval-batch-mode",
        choices=("auto", "daily", "file"),
        default="auto",
        help="Batching of the infill loop in crai-evaluate: 'daily' processes "
        "the test file day by day (many small batches, safe for large "
        "experiments such as precipitation), 'file' loads the whole test "
        "file into one batch (single forward pass, for smaller variables), "
        "'auto' (default) = daily when a target is a precipitation variable, "
        "file otherwise",
    )

    arg_parser.add_argument(
        "--eval-format",
        type=str,
        default=None,
        help="Format for eval output files, if different from training",
    )
    arg_parser.add_argument(
        "--eval-member",
        type=str,
        default="r2i8p4",
        help="Ensemble member for evaluation",
    )
    arg_parser.add_argument(
        "--evaluation-dirs",
        type=str_list,
        default="evaluation/",
        help="Directory where the output files will be stored",
    )
    arg_parser.add_argument(
        "--eval-names",
        type=str_list,
        default="output",
        help="Prefix used for the output filenames",
    )
    arg_parser.add_argument(
        "--depth",
        type=int,
        default=None,
        help="if single depth dimension training wanted, specification of depth level ",
    )
    arg_parser.add_argument(
        "--use-train-stats",
        action="store_true",
        help="Use mean and std from training data for normalization",
    )
    arg_parser.add_argument(
        "--create-graph",
        action="store_true",
        help="Create a Tensorboard graph of the NN",
    )
    arg_parser.add_argument(
        "--plot-results",
        type=int_list,
        default=[],
        help="Create plot images of the results for the comma separated list of time indices",
    )
    arg_parser.add_argument(
        "--partitions",
        type=int,
        default=1,
        help="Split the climate dataset into several partitions along the time coordinate",
    )
    arg_parser.add_argument(
        "--maxmem",
        type=int,
        default=None,
        help="Maximum available memory in MB (overwrite partitions parameter)",
    )
    arg_parser.add_argument(
        "--split-outputs",
        action="store_true",
        help="Do not merge the outputs when using multiple models and/or partitions",
    )
    arg_parser.add_argument(
        "-f",
        "--load-from-file",
        type=str,
        action=LoadFromFile,
        help="Load all the arguments from a text file",
    )
    global_args(arg_parser, arg_file, prog_func)
    eval_args(arg_parser, arg_file, prog_func)
