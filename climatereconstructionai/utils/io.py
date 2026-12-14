import re

import torch
import torch.nn as nn


def get_state_dict_on_cpu(obj):
    cpu_device = torch.device("cpu")
    state_dict = obj.state_dict()
    for key in state_dict.keys():
        state_dict[key] = state_dict[key].to(cpu_device)
    return state_dict


def save_ckpt(ckpt_name, train_stats, savelist, loss_comp=None):
    ckpt_dict = {"labels": [], "train_stats": train_stats}
    for label, iter, model, optimizer in savelist:
        if model is not None:
            ckpt_dict["labels"].append(label)
            ckpt_dict[label] = {
                "n_iter": iter,
                "model": get_state_dict_on_cpu(model),
                "optimizer": optimizer.state_dict(),
            }
            if loss_comp is not None:
                # learned per-term loss weights (--learned-loss-weights)
                ckpt_dict[label]["loss_comp"] = get_state_dict_on_cpu(loss_comp)
    if ckpt_dict["labels"]:
        torch.save(ckpt_dict, ckpt_name)


def load_ckpt(ckpt_name, device):
    ckpt_dict = torch.load(ckpt_name, map_location=device, weights_only=False)
    keys = ckpt_dict.keys()
    if "labels" not in keys:
        label = str(ckpt_dict["n_iter"])
        ckpt_dict["labels"] = [label]
        ckpt_dict[label] = {key: ckpt_dict[key] for key in keys}

    return ckpt_dict


def remap_state_dict_keys(state_dict):
    remapped = {}
    for key, value in state_dict.items():
        key = re.sub(r"^module\.", "", key)
        key = re.sub(r"^attention_(\d+)\.", r"attention_module.\1.", key)
        remapped[key] = value
    return remapped


def load_model(ckpt_dict, model, optimizer=None, label=None, loss_comp=None):
    assert isinstance(model, nn.Module)
    if label is None:
        label = ckpt_dict["labels"][-1]

    ckpt_dict[label]["model"] = remap_state_dict_keys(ckpt_dict[label]["model"])
    model.load_state_dict(ckpt_dict[label]["model"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt_dict[label]["optimizer"])
    if loss_comp is not None and "loss_comp" in ckpt_dict[label]:
        loss_comp.load_state_dict(ckpt_dict[label]["loss_comp"])
    return ckpt_dict[label]["n_iter"]
