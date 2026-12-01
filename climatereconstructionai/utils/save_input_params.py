import json
import os
import types

JSON_LIST_ARGS = (
    ("data_names", "data_root_dir"),
    ("val_names", "data_root_dir"),
    ("mask_names", "mask_dir"),
)


def _is_config_value(value):
    return not isinstance(
        value, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)
    )


def _load_json_file_lists(cfg):
    json_files = {}
    for names_attr, root_attr in JSON_LIST_ARGS:
        names = getattr(cfg, names_attr, None)
        root = getattr(cfg, root_attr, None)
        if not names or not root:
            continue
        for name in names:
            if ".json" in name and name not in json_files:
                with open(os.path.join(root, name)) as f:
                    json_files[name] = json.load(f)
    return json_files


def save_input_params(cfg, dir, filename="config.json"):
    """
    Save the full configuration to a JSON file in the experiment directory
    (snapshot directory for training, evaluation directory for evaluation),
    including the parsed contents of all referenced .json file lists.

    Parameters:
    cfg (module): The configuration module containing the parameters.
    dir (str): Directory in which the config file is saved.
    filename (str): The name of the config file to save.
    """
    config = {
        key: value
        for key, value in vars(cfg).items()
        if not key.startswith("_") and _is_config_value(value)
    }

    json_files = _load_json_file_lists(cfg)
    if json_files:
        config["json_files"] = json_files

    config_file = os.path.join(dir, filename)
    with open(config_file, "w") as f:
        json.dump(config, f, indent=4, default=str)
