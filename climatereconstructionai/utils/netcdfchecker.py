import logging

import numpy as np
import xarray as xr
import xesmf as xe

from .. import config as cfg


def reformat_dataset(ds1, ds2, data_type, format_name=None):
    if cfg.dataset_name is not None:
        import xesmf as xe

        if not format_name:
            ds2[data_type] = ds2[data_type].transpose(*cfg.dataset_format["dimensions"])
        else:
            ds2[data_type] = ds2[data_type].transpose(
                *cfg.get_format(format_name)["dimensions"]
            )

        regrid = False
        for i in range(2):
            coordinate = cfg.dataset_format["dimensions"][i + 1]
            if not ds1[coordinate].equals(ds2[coordinate]):
                regrid = True

        if regrid:
            ds2 = xe.Regridder(ds2, ds1, "nearest_s2d")(ds2, keep_attrs=True)
            del ds2.attrs["regrid_method"]

    return ds2


def _file_format(ds, data_type):
    """Format a file is checked against: --lowres-dataset-name if the file's
    grid spacing matches it (and not the main format's), else --dataset-name.
    Lets coarse native inputs keep their grid in mixed-resolution runs."""
    low = getattr(cfg, "lowres_dataset_format", None)
    main = cfg.dataset_format
    if not low:
        return main
    try:
        steps = []
        for i in range(2):
            coord = low["axes"][i + 1]
            vals = ds[data_type][coord].values
            if vals.size < 2:
                return main
            steps.append(abs(float(vals[1] - vals[0])))
    except (KeyError, IndexError, TypeError):
        return main

    def same(fmt):
        return all(abs(steps[i] - abs(float(fmt["step"][i]))) < 1e-6 for i in range(2))
    return low if same(low) and not same(main) else main


def dataset_formatter(ds, data_type, basename):
    # Check and format dataset to match the targeted dataset format. Squeeze first in case of empty dimensions
    ds[data_type] = ds[data_type].squeeze()
    if data_type not in list(ds.keys()):
        raise ValueError(
            "Variable name '{}' not found in {}.".format(data_type, basename)
        )

    if cfg.dataset_name is not None:
        fmt = _file_format(ds, data_type)

        ds_dims = list(ds[data_type].dims)
        ndims = len(fmt["dimensions"])

        if ndims != len(ds_dims):
            raise ValueError(
                "Inconsistent number of dimensions in {}.\nThe number of dimensions should be: {}. "
                "Instead, the shape is {}".format(
                    basename, ndims, ds[data_type].shape
                )
            )

        for i in range(ndims):
            if fmt["dimensions"][i] != ds_dims[i]:
                raise ValueError(
                    "Inconsistent dimensions in {}."
                    "\nThe input file should contain: {}. {} is not {}".format(
                        basename,
                        fmt["dimensions"],
                        ds_dims[i],
                        fmt["dimensions"][i],
                    )
                )

        ds[data_type] = ds[data_type].transpose(*fmt["axes"])

        step = []
        regrid = False
        for i in range(2):
            coordinate = fmt["axes"][i + 1]

            step.append(np.unique(np.round(np.gradient(ds[data_type][coordinate].values), 10)))
            if len(step[i]) != 1:
                raise ValueError(
                    "The {} grid is not uniform in {}.".format(coordinate, basename)
                )

            extent = fmt["grid"][i][1] - fmt["grid"][i][0]
            diff = abs(
                ds[data_type][coordinate].values[-1]
                - ds[data_type][coordinate].values[0]
                + step[i]
                - extent
            )
            if diff > 1e-2:
                print(
                    ds[data_type][coordinate].values[-1],
                    ds[data_type][coordinate].values[0],
                    step[i],
                    extent,
                    diff,
                )
                raise ValueError(
                    "Incorrect {} extent in {}.\nThe extent should be: {}.".format(
                        coordinate, basename, extent
                    )
                )

            if step[i] != fmt["step"][i]:
                step[i] = fmt["step"][i]
                logging.warning(
                    "The {} step does not match the targeted dataset in {}.".format(
                        coordinate, basename
                    )
                )
                regrid = True

        if regrid:
            logging.warning(
                "The spatial coordinates have been interpolated using nearest_s2d in {}.".format(
                    basename
                )
            )
            grid = xr.Dataset(
                {
                    fmt["axes"][1]: (
                        [fmt["axes"][1]],
                        xe.util._grid_1d(*fmt["grid"][0][:2], step[0])[
                            0
                        ],
                    ),
                    fmt["axes"][2]: (
                        [fmt["axes"][2]],
                        xe.util._grid_1d(*fmt["grid"][1][:2], step[1])[
                            0
                        ],
                    ),
                }
            )
            ds = xe.Regridder(ds, grid, "nearest_s2d")(ds, keep_attrs=True)

        if ds[data_type].dtype != "float32":
            # --dtype-warnings: all = warn per file (default), large = only
            # when the loaded variable is big, none = silent; the conversion
            # itself always happens
            mode = getattr(cfg, "dtype_warnings", "all")
            if mode == "large":
                size_mb = float(ds[data_type].nbytes) / 1e6
                if size_mb < float(getattr(cfg, "dtype_warning_min_mb", 100.0)):
                    mode = "none"
            if mode != "none":
                logging.warning(
                    "Incorrect data type for {}.\nData type has been converted to float32.".format(
                        basename
                    )
                )
            ds[data_type] = ds[data_type].astype(dtype=np.float32)

    return ds
