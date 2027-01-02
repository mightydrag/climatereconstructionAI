"""Auto-configured PP diagnostics: pass only --vars and --period.

Resolves all file paths from climatereconstructionai/variables.py and the
standard directory layout of the MPI-GE QDM pipeline (qdm-mpige.sh), then runs
the perfect-prognosis diagnostics of climatereconstructionai/pp_diagnostics.py
and produces evaluation plots of the QDM effect (raw vs corrected vs reference).

Usage
-----
  python -m climatereconstructionai.pp_diagnostics_auto \
      --vars t2m,tp,t850,rh700,u500,q850,z500 \
      --period 1985-2014 \
      --out-dir pp_diagnostics_output

Directory layout (defaults match qdm-mpige.sh on Levante; override with
--era5-root/--mpi-root/--qdm-root or the ERA5_ROOT/MPI_ROOT/QDM_ROOT env vars):

  ERA5 reference : {era5_root}/{evar}/era5_{prefix}_{evar}[_lev{L}]_{year}_{tag}_{reg}_2deg.nc
  Raw MPI        : {mpi_root}/{key}/{key}_day_{model}_historical_{member}_{years}.nc
  QDM-corrected  : {qdm_root}/{key}/{key}_day_{model}_historical_{member}_{years}_qdm.nc

For CERRA-trained variables the ERA5 reference product is taken from
ERA5_TWINS of variables.py; for ERA5-trained variables (q850, q500, ssrd, ...)
from era5_ref(). The variable name inside the MPI files is the CERRA short
name; inside the ERA5 files it is the ERA5 name (e.g. t850 -> t at 850 hPa).

Outputs (into --out-dir):
  pp_diagnostics.csv       one row per variable/member/dataset (raw, qdm)
  pp_coverage.nc           per-cell range-coverage maps (--maps)
  qdm_effect.pdf           multi-page PDF with the QDM effect plots:
                             page 1  metric comparison (rel_bias, var_ratio,
                                     ks_d, ks_p, coverage) raw vs qdm per var
                             page 2  category summary: surface vs upper-air
                             page 3+ per-variable PDF/CDF and Q-Q plots
  qdm_effect.png           metric comparison overview figure

Example
-------
  python -m climatereconstructionai.pp_diagnostics_auto \
      --vars t2m,tp,mslp,t850,rh850,u850,v850,t700,rh700,u700,v700,t500,rh500,u500,v500,q850,q700,q500,z850,z700,z500 \
      --period 1985-2014 --reg ger --out-dir pp_diag_1985-2014
"""

import argparse
import csv
import os
import sys

import numpy as np

from . import variables as vartab
from .pp_diagnostics import (
    CSV_FIELDS,
    PP_REFERENCE,
    category_summary,
    diagnose_variable,
    print_category_summary,
    print_summary,
    write_csv,
    write_maps,
)
from .quantile_mapping.ensemble import (
    DEFAULT_MEMBER_REGEX,
    expand,
    open_members,
    open_var,
    parse_years,
    to_datetime_index,
)

DEFAULT_WORK = "/work/uo1075/u244085"
DEFAULT_MODEL = "MPI-ESM1-2-LR"


# --------------------------------------------------------- path resolution ---
def resolve_variable(key, era5_root, mpi_root, qdm_root, reg, model):
    """Resolve all file patterns and variable names for one variables.py key.

    Returns a dict with ref_pat/ref_var/mod_pat/mod_var/qdm_pat, or None when
    the key has no MPI source or no ERA5 reference."""
    entry = vartab.VARIABLES.get(key)
    if entry is None:
        print("  WARNING: unknown variable key {!r}, skipped".format(key))
        return None
    if not entry.get("mpi"):
        print("  WARNING: {} has no MPI source, skipped".format(key))
        return None
    short = entry["short"]

    mod_pat = "{root}/{key}/{key}_day_{model}_historical_*.nc".format(
        root=mpi_root, key=key, model=model)
    qdm_pat = "{root}/{key}/{key}_day_{model}_historical_*_qdm.nc".format(
        root=qdm_root, key=key, model=model)

    era5_src = vartab.era5_source(key)
    if era5_src is not None:
        ref_var, ref_pat = vartab.era5_ref(key, era5_root, reg)
    else:
        twin = vartab.ERA5_TWINS.get(key)
        if twin is None:
            print("  WARNING: {} has no ERA5 reference product, skipped".format(key))
            return None
        evar = twin["var"]
        level = twin.get("level")
        tag = twin.get("tag", "remapcon")
        prefix = twin.get("prefix", "dm")
        lev = "_lev{}".format(level * 100) if level else ""
        ref_pat = ("{root}/{evar}/era5_{prefix}_{evar}{lev}"
                   "_[12][0-9][0-9][0-9]_{tag}_{reg}_2deg.nc").format(
                       root=era5_root, evar=evar, prefix=prefix, lev=lev,
                       tag=tag, reg=reg)
        ref_var = evar

    return {
        "key": key,
        "short": short,
        "ref_pat": ref_pat,
        "ref_var": ref_var,
        "mod_pat": mod_pat,
        "mod_var": short,
        "qdm_pat": qdm_pat,
    }


def resolve_all(var_keys, era5_root, mpi_root, qdm_root, reg, model):
    """Resolve all requested keys; returns {key: resolve_variable(...) dict}."""
    out = {}
    for key in var_keys:
        key = key.strip()
        if not key:
            continue
        r = resolve_variable(key, era5_root, mpi_root, qdm_root, reg, model)
        if r is not None:
            out[key] = r
    return out


# ------------------------------------------------------------- diagnostics ---
def _common_time(ref, members):
    common = to_datetime_index(ref)
    for da in members.values():
        common = common.intersection(to_datetime_index(da))
    if len(common) == 0:
        raise RuntimeError("No common time steps of reference and members")
    return common


def run_one(resolved, years, time_floor, member_regex, ks_max_points):
    """Run the diagnostics for one resolved variable.

    Returns (rows, maps, fields) where fields holds the raw/qdm/ref arrays
    for plotting: {dataset: {member: (time, lat, lon) array}} plus 'ref'."""
    key = resolved["key"]
    print("=== {} (ref var: {}, mod var: {}) ===".format(
        key, resolved["ref_var"], resolved["mod_var"]))

    ref = open_var(expand(resolved["ref_pat"], resolved["ref_var"], key),
                   resolved["ref_var"], years, time_floor)
    if ref.ndim != 3 or ref.dims[0] != "time":
        raise ValueError("reference must be (time, lat, lon), got {}".format(ref.dims))

    raw = open_members(resolved["mod_pat"], resolved["mod_var"], member_regex,
                       years, time_floor, key)
    if not raw:
        print("  WARNING: no raw MPI files found, skipped")
        return [], {}, None

    qdm = None
    try:
        qdm = open_members(resolved["qdm_pat"], resolved["mod_var"], member_regex,
                           years, time_floor, key)
        missing = sorted(set(raw) - set(qdm))
        if missing:
            print("  WARNING: no QDM files for member(s) {}".format(", ".join(missing)))
        qdm = {k: v for k, v in qdm.items() if k in raw}
        if not qdm:
            qdm = None
    except FileNotFoundError:
        print("  (no QDM-corrected files found; raw only)")

    common = _common_time(ref, raw)
    for da in ([*raw.values()] + ([*qdm.values()] if qdm else [])):
        if da.shape[1:] != ref.shape[1:]:
            raise ValueError("grid {} != reference grid {}: regrid first".format(
                da.shape[1:], ref.shape[1:]))
    print("  {} members x {} common steps ({} .. {})".format(
        len(raw), len(common), common[0].date(), common[-1].date()))

    ref_v = ref.sel(time=common).values.astype(np.float64)
    raw_v = {m: da.sel(time=common).values.astype(np.float64)
             for m, da in raw.items()}
    qdm_v = ({m: da.sel(time=common).values.astype(np.float64)
              for m, da in qdm.items()} if qdm else None)

    rows = diagnose_variable(key, ref_v, raw_v, qdm_v,
                             ks_max_points=ks_max_points)

    maps = {}
    from .pp_diagnostics import range_coverage_per_cell
    cov_raw = {m: range_coverage_per_cell(ref_v, x) for m, x in raw_v.items()}
    maps[key] = {"raw": cov_raw}
    if qdm_v:
        maps[key]["qdm"] = {m: range_coverage_per_cell(ref_v, x)
                            for m, x in qdm_v.items()}

    fields = {"ref": ref_v, "raw": raw_v, "qdm": qdm_v}
    return rows, maps, fields


# ------------------------------------------------------------------ plots ---
def plot_qdm_effect(all_fields, rows, out_pdf, out_png, category_summary_data):
    """Multi-page PDF + overview PNG of the QDM effect.

    Page 1: metric comparison raw vs qdm (grouped bars per variable).
    Page 2: category summary (surface vs upper-air levels).
    Page 3+: per-variable PDF/CDF and Q-Q plots (raw vs qdm vs ref).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    metrics = ["rel_bias", "var_ratio", "ks_d", "ks_p", "coverage"]
    metric_labels = ["|rel. bias|", "var ratio", "KS D", "KS p", "coverage"]
    ideal = [0.0, 1.0, 0.0, 1.0, 1.0]

    vars_list = sorted({r["var"] for r in rows})
    if not vars_list:
        print("no rows to plot")
        return

    # ---- overview PNG + PDF page 1: metric comparison ----
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4.5))
    if len(metrics) == 1:
        axes = [axes]
    x = np.arange(len(vars_list))
    width = 0.35
    for ax, metric, label, ideal_val in zip(axes, metrics, metric_labels, ideal):
        raw_vals, qdm_vals = [], []
        for v in vars_list:
            r_raw = [r[metric] for r in rows if r["var"] == v and r["dataset"] == "raw"]
            r_qdm = [r[metric] for r in rows if r["var"] == v and r["dataset"] == "qdm"]
            if metric == "rel_bias":
                raw_vals.append(abs(float(np.nanmean(r_raw))) if r_raw else np.nan)
                qdm_vals.append(abs(float(np.nanmean(r_qdm))) if r_qdm else np.nan)
            else:
                raw_vals.append(float(np.nanmean(r_raw)) if r_raw else np.nan)
                qdm_vals.append(float(np.nanmean(r_qdm)) if r_qdm else np.nan)
        ax.bar(x - width / 2, raw_vals, width, label="raw", color="tab:red", alpha=0.8)
        ax.bar(x + width / 2, qdm_vals, width, label="qdm", color="tab:blue", alpha=0.8)
        ax.axhline(ideal_val, color="k", linestyle="--", linewidth=1, label="ideal")
        ax.set_xticks(x)
        ax.set_xticklabels(vars_list, rotation=45, ha="right", fontsize=8)
        ax.set_title(label)
        ax.legend(fontsize=7)
    fig.suptitle("QDM effect: raw vs corrected MPI-GE against ERA5")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=150)
    print("wrote {}".format(out_png))

    pdf = PdfPages(out_pdf)
    pdf.savefig(fig)
    plt.close(fig)

    # ---- PDF page 2: category summary ----
    if category_summary_data:
        cats = sorted(category_summary_data, key=lambda c: (c != "surface", c))
        fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4.5))
        if len(metrics) == 1:
            axes = [axes]
        x = np.arange(len(cats))
        for ax, metric, label, ideal_val in zip(axes, metrics, metric_labels, ideal):
            raw_vals, qdm_vals = [], []
            for c in cats:
                e_raw = category_summary_data[c].get("raw", {})
                e_qdm = category_summary_data[c].get("qdm", {})
                rv = e_raw.get(metric, np.nan)
                qv = e_qdm.get(metric, np.nan)
                if metric == "rel_bias":
                    raw_vals.append(abs(rv) if np.isfinite(rv) else np.nan)
                    qdm_vals.append(abs(qv) if np.isfinite(qv) else np.nan)
                else:
                    raw_vals.append(rv)
                    qdm_vals.append(qv)
            ax.bar(x - width / 2, raw_vals, width, label="raw", color="tab:red", alpha=0.8)
            ax.bar(x + width / 2, qdm_vals, width, label="qdm", color="tab:blue", alpha=0.8)
            ax.axhline(ideal_val, color="k", linestyle="--", linewidth=1)
            ax.set_xticks(x)
            ax.set_xticklabels(cats, rotation=45, ha="right", fontsize=8)
            ax.set_title(label)
            ax.legend(fontsize=7)
        fig.suptitle("Category summary: surface vs upper-air (member+variable means)")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        pdf.savefig(fig)
        plt.close(fig)

    # ---- PDF page 3+: per-variable PDF/CDF and Q-Q ----
    for key in vars_list:
        fields = all_fields.get(key)
        if fields is None:
            continue
        ref_v = fields["ref"].ravel()
        ref_v = ref_v[np.isfinite(ref_v)]
        raw_members = fields.get("raw") or {}
        qdm_members = fields.get("qdm") or {}

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

        # PDF/CDF
        ax = axes[0]
        ax.hist(ref_v, bins=100, density=True, histtype="step", linewidth=1.5,
                color="k", label="ERA5 ref")
        for m, arr in sorted(raw_members.items()):
            v = arr.ravel()
            v = v[np.isfinite(v)]
            ax.hist(v, bins=100, density=True, histtype="step", linewidth=0.8,
                    color="tab:red", alpha=0.5,
                    label="raw" if m == sorted(raw_members)[0] else None)
        for m, arr in sorted(qdm_members.items()):
            v = arr.ravel()
            v = v[np.isfinite(v)]
            ax.hist(v, bins=100, density=True, histtype="step", linewidth=0.8,
                    color="tab:blue", alpha=0.5,
                    label="qdm" if m == sorted(qdm_members)[0] else None)
        ax.set_title("{}: value distribution".format(key))
        ax.legend(fontsize=8)

        # CDF
        ax = axes[1]
        for arr, color, label in ((ref_v, "k", "ERA5 ref"),):
            s = np.sort(arr)
            ax.plot(s, np.linspace(0, 1, len(s)), color=color, linewidth=1.5, label=label)
        for m, arr in sorted(raw_members.items()):
            v = np.sort(arr.ravel()[np.isfinite(arr.ravel())])
            ax.plot(v, np.linspace(0, 1, len(v)), color="tab:red", linewidth=0.6, alpha=0.5)
        for m, arr in sorted(qdm_members.items()):
            v = np.sort(arr.ravel()[np.isfinite(arr.ravel())])
            ax.plot(v, np.linspace(0, 1, len(v)), color="tab:blue", linewidth=0.6, alpha=0.5)
        ax.plot([], [], color="tab:red", label="raw members")
        ax.plot([], [], color="tab:blue", label="qdm members")
        ax.set_title("{}: CDF".format(key))
        ax.legend(fontsize=8)

        # Q-Q plot (member-mean vs ref)
        ax = axes[2]
        qs = np.linspace(0, 100, 101)
        ref_q = np.percentile(ref_v, qs)
        if raw_members:
            raw_mean = np.nanmean([a.ravel() for a in raw_members.values()], axis=0)
            raw_mean = raw_mean[np.isfinite(raw_mean)]
            raw_q = np.percentile(raw_mean, qs)
            ax.plot(ref_q, raw_q, "r.", markersize=3, label="raw")
        if qdm_members:
            qdm_mean = np.nanmean([a.ravel() for a in qdm_members.values()], axis=0)
            qdm_mean = qdm_mean[np.isfinite(qdm_mean)]
            qdm_q = np.percentile(qdm_mean, qs)
            ax.plot(ref_q, qdm_q, "b.", markersize=3, label="qdm")
        lim = [min(ref_q), max(ref_q)]
        ax.plot(lim, lim, "k--", linewidth=1)
        ax.set_xlabel("ERA5 ref quantile")
        ax.set_ylabel("MPI quantile")
        ax.set_title("{}: Q-Q (member mean)".format(key))
        ax.legend(fontsize=8)

        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    pdf.close()
    print("wrote {}".format(out_pdf))


# -------------------------------------------------------------------- main ---
def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m climatereconstructionai.pp_diagnostics_auto",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vars", required=True,
                   help="comma-separated variables.py keys, e.g. "
                        "t2m,tp,t850,rh700,u500,q850,z500")
    p.add_argument("--period", required=True, help="calibration period YYYY-YYYY")
    p.add_argument("--era5-root", default=os.environ.get("ERA5_ROOT", DEFAULT_WORK + "/era5_data"),
                   help="ERA5 2deg product root (env ERA5_ROOT)")
    p.add_argument("--mpi-root", default=os.environ.get("MPI_ROOT", DEFAULT_WORK + "/mpige_2deg"),
                   help="raw preprocessed MPI root (env MPI_ROOT)")
    p.add_argument("--qdm-root", default=os.environ.get("QDM_ROOT", DEFAULT_WORK + "/mpige_2deg_qdm"),
                   help="QDM-corrected MPI root (env QDM_ROOT)")
    p.add_argument("--reg", default=os.environ.get("REG", "ger"),
                   help="region of the 2deg files (env REG, default: ger)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="CMIP6 model name")
    p.add_argument("--time-floor", default="D", help="floor time stamps (default: D)")
    p.add_argument("--member-regex", default=DEFAULT_MEMBER_REGEX)
    p.add_argument("--ks-max-points", type=int, default=200000,
                   help="subsample size for the KS test (0 = all)")
    p.add_argument("--out-dir", default="pp_diagnostics_output",
                   help="output directory (default: pp_diagnostics_output)")
    p.add_argument("--maps", action="store_true",
                   help="also write per-cell range-coverage maps to NetCDF")
    p.add_argument("--no-plots", action="store_true", help="skip the QDM effect plots")
    args = p.parse_args(argv)
    args.ks_max_points = args.ks_max_points or None
    args.time_floor = args.time_floor or None

    os.makedirs(args.out_dir, exist_ok=True)
    years = parse_years(args.period)
    var_keys = [k.strip() for k in args.vars.split(",") if k.strip()]

    print("resolving paths for: {}".format(", ".join(var_keys)))
    print("  ERA5 root : {}".format(args.era5_root))
    print("  MPI root  : {}".format(args.mpi_root))
    print("  QDM root  : {}".format(args.qdm_root))
    print("  region    : {}".format(args.reg))
    resolved = resolve_all(var_keys, args.era5_root, args.mpi_root,
                           args.qdm_root, args.reg, args.model)
    if not resolved:
        print("ERROR: no variables could be resolved", file=sys.stderr)
        return 1

    all_rows, all_maps, all_fields = [], {}, {}
    for key, r in resolved.items():
        try:
            rows, maps, fields = run_one(r, years, args.time_floor,
                                         args.member_regex, args.ks_max_points)
            all_rows += rows
            all_maps.update(maps)
            if fields is not None:
                all_fields[key] = fields
        except FileNotFoundError as exc:
            print("  WARNING: {} skipped: {}".format(key, exc))
        except Exception as exc:
            print("  ERROR in {}: {}".format(key, exc), file=sys.stderr)

    if not all_rows:
        print("ERROR: no diagnostic rows produced", file=sys.stderr)
        return 1

    csv_path = os.path.join(args.out_dir, "pp_diagnostics.csv")
    write_csv(all_rows, csv_path)
    print("wrote {} ({} rows)".format(csv_path, len(all_rows)))

    if args.maps and all_maps:
        maps_path = os.path.join(args.out_dir, "pp_coverage.nc")
        write_maps(all_maps, maps_path)
        print("wrote {}".format(maps_path))

    print_summary(all_rows)
    print_category_summary(all_rows)

    if not args.no_plots:
        cat_summary = category_summary(all_rows)
        plot_qdm_effect(
            all_fields, all_rows,
            out_pdf=os.path.join(args.out_dir, "qdm_effect.pdf"),
            out_png=os.path.join(args.out_dir, "qdm_effect.png"),
            category_summary_data=cat_summary,
        )

    print("\nreference: " + PP_REFERENCE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
