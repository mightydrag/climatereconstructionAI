#!/usr/bin/env python3
"""Delete all files with an nn-fill marker in their name (the
nearest-neighbour-filled copies of the 2 deg products: *_2deg_nnfill.nc, but
also nn_fill / "nn fill" spellings). They are derived files: the experiment
generator re-creates them with the cdo commands it writes to
input/levante/make_native_inputs_<experiment>.sh when they are missing.

Dry run by default -- prints the matches, deletes nothing. --yes deletes.

    python3 notebooks/delete_nnfill_files.py                          # dry run on cerra_data
    python3 notebooks/delete_nnfill_files.py /path/to/dir --yes      # delete under a directory
    python3 notebooks/delete_nnfill_files.py --pattern 2deg_nn      # custom literal substring
"""
import argparse
import os
import sys


def is_match(name, pattern):
    if pattern is not None:
        return pattern in name
    # default: nnfill in any spelling (nnfill, nn_fill, "nn fill", ...)
    return "nnfill" in name.replace(" ", "").replace("_", "")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", nargs="?", default="/work/uo1075/u244085/cerra_data",
                    help="directory to search recursively (default: the CERRA data root)")
    ap.add_argument("--pattern", default=None,
                    help="literal substring of the file name to match "
                         "(default: nnfill in any spelling: nnfill, nn_fill, 'nn fill')")
    ap.add_argument("--yes", action="store_true", help="actually delete (default: dry run)")
    args = ap.parse_args()

    if not os.path.isdir(args.directory):
        sys.exit(f"not a directory: {args.directory}")
    matches = sorted(
        os.path.join(root, f)
        for root, _dirs, files in os.walk(args.directory)
        for f in files if is_match(f, args.pattern)
    )
    what = f"'{args.pattern}'" if args.pattern else "an nn-fill marker (nnfill / nn_fill / 'nn fill')"
    if not matches:
        print(f"no files with {what} in the name under {args.directory}")
        return
    print(f"{len(matches)} file(s) with {what} in the name under {args.directory}:")
    for p in matches:
        print(f"  {p}")
    if not args.yes:
        print("\ndry run -- rerun with --yes to delete")
        return
    for p in matches:
        os.remove(p)
        print(f"deleted {p}")
    print(f"deleted {len(matches)} file(s)")


if __name__ == "__main__":
    main()
