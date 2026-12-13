#!/usr/bin/env python3
"""Delete all files with "nnfill" in their name (the nearest-neighbour-filled
copies of the 2 deg products, *_2deg_nnfill.nc). They are derived files:
the experiment generator re-creates them with the cdo commands it writes to
input/levante/make_native_inputs_<experiment>.sh when they are missing.

Dry run by default -- prints the matches, deletes nothing. --yes deletes.

    python3 notebooks/delete_nnfill_files.py                          # dry run on cerra_data
    python3 notebooks/delete_nnfill_files.py /path/to/dir --yes      # delete under a directory
    python3 notebooks/delete_nnfill_files.py --pattern nn_fill      # custom substring
"""
import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", nargs="?", default="/work/uo1075/u244085/cerra_data",
                    help="directory to search recursively (default: the CERRA data root)")
    ap.add_argument("--pattern", default="nnfill",
                    help="substring of the file name to match (default: nnfill)")
    ap.add_argument("--yes", action="store_true", help="actually delete (default: dry run)")
    args = ap.parse_args()

    if not os.path.isdir(args.directory):
        sys.exit(f"not a directory: {args.directory}")
    matches = sorted(
        os.path.join(root, f)
        for root, _dirs, files in os.walk(args.directory)
        for f in files if args.pattern in f
    )
    if not matches:
        print(f"no files with '{args.pattern}' in the name under {args.directory}")
        return
    print(f"{len(matches)} file(s) with '{args.pattern}' in the name under {args.directory}:")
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
