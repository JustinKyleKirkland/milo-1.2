#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Creates a .xyz file for each .out file in the current directory."""

import argparse
import os
import re

from AaronTools.utils.utils import (
    get_filename,
    get_outfile,
)

# from cProfile import Profile


def main():
    """."""
    parser = argparse.ArgumentParser(
        description="Make .xyz files from Milo output files",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("-c", "--comment", action="store_true",
                        help="Include comment with step number and time.")
    parser.add_argument('out_files', nargs='*',
                        help="Milo output file(s). All .out files in current "
                        "directory by default.")
    parser.add_argument(
        "-s", "--skip",
        dest="skip",
        type=int,
        default=1,
        help="skip steps",
    )
    parser.add_argument("-o", "--output",
        dest="output_name",
        default="$INFILE.xyz",
        help="output file name\n" + \
        "$INFILE will be replaced with the name of the input file\n" + \
        "$INDIR will be replaced with the name of the input file's directory\n" + \
        "Default: $INFILE.xyz"
    )
    parser.add_argument(
        "-a", "--append",
        dest="append",
        action="store_true",
        default=False,
        help="append structures to existing output file\n" + \
        "Default: overwrite file if it exists"
    )

    args = parser.parse_args()

    # profile = Profile()
    # profile.enable()

    if not args.out_files:
        out_files = [f for f in os.listdir('.') if os.path.isfile(f)
                     and f.endswith('.out')]
    else:
        out_files = args.out_files

    for out_file in out_files:
        step = 0
        n_lines = None
        with open(out_file, mode="r") as out_reader:
            final_xyz_lines = list()
            current_xyz = list()
            comment = ""

            for line in out_reader:
                if "###" in line and "Step" in line:
                    comment = " ".join(line.split()[1:-1])
                    step += 1
                if "Coordinates (angstrom):" in line:
                    for line in out_reader:
                        if not line.strip():
                            break
                        if any(stop_phrase in line for stop_phrase in [":", "Normal termination.", "took", "#", "task"]):
                            break
                        current_xyz.append(line.strip())
                    if step % args.skip != 0:
                        current_xyz = list()
                        continue
                    if n_lines is None:
                        n_lines = len(current_xyz)
                    if len(current_xyz) != n_lines:
                        continue
                    final_xyz_lines.append(str(len(current_xyz)))
                    if args.comment:
                        final_xyz_lines.append(comment)
                    else:
                        final_xyz_lines.append("")
                    final_xyz_lines.extend(current_xyz)
                    current_xyz = list()

        output_name = get_outfile(
            args.output_name,
            INFILE=get_filename(out_file, include_parent_dir=False),
            INDIR=os.path.dirname(out_file),
        )

        mode = "w"
        if args.append:
            mode = "a"
        with open(output_name, mode=mode) as xyz_writer:
            xyz_writer.write("\n".join(final_xyz_lines))
            xyz_writer.write("\n")

        # profile.disable()
        # profile.print_stats()


if __name__ == "__main__":
    main()
