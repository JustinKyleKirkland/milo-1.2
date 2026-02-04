#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create an input file with opposite phase for each output file in the directory.

This script will create and input file (.in) and a SLURM submission script
(.sh) for each .out file in the directory this script is called from. The input
files will have opposite phase, meaning they will have push_apart instead of
bring_together or bring_together instead of push_apart. This is only helpful
for trajectories that are initiated from a transition state. This only works if
the .out files had phase specified as push_apart or bring_together, not as
random.

You can use command line options to determine max_steps for the input file and
memory, number of CPUs, and time limit for the submission script.
"""

import argparse
import os


def main():
    """Serve as main."""
    parser = argparse.ArgumentParser(description="Make Milo input files "
                                     "with opposite phase from .out files.\n")
    parser.add_argument("-s", "--max_steps", default=None,
                        help="The maximum number of trajectory steps. Either "
                        "an integer or 'no_limit'. Default: leave the same as"
                        "the .out file.")
    parser.add_argument('out_files', nargs='*',
                        help="Milo output file(s). All .out files in current "
                        "directory by default.")
    args = parser.parse_args()

    if not args.out_files:
        out_files = [f for f in os.listdir('.') if os.path.isfile(f)
                     and f.endswith('.out')]
    else:
        out_files = args.out_files

    for out_file in out_files:
        with open(out_file, mode="r") as out_reader:
            input = list()
            random_seed = None
            job_name = out_file.replace(".out", "") + "_bwd"

            in_input_section = False
            for line in out_reader:
                if "### Input File ----------------------------------" in line:
                    in_input_section = True
                elif "### Job Summary" in line:
                    in_input_section = False
                elif in_input_section:
                    input.append(line)
                elif "random_seed" in line:
                    random_seed = line.split()[1]
                    break

            make_input_file(job_name, input, random_seed, args.max_steps)


def make_input_file(job_name, old_input, random_seed, max_steps):
    """Make an input file that matches, but with phase switched."""
    new_input = list()

    in_job_section = False
    random_seed_set = False
    for line in old_input:
        if "$job" in line.casefold():
            in_job_section = True
        elif in_job_section and "$end" in line.casefold():
            in_job_section = False
            if not random_seed_set:
                new_input.append(f"  random_seed                      "
                                 f"{random_seed}\n")
                random_seed_set = True
        elif in_job_section and "random_seed" in line.casefold():
            line = f"  random_seed                      {random_seed}\n"
            random_seed_set = True
        elif (in_job_section and max_steps is not None
              and "max_steps" in line.casefold()):
            line = f"    max_steps               {max_steps}\n"
        elif in_job_section and "phase" in line.casefold():
            if "bring_together" in line.casefold():
                line = line.casefold().replace("bring_together", "push_apart")
            elif "push_apart" in line.casefold():
                line = line.casefold().replace("push_apart", "bring_together")
        new_input.append(line)

    with open(job_name + ".in", "w") as file:
        for line in new_input:
            file.write(line)


if __name__ == "__main__":
    main()
