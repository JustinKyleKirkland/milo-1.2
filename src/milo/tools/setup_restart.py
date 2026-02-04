#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create input files to continue job from last completed step."""

import argparse
import os
import sys
import logging

import numpy as np

from milo import enumerations as en
from milo import containers
from milo import output_handler as out
from milo.input_parsing import input_parser
from milo.input_parsing import job_parameters
from milo.program_state import ProgramState
from milo import scientific_constants as sc

from AaronTools.utils.utils import glob_files, get_outfile, get_filename

from cProfile import Profile


def main():
    """Parse old Milo output and print to new Milo input to continue MD."""
    parser = argparse.ArgumentParser(
        description="Make a Milo input file to restart a "
        "job from the last completed step.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        'job_to_restart',
        nargs='*',
        type=str,
        default=[sys.stdin],
        help="Milo output file. <stdin> by default.",
    )
    parser.add_argument(
        '-o', '--output',
        dest="new_input_file",
        type=str,
        default=False,
        help="New Milo input file. <stdout> by default.\n" + \
        "$INFILE will be replaced with the name of the input file\n"
        "$INDIR will be replaced with the directory of the input file\n" + \
        "$i will be replaced with the step number",
    )
    parser.add_argument(
        "-n", "--restart-every",
        type=int,
        dest="restart_stride",
        default=-1,
        help="make a new restart file for every N iterations\ninstead of just the last iteration",
    )
    parser.add_argument(
        "-s", "--specific-steps",
        dest="restart_steps",
        default="",
        help="comma-separated list of steps to write a restart file"
    )
    args = parser.parse_args()

    # profile = Profile()
    # profile.enable()

    restart_steps = []
    if args.restart_steps:
        restart_steps = [int(x) for x in args.restart_steps.split(",")]

    for job in glob_files(args.job_to_restart):
        ps = ProgramState()
        theory_setup = False

        if os.path.isfile(job):
            f = open(job, "r")
        else:
            f = job

        # Get ### Input File section from output file
        in_input_section = False
        old_input = list()
        line = f.readline()
        while line:
            if "### Input File" in line:
                in_input_section = True
            elif in_input_section:
                if "### Job Summary" in line:
                    break
                old_input.append(line)
            
            line = f.readline()
        log = logging.getLogger()
        log.setLevel(logging.INFO)
        log.debug("old input:")
        log.debug("\n".join(old_input))

        # Parse the old input into program state, w/o printing input_parser output
        input_parser.parse_input(old_input, ps, printLevel=logging.WARNING)

    

        # Get random seed
        while line:
            if "random_seed" in line:
                ps.random.reset_seed(int(line.split()[1]))
                break

            line = f.readline()

        # Get correct number of atoms and set up molecule groups
        atom_index = ps.number_atoms
        group_index = len(ps.molecule_groups)
        for solvent, number in ps.solvents_to_pack:
            ps.atoms += number * ps.solvent_structure_inputs[solvent].atoms
        for name, number in ps.solvents_to_pack:
            for _ in range(number):
                molecule_group = list()
                for _ in range(len(ps.solvent_structure_inputs[name])):
                    molecule_group.append(atom_index)
                    atom_index += 1
                ps.molecule_groups.append(molecule_group)
                ps.molecule_group_names[group_index] = name
                group_index += 1

        # Set all sampled velocities to none
        ps.translations = en.Partition.NONE
        ps.rotations = en.Partition.NONE
        ps.vibrations = en.Partition.NONE
        ps.set_partitions()

        # Pull coordinates, velocities, and accelerations
        coordinates = containers.Positions()
        velocities = containers.Velocities()
        accelerations = containers.Accelerations()
        coord_array = None
        prev_vel_array = None
        vel_array = None
        acc_array = None
        prev_coord_array = None
        state_densities = None
        state_coefficients = None
        write_this_step = False
        while line:
            if "###" in line and "Step" in line:
                ps.current_step = int(line.split(":")[0].split()[-1])
                write_this_step = False
                if args.restart_stride > 0 and ps.current_step % args.restart_stride == 0:
                    write_this_step = True
                elif restart_steps and ps.current_step in restart_steps:
                    write_this_step = True
            if "Coordinates (angstrom):" in line:
                prev_coord_array = coord_array
                coord_array = ""
                for ndx in range(ps.number_atoms):
                    line = f.readline()
                    coord_array += line

                if not theory_setup and ps.api_id is en.API.AARONTOOLS:
                    coord_array = [float(x) for i, x in enumerate(coord_array.split()) if i % 4 != 0]
                    coord_array = np.reshape(
                        coord_array,
                        (ps.number_atoms, 3)
                    )
                    coordinates = containers.Positions.from_numpy(
                        coord_array, en.DistanceUnit.ANGSTROM
                    )
                    ps.structures = [coordinates]
                    ps.setup_theory()
                    theory_setup = True
                
                if (
                    vel_array is not None and
                    acc_array is not None and
                    write_this_step
                ):
                    coord_array = [float(x) for i, x in enumerate(coord_array.split()) if i % 4 != 0]
                    coord_array = np.reshape(
                        coord_array,
                        (ps.number_atoms, 3)
                    )
                    coordinates = containers.Positions.from_numpy(
                        coord_array, en.DistanceUnit.ANGSTROM
                    )
                    if prev_coord_array is not None:
                        if not isinstance(prev_coord_array, np.ndarray):
                            prev_coord_array = [float(x) for i, x in enumerate(prev_coord_array.split()) if i % 4 != 0]
                            prev_coord_array = np.reshape(
                                prev_coord_array,
                                (ps.number_atoms, 3)
                            )
                        prev_coordinates = containers.Positions.from_numpy(
                            prev_coord_array, en.DistanceUnit.ANGSTROM
                        )
                        ps.structures = [prev_coordinates, coordinates]
                    else:
                        ps.structures = [coordinates]
                    vel_array = [float(x) for i, x in enumerate(vel_array.split()) if i % 4 != 0]
                    vel_array = np.reshape(
                        vel_array,
                        (ps.number_atoms, 3)
                    )
                    velocities = containers.Velocities.from_numpy(
                        vel_array, en.VelocityUnit.METER_PER_SEC
                    )
                    ps.velocities = [velocities]
                    if prev_vel_array:
                        prev_vel_array = [float(x) for i, x in enumerate(prev_vel_array.split()) if i % 4 != 0]
                        prev_vel_array = np.reshape(
                            prev_vel_array,
                            (ps.number_atoms, 3)
                        )
                        prev_velocities = containers.Velocities.from_numpy(
                            prev_vel_array, en.VelocityUnit.METER_PER_SEC
                        )
                        ps.velocities = [prev_velocities, velocities]
                        
                    acc_array = [float(x) for i, x in enumerate(acc_array.split()) if i % 4 != 0]
                    acc_array = np.reshape(
                        acc_array,
                        (ps.number_atoms, 3)
                    )
                    accelerations = containers.Accelerations.from_numpy(
                        acc_array, en.AccelerationUnit.METER_PER_SEC_SQRD
                    )
                    ps.accelerations = [accelerations]
                    restart_file = args.new_input_file
                    if isinstance(restart_file, str):
                        restart_file = get_outfile(
                            restart_file,
                            INFILE=get_filename(job, include_parent_dir="$INDIR" not in restart_file),
                            INDIR=os.path.dirname(job),
                            i=str(int(ps.current_step)),
                        )
                    
                    if state_densities is not None:
                        ps.rho = np.fromstring(
                            "\n".join(state_densities),
                            dtype=np.cdouble,
                            count=len(state_densities) ** 2
                        )
                        ps.rho = np.reshape(ps.rho, (len(state_densities), len(state_densities)))

                    if state_coefficients is not None:
                        ps.state_coefficients = [complex(x) for x in state_coefficients.split()]
                    
                    write_restart_input(
                        ps,
                        restart_file,
                        job,
                        old_input,
                    )
            if "Velocities (meter/second):" in line:
                prev_vel_array = vel_array
                vel_array = ""
                for ndx in range(ps.number_atoms):
                    line = f.readline()
                    vel_array += line

            if "Accelerations (meter/second^2):" in line:
                acc_array = ""
                for ndx in range(ps.number_atoms):
                    line = f.readline()
                    acc_array += line
           
            if "State Densities" in line:
                line = f.readline()
                state_densities = []
                while "===" not in line:
                    state_densities.append(line.strip())
                    line = f.readline()

            if "Energy bias potentials" in line:
                # first line is a header, skip
                line = f.readline()
                line = f.readline()
                ps.gaussian_biases = []
                while line.strip():
                    ps.gaussian_biases.append([float(x) for x in line.split()[::2]])
                    line = f.readline()
                
            if "State Coefficients" in line:
                line = f.readline()
                state_coefficients = []
                while "===" not in line:
                    state_coefficients.append(line.strip())
                    line = f.readline()
 
            if "accepting hop" in line:
                ps.current_electronic_state = int(line.split()[-1])

            if "Boundary Reflection:" in line:
                line = f.readline()
                if (
                    ps.boundary_shape == en.BoundaryShape.SPHERE or
                    ps.boundary_shape == en.BoundaryShape.ELLIPSOID
                ): 
                    continue
                    ps.outside_boundary_flags = len(ps.molecule_groups) * [False]
                if ps.boundary_shape == en.BoundaryShape.CYLINDER:
                    ps.outside_boundary_flags = len(ps.molecule_groups) * [False, False]
                else:
                    ps.outside_boundary_flags = \
                        [[False] * 6] * len(ps.molecule_groups)
                while line:
                    if "Forces (newton):" in line:
                        break
                    if not line.strip():
                        break
                    elif "No molecule crossed the boundary." in line:
                        break
                    elif ps.boundary_shape == en.BoundaryShape.SPHERE:
                        try:
                            ps.outside_boundary_flags[int(line.split()[2]) - 1] = True
                        except IndexError:
                            log.debug(line.strip())
                    else:
                       job_parameters.JobParameters.restart_boundary_crosser(
                            line.split()[0] + line.split()[2], ps)

                    line = f.readline()

            line = f.readline()

        f.close()

        log.debug(args.new_input_file)

        log.debug("%s %s" % (args.restart_steps == "", args.restart_stride == -1))

        if args.restart_steps == "" and args.restart_stride == -1:
            restart_file = args.new_input_file
            if isinstance(restart_file, str):
                restart_file = get_outfile(
                    restart_file,
                    INFILE=get_filename(job, include_parent_dir="$INDIR" not in restart_file),
                    INDIR=os.path.dirname(job),
                    i="final",
                )
            log.debug(restart_file)
            try:
                coord_array = [float(x) for i, x in enumerate(coord_array.split()) if i % 4 != 0]
                coord_array = np.reshape(
                    coord_array,
                    (ps.number_atoms, 3)
                )
            except AttributeError:
                pass
            coordinates = containers.Positions.from_numpy(
                coord_array, en.DistanceUnit.ANGSTROM
            )
            if prev_coord_array is not None:
                prev_coord_array = [float(x) for i, x in enumerate(prev_coord_array.split()) if i % 4 != 0]
                prev_coord_array = np.reshape(
                    prev_coord_array,
                    (ps.number_atoms, 3)
                )
                prev_coordinates = containers.Positions.from_numpy(
                    prev_coord_array, en.DistanceUnit.ANGSTROM
                )
                ps.structures = [prev_coordinates, coordinates]
            else:
                ps.structures = [coordinates]
            
            if vel_array:
                vel_array = [float(x) for i, x in enumerate(vel_array.split()) if i % 4 != 0]
                vel_array = np.reshape(
                    vel_array,
                    (ps.number_atoms, 3)
                )
                velocities = containers.Velocities.from_numpy(
                    vel_array, en.VelocityUnit.METER_PER_SEC
                )
                ps.velocities = [velocities]
                if prev_vel_array:
                    prev_vel_array = [float(x) for i, x in enumerate(prev_vel_array.split()) if i % 4 != 0]
                    prev_vel_array = np.reshape(
                        prev_vel_array,
                        (ps.number_atoms, 3)
                    )
                    prev_velocities = containers.Velocities.from_numpy(
                        prev_vel_array, en.VelocityUnit.METER_PER_SEC
                    )
                    ps.velocities = [prev_velocities, velocities]
                    
            
            if acc_array:
                acc_array = [float(x) for i, x in enumerate(acc_array.split()) if i % 4 != 0]
                acc_array = np.reshape(
                    acc_array,
                    (ps.number_atoms, 3)
                )
                accelerations = containers.Accelerations.from_numpy(
                    acc_array, en.AccelerationUnit.METER_PER_SEC_SQRD
                )
                ps.accelerations = [accelerations]
            
                if state_densities is not None:
                    ps.rho = [complex(x) for r in state_densities for x in r.split()]
                    ps.rho = np.reshape(ps.rho, (len(state_densities), len(state_densities)))

                if state_coefficients is not None:
                    ps.state_coefficients = [complex(x.split()[1]) for x in state_coefficients]

            write_restart_input(ps, restart_file, job, old_input)

    # profile.disable()
    # profile.print_stats()

def write_restart_input(ps, new_input_file, comment, old_input):
    if new_input_file:
        print("writing to", new_input_file)
    if len(ps.structures) > 1:
       ps.solvents_to_pack = list()
    # Output new input files
    output = sys.stdout
    if isinstance(new_input_file, str):
        dirname = os.path.dirname(new_input_file)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        output = open(new_input_file, "w")
    output.write("$comment\n")
    output.write("  Restart from last completed step of %s\n" % comment)
    output.write("$end\n")

    output.write("$job\n")
    out.print_parameters(ps, header=False, stream=output)
    output.write("$end\n\n")

    if ps.api_id is en.API.AARONTOOLS:
        output.write("$theory\n")
        out.print_theory(ps.theory, header=False, stream=output)
        output.write("$end\n\n")
        out.print_other_theory_sections(ps.theory, stream=output)
        if len(ps.state_theory) > 1:
            for state, theory in ps.state_theory.items():
                for attr in ps.theory.__dict__:
                    if attr in ["multiplicity", "charge"]:
                        continue
                    try:
                        if getattr(ps.theory, attr) != getattr(theory, attr):
                            break
                    except AttributeError:
                        break
                else:
                    continue
                output.write("\n$theory\n")
                output.write("  state               %i\n" % state)
                out.print_theory(theory, header=False, stream=output)
                output.write("$end\n\n")
    
    elif ps.api_id is en.API.ASE:
        output.write("$ase\n")
        out.print_ase_settings(ps, header=False, stream=output)
        output.write("$end\n\n")
   
    elif ps.api_id is en.API.MILO:
        if ps.gaussian_template:
            out.write("$gaussian_template\n")
            out.write("".join(ps.gaussian_template))
            out.write("$end\n\n")

        if ps.bagel_template:
            out.write("$bagel_template\n")
            out.write("".join(ps.bagel_template))
            out.write("$end\n\n")

        if ps.gaussian_footer:
            out.write("$gaussian_footer\n")
            out.write(ps.gaussian_footer)
            out.write("$end\n\n")

    output.write("$molecule\n")
    if ps.api_id is en.API.AARONTOOLS and hasattr(ps.theory.charge, "__iter__"):
        output.write("%i %i\n" % (ps.theory.charge[0], ps.theory.multiplicity[0]))
    else:
        output.write("%i %i\n" % (ps.charge, ps.multiplicity))
    out.print_structure(ps, header=False, stream=output, step=-1)
    output.write("$end\n\n")

    output.write("$molecule_groups\n")
    out.print_molecule_groups(ps, header=False, stream=output)
    output.write("$end\n\n")

    for group, charges in ps.molecule_group_charges.items():
        if group:
            output.write("$solvent_atom_charges\n")
            output.write(group + "\n")
        else:
            output.write("$atom_charges\n")

        output.write("\n".join(["%8.5f" % q for q in charges]))
        output.write("\n$end\n\n")
    
    for group, atom_types in ps.molecule_group_types.items():
        if group:
            output.write("$solvent_atom_types\n")
            output.write(group + "\n")
        else:
            output.write("$atom_types\n")

        output.write("\n".join(atom_types))
        output.write("\n$end\n\n")

    output.write("$isotope\n")
    out.print_atomic_mass_data(ps, header=False, stream=output)
    output.write("$end\n\n")

    if len(ps.structures) > 1:
        output.write("$previous_structure\n")
        out.print_structure(ps, header=False, step=-2, stream=output)
        output.write("$end\n\n")

    output.write("$velocities\n")
    out.print_velocities(ps, header=False, stream=output)
    output.write("$end\n\n")

    if len(ps.velocities) > 1:
        output.write("$previous_velocities\n")
        out.print_velocities(ps, header=False, stream=output, step=-2)
        output.write("$end\n\n")

    if ps.accelerations:
        output.write("$accelerations\n")
        out.print_accelerations(ps, header=False, stream=output)
        output.write("$end\n\n")
   
    if ps.gaussian_biases:
        output.write("$metadynamics_potentials\n")
        for center, height, width in ps.gaussian_biases:
            output.write("%.5f %.5f %.5f\n" % (center, height, width))
        output.write("$end\n\n")

    if (
        ps.spinmixmethod == en.SpinMixMethod.FSSH or
        ps.spinmixmethod == en.SpinMixMethod.CFSSH
    ):
        out.write("\n")
        out.print_fewest_switches_stuff(ps, use_input_style=True, stream=output)
        out.write("\n")

    i = 0
    while i < len(old_input):
        line = old_input[i]
        if (
            line.strip().startswith("$frequency_data") or
            line.strip().startswith("$solvent_frequency_data")
        ):
            output.write(line)
            while not line.strip().startswith("$end"):
                i += 1
                line = old_input[i]
                output.write(line)

        i += 1

if __name__ == "__main__":
    main()

