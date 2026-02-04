#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Serves as the main."""

import argparse
import sys
import traceback
import logging
from time import perf_counter

import numpy as np

from milo import containers
from milo import electronic_structure_program_handler as esph
from milo import energy_biasing as fep
from milo import energy_calculator
from milo import enumerations as en
from milo import force_propagation_handler as fph
from milo import output_handler as out
from milo import solvent_packing_handler as sph
from milo import thermostats as tc
from milo import velocity_sampling
from milo.input_parsing import input_parser
from milo.program_state import ProgramState
from milo.spin_mixing import calculate_multistate_forces


def main(argv=None):
    """Run Milo."""
    parser = argparse.ArgumentParser(
        description="run MD simulations with Milo",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "input",
        nargs="?",
        default=sys.stdin,
        type=argparse.FileType('r'),
        help="a Milo input file (default: read standard input)",
    )
        
    parser.add_argument(
        "-e", "--executable",
        required=False,
        dest="executable",
        default=None,
        help="path to QM executable for running jobs",
    )

    parser.add_argument(
        "-v", "--version",
        dest="print_version",
        action="store_true",
        default=False,
        help="print milo version and exit",
    )

    parser.add_argument(
        "-d", "--debug",
        dest="debug",
        default=False,
        action="store_true",
        help="possibly print additional info to help debug issues",
    )

    args = parser.parse_args(argv)

    if args.print_version:
        from milo import __version__
        print(__version__)
        sys.exit(0)

    log = logging.getLogger()
    try:

        out.print_header()

        ps = ProgramState()

        printLevel = logging.INFO
        if args.debug:
            printLevel = logging.DEBUG
        input_parser.parse_input(args.input, ps, printLevel=printLevel)

        if args.input is not sys.stdin:
            args.input.close()

        ps.executable = args.executable
        program_handler = esph.get_program_handler(
            ps,
            nonadiabatic=ps.spinmixmethod == en.SpinMixMethod.FSSH,
            spinorbit=ps.intersystem_crossing,
        )
        if (
            ps.spinmixmethod in [en.SpinMixMethod.FSSH, en.SpinMixMethod.CFSSH]
            and ps.rho is not None
            and np.sum(ps.rho) == 0
        ):
            ps.rho[ps.initial_electronic_state][ps.initial_electronic_state] = 1
            ps.state_coefficients[ps.initial_electronic_state] = 1
        thermostat = tc.get_thermostat(ps)
        propagation_handler = fph.get_propagation_handler(ps)
        sample_bias = fep.get_sample_bias(ps)

        if ps.solvents_to_pack:
            print("packing solvents")
            solvent_packer = sph.get_program_handler(ps)
            solvent_packer.generate_packed_structure(ps)
            ps.solvents_to_pack = False
            print("done packing")

        ps.set_partitions()
        if ps.frozen and ps.constraints and thermostat:
            error_msg = ""
            for constraint in ps.constraints:
                for frozen_group in ps.frozen:
                    for ndx in ps.molecule_groups[frozen_group]:
                        if ndx == constraint.atom:
                            error_msg += "atom %i is both frozen and constrained\n" % (ndx + 1)
                            error_msg += "remove it from one of these groups to ensure\n"
                            error_msg += "the thermostat is applied correctly\n"
            if error_msg:
                raise RuntimeError(error_msg)

        if ps.api_id is en.API.AARONTOOLS:
            ps.setup_theory()
        if ps.api_id is en.API.MILO:
            ps.setup_milo()
        
        out.print_setup_summary(ps)

        if not ps.velocities:
            ps.velocities.append(containers.Velocities())
            while len(ps.velocities[-1]) < ps.number_atoms:
                ps.velocities[-1].append(
                    0, 0, 0, en.VelocityUnit.METER_PER_SEC)
        ps.velocities[-1] += velocity_sampling.translations.sample(ps)
        ps.velocities[-1] += velocity_sampling.rotations.sample(ps)
        ps.velocities[-1] += velocity_sampling.vibrations.sample(ps)
        print("### Velocity Initialization Summary")
        out.print_velocities(ps)
        energy_calculator.calculate_kinetic_energies(ps)
        out.print_energy_summary(ps)
        print()

        time = round(ps.current_step * ps.step_size.as_femtosecond(), 10)
        log.info(f"### Step {ps.current_step}: {time} fs ".ljust(66, '-'))
        out.print_structure(ps)
        if ps.boundary_side_length is not None:
            out.print_boundary_crossers(ps)

        while not end_conditions_met(ps):
            iteration_start = perf_counter()
            forces_start = perf_counter()
            if ps.spinmixmethod == en.SpinMixMethod.NONE:
                program_handler.generate_forces(ps)
            
            elif ps.spinmixmethod == en.SpinMixMethod.SINGLE_FLIP:
                ps.state_energies.append(dict())
                ps.state_forces.append(dict())
                if ps.spin_has_flipped and not ps.continue_excited_calculation_post_flip:
                    program_handler.generate_forces(ps, state=1)
                else:
                    for i in range(0, 2):
                        program_handler.generate_forces(ps, state=i)
                calculate_multistate_forces(ps)
                    
            elif ps.spinmixmethod == en.SpinMixMethod.NSSMM:
                ps.state_energies.append(dict())
                ps.state_forces.append(dict())
                n_states = len(ps.state_multiplicities)
                for i in range(0, n_states):
                    program_handler.generate_forces(ps, state=i)
                calculate_multistate_forces(ps)
            
            elif ps.spinmixmethod == en.SpinMixMethod.CFSSH:
                ps.state_energies.append(dict())
                ps.state_forces.append(dict())
                n_states = len(ps.state_multiplicities)
                for i in range(0, n_states):
                    program_handler.generate_forces(ps, state=i)
                calculate_multistate_forces(ps)
            
            elif ps.spinmixmethod == en.SpinMixMethod.FSSH:
                program_handler.generate_forces(ps)
            
            else:
                raise NotImplementedError
            forces_stop = perf_counter()
            log.info("computing forces took %.2fs" % (forces_stop - forces_start))
            if sample_bias:
                sample_bias.adjust_forces(ps)
            propagation_handler.run_next_step(ps, thermostat)
            energy_calculator.calculate_kinetic_energies(ps)

            out.print_forces(ps)
            if sample_bias:
                out.print_bias_forces(ps)
            out.print_accelerations(ps)
            out.print_velocities(ps)
            out.print_energy_summary(ps)
            if sample_bias:
                out.print_bias_summary(ps, sample_bias)
            if ps.spinmixmethod != en.SpinMixMethod.NONE:
                out.print_spinmix_stuff(ps)
            if (
                ps.spinmixmethod == en.SpinMixMethod.FSSH or
                ps.spinmixmethod == en.SpinMixMethod.CFSSH
            ):
                out.print_fewest_switches_stuff(ps)
            if ps.print_info:
                out.print_extra_info(ps)
                ps.other_info = dict()
            print(flush=True)

            ps.current_step += 1
            time = round(ps.current_step * ps.step_size.as_femtosecond(), 10)
            log.info(f"### Step {ps.current_step}: {time} fs ".ljust(66, '-'))
            out.print_structure(ps)
            if ps.boundary_side_length is not None:
                out.print_boundary_crossers(ps)

            iteration_stop = perf_counter()
            log.info("\niteration took %.2fs\n\n" % (iteration_stop - iteration_start))
            ps.first_step = False

            # delete some data we don't need anymore
            # these are split up because sometimes we don't calculate
            # some of them (e.g. steepest descent doesn't calculate velocities)
            if len(ps.structures) > 5:
                del ps.structures[0]
            if len(ps.velocities) > 5:
                del ps.velocities[0]
            if len(ps.accelerations) > 5:
                del ps.accelerations[0]
            if len(ps.forces) > 5:
                del ps.forces[0]

        out.write_xyz_file(ps)
        out.print_footer()

    except Exception as e:
        log.info("\n\n")
        log.info("Oh no! It looks like there was an error! Error message:")
        log.info(e)
        log.info("\n\nPython error details:")
        log.info(traceback.format_exc())
        raise


def end_conditions_met(ps: ProgramState):
    """Check conditions to see if the program should abort."""
    # Step count conditions
    log = logging.getLogger()
    if (ps.max_steps is not None
            and ps.current_step >= ps.max_steps):
        return True
    coords = ps.structures[-1].as_angstrom()
    for (coord, conditional, limit) in ps.end_conditions:
        log.debug(str(coord.bonds))
        current_value = coord.value(coords)
        log.debug("%f %f %s" % (current_value, limit, conditional))
        if conditional == "<=":
            if current_value <= limit:
                return True
        elif conditional == "<":
            if current_value < limit:
                return True
        elif conditional == ">=":
            if current_value >= limit:
                return True
        elif conditional == ">":
            if current_value > limit:
                return True
    return False


if __name__ == "__main__":
    main()
