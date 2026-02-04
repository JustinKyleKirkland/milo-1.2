#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""."""

from milo import enumerations as en
from milo import __version__


def print_header():
    """Print the output file header."""
    print("Thank you for using")
    print()
    print("               ___   ___   ___   ___       _______ ")
    print("              |   |_|   | |   | |   |     |       |")
    print("              |         | |   | |   |     |   _   |")
    print("              |         | |   | |   |     |  | |  |")
    print("              |  ||_||  | |   | |   |___  |  |_|  |")
    print("              |  |   |  | |   | |       | |       |")
    print("              |__|   |__| |___| |_______| |_______|")
    print()
    print("Milo is free software; you can redistribute it and/or modify it")
    print("under the terms of the GNU General Public License as published by")
    print("the Free Software Foundation, either version 3 of the License, or")
    print("(at your option) any later version.")
    print()
    print("Milo is distributed in the hope that it will be useful,")
    print("but WITHOUT ANY WARRANTY; without even the implied warranty of")
    print("MERCHNATABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the")
    print("GNU General Public License for more details.")
    print()
    print("You should have received a copy of the GNU General Public License")
    print("along with Milo. If not, see <http://www.gnu.org/licenses/>.")
    print()
    print("Copyright 2022 Brigham Young University")
    print()
    print("You are using Milo %s" % __version__)
    print()
    print("Authors:")
    print("Matthew S. Teynor, Nathan Wohlgemuth, Lily Carlson, Johnny Huang,")
    print("Samuel L. Pugh, Benjamin O. Grant, R. Spencer Hamilton, Ryan")
    print("Carlsen, Daniel H. Ess")
    print()
    print("Please cite Milo as:")
    print("Milo, Revision 1.1.0, M. S. Teynor, N. Wohlgemuth, L. Carlson,")
    print("J. Huang, S. L. Pugh, B. O. Grant, R. S. Hamilton, R. Carlsen,")
    print("D. H. Ess, Brigham Young University, Provo UT, 2022.")
    print()


def write(*msg, stream=None, end="\n", sep=" "):
    if stream is None:
        print(*msg, sep=sep, end=end)
    else:
        stream.write(" ".join(msg) + end)

def print_footer():
    """Print the closing message to the output file."""
    print()
    print()
    print("Normal termination.")
    print("Thank you for using Milo!")


def write_xyz_file(ps, file_name=None):
    """Write .xyz file."""
    if file_name is None:
        file_name = ps.job_name + ".xyz"
    with open(file_name, 'w') as file:
        first_step = ps.current_step - len(ps.structures) + 1
        for current_step, structure in enumerate(ps.structures,
                                                 start=first_step):
            file.write(f"{ps.number_atoms}\n")
            current_time = round(
                current_step * ps.step_size.as_femtosecond(), 10)
            file.write(f"Step {current_step}: {current_time} fs\n")
            for atom, (x, y, z) in zip(ps.atoms, structure.as_angstrom()):
                file.write(f"{atom.symbol:2} {x:15.6f} {y:15.6f} {z:15.6f}\n")


def print_structure(ps, header=True, step=-1, stream=None):
    """Print the last structure list in ps."""
    if header:
        write("  Coordinates (angstrom):", stream=stream)

    for atom, (x, y, z) in zip(ps.atoms, ps.structures[step].as_angstrom()):
        write(f"    {atom.symbol:2} {x:15.6f} {y:15.6f} {z:15.6f}", stream=stream)


def print_velocities(ps, header=True, stream=None, step=-1):
    """Print the last set of velocities in ps."""
    if header:
        write("  Velocities (meter/second):", stream=stream)

    for atom, (x, y, z) in zip(ps.atoms, ps.velocities[step].as_meter_per_sec()):
        write(f"    {atom.symbol:2} {x:15.6e} {y:15.6e} {z:15.6e}", stream=stream)


def print_accelerations(ps, header=True, stream=None, step=-1):
    """Print the last set of accelerations in ps."""
    if header:
        write("  Accelerations (meter/second^2):", stream=stream)

    for atom, (x, y, z) in zip(
            ps.atoms, ps.accelerations[step].as_meter_per_sec_sqrd()):
        write(f"    {atom.symbol:2} {x:15.6e} {y:15.6e} {z:15.6e}", stream=stream)


def print_forces(ps, header=True, stream=None):
    """Print the last set of forces in ps."""
    if header:
        write("  Forces (newton):", stream=stream)

    forces = ps.forces[-1]
    if ps.bias_forces:
        forces = forces - ps.bias_forces[-1]

    for atom, (x, y, z) in zip(ps.atoms, forces.as_newton()):
        write(f"    {atom.symbol:2} {x:15.6e} {y:15.6e} {z:15.6e}", stream=stream)


def print_bias_forces(ps, header=True, stream=None):
    """Print the last set of bias forces in ps."""
    if header:
        write("  Bias forces (newton):", stream=stream)

    for atom, (x, y, z) in zip(ps.atoms, ps.bias_forces[-1].as_newton()):
        write(f"    {atom.symbol:2} {x:15.6e} {y:15.6e} {z:15.6e}", stream=stream)

def print_bias_summary(ps, sample_bias, header=True, stream=None):
    """prints the values of collective variables"""
    if header:
        write("  Collective Variables (Angstrom)", stream=stream)

    for cv in sample_bias.collective_variable:
        value = cv.value(ps.structures[-1].as_angstrom())
        write(f"    {cv} {value:.6e}", stream=stream)


def print_energy_summary(ps):
    """."""
    print("  Energy Summary (kcal/mol):")

    try:
        tot_kin = ps.kinetic_energies[-1].as_kcal_per_mole()
        tot_trans = ps.translationl_energies[-1].as_kcal_per_mole()
        tot_rovib = tot_kin - tot_trans
        print(f"    Total Kinetic: {tot_kin:31.6f}")
        print(f"    Total Translational: {tot_trans:25.6f}")
        print(f"    Total Vibrational + Rotational: {tot_rovib:14.6f}")
    except IndexError:
        print("    Total Kinetic: N/A")

    if ps.solvent_kinetic_energies:
        solv_kin = ps.solvent_kinetic_energies[-1].as_kcal_per_mole()
        solv_trans = ps.solvent_translational_energies[-1].as_kcal_per_mole()
        solv_rovib = solv_kin - solv_trans

        solute_kin = tot_kin - solv_kin
        solute_trans = tot_trans - solv_trans
        solute_rovib = tot_rovib - solv_rovib

        print(f"    Solute Kinetic: {solute_kin:30.6f}")
        print(f"    Solute Translational: {solute_trans:24.6f}")
        print(f"    Solute Vibrational + Rotational: {solute_rovib:13.6f}")

        print(f"    Solvent Kinetic: {solv_kin:29.6f}")
        print(f"    Solvent Translational: {solv_trans:23.6f}")
        print(f"    Solvent Vibrational + Rotational: {solv_rovib:12.6f}")

    if ps.temperatures:
        temp = ps.temperatures[-1]
        print(f"    Temperature (K): %29.3f" % temp)

    if ps.bias_energies:
        pot_bias = ps.bias_energies[-1].as_kcal_per_mole()
        print(f"    Bias potential: {pot_bias:30.6f}")

    if ps.potential_energies:
        pot = ps.potential_energies[-1].as_kcal_per_mole()
        print(f"    Potential: {pot:35.6f}")
        print(f"    Potential + Total Kinetic: {pot + tot_kin:19.6f}")


def print_spinmix_stuff(ps, stream=None):
    if (
        ps.spinmixmethod == en.SpinMixMethod.NSSMM or
        ps.spinmixmethod == en.SpinMixMethod.SINGLE_FLIP
    ):
        write("  Mixed-State Summary", stream=stream)
        write("  |  state  | ratio |  mult.  |  E (kcal/mol)  |    S^2    |", stream=stream)
        write("  ==========================================================", stream=stream)
        for i in range(0, len(ps.state_multiplicities)):
            try:
                nrg = ps.state_energies[-1][i].as_kcal_per_mole()
            except KeyError:
                continue
            s2 = ps.state_S2s.get(i, "N/A")
            mult = ps.state_multiplicities[i]
            if ps.spinmixmethod == en.SpinMixMethod.NSSMM:
                coeff = ps.state_coefficients[-1][i]
            else:
                if ps.spin_has_flipped and i == 0:
                    coeff = 0.0
                elif ps.spin_has_flipped and i == 1:
                    coeff = 1.0
                elif not ps.spin_has_flipped and i == 0:
                    coeff = 1.0
                else:
                    coeff = 0.0
            if isinstance(s2, str):
                write("  |  %3i    | %5.3f |  %3i    | %15f |    N/A    |" % (i, coeff, mult, nrg), stream=stream)
            else:
                write("  |  %3i    | %5.3f |  %3i    | %15f |   %.3f   |" % (i, coeff, mult, nrg, s2), stream=stream)

def print_fewest_switches_stuff(ps, use_input_style=False, stream=None):
    if (
        ps.spinmixmethod == en.SpinMixMethod.FSSH or
        ps.spinmixmethod == en.SpinMixMethod.CFSSH
    ):
        if use_input_style:
            write("$rho", stream=stream)
        else:
            write("State Densities", stream=stream)
        
        for row in ps.rho:
            for item in row:
                num = " %11.5e%+11.5ej " % (item.real, item.imag)
                write(num, stream=stream, end="")
            write("", stream=stream)

        if use_input_style:
            write("$end", stream=stream)
        else:
            write("===============", stream=stream)

        if ps.electronic_propagation_type == "coefficient":
            if use_input_style:
                write("$state_coefficients", stream=stream)
            else:
                write("State Coefficients")
            for i, c in enumerate(ps.state_coefficients):
                write("%2i  %11.5e%+11.5ej" % (i, c.real, c.imag), stream=stream)
            if use_input_style:
                write("$end", stream=stream)
            else:
                write("===============", stream=stream)

    if ps.spinmixmethod == en.SpinMixMethod.FSSH:
        if ps.current_mo_coefficients is not None:
            with open("mo_coefficients.txt", "w") as f:
                write("$mo_coefficients", stream=f)
                write("%i %i" % (
                    len(ps.current_mo_coefficients),
                    len(ps.current_mo_coefficients[0])
                ), stream=f)
                for mo in ps.current_mo_coefficients:
                    for coeff in mo:
                        write(" %.5e " % coeff, stream=f, end="")
                    write("", stream=f)
                write("$end", stream=f)
            write("MO coefficients written to mo_coefficients.txt", stream=stream)

        if ps.current_ci_coefficients is not None:
            with open("ci_coefficients.txt", "w") as f:
                write("$ci_coefficients", stream=f)
                write("%i %i %i" % (
                    ps.number_of_electronic_states,
                    ps.number_of_alpha_occupied,
                    ps.number_of_alpha_virtual
                ),
                    stream=f
                )
                
                ps.current_ci_coefficients.tofile(f, sep=" ", format="%f")
                write("", stream=f)
                write("$end", stream=f)
            write("CI coefficients written to ci_coefficients.txt", stream=stream)

def print_extra_info(ps, stream=None):
    write("  Extra Data", stream=stream)
    # print stuff for different states
    if (
        ps.spinmixmethod == en.SpinMixMethod.SINGLE_FLIP or 
        ps.spinmixmethod == en.SpinMixMethod.NSSMM or
        ps.spinmixmethod == en.SpinMixMethod.CFSSH
    ):
        for key, state_dict in ps.other_info.items():
            for state in range(0, len(ps.state_multiplicities)):
                # in case something is there for one state and not another
                try:
                    value = state_dict[state]
                except KeyError:
                    continue

                write("state %i    %26s: " % (state, key), end="", stream=stream)
                if isinstance(value, str):
                    write(value, stream=stream)
                elif not hasattr(value, "__iter__"):
                    # things that are not strings or arrays
                    write(value, stream=stream)
                else:
                    write(", ".join([str(x) for x in value]), stream=stream)
            
        return
    
    # print stuff for methods when there's one job per iteration
    for key, value in ps.other_info.items():
        write("    %26s: " % key, end="", stream=stream)
        if isinstance(value, str):
            write(value, stream=stream)
        elif not hasattr(value, "__iter__"):
            # things that are not strings or arrays
            write(value, stream=stream)
        else:
            write(", ".join([str(x) for x in value]), stream=stream)

def print_boundary_crossers(ps, stream=None):
    """."""
    write("  Boundary Reflection:", stream=stream)
    if ps.boundary_shape == en.BoundaryShape.SPHERE:
        boundary_crosser = False
        for i, flag in enumerate(ps.outside_boundary_flags):
            if not flag:
                continue
            
            boundary_crosser = True
            atoms_output = ", ".join(
                str(j + 1) for j in ps.molecule_groups[i]
            )
            write("R: Group %i (Atoms: %s)" % (i + 1, atoms_output), stream=stream)

        if not boundary_crosser:
            write("    No molecule crossed the boundary.", stream=stream)
            

    elif ps.boundary_shape == en.BoundaryShape.CUBE:
        if any([
            flag for group in ps.outside_boundary_flags for flag in group
        ]):
            for i, flags in enumerate(ps.outside_boundary_flags):
                for flag, label in zip(
                    flags,
                    ["-x", "+x", "-y", "+y", "-z", "+z"]
                ):
                    if flag:
                        atoms_ouptut = ", ".join(str(j + 1) for j in
                                             ps.molecule_groups[i])
                        write(
                            f"    {label}: Group {i + 1} "
                            f"(Atoms: {atoms_ouptut})",
                            stream=stream
                        )
        else:
            write("    No molecule crossed the boundary.", stream=stream)

def print_parameters(ps, header=True, stream=None):
    """."""
    if header:
        write("### Job Summary ".ljust(66, '-'), stream=stream)

    def print_(parameter, option):
        write(f"  {parameter:32} {option}", stream=stream)

    if ps.api_id is en.API.MILO:
        print_("api", "milo")
    elif ps.api_id is en.API.AARONTOOLS:
        print_("api", "aarontools")
    elif ps.api_id is en.API.ASE:
        print_("api", "ase")
        

    if ps.job_type is en.JobType.TRAJECTORY:
        print_("job_type", "trajectory")
    elif ps.job_type is en.JobType.EQUILIBRATION:
        print_("job_type", "equilibration")

    if ps.program_id is en.ProgramID.GAUSSIAN:
        print_("program", "gaussian")
    elif ps.program_id is en.ProgramID.ORCA:
        print_("program", "orca")
    elif ps.program_id is en.ProgramID.PSI4:
        print_("program", "psi4")
    elif ps.program_id is en.ProgramID.QCHEM:
        print_("program", "qchem")
    elif ps.program_id is en.ProgramID.XTB:
        print_("program", "xtb")

    if ps.oniom_high:
        print_("oniom_high", ps.oniom_high)
    if ps.oniom_medium:
        print_("oniom_medium", ps.oniom_medium)
    if ps.oniom_low:
        print_("oniom_low", ps.oniom_low)
    # we prefer writing link_bonds because otherwise we would have
    # to parse the gaussian connectivity table when restarting a job
    # link atoms is probably more convenient when first starting
    # a trajectory, but due to structure changes during a trajectory
    # the program might not be able to correctly determine bonds
    # without parsing the connectivity table (which might not even
    # be available if doing QM/QM2 or QM/SQM)
    if ps.link_atoms:
        link_bonds = ""
        link_atoms = ps.geometry.find(ps.link_atoms)
        for atom in link_atoms:
            link_bonds += "%s,%s " % (atom.name, atom.link_info["connected"])
        print_("link_bonds", link_bonds)
    if ps.link_bonds:
        print_("link_bonds", ps.link_bonds)
    if ps.link_charges:
        charges = ""
        for (i, q) in ps.link_charges:
            charges += "%s %f " % (i, q)
        print_("link_charges", charges)
    if ps.link_types:
        types = ""
        for (i, t) in ps.link_types:
            types += "%s %s " % (i, t)
        print_("link_types", types)
    if ps.link_elements:
        eles = ""
        for (i, e) in ps.link_elements:
            eles += "%s %s " % (i, e)
        print_("link_elements", eles)

    if ps.propagation_algorithm is en.PropagationAlgorithm.VERLET:
        print_("integration_algorithm", "verlet")
    elif ps.propagation_algorithm is \
            en.PropagationAlgorithm.VELOCITY_VERLET:
        print_("integration_algorithm", "velocity_verlet")

    if ps.max_steps is None:
        print_("max_steps", "no_limit")
    else:
        print_("max_steps", ps.max_steps)

    print_("current_step", ps.current_step)

    print_("step_size", ps.step_size.as_femtosecond())

    if ps.boundary_side_length is None:
        print_("boundary_side_length", "no_boundary")
    else:
        print_("boundary_side_length", ps.boundary_side_length)
        if ps.boundary_shape == en.BoundaryShape.CUBE:
            print_("boundary_shape", "box")
        elif ps.boundary_shape == en.BoundaryShape.SPHERE:
            print_("boundary_shape", "sphere")
        elif ps.boundary_shape == en.BoundaryShape.ELLIPSOID:
            print_("boundary_shape", "ellipsoid")
        elif ps.boundary_shape == en.BoundaryShape.CYLINDER:
            print_("boundary_shape", "cylinder")
        elif ps.boundary_shape == en.BoundaryShape.RECTANGLE:
            print_("boundary_shape", "RECTANGLE")

    if ps.solvents_to_pack:
        for name, number in ps.solvents_to_pack:
            print_("explicit_solvent", f"{name} {number}")
        print_("packmol_tolerance", ps.packmol_tolerance)
    else:
        print_("explicit_solvent", "none")

    if ps.frozen:
        print_("frozen", _combine_consecutive_integers(
               x + 1 for x in ps.frozen))
    else:
        print_("frozen", "none")

    print_("temperature", ps.temperature)

    if ps.translations:
        print_("translations", _combine_consecutive_integers(
               x + 1 for x in ps.translations))
        print_("translational_energy_scalar", ps.translational_energy_scalar)
    else:
        print_("translations", "none")

    if ps.rotations:
        print_("rotations", _combine_consecutive_integers(
               x + 1 for x in ps.rotations))
        if ps.rotational_sampling is en.RotationalSampling.SYMMETRIC_TOP:
            print_("rotational_sampling", "symmetric_top")
        elif ps.rotational_sampling is en.RotationalSampling.EQUIPARTITION:
            print_("rotational_sampling", "equipartition")
        print_("rotational_energy_scalar", ps.rotational_energy_scalar)
    else:
        print_("rotations", "none")

    if ps.vibrations:
        print_("vibrations", _combine_consecutive_integers(
            x + 1 for x in ps.vibrations))
        print_("vibrational_energy_scalar", ps.vibrational_energy_scalar)
        if ps.phase_direction is en.PhaseDirection.BRING_TOGETHER:
            print_("phase",
                   f"bring_together {ps.phase[0] + 1} {ps.phase[1] + 1}")
        elif ps.phase_direction is en.PhaseDirection.PUSH_APART:
            print_("phase",
                   f"push_apart {ps.phase[0] + 1} {ps.phase[1] + 1}")
        elif ps.phase_direction is en.PhaseDirection.RANDOM:
            print_("phase", "random")
        for mode, direction in ps.fixed_mode_directions.items():
            print_("fixed_mode_direction", f"{mode + 1} {direction}")
        for mode, number in ps.fixed_vibrational_quanta.items():
            print_("fixed_vibrational_quanta", f"{mode + 1} {number}")
    else:
        print_("vibrations", "none")

    if ps.vibrational_sampling is en.VibrationalSampling.QUASICLASSICAL:
        print_("vibrational_sampling", "quasiclassical")
    elif ps.vibrational_sampling is en.VibrationalSampling.CLASSICAL:
        print_("vibrational_sampling", "classical")
    
    for group, flags in enumerate(ps.outside_boundary_flags):
        for flag, label in zip(flags, ["-x", "+x", "-y", "+y", "-z", "+z"]):
            if flag:
                print_("restart_boundary_crosser", f"{flag}:{group + 1}")

    if ps.thermostat_id is not en.ThermostatID.NONE:
        if ps.thermostat_id is en.ThermostatID.BERENDSEN:
            print_("thermostat", "berendsen")
        elif ps.thermostat_id is en.ThermostatID.STOCHASTIC:
            print_("thermostat", "stochastic")

        tau = ps.temperature_coupling_time.as_femtosecond()
        print_("temperature_coupling_time", "%.1f" % tau)
        n_tc = ps.temperature_coupling_frequency
        print_("temperature_coupling_frequency", "%i" % n_tc)
        ref_T = ps.reference_temperature
        print_("reference_temperature", "%.2f" % ref_T)

    if ps.processor_count is None:
        print_("processors", "not_specified")
    else:
        print_("processors", ps.processor_count)

    if ps.memory_amount is None:
        print_("memory", "not_specified")
    else:
        print_("memory", ps.memory_amount)

    print_("random_seed", ps.random.seed)

    for (coord, conditional, limit) in ps.end_conditions:
        print_("end_when", "%s %s %f" % (repr(coord), conditional, limit))

    if ps.sampling_bias_id is not en.SamplingBias.NONE:
        for var in ps.collective_variable:
            if var[0] == "bonds":
                out = "bonds"
                for bond, sign in zip(var[1], var[2]):
                    out += " %s %i,%i" % (
                        "+" if sign > 0 else "-1",
                        bond[0] + 1,
                        bond[1] + 1,
                    )
            elif var[0] == "centroid_distance":
                atoms1 = var[1]
                atoms2 = var[2]
                out = "centroid_distance "
                out += ",".join([str(i + 1) for i in atoms1])
                out += " - "
                out += ",".join([str(i + 1) for i in atoms2])
            print_("collective_variable", out)
        if ps.sampling_bias_id == en.SamplingBias.METADYNAMICS:
            print_("sampling_bias", "metadynamics")
            print_("gaussian_width", ps.gaussian_width)
            print_("gaussian_height", ps.gaussian_height.as_kcal_per_mole())
            print_("deposition_stride", ps.deposition_stride)
        elif ps.sampling_bias_id == en.SamplingBias.UMBRELLA:
            print_("sampling_bias", "umbrella")
            print_("umbrella_constants", ",".join(str(k) for k in ps.umbrella_constants))
            print_("umbrella_centers", ",".join(str(k) for k in ps.umbrella_centers))

    if ps.spinmixmethod not in [en.SpinMixMethod.NONE, en.SpinMixMethod.FSSH]:
        print_("state_multiplicities", " ".join([str(m) for m in ps.state_multiplicities]))
        print_("initial_electronic_state", str(ps.current_electronic_state))
        
        if ps.spinmixmethod in [en.SpinMixMethod.NSSMM, en.SpinMixMethod.CFSSH]:
            if ps.spinmixmethod == en.SpinMixMethod.CFSSH:
                print_("spin_mix", "constant-coupling-fssh")
            else:
                print_("spin_mix", "NSSMM")
            cplg = ""
            for i in range(0, len(ps.state_multiplicities)):
                for j in range(0, i):
                    cplg += "%i %i %f " % (i, j, ps.coupling_matrix[i][j])
            print_("state_coupling", cplg)
        
        elif ps.spinmixmethod == en.SpinMixMethod.SINGLE_FLIP:
            print_("continue_excited_calculation_post_flip", str(ps.continue_excited_calculation_post_flip))
            print_("flip_threshold", "%.5e" % ps.flip_threshold.as_hartree())

    elif ps.spinmixmethod == en.SpinMixMethod.FSSH:
        print_("spin_mix", "fewest-switches")
    
    if ps.spinmixmethod in [en.SpinMixMethod.FSSH, en.SpinMixMethod.CFSSH]:
        print_("decoherence_correction", str(ps.decoherence_correction))

    if ps.constraints:
        from AaronTools.internal_coordinates import CartesianCoordinate
        for con in ps.constraints:
            if isinstance(con, CartesianCoordinate):
                print_("constraint", "cartesian_coordinate %s" % str(con.atom + 1))

    if ps.print_info:
        print_("print_info", ",".join(ps.print_info))

    if header:
        write("", stream=stream)

def print_ase_settings(ps, header=True, stream=None):
    """print ASE-related settings"""
    if header:
        write("### ASE Settings ".ljust(66, '-'), stream=stream)

    def get_text_and_dtype(value):
        text = value
        dtype = type(value).__name__
        if any(isinstance(value, kind) for kind in [list, tuple]):
            dtype = "list(%s)" % type(value[0]).__name__
            text = "[%s]" % ",".join(str(x) for x in value)
        if dtype == "str":
            dtype = ""
            if " " in text:
                text = "\"" + value + "\""
        else:
            text = str(text)
        
        return text, dtype

    write("  %-32s   %s" % ("calculator", ps.ase_calculator), stream=stream)
    
    for setting in ps.ase_args:
        text, dtype = get_text_and_dtype(setting)
        write("  %-32s   %s %s" % ("calculator_positional", text, dtype), stream=stream)

    for kw, value in ps.ase_kwargs.items():
        text, dtype = get_text_and_dtype(value)
        write("  %-32s   %s %s %s" % ("calculator_keyword", kw, text, dtype), stream=stream)

    if ps.fairchem_mlip:
        write("  %-32s   %s" % ("fairchem_pretrained_mlip", ps.fairchem_mlip), stream=stream)

    for kw, value in ps.fairchem_kwargs.items():
        text, dtype = get_text_and_dtype(value)
        write("  %-32s   %s %s %s" % ("fairchem_keyword", kw, text, dtype), stream=stream)

def print_theory(theory, header=True, stream=None):
    """print AaronTools theory"""
    if header:
        write("### Level of Theory ".ljust(66, '-'), stream=stream)


    for layer in ["", "high_", "medium_", "low_"]:
        # method (e.g. B3LYP)
        layer_method = getattr(theory, "%smethod" % layer)
        if layer_method:
            write("  %-32s        %s" % ("%smethod" % layer, layer_method.name), stream=stream)

        layer_basis = getattr(theory, "%sbasis" % layer)
        # basis set and ECP
        if layer_basis:
            for attr in ["basis", "ecp"]:
                for basis in getattr(layer_basis, attr):
                    write("  %-32s        " % (layer + attr), end="", stream=stream)
                    if basis.elements:
                        write(" ".join(basis.elements), end=" ", stream=stream)
                    if basis.aux_type:
                        write("Aux %s" % basis.aux_type, end=" ", stream=stream)
                    write("%s" % basis.name, end="", stream=stream)
                    if basis.user_defined:
                        write(" %s" % basis.user_defined, end="", stream=stream)
                    write("", stream=stream)

        try:
            layer_route = theory.kwargs["%sroute" % layer]
            write("  %-32s        " % (layer + "route"), end="", stream=stream)
            for kw, options in layer_route.items():
                if kw.casefold() == "guess" and "read" in options:
                    continue
                if options:
                    write("%s=(" % kw, end="", stream=stream)
                    used_options = []
                    out = ""
                    for opt in options:
                        # don't want to accidentally put a repeat option
                        # for a route keyword
                        # we exclude scrf keywords from this check in case
                        # someone put a solvent, e.g. 1,1,1-trichloroethane
                        # in their route instead of the implicit_solvent keyword
                        # if they did that and we removed duplicates, we'd
                        # end up printing 1-trichloroethane instead
                        if (
                            opt.casefold() not in used_options or
                            kw.casefold() == "scrf"
                        ):
                            out += opt
                            out += ","
                            used_options.append(opt.casefold())
                    out = out.strip(",")
                    write(out, end="", stream=stream)
                    write(") ", end="", stream=stream)
                else:
                    write("%s " % kw, end = "", stream=stream)
            write("", stream=stream)
        except KeyError:
            pass

    # implicit solvent
    if theory.solvent:
        write(
            "  %-32s        %s %s" % (
                "implicit_solvent",
                theory.solvent.solvent_model,
                theory.solvent.solvent,
            ),
            stream=stream
        )

    # dispersion
    if theory.empirical_dispersion:
        write("  %-32s        %s" % ("empirical_dispersion", theory.empirical_dispersion.name), stream=stream)

    # grid
    if theory.grid:
        write("  %-32s        %s" % ("grid", theory.grid.name), stream=stream)

    try:
        mm_params = theory.kwargs["mm_parameters"]
        write("  %-32s        %s" % ("mm_parameters", " ".join(mm_params)), stream=stream)
    except KeyError:
        pass

    try:
        simple = theory.kwargs["simple"]
        write("  %-32s        %s" % ("simple", " ".join(simple)), stream=stream)
    except KeyError:
        pass

    try:
        blocks = theory.kwargs["blocks"]
        for block, settings in blocks.items():
            if not isinstance(settings, str):
                for setting in settings:
                    write("  %-32s     %-10s   %s" % ("blocks", block, setting), stream=stream)
            else: 
                write("  %-32s     %-10s   %s" % ("blocks", block, settings), stream=stream)
    except KeyError:
        pass


def print_other_theory_sections(theory, ignore=None, stream=None):
    if ignore is None or "end_of_file" not in ignore:
        try:
            eof = theory.kwargs["end_of_file"]
            write("$end_of_file", stream=stream)
            write("\n".join(eof), stream=stream)
            write("$end", stream=stream)
            write(stream=stream)
        except KeyError:
            pass

    
    if ignore is None or "connectivity" not in ignore:
        try:
            connect = theory.kwargs["connectivity"]
            write("$connectivity", stream=stream)
            write("\n".join(connect), stream=stream)
            write("$end", stream=stream)
            write(stream=stream)
        except KeyError:
            pass


def print_atomic_mass_data(ps, header=True, stream=None):
    """."""
    if header:
        write("### Isotope Data (amu) ".ljust(66, '-'), stream=stream)

    for i, atom_ in enumerate(ps.atoms, start=1):
        write(f"  {i:<4} {atom_.mass:11.5f}", stream=stream)

    if header:
        write(stream=None)


def print_molecule_groups(ps, header=True, stream=None):
    """."""
    if header:
        print("### Molecule Groups ".ljust(66, '-'))

    for index, group in enumerate(ps.molecule_groups):
        line = ["  "]
        if index in ps.molecule_group_names:
            line.append(ps.molecule_group_names[index])
            line.append(": ")
        if not group:
            line.append("none")
        else:
            line.append(_combine_consecutive_integers(x + 1 for x in group))
        write("".join(line), stream=stream)

    if header:
        write(stream=stream)


def print_frequency_data(ps, stream=None):
    """Print frequency data from program state."""
    for frequency, reduced_mass, force_constant, mode_displacement in zip(
            ps.frequencies.as_recip_cm(),
            ps.reduced_masses.as_amu(),
            ps.force_constants.as_millidyne_per_angstrom(),
            ps.mode_displacements):
        write(
            f"  {frequency:10.4f} {reduced_mass:7.4f} {force_constant:7.4f}",
            end="",
            stream=stream
        )
        for x, y, z in mode_displacement:
            write(f"  {x:8.5f} {y:8.5f} {z:8.5f}", end="", stream=stream)
        write(stream=stream)


def print_filename_comment(job, stream=None):
    """Print comment with file name and date."""
    from datetime import datetime
    import os
    import sys

    comment = list()
    if input != sys.stdin:
        comment.append(os.path.basename(job.name))
    else:
        try:
            name = os.readlink('/proc/self/fd/0').split('/')[-1].split('.')[0]
            comment.append(name)
        except FileNotFoundError:
            comment.append("<stdin>")
    comment.append(datetime.now().strftime(" (%d-%b-%Y at %X)"))
    write("".join(comment), stream=stream)


def print_setup_summary(ps, stream=None):
    """."""
    print_parameters(ps, stream=stream)
    print_atomic_mass_data(ps, stream=stream)
    print_molecule_groups(ps, stream=stream)


def _combine_consecutive_integers(nums, sep=" "):
    """Return string of combined ints, with 1 2 3 replaced with 1-3."""
    from itertools import groupby
    from operator import itemgetter

    output = list()
    for k, g in groupby(enumerate(sorted(nums)), lambda ix: ix[0] - ix[1]):
        grouped = list(map(itemgetter(1), g))
        if len(grouped) == 1:
            output.append(str(grouped[0]))
        else:
            output.append(str(grouped[0]) + "-" + str(grouped[-1]))
    return sep.join(output)
