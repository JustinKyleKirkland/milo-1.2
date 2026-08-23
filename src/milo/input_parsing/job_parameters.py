#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Define JobParameters class for input parsing."""

from copy import deepcopy
import re

import numpy as np

from milo import containers
from milo import enumerations as en
from milo.exceptions import InputError

# these options can be repeated
_repeatable_parameters = set()
def can_be_repeated(f):
    """
    decorator for options that can be repeated
    this must go before the staticmethod decorator
    """
    _repeatable_parameters.add(f.__name__)
    return f


class JobParameters():
    """
    Namespace for all the parameter functions in $job.

    The name of each function must match the name of the input parameter. These
    functions are automatically called by:
            job_function = getattr(JobParameters, tokens[0].casefold())
            options = tokens[1] if len(tokens) > 1 else ""
            job_function(options, ps)

    Function parameters:
        options - A string containing all characters after the parameter key
                  word, with leading and trailing white space, and comments
                  removed. An empty string ("") if there were no non-whitespace
                  characters after the parameter key word

    Template:
        @staticmethod
        def placeholder(options, ps):
            err_msg = (f"Could not interpret 'placeholder {options}'."
                       "Expected 'placeholder option'.")
            try:
                ps.placeholder = options
            except ValueError:
                raise InputError(err_msg)
    """

    @staticmethod
    def gaussian_header(options, ps):
        """Populate ps.gaussian_header from options."""
        ps.gaussian_header = options
    
    @staticmethod
    def boundary_side_length(options, ps):
        """Populate ps.boundary_side_length from options."""
        err_msg = (f"Could not interpret 'boundary_side_length {options}'."
                   "Expected 'boundary_side_length no_boundary' or "
                   "'boundary_side_length floating-point'.")
        if options.casefold() == "no_boundary":
            ps.boundary_side_length = None
        else:
            try:
                
                ps.boundary_side_length = [float(x) for x in options.split()]
                if len(ps.boundary_side_length) == 1:
                    ps.boundary_side_length = ps.boundary_side_length[0]
            except ValueError:
                raise InputError(err_msg)

    @staticmethod
    def current_step(options, ps):
        """Populate ps.current_step from options."""
        err_msg = (f"Could not interpret 'current_step {options}'. Expected "
                   "'current_step int'.")
        try:
            ps.current_step = int(options)
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    @can_be_repeated
    def explicit_solvent(options, ps):
        """Populate solvents to pack, checking that they are valid."""
        err_msg = (f"Could not interpret 'explicit_solvent {options}'."
                   "Expected 'explicit_solvent name int'.")
        if options.casefold() == "none":
            return
        try:
            name, number = options.split()
            if name not in ps.solvent_structure_inputs:
                raise InputError(f"Could not find '{name}' in default or user "
                                 "defined solvent structures.")
            number = int(number)
            ps.solvents_to_pack.append((name, number))
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    @can_be_repeated
    def fixed_mode_direction(options, ps):
        """Add mode direction (1 or -1) to fixed_mode_directions."""
        err_msg = ("Could not interpret parameter 'fixed_mode_direction "
                   f"{options}'. Expected 'fixed_mode_direction n 1', or "
                   "'fixed_mode_direction n -1', where n is the mode index.")
        try:
            mode, direction = [int(x) for x in options.split()]
        except ValueError:
            raise InputError(err_msg)
        if mode < 1 or (direction != -1 and direction != 1):
            raise InputError(err_msg)
        ps.fixed_mode_directions[mode - 1] = direction

    @staticmethod
    @can_be_repeated
    def fixed_vibrational_quanta(options, ps):
        """Add vibrational quantum to fixed_vibrational_quanta."""
        err_msg = ("Could not interpret parameter 'fixed_vibrational_quanta "
                   f"{options}'. Expected 'fixed_vibrational_quanta n m', "
                   "where n is the mode index and m is the vibrational "
                   "quantum number (integer >= 0).")
        try:
            mode, quantum_number = [int(x) for x in options.split()]
        except ValueError:
            raise InputError(err_msg)
        if mode < 1 or quantum_number < 0:
            raise InputError(err_msg)
        ps.fixed_vibrational_quanta[mode - 1] = quantum_number

    @staticmethod
    def frozen(options, ps):
        """."""
        err_msg = (f"Could not interpret parameter 'frozen {options}. "
                   "Expected 'frozen solvent' or 'frozen solute' or 'frozen "
                   "molecule-group-indexes'.")
        if options.casefold() == "all":
            ps.frozen = en.Partition.ALL
        elif options.casefold() == "solvent":
            ps.frozen = en.Partition.SOLVENT
        elif options.casefold() == "solute":
            ps.frozen = en.Partition.SOLUTE
        elif options.casefold() == "none":
            ps.frozen = en.Partition.NONE
        else:
            try:
                ps.frozen = list()
                for index in options.split():
                    if "-" in index:
                        a, b = [int(i) - 1 for i in index.split("-")]
                        if b < a:
                            raise InputError(err_msg)
                        ps.frozen += list(range(a, b + 1))
                    else:
                        ps.frozen.append(int(index) - 1)
            except ValueError:
                raise InputError(err_msg)

    @staticmethod
    def integration_algorithm(options, ps):
        """Populate ps.propagation_algorithm from options."""
        err_msg = (f"Could not interpret parameter 'integration_algorithm "
                   f"{options}'. Expected 'verlet', 'velocity_verlet', or "
                   "'steepest_descent'.")
        if options.casefold() == "verlet":
            ps.propagation_algorithm = \
                en.PropagationAlgorithm.VERLET
        elif options.casefold() == "velocity_verlet":
            ps.propagation_algorithm = \
                en.PropagationAlgorithm.VELOCITY_VERLET
        elif options.casefold() == "steepest_descent":
            ps.propagation_algorithm = \
                en.PropagationAlgorithm.STEEPEST_DESCENT
        else:
            raise InputError(err_msg)

    @staticmethod
    def job_type(options, ps):
        """Populate ps.job_type from options."""
        err_msg = (f"Could not interpret 'job_type {options}'. Expected "
                   "'job_type trajectory', 'job_type equilibration'.")
        if options.casefold() == "trajectory":
            ps.job_type = en.JobType.TRAJECTORY
        elif options.casefold() == "equilibration":
            ps.job_type = en.JobType.EQUILIBRATION
        else:
            raise InputError(err_msg)

    @staticmethod
    def max_steps(options, ps):
        """Populate ps.max_steps from options."""
        err_msg = (f"Could not interpret parameter 'max_steps {options}'. "
                   "Expected 'max_steps integer' or 'no_limit'.")
        if options.casefold() == "no_limit":
            ps.max_steps = None
        else:
            try:
                ps.max_steps = int(options)
            except ValueError:
                raise InputError(err_msg)

    @staticmethod
    def memory(options, ps):
        """Populate ps.memory_amount from options."""
        err_msg = (f"Could not interpret parameter 'memory {options}'. "
                   "Expected 'memory integer'.")
        if options.casefold() == "not_specified":
            return
        try:
            ps.memory_amount = int(options)
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def packmol_tolerance(options, ps):
        """Populate ps.packmol_tolerance from options."""
        err_msg = ("Could not interpret parameter 'packmol_tolerance "
                   f"{options}'. Expected 'packmol_tolerance floating-point'.")
        try:
            ps.packmol_tolerance = float(options)
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def phase(options, ps):
        """Populate ps.phase_direction from options."""
        err_msg = (f"Could not interpret parameter 'phase {options}'. "
                   "Expected 'phase bring_together index1 index2', 'phase "
                   "push_apart index1 index2' or 'phase random'.")
        split = options.split()
        if options.casefold() == "random":
            ps.phase_direction = en.PhaseDirection.RANDOM
            return
        elif split[0].casefold() == "bring_together":
            ps.phase_direction = en.PhaseDirection.BRING_TOGETHER
        elif options.split()[0].casefold() == "push_apart":
            ps.phase_direction = en.PhaseDirection.PUSH_APART
        else:
            raise InputError(err_msg)

        try:
            ps.phase = (int(split[1]) - 1, int(split[2]) - 1)
        except (IndexError, ValueError):
            raise InputError(err_msg)

    @staticmethod
    def processors(options, ps):
        """Populate ps.processor_count from options."""
        err_msg = (f"Could not interpret parameter 'processors {options}'. "
                   "Expected 'processors integer'.")
        if options.casefold() == "not_specified":
            return
        try:
            ps.processor_count = int(options)
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def program(options, ps):
        """Populate ps.program_id from options."""
        err_msg = (f"Could not interpret parameter 'program {options}'. "
                   "Expected 'program gaussian, orca, psi4, qchem, or xtb'.")
        if options.casefold() == "gaussian":
            ps.program_id = en.ProgramID.GAUSSIAN
        elif options.casefold() == "orca":
            ps.program_id = en.ProgramID.ORCA
        elif options.casefold() == "psi4":
            ps.program_id = en.ProgramID.PSI4
        elif options.casefold() == "qchem":
            ps.program_id = en.ProgramID.QCHEM
        elif options.casefold() == "xtb":
            ps.program_id = en.ProgramID.XTB
        elif options.casefold() == "bagel":
            ps.program_id = en.ProgramID.BAGEL
        else:
            raise InputError(err_msg)

    @staticmethod
    def api(options, ps):
        err_msg = (f"Could not interpret parameter 'api {options}'. "
                   "Expected 'api milo, aarontools, or ase'.")
        if options.casefold() == "milo":
            ps.api_id = en.API.MILO
        elif options.casefold() == "aarontools":
            ps.api_id = en.API.AARONTOOLS
        elif options.casefold() == "ase":
            ps.api_id = en.API.ASE
        else:
            raise InputError(err_msg)

    @staticmethod
    def random_seed(options, ps):
        """Reset ps.random seed from options."""
        err_msg = (f"Could not interpret parameter 'random_seed {options}'. "
                   "Expected 'random_seed integer' or 'random_seed generate'.")
        if options.casefold() == "generate":
            ps.random.reset_seed()
        else:
            try:
                ps.random.reset_seed(int(options))
            except ValueError:
                raise InputError(err_msg)

    @staticmethod
    def reference_temperature(options, ps):
        """Populate ps.reference_temperatures"""
        err_msg = (f"Could not interpret parameter 'reference_temperatures "
                   f"{options}'. Expected 'reference_temperatures T' where T "
                   f"is a the target average temperature in K")

        try:
            ps.reference_temperature = float(options)
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def restart_boundary_crosser(options, ps):
        """Populate ps.outside_boundary_flags."""
        err_msg = (f"Could not interpret parameter 'restart_boundary_crosser "
                   f"{options}'. Expected 'restart_boundary_crosser +x:2' or "
                   "similar.")
        try:
            if not ps.outside_boundary_flags:
                ps.outside_boundary_flags = \
                    [[False] * 6] * len(ps.molecule_groups)
            flag, group = options.split(":")
            group = int(group)
            if flag.casefold() == "-x":
                ps.outside_boundary_flags[group - 1][0] = True
            elif flag.casefold() == "+x":
                ps.outside_boundary_flags[group - 1][1] = True
            elif flag.casefold() == "-y":
                ps.outside_boundary_flags[group - 1][2] = True
            elif flag.casefold() == "+y":
                ps.outside_boundary_flags[group - 1][3] = True
            elif flag.casefold() == "-z":
                ps.outside_boundary_flags[group - 1][4] = True
            elif flag.casefold() == "+z":
                ps.outside_boundary_flags[group - 1][5] = True
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def rotational_energy_scalar(options, ps):
        """Populate ps.rotational_energy_scalar from options."""
        err_msg = (f"Could not interpret parameter 'rotational_energy"
                   f"_scalar {options}'. Expected 'rotational_energy_scalar"
                   " floating-point'.")
        try:
            ps.rotational_energy_scalar = float(options)
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def rotational_sampling(options, ps):
        """Populate ps.rotational_sampling from options."""
        err_msg = (f"Could not interpret parameter 'rotational_sampling"
                   f" {options}'. Expected 'rotational_sampling symmetric_top'"
                   f" or 'rotational_sampling equipartition'.")
        if options.casefold() == "symmetric_top":
            ps.rotational_sampling = en.RotationalSampling.SYMMETRIC_TOP
        elif options.casefold() == "equipartition":
            ps.rotational_sampling = en.RotationalSampling.EQUIPARTITION
        else:
            raise InputError(err_msg)

    @staticmethod
    def rotations(options, ps):
        """."""
        err_msg = (f"Could not interpret parameter 'rotations {options}. "
                   "Expected 'rotations all' or 'rotations solvent' or "
                   "'rotations solute' or 'rotations molecule-group-"
                   "indexes'.")
        if options.casefold() == "all":
            ps.rotations = en.Partition.ALL
        elif options.casefold() == "solvent":
            ps.rotations = en.Partition.SOLVENT
        elif options.casefold() == "solute":
            ps.rotations = en.Partition.SOLUTE
        elif options.casefold() == "none":
            ps.rotations = en.Partition.NONE
        else:
            try:
                ps.rotations = list()
                for index in options.split():
                    if "-" in index:
                        a, b = [int(i) - 1 for i in index.split("-")]
                        if b < a:
                            raise InputError(err_msg)
                        ps.rotations += list(range(a, b + 1))
                    else:
                        ps.rotations.append(int(index) - 1)
            except ValueError:
                raise InputError(err_msg)

    @staticmethod
    def step_size(options, ps):
        """Populate ps.step_size from options."""
        err_msg = (f"Could not interpret parameter 'step_size {options}'. "
                   "Expected 'step_size floating-point'.")
        try:
            ps.step_size = \
                containers.Time(float(options), en.TimeUnit.FEMTOSECOND)
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def temperature(options, ps):
        """Populate ps.temperature from options."""
        err_msg = (f"Could not interpret parameter 'temperature {options}'. "
                   "Expected 'temperature floating-point'.")
        try:
            ps.temperature = float(options)
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def temperature_coupling_frequency(options, ps):
        """Populate ps.temperature_coupling_frequency"""
        err_msg = (f"Could not interpret parameter 'temperature_coupling_frequency "
                   f"{options}'. Expected 'temperature_coupling_frequency n' where n "
                   f"is the number of iterations between adjustments to velocity")

        try:
            n_tc = int(options)
            ps.temperature_coupling_frequency = n_tc
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def temperature_coupling_time(options, ps):
        """Populate ps.temperature_coupling_time"""
        err_msg = (f"Could not interpret parameter 'temperature_coupling_time "
                   f"{options}'. Expected 'temperature_coupling_time t' where t "
                   f"is the time constant for Berendsen-type thermostats (fs)")

        try:
            tau_t = containers.Time(float(options), en.TimeUnit.FEMTOSECOND)
            ps.temperature_coupling_time = tau_t
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def thermostat(options, ps):
        """Populate ps.thermostat_id from options."""
        err_msg = (f"Could not interpret parameter 'thermostat {options}'. "
                   "Expected 'thermostat none', 'thermostat berendsen', or "
                   "'thermostat stochastic'")
        if options.casefold() == "none":
            ps.thermostat_id = en.ThermostatID.NONE
        elif options.casefold() == "berendsen":
            ps.thermostat_id = en.ThermostatID.BERENDSEN
        elif options.casefold() == "stochastic":
            ps.thermostat_id = en.ThermostatID.STOCHASTIC
        else:
            raise InputError(err_msg)

    @staticmethod
    def translational_energy_scalar(options, ps):
        """Populate ps.translational_energy_scalar from options."""
        err_msg = (f"Could not interpret parameter 'translational_energy"
                   f"_scalar {options}'. Expected 'translational_energy_scalar"
                   " floating-point'.")
        try:
            ps.translational_energy_scalar = float(options)
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def translations(options, ps):
        """."""
        err_msg = (f"Could not interpret parameter 'translations {options}. "
                   "Expected 'translations all' or 'translations solvent' or "
                   "'translations solute' or 'translations molecule-group-"
                   "indexes'.")
        if options.casefold() == "all":
            ps.translations = en.Partition.ALL
        elif options.casefold() == "solvent":
            ps.translations = en.Partition.SOLVENT
        elif options.casefold() == "solute":
            ps.translations = en.Partition.SOLUTE
        elif options.casefold() == "none":
            ps.translations = en.Partition.NONE
        else:
            try:
                ps.translations = list()
                for index in options.split():
                    if "-" in index:
                        a, b = [int(i) - 1 for i in index.split("-")]
                        if b < a:
                            raise InputError(err_msg)
                        ps.translations += list(range(a, b + 1))
                    else:
                        ps.translations.append(int(index) - 1)
            except ValueError:
                raise InputError(err_msg)

    @staticmethod
    def vibrational_energy_scalar(options, ps):
        """Populate ps.vibrational_energy_scalar from options."""
        err_msg = (f"Could not interpret parameter 'rotational_energy"
                   f"_scalar {options}'. Expected 'vibrational_energy_scalar"
                   " floating-point'.")
        try:
            ps.vibrational_energy_scalar = float(options)
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def vibrational_sampling(options, ps):
        """Populate ps.vibrational_sampling from options."""
        err_msg = (f"Could not interpret parameter 'vibrational_sampling "
                   f"{options}'. Expected 'vibrational_sampling classical' or "
                   "'vibrational_sampling quasiclassical'.")
        if options.casefold() == "classical":
            ps.vibrational_sampling = en.VibrationalSampling.CLASSICAL
        elif options.casefold() == "quasiclassical":
            ps.vibrational_sampling = en.VibrationalSampling.QUASICLASSICAL
        else:
            raise InputError(err_msg)

    @staticmethod
    def vibrations(options, ps):
        """."""
        err_msg = (f"Could not interpret parameter 'vibrations {options}. "
                   "Expected 'vibrations all' or 'vibrations solvent' or "
                   "'vibrations solute' or 'vibrations molecule-group-"
                   "indexes'.")
        if options.casefold() == "all":
            ps.vibrations = en.Partition.ALL
        elif options.casefold() == "solvent":
            ps.vibrations = en.Partition.SOLVENT
        elif options.casefold() == "solute":
            ps.vibrations = en.Partition.SOLUTE
        elif options.casefold() == "none":
            ps.vibrations = en.Partition.NONE
        else:
            try:
                ps.vibrations = list()
                for index in options.split():
                    if "-" in index:
                        a, b = [int(i) - 1 for i in index.split("-")]
                        if b < a:
                            raise InputError(err_msg)
                        ps.vibrations += list(range(a, b + 1))
                    else:
                        ps.vibrations.append(int(index) - 1)
            except ValueError:
                raise InputError(err_msg)

    @staticmethod
    def sampling_bias(options, ps):
        error_msg = f"could not interpret 'sampling_bias {options}'\n" + \
        "valid sampling_bias options are 'none', 'umbrella', and 'metadynamics'"
        if options.casefold() == "metadynamics":
            ps.sampling_bias_id = en.SamplingBias.METADYNAMICS
        elif options.casefold() == "umbrella":
            ps.sampling_bias_id = en.SamplingBias.UMBRELLA
        elif options.casefold() == "none":
            ps.sampling_bias_id = en.SamplingBias.NONE
        else:
            raise InputError(error_msg)

    @staticmethod
    @can_be_repeated
    def end_when(options, ps):
        error_msg = f"could not interpret 'end_when {options}\n" + \
        "expected 'bonds' or 'centroid_distances' as the first word" 
        # TODO: allow angles and torsions
        try:
            # grab one bond at a time
            info = options.split()
            coord_type = info[0]
            data = "".join(info[1:])
            conditional = re.search("(<|>)=?", data)
            if not conditional:
                raise InputError(
                    "'end_when' should have a coordinate, <= or >=, and a value\n"
                    "example: bonds 1,6 <= 1.5"
                )
            conditional = conditional.group(0)
            value = data.split(conditional)[1]
            data = data[:-(len(conditional) + len(value))]
            value = float(value)
            if coord_type.casefold() == "bonds":
                from milo.energy_biasing import BondLengths
                pairs = []
                signs = []
                while data:
                    bond_match = re.match(r"([-+]?)(\d+),(\d+)", data)
                    pairs.append([
                        int(bond_match.group(2)) - 1,
                        int(bond_match.group(3)) - 1,
                    ])
                    if bond_match.group(1) == "-":
                        signs.append(-1)
                    elif not bond_match.group(1) or bond_match.group(1) == "+":
                        signs.append(1)
                    else:
                        raise InputError(error_msg)
                    data = data[bond_match.end():]
                
                coord = BondLengths(pairs, signs, 1)

            elif coord_type.casefold() == "centroid_distance":
                from milo.energy_biasing import CentroidDistance
                group1 = []
                group2 = []
                com_data = data.split("-")
                try:
                    group1 = [int(x) - 1 for x in com_data[0].split(",")]
                except ValueError:
                    raise InputError(
                        "centroid_distance should be a comma-separated list for each COM, with a hyphen between\n"
                        "example: com_distance      1,2,3 - 4,5,6"
                    )
                try:
                    group2 = [int(x) - 1 for x in com_data[1].split(",")]
                except ValueError:
                    raise InputError(
                        "centroid_distance should be a comma-separated list for each COM, with a hyphen between\n"
                        "example: com_distance      1,2,3 - 4,5,6"
                    )
                coord = CentroidDistance(group1, group2)
            else:
                raise InputError(error_msg)
            
            if not ps.end_conditions:
                ps.end_conditions = list()
            ps.end_conditions.append([coord, conditional, value])

        except (TypeError, IndexError, ValueError):
            raise InputError(error_msg)

    @staticmethod
    def gaussian_width(options, ps):
        error_msg = f"could not interpret 'gaussian_width {options}'"
        try:
            ps.gaussian_width = float(options)
        except ValueError:
            raise InputError(error_msg)

    @staticmethod
    def gaussian_height(options, ps):
        error_msg = f"could not interpret 'gaussian_height {options}'"
        try:
            ps.gaussian_height = containers.Energy(float(options), unit=en.EnergyUnit.KCAL_PER_MOLE)
        except ValueError:
            raise InputError(error_msg)

    @staticmethod
    def deposition_stride(options, ps):
        error_msg = f"could not interpret 'deposition_stride {options}'"
        try:
            ps.deposition_stride = int(options)
        except ValueError:
            raise InputError(error_msg)

    @staticmethod
    def umbrella_constants(options, ps):
        error_msg = f"could not interpret 'umbrella_constants {options}'"
        try:
            # we don't use a ForceConstants container for this
            # one day, we might want to have angles or w/e
            # as a CV
            for k in options.split(","):
                ps.umbrella_constants.append(float(k))
        except ValueError:
            raise InputError(error_msg)

    @staticmethod
    def umbrella_centers(options, ps):
        error_msg = f"could not imperpret 'umbrella_centers {options}'"
        try:
            for x in options.split(","):
                ps.umbrella_centers.append(float(x))
        except ValueError:
            raise InputError(error_msg)

    @staticmethod
    def spin_mix(options, program_state):
        """Populate program_state.spin_mix from options."""
        err_msg = (
            "Could not interpret parameter 'spin_mix %s'. " % options + \
            "Expected 'spin_mix SYNTAX' or 'spin_mix off'." + \
            "acceptable options are: NSSMM, single_flip, fewest-switches, fewest-switches, and constant-coupling-fssh" 
        )

        if options.casefold() == "none" or options.casefold() == "off":
            program_state.spinmixmethod = en.SpinMixMethod.NONE
        elif options.casefold() == "nssmm":
            program_state.spinmixmethod = en.SpinMixMethod.NSSMM
        elif options.casefold() == "single_flip":
            program_state.spinmixmethod = en.SpinMixMethod.SINGLE_FLIP
        elif options.casefold() == "fewest-switches":
            program_state.spinmixmethod = en.SpinMixMethod.FSSH
        elif options.casefold() == "constant-coupling-fssh":
            program_state.spinmixmethod = en.SpinMixMethod.CFSSH
        else:
            raise InputError(err_msg)

    @staticmethod
    def state_multiplicities(options, program_state):
        try:
            spin_states = [int(s) for s in options.split()]
        except ValueError:
            raise InputError("state_multiplicities should be a list of integers")

        program_state.state_multiplicities = spin_states
        program_state.number_of_electronic_states = len(spin_states)

    @staticmethod
    def state_coupling(options, program_state):
        coupling_data = options.split()
        if len(coupling_data) % 3 != 0:
            raise InputError("state_coupling requires 3 items: two state indices and the coupling constant")

        # should have N_states * (N_states - 1) / 2 coupling constants
        i = 1
        while i < len(coupling_data):
            if i * (i - 1) / 2 == len(coupling_data) // 3:
                break
            i += 1
        else:
            raise InputError("state_coupling: not enough coupling constants given")
        n_states = i
        coupling_matrix = [[None for a in range(0, n_states)] for b in range(0, n_states)]
        for i in range(0, len(coupling_data) // 3):
            state_a = coupling_data[3 * i]
            state_b = coupling_data[3 * i + 1]
            coupling = coupling_data[3 * i + 2]
            if not state_a.isdigit():
                raise InputError("state_coupling: could not interpret state index - %s" % state_a)
            if not state_b.isdigit():
                raise InputError("state_coupling: could not interpret state index - %s" % state_b)
            try:
                coupling = float(coupling)
            except ValueError:
                raise InputError("state_coupling: could not interpret coupling as a floating point number - %s" % coupling)

            ndx_a = int(state_a)
            ndx_b = int(state_b)
            if ndx_a == ndx_b:
                raise InputError("state_coupling: state %i cannot be coupled to itself" % ndx_a)
            if coupling_matrix[ndx_a][ndx_b] is not None:
                raise InputError("state_coupling: coupling for states %s and %s has been specified twice" % (state_a, state_b))

            coupling_matrix[ndx_a][ndx_b] = coupling
            coupling_matrix[ndx_b][ndx_a] = coupling

        for i in range(0, n_states):
            for j in range(0, i):
                if coupling_matrix[i][j] is None:
                    raise InputError("state_coupling: no coupling given for states %i and %i" % (j, i))
       
        program_state.coupling_matrix = coupling_matrix

    @staticmethod
    def continue_excited_calculation_post_flip(options, program_state):
        """for single_flip"""
        if any(options.casefold() == x for x in ["true", "yes"]):
            program_state.continue_excited_calculation_post_flip = True
        elif any(options.casefold() == x for x in ["false", "no"]):
            program_state.continue_excited_calculation_post_flip = False
        else:
            raise InputError("continue_excited_calculation_post_flip option should be either true for false; got %s" % options)

    @staticmethod
    def flip_threshold(options, program_state):
        """threshold for going from state 0 to state 1 in single-flip"""
        try:
            program_state.flip_threshold = containers.Energy(float(options), unit=en.EnergyUnit.KCAL_PER_MOLE)
        except ValueError:
            raise InputError("flip_threshold options should be a floating-point number; got %s" % options)

    @staticmethod
    def number_of_electronic_states(options, program_state):
        """Populate program_state.number_of_electronic_states from options."""
        err_msg = (f"Could not interpret parameter 'number_of_electronic_states {options}'. "
                   "Expected 'number_of_electronic_states integer'.")
        try:
            program_state.number_of_electronic_states = int(options)
            program_state.state_coefficients = np.zeros(
                program_state.number_of_electronic_states, dtype=np.cdouble
            )
            program_state.rho = np.zeros(
                (
                    program_state.number_of_electronic_states,
                    program_state.number_of_electronic_states,
                ),
                dtype=np.cdouble
            )
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def electronic_propagation_steps(options, program_state):
        """Populate program_state.electronic_propagation_steps from options."""
        err_msg = (f"Could not interpret parameter 'electronic_propagation_steps {options}'. "
                   "Expected 'electronic_propagation_steps integer'.")
        try:
            program_state.electronic_propagation_steps = int(options)
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def electronic_propagation_type(options, program_state):
        """Populate program_state.electronic_propagation_type from options."""
        err_msg = (f"Could not interpret parameter 'electronic_propagation_type {options}'. "
                   "Expected 'electronic_propagation_type {density|coefficient}'.")
        try:
            if options.casefold() not in ["density", "coefficient"]:
                raise ValueError
            program_state.electronic_propagation_type = options.casefold()
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def decoherence_correction(options, program_state):
        """Populate program_state.decoherence_correction from options."""
        err_msg = (f"Could not interpret parameter 'decoherence_correction {options}'. "
                   "Expected 'decoherence_correction {instantaneous|energy-based}'.")
        try:
            if options.casefold() not in ["instantaneous", "energy-based", "none"]:
                raise ValueError
            program_state.decoherence_correction = options.casefold()
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def initial_electronic_state(options, program_state):
        """Populate program_state.initial_electronic_state from options."""
        err_msg = (f"Could not interpret parameter 'initial_electronic_state {options}'. "
                   "Expected 'initial_electronic_state integer'.")
        try:
            program_state.initial_electronic_state = int(options)
            program_state.current_electronic_state = program_state.initial_electronic_state
        except ValueError:
            raise InputError(err_msg)

    @staticmethod
    def ecd_parameter(options, program_state):
        """Populate program_state.edc_parameter from options."""
        err_msg = (f"Could not interpret parameter 'ecd_parameter {options}'. "
                   "Expected 'edc_parameter floating-point'.")
        try:
            program_state.edc_parameter = containers.Energy(
                float(options), en.EnergyUnit.HARTREE
            )
        except ValueError:
            raise InputError(err_msg)
    
    @staticmethod
    def intersystem_crossing(options, program_state):
        """Populate program_state.intersystem_crossing from options."""
        err_msg = (f"Could not interpret parameter 'intersystem_crossing {options}'. "
                   "Expected 'intersystem_crossing {true|false}'.")
        try:
            program_state.intersystem_crossing = {"true": True, "false": False}[options.casefold()]
        except KeyError:
            raise InputError(err_msg)

    @staticmethod
    def generate_connectivity_table(options, program_state):
        err_msg = (f"Could not interpret parameter 'generate_connectivity_table {options}'. "
                   "Expected 'generate_connectivity_table {true|false}'.")
        try:
            program_state.generate_connectivity_table = {"true": True, "false": False}[options.casefold()]
        except KeyError:
            raise InputError(err_msg)

    @staticmethod
    def oniom_high(options, program_state):
        program_state.oniom_high = options.strip()

    @staticmethod
    def oniom_medium(options, program_state):
        program_state.oniom_medium = options.strip()
    
    @staticmethod
    def oniom_low(options, program_state):
        program_state.oniom_low = options.strip()
   
    @staticmethod
    def learning_rate(options, program_state):
        try:
            program_state.learning_rate = float(options)
        except ValueError:
            raise InputError(
                "expected a decimal number for learning_rate; got '%s'" % options
            )

    @staticmethod
    def momentum_ratio(options, program_state):
        try:
            program_state.momentum_ratio = float(options)
        except ValueError:
            raise InputError(
                "expected a decimal number for momentum_ratio; got '%s'" % options
            )

    @staticmethod
    def max_step_size(options, program_state):
        try:
            program_state.max_step_size = float(options)
        except ValueError:
            raise InputError(
                "expected a decimal number for max_step_size; got '%s'" % options
            )

    @staticmethod
    def boundary_shape(options, program_state):
        if options.casefold() == "box":
            program_state.boundary_shape = en.BoundaryShape.CUBE
        elif options.casefold() == "sphere":
            program_state.boundary_shape = en.BoundaryShape.SPHERE
        elif options.casefold() == "ellipsoid":
            program_state.boundary_shape = en.BoundaryShape.ELLIPSOID
        elif options.casefold() == "cylinder":
            program_state.boundary_shape = en.BoundaryShape.CYLINDER
        elif options.casefold() == "rectangle":
            program_state.boundary_shape = en.BoundaryShape.RECTANGLE
        else:
            raise InputError("boundary_shape expected box, sphere, ellipsoid, cylinder, or rectangle\ngot %s" % options)

    @staticmethod
    def remove_files(options, program_state):
        """delete input/output files for completed force computations"""
        if any(options.casefold() == x for x in ["true", "yes"]):
            program_state.remove_files = True
        elif any(options.casefold() == x for x in ["false", "no"]):
            program_state.remove_files = False
        else:
            raise InputError("remove_files option should be either true for false; got %s" % options)

    @staticmethod
    def ignore_huge_forces(options, program_state):
        """delete input/output files for completed force computations"""
        if any(options.casefold() == x for x in ["true", "yes"]):
            program_state.ignore_huge_forces = True
        elif any(options.casefold() == x for x in ["false", "no"]):
            program_state.ignore_huge_forces = False
        else:
            raise InputError("remove_files option should be either true for false; got %s" % options)

    @staticmethod
    def print_info(options, program_state):
        """extra info to print"""
        program_state.print_info = [x.strip() for x in options.split(",")]

    @staticmethod
    def allow_scf_guess(options, program_state):
        """use MO coefficients from previous iteration as SCF guess"""
        if any(options.casefold() == x for x in ["true", "yes"]):
            program_state.allow_scf_guess = True
        elif any(options.casefold() == x for x in ["false", "no"]):
            program_state.allow_scf_guess = False
        else:
            raise InputError("allow_scf_guess option should be either true for false; got %s" % options)
    
    @staticmethod
    @can_be_repeated
    def constraint(options, ps):
        error_msg = f"could not interpret 'constraint {options}\n" + \
        "expected the first word to be one of the following: %s" % "\n".join([
            "cartesian_coordinate",
        ])
        # TODO: allow angles and torsions
        from AaronTools.internal_coordinates import CartesianCoordinate, XCoordinate, YCoordinate, ZCoordinate
        try:
            # grab one bond at a time
            info = options.split(maxsplit=1)
            coord_type = info[0].casefold()
            data = info[1]
            atoms = []
            for atom_range in data.split(","):
                is_range = atom_range.count("-")
                if is_range == 0:
                    atoms.append(int(atom_range) - 1)
                elif is_range == 1:
                    start, stop = [int(i) for i in atom_range.split("-")]
                    atoms.extend([i for i in range(start - 1, stop)])
                else:
                    raise InputError("could not interpret constrained atoms: %s" % atom_range)
            
            if coord_type == "cartesian_coordinate":
                ps.constraints.extend([CartesianCoordinate(i) for i in atoms])
            
        except (ValueError, TypeError, IndexError):
            raise InputError(error_msg)
    
    @staticmethod
    @can_be_repeated
    def collective_variable(options, ps):
        error_msg = f"could not interpret 'collective_variable {options}\n" + \
        "expected 'bonds' or 'centroid_distances' as the first word" 
        # TODO: allow angles and torsions
        try:
            # grab one bond at a time
            info = options.split()
            coord_type = info[0]
            data = "".join(info[1:])
            if coord_type.casefold() == "bonds":
                coord_data = ["bonds", list(), list()]
                while data:
                    bond_match = re.match(r"([-+]?)(\d+),(\d+)", data)
                    coord_data[1].append([
                        int(bond_match.group(2)) - 1,
                        int(bond_match.group(3)) - 1,
                    ])
                    if bond_match.group(1) == "-":
                        coord_data[2].append(-1)
                    elif not bond_match.group(1) or bond_match.group(1) == "+":
                        coord_data[2].append(1)
                    else:
                        raise InputError(error_msg)
                    data = data[bond_match.end():]

            elif coord_type.casefold() == "centroid_distance":
                coord_data = ["centroid_distance", list(), list()]
                com_data = data.split("-")
                try:
                    coord_data[1].extend([int(x) - 1 for x in com_data[0].split(",")])
                except ValueError:
                    raise InputError(
                        "centroid_distance should be a comma-separated list for each COM, with a hyphen between\n"
                        "example: com_distance      1,2,3 - 4,5,6"
                    )
                try:
                    coord_data[2].extend([int(x) - 1 for x in com_data[1].split(",")])
                except ValueError:
                    raise InputError(
                        "centroid_distance should be a comma-separated list for each COM, with a hyphen between\n"
                        "example: com_distance      1,2,3 - 4,5,6"
                    )
            else:
                raise InputError(error_msg)
            
            if not ps.collective_variable:
                ps.collective_variable = list()
            ps.collective_variable.append(coord_data)

        except (TypeError, IndexError, ValueError):
            raise InputError(error_msg)

    @staticmethod
    def add_force_job(options, ps):
        """automatically add a force job to the theory"""
        if any(options.casefold() == x for x in ["true", "yes"]):
            ps.add_force_job = True
        elif any(options.casefold() == x for x in ["false", "no"]):
            ps.add_force_job = False
        else:
            raise InputError("add_force_job option should be either true for false; got %s" % options)
    
    @staticmethod
    def link_atoms(options, ps):
        """list which atoms are link atoms"""
        ps.link_atoms = options.strip()

    @staticmethod
    def link_bonds(options, ps):
        """
        which atoms are link atoms bonded to
        link_bonds 1,3 5,6 means the bond between atoms 1 and 3 involves a link
        atom, same with the bond between 5 and 6
    
        """
        ps.link_bonds = [b for b in options.split()]

    @staticmethod
    def link_types(options, ps):
        """link atom types"""
        data = options.split()
        for i in range(0, len(data), 2):
            ps.link_types.append(data[i], data[i + 1])

    @staticmethod
    def link_charges(options, ps):
        """link atom partial charges"""
        data = options.split()
        for i in range(0, len(data), 2):
            ps.link_charges.append(data[i], float(data[i + 1]))
        
    @staticmethod
    def link_elements(options, ps):
        """link atom elements"""
        data = options.split()
        for i in range(0, len(data), 2):
            ps.link_elements.append(data[i], data[i + 1])
        
    
