#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Define JobParameters class for input parsing."""

from milo import enumerations as en
from milo.exceptions import InputError
from milo.program_state import ProgramState
from milo.input_parsing.job_parameters import _repeatable_parameters

def check_sections(input_lines):
    """Check input for allowed, required and duplicate sections."""
    clean_input = [line.strip().casefold() for line in input_lines]

    sections = list()
    inside_a_section = False
    for line in clean_input:
        if line.split("=")[0].strip() == "$end" and inside_a_section:
            inside_a_section = False
        elif line.split("=")[0].strip() == "$end" and not inside_a_section:
            raise InputError("Unexpected $end.")
        elif line.startswith("$") and not inside_a_section:
            inside_a_section = True
            sections.append(line.split()[0])
        elif line.startswith("$") and inside_a_section:
            raise InputError(f"Missing $end between {sections[-1]} and "
                             f"{line}.")

    allowed_sections = (
        "$comment",
        "$job",
        "$molecule",
        "$previous_structure",
        "$accelerations",
        "$solvent_molecule",
        "$molecule_groups",
        "$isotope",
        "$velocities",
        "$previous_velocities",
        "$frequency_data",
        "$solvent_frequency_data",
        "$end",
        "$theory",
        "$solvent_atom_types",
        "$solvent_atom_charges",
        "$atom_charges",
        "$atom_types",
        "$connectivity",
        "$end_of_file",
        "$rho",
        "$state_coefficients",
        "$mo_coefficients",
        "$ci_coefficients",
        "$gaussian_header",
        "$gaussian_footer",
        "$gaussian_template",
        "$ase",
        "$bagel_template",
        "$metadynamics_potentials",
    )
    
    for section in sections:
        if section not in allowed_sections:
            raise InputError(f"Unexpected {section} section.")

    required_sections = ("$job", "$molecule")
    for required_section in required_sections:
        if required_section not in sections:
            raise InputError(f"Missing {required_section} section.")

    allowed_duplicate_sections = ("$comment", "$solvent_molecule", "$theory")
    for section in sections:
        if (section not in allowed_duplicate_sections
                and sections.count(section) > 1):
            raise InputError(f"Multiple {section} sections.")


def check_job_parameters(job_tokens):
    """Check the job parameters for required and duplicate parameters."""
    # Check for required job parameters
    job_parameters = [tokens[0].casefold() for tokens in job_tokens]

    for parameter in job_parameters:
        if (
            parameter not in _repeatable_parameters
            and job_parameters.count(parameter) > 1
        ):
            raise InputError(f"'{parameter}' can only be listed once.")


def check_api_errors(ps: ProgramState, input_lines):
    """check for sections that are required for certain APIs"""
    sections = list()
    inside_a_section = False
    for line in input_lines:
        if line.split("=")[0].strip() == "$end" and inside_a_section:
            inside_a_section = False
        elif line.split("=")[0].strip() == "$end" and not inside_a_section:
            raise InputError("Unexpected $end.")
        elif line.startswith("$") and not inside_a_section:
            inside_a_section = True
            sections.append(line.split()[0])
        elif line.startswith("$") and inside_a_section:
            raise InputError(f"Missing $end between {sections[-1]} and "
                             f"{line}.")

    if ps.api_id == en.API.AARONTOOLS:
        if ps.gaussian_header:
            raise InputError(
                "AaronTools API does not use gaussian_header in the $job section. " + \
                "This option is for the milo API. For AaronTools, use the $theory section instead."
            )

        required_sections = ("$theory",)
        for required_section in required_sections:
            if required_section not in sections:
                raise InputError(f"Missing {required_section} section.")

        useless_sections = {
            "$gaussian_header": "milo",
            "$gaussian_footer": "milo",
            "$gaussian_template": "milo",
            "$bagel_template": "milo",
            "$ase": "ase",
        }
        for useless_section in useless_sections:
            if useless_section in sections:
                raise InputError(
                    f"Found {useless_section} section with AaronTools API. " + \
                    f"This section corresponds to the {useless_sections[useless_section]} API."
                )

    if ps.api_id == en.API.MILO:
        required_sections = tuple()
        for required_section in required_sections:
            if required_section not in sections:
                raise InputError(f"Missing {required_section} section.")

        if ps.program_id is en.ProgramID.BAGEL:
            if "$bagel_template" not in sections:
                raise InputError(
                    "$bagel_template is required. This should be a template BAGEL " \
                    "json file where %%XYZ%% will be replaced with an atom's " \
                    "coordinates in Angstroms"
                )

        elif ps.program_id is en.ProgramID.GAUSSIAN:
            if not ps.gaussian_header and not ps.gaussian_template:
                raise InputError(
                    "gaussian_header in $job section, or a $gaussian_template section "\
                    "is expected." \
                    "gaussian_header should be the route section of a Gaussian input, minus " \
                    "the '#', and it should not include the 'force' keyword." \
                    "$gaussian_template should be an entire gaussian input with the atomic " \
                    "coordinates replaced with %%XYZ%%."
                )

        useless_sections = {
            "$theory": "AaronTools",
            "$ase": "ase",
        }
        for useless_section in useless_sections:
            if useless_section in sections:
                raise InputError(
                    f"Found {useless_section} section with AaronTools API. " + \
                    f"This section corresponds to the {useless_sections[useless_section]} API."
                )

    if ps.api_id == en.API.ASE:
        required_sections = ("$ase",)
        for required_section in required_sections:
            if required_section not in sections:
                raise InputError(f"Missing {required_section} section.")

        useless_sections = {
            "$theory": "AaronTools",
            "$gaussian_header": "milo",
            "$gaussian_footer": "milo",
            "$gaussian_template": "milo",
            "$bagel_template": "milo",
        }
        for useless_section in useless_sections:
            if useless_section in sections:
                raise InputError(
                    f"Found {useless_section} section with ASE API. " + \
                    f"This section corresponds to the {useless_sections[useless_section]} API."
                )
        

def check_program_state(ps: ProgramState):
    """Check program state for input errors after everything has been set."""

    if ps.boundary_side_length is None and ps.solvents_to_pack:
        raise InputError("Must must specify boundary_side_length to use "
                         "explicit_solvent.")

    if (
        len(ps.velocities) >= 2 and not (
            ps.translations is en.Partition.NONE and
            ps.rotations is en.Partition.NONE and
            ps.vibrations is en.Partition.NONE
        )
    ):
        raise InputError("Cannot sample initial velocities for job using "
                         "$previous_velocities.")

    atom_indexes = [i for group in ps.molecule_groups for i in group]
    if len(atom_indexes) != len(set(atom_indexes)):
        raise InputError("The same atom can't be in multiple molecule groups.")
    if sorted(atom_indexes) != list(range(ps.number_atoms)):
        ref = set(range(ps.number_atoms))
        for ndx in atom_indexes:
            if ndx not in ref:
                print(ndx)
        raise InputError("All atoms must be assigned to a molecule group.")

    if (
        ps.thermostat_id is not en.ThermostatID.NONE and
        ps.propagation_algorithm != en.PropagationAlgorithm.VELOCITY_VERLET
    ):
        raise InputError("must use a velocity-based propogation algorithm (i.e., velocity-verlet) with a thermostat")

    if (
        ps.boundary_side_length is not None and
        ps.propagation_algorithm == en.PropagationAlgorithm.VERLET
    ):
        raise InputError("must use a velocity-based propogation algorithm (i.e., velocity-verlet) with a boundary")

    if (
        ps.thermostat_id is not en.ThermostatID.NONE and
        ps.vibrational_sampling != en.VibrationalSampling.CLASSICAL and
        any(x is not en.Partition.NONE for x in [ps.vibrations, ps.rotations, ps.translations])
    ):
        raise InputError("must use classical sampling with a thermostat")

    if ps.spinmixmethod == en.SpinMixMethod.NSSMM:
        if ps.coupling_matrix is None:
            raise InputError("state_coupling is required for NSSMM")
        if ps.state_multiplicities is None:
            raise InputError("state_multiplicities is required for NSSMM")
        if len(ps.state_multiplicities) != len(ps.coupling_matrix):
            print("state_multiplicities:", ps.state_multiplicities)
            print("state_coupling matrix:", ps.coupling_matrix)
            raise InputError("number of states differs from dimension of coupling matrix")

    elif ps.spinmixmethod == en.SpinMixMethod.SINGLE_FLIP:
        try:
            assert(ps.flip_threshold is not None)
        except AssertionError:
            raise InputError("flip_threshold must be set")

        try:
            assert(len(ps.state_multiplicities) == 2)
        except AssertionError:
            raise InputError("single flip requires exactly 2 spin states")

    elif ps.spinmixmethod == en.SpinMixMethod.FSSH:
        if ps.electronic_propagation_type == "density" and ps.intersystem_crossing:
            raise InputError(
                "density propagation is not implemented with interssystem crossing\n"
                "use coefficient instead"
            )

    # charge/multiplicity line was set in the molecule section
    # this is incompatible with NSSMM
    if ps.spinmixmethod != en.SpinMixMethod.NONE and ps.charge_spin_line:
        raise InputError(
            "Multiple charges and multiplicities are not allowed in the "
            "$molecule section for mixed spin jobs. Use the net charge "
            "and multiplicity in the $molecule section."
        )

    # some steepest descent things
    if ps.momentum_ratio >= 1 or ps.momentum_ratio < 0:
        raise InputError("momentum_ratio must be between 0 and 1")

    not_normal_shapes = [en.BoundaryShape.ELLIPSOID, en.BoundaryShape.RECTANGLE, en.BoundaryShape.CYLINDER]

    if (
        hasattr(ps.boundary_side_length, "__iter__") and
        ps.boundary_shape not in not_normal_shapes
    ):
        raise InputError("can only have multiple values for boundary_side_length if boundary_shape is ellipsoid")

    if (
        not hasattr(ps.boundary_side_length, "__iter__") and
        ps.boundary_shape in not_normal_shapes
    ):
        if ps.boundary_shape == en.BoundaryShape.ELLIPSOID:
            raise InputError("must have 3 values for boundary_side_length if boundary_shape is ellipsoid")
        if ps.boundary_shape == en.BoundaryShape.RECTANGLE:
            raise InputError("must have 3 values for boundary_side_length if boundary_shape is rectangle")
        if ps.boundary_shape == en.BoundaryShape.CYLINDER:
            raise InputError("must have 2 values for boundary_side_length if boundary_shape is cylinder")

    if (
        hasattr(ps.boundary_side_length, "__iter__") and
        len(ps.boundary_side_length) != 3 and
        ps.boundary_shape == en.BoundaryShape.ELLIPSOID
    ):
        raise InputError("must have 3 values for boundary_side_length if boundary_shape is ellipsoid")
    
    if (
        hasattr(ps.boundary_side_length, "__iter__") and
        len(ps.boundary_side_length) != 3 and
        ps.boundary_shape == en.BoundaryShape.RECTANGLE
    ):
        raise InputError("must have 3 values for boundary_side_length if boundary_shape is rectangle")
    
    if (
        hasattr(ps.boundary_side_length, "__iter__") and
        len(ps.boundary_side_length) != 2 and
        ps.boundary_shape == en.BoundaryShape.CYLINDER
    ):
        raise InputError("must have 2 values for boundary_side_length if boundary_shape is cylinder")
