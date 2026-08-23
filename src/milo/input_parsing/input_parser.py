#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parses input file and populates a ProgramState object."""

import io
import os
import re
import logging

import numpy as np

from milo import atom
from milo import containers
from milo import enumerations as en
from milo import solvent_structure_inputs as ssi
from milo.exceptions import InputError
from milo.input_parsing import error_checker
from milo.input_parsing.job_parameters import JobParameters
from milo.program_state import ProgramState

try:
    from AaronTools.theory import (
        GAUSSIAN_COMMENT,
        GAUSSIAN_POST,
        GAUSSIAN_PRE_ROUTE,
        GAUSSIAN_ROUTE,
        GAUSSIAN_HIGH_ROUTE,
        GAUSSIAN_MEDIUM_ROUTE,
        GAUSSIAN_LOW_ROUTE,
        GAUSSIAN_MM,
        GAUSSIAN_ONIOM,
        GAUSSIAN_MM_PARAMS,
        GAUSSIAN_CONNECTIVITY,
        ORCA_BLOCKS,
        ORCA_COMMENT,
        ORCA_ROUTE,
        XTB_CONTROL_BLOCKS,
        XTB_COMMAND_LINE,
        QCHEM_REM,
        QCHEM_SETTINGS,
        QCHEM_COMMENT,
        PSI4_SETTINGS,
        PSI4_BEFORE_GEOM,
        PSI4_AFTER_JOB,
        PSI4_COMMENT,
        PSI4_JOB,
        Theory,
        BasisSet,
        Basis,
        ECP,
        ImplicitSolvent,
    )
    from AaronTools.theory.implicit_solvent import _KNOWN_GAUSSIAN_SOLVENTS
    from AaronTools.utils.utils import to_closing

except (ImportError, ModuleNotFoundError):
    pass


def parse_input(input_iterable, ps: ProgramState, printLevel=logging.INFO):
    """Populate a ProgramState object from an input file."""
    log = logging.getLogger()
    log.setLevel(printLevel)
    job_params = JobParameters

    # Break input into lines
    if isinstance(input_iterable, io.IOBase):
        input = input_iterable.readlines()
    elif isinstance(input_iterable, list):
        input = input_iterable
    else:
        raise InputError("Unrecognized input iterable.")

    # move the insert files into the input proper
    insert_found = True
    files_read = set()
    while insert_found:
        insert_found = False
        new_input = []
        for line in input:
            if line.strip().startswith("<<"):
                insert_found = True
                insert_file = line.replace("<<", "", 1).strip()
                if insert_file in files_read:
                    raise InputError("circular input files: %s has already been read" % insert_file)
                files_read.add(insert_file)
                try:
                    with open(insert_file, "r") as f:
                        insert_data = f.readlines()
                    for insert_line in insert_data:
                        new_input.append(insert_line)
                    log.debug("combined %s" % insert_file)
                except FileNotFoundError:
                    raise InputError(
                        "could not find insert file '%s'\n" % insert_file +
                        "from line '%s'" % line
                    )
            else:
                new_input.append(line)
        input = new_input

    # Print entire input file
    log.info("### Input File ---------------------------------------------------")
    log.info("".join(input))
    log.info("")
    for hdlr in log.handlers:
        hdlr.flush()

    error_checker.check_sections(input)

    # Store input lines in dictionary with section names as keys
    input_data = dict()
    current_section = None
    grouped_sections = {"$theory"}
    for line in input:
        if line.split("#")[0].strip().casefold() == "$end":
            current_section = None
        elif line.strip().startswith("$"):
            section_name = line.split(maxsplit=1)[0].casefold()
            if section_name not in input_data:
                input_data[section_name] = list()
            current_section = input_data[section_name]
            if section_name in grouped_sections:
                input_data[section_name].append([])
                current_section = input_data[section_name][-1]
        elif current_section is not None:
            current_section.append(line)

    # POPULATE DATA
    # $previous_structure
    if "$previous_structure" in input_data:
        previous_structure_lines = remove_comments_and_blank_lines(
            input_data["$previous_structure"])
        previous_structure = containers.Positions()
        for line in previous_structure_lines:
            try:
                previous_structure_data = line.split()
                if len(previous_structure_data) == 3:
                    x, y, z = previous_structure_data
                else:
                    atom_symbol, x, y, z = previous_structure_data
                previous_structure.append(float(x), float(y), float(z),
                                          en.DistanceUnit.ANGSTROM)
            except ValueError:
                raise InputError(f"Couldn't interpret '{line}' in the "
                                 "$previous_structure section.")
        ps.structures.append(previous_structure)

    # $molecule
    molecule_lines = remove_comments_and_blank_lines(input_data["$molecule"])
    try:
        charge_spin_line = molecule_lines.pop(0)
        charge_spin_data = charge_spin_line.split()
        if len(charge_spin_data) == 2:
            ps.charge = int(charge_spin_data[0])
            ps.multiplicity = int(charge_spin_data[1])
        else:
            ps.charge_spin_line = charge_spin_line
    except ValueError:
        raise InputError("Couldn't interpret charge and/or spin multiplicity "
                         "in the $molecule section.")
    # ps.number_atoms = len(molecule_lines)
    structure = containers.Positions()
    for atom_line in molecule_lines:
        try:
            atom_symbol, x, y, z = atom_line.split()
            ps.atoms.append(atom.Atom.from_symbol(atom_symbol))
            structure.append(float(x), float(y), float(z),
                             en.DistanceUnit.ANGSTROM)
        except ValueError:
            raise InputError(f"Couldn't interpret '{atom_line}' in the "
                             "$molecule section.")
    ps.structures.append(structure)

    # $metadynamics_potentials
    if "$metadynamics_potentials" in input_data:
        metadynamics_lines = remove_comments_and_blank_lines(
            input_data["$metadynamics_potentials"]
        )
        potentials = []
        for line in metadynamics_lines:
            center, height, width = [float(x) for x in line.split()]
            potentials.append([center, height, width])
            try:
                assert all(isinstance(x, float) for x in potentials[-1])
            except AssertionError:
                raise InputError(
                    f"could not interpret gaussian potential parameters:\n {line}\n" + \
                    "expected three floating point numbers (center in CV\n" + \
                    "coordinates, height in kcal/mol, and sigma squared)"
                )

        ps.gaussian_biases.extend(potentials)

    # $velocities
    if "$previous_velocities" in input_data:
        velocities_lines = remove_comments_and_blank_lines(
            input_data["$previous_velocities"])
        velocities = containers.Velocities()
        for line in velocities_lines:
            try:
                velocities_data = line.split()
                if len(velocities_data) == 3:
                    x, y, z = velocities_data
                else:
                    atom_symbol, x, y, z = velocities_data
                velocities.append(float(x), float(y), float(z),
                                  en.VelocityUnit.METER_PER_SEC)
            except ValueError:
                raise InputError(f"Couldn't interpret '{line}' in "
                                 "the $previous_velocities section.")
        ps.velocities.append(velocities)
    
    # $velocities
    if "$velocities" in input_data:
        velocities_lines = remove_comments_and_blank_lines(
            input_data["$velocities"])
        velocities = containers.Velocities()
        for line in velocities_lines:
            try:
                velocities_data = line.split()
                if len(velocities_data) == 3:
                    x, y, z = velocities_data
                else:
                    atom_symbol, x, y, z = velocities_data
                velocities.append(float(x), float(y), float(z),
                                  en.VelocityUnit.METER_PER_SEC)
            except ValueError:
                raise InputError(f"Couldn't interpret '{line}' in "
                                 "the $velocities section.")
        ps.velocities.append(velocities)

    # $accelerations
    if "$accelerations" in input_data:
        accelerations_lines = remove_comments_and_blank_lines(
            input_data["$accelerations"])
        accelerations = containers.Accelerations()
        for line in accelerations_lines:
            try:
                acceler_data = line.split()
                if len(acceler_data) == 3:
                    x, y, z = acceler_data
                else:
                    atom_symbol, x, y, z = acceler_data
                accelerations.append(float(x), float(y), float(z),
                                     en.AccelerationUnit.METER_PER_SEC_SQRD)
            except ValueError:
                raise InputError(f"Couldn't interpret '{line}' in the "
                                 "$accelerations section.")
        ps.accelerations.append(accelerations)

    # $isotope
    if "$isotope" in input_data:
        isotope_lines = remove_comments_and_blank_lines(input_data["$isotope"])
        for isotope_line in isotope_lines:
            try:
                index, mass = isotope_line.split()
                index = int(index) - 1  # '- 1' to bring to 0-based index
                ps.atoms[index].change_mass(mass)
            except (IndexError, ValueError):
                raise InputError(f"Couldn't interpret '{isotope_line}' in "
                                 "the $isotope section.")

    # $solvent_molecule
    if "$solvent_molecule" in input_data:
        solvent_molecule_lines = remove_comments_and_blank_lines(
            input_data["$solvent_molecule"])
        name = solvent_molecule_lines.pop(0).strip()
        if any(x.isspace() for x in name):
            raise InputError("Couldn't interpret $solvent_molecule section.")
        atoms = list()
        structure = containers.Positions()
        for solvent_molecule_line in solvent_molecule_lines:
            solvent_molecule_data = solvent_molecule_line.split()
            try:
                if len(solvent_molecule_data) == 1:
                    ps.solvent_structure_inputs[name] = \
                        ssi.SolventStructureInput(name, atoms, structure)
                    name = solvent_molecule_data[0]
                    atoms = list()
                    structure = containers.Positions()
                else:
                    atom_symbol, x, y, z = solvent_molecule_data
                    atoms.append(atom.Atom.from_symbol(atom_symbol))
                    structure.append(float(x), float(y), float(z),
                                     en.DistanceUnit.ANGSTROM)
            except (IndexError, KeyError, ValueError):
                raise InputError(f"Couldn't interpret '{solvent_molecule_line}"
                                 "' in the $solvent_molecule section.")
        ps.solvent_structure_inputs[name] = \
            ssi.SolventStructureInput(name, atoms, structure)

    # $molecule_groups
    if "$molecule_groups" in input_data:
        molecule_groups_lines = remove_comments_and_blank_lines(
            input_data["$molecule_groups"])
        for group_index, line in enumerate(molecule_groups_lines):
            if line.casefold() == "none":
                ps.molecule_groups.append([])
                continue
            if ":" in line:
                name, line = [x.strip() for x in line.split(":")]
                ps.molecule_group_names[group_index] = name
            try:
                group = list()
                for atom_index in line.split():
                    if "-" in atom_index:
                        a, b = [int(i) - 1 for i in atom_index.split("-")]
                        group += list(range(a, b + 1))
                    else:
                        group.append(int(atom_index) - 1)

                ps.molecule_groups.append(group)
            except (ValueError, IndexError):
                raise InputError(f"Couldn't interpret '{line}' in "
                                 "$molecule_groups section.")
        ps.number_solute_atoms = \
            len(ps.molecule_groups[0])
    else:
        solute_group = list(range(ps.number_atoms))
        ps.molecule_groups.append(solute_group)
        ps.number_solute_atoms = ps.number_atoms

    # $job
    job_lines = remove_comments_and_blank_lines(input_data["$job"])
    job_tokens = [line.split(maxsplit=1) for line in job_lines]
    error_checker.check_job_parameters(job_tokens)
    for token in job_tokens:
        parameter = token[0].casefold()
        log.debug("setting $job parameter %s" % parameter)
        try:
            job_function = getattr(job_params, parameter)
        except AttributeError:
            raise InputError(f"Unknown parameter '{token[0]}' in $job.")
        options = token[1] if len(token) > 1 else ""
        job_function(options, ps)

    for key in input_data:
        if key.startswith("gaussian_template_state_"):
            state = int(key.split("_")[-1])
            if state in ps.gaussian_templates_by_state:
                raise InputError("multiple templates found for state %i" % state)
            ps.gaussian_templates_by_state[state] = input_data[key]
   
    if "$rho" in input_data:
        rho_data = remove_comments_and_blank_lines(input_data["$rho"])
        n_states = len(rho_data)
        rho = np.zeros((n_states, n_states), dtype=np.cdouble)
        for i, line in enumerate(rho_data):
            # find all complex numbers in the line
            for j, coeff in enumerate(re.findall(r"-?\d+\.\d+e[+-]\d+\s*[+-]\s*\d+\.\d+e[+-]\d+j", line)):
                rho[i, j] = complex(coeff)
        ps.rho = rho

    if "$state_coefficients" in input_data:
        sc_data = remove_comments_and_blank_lines(input_data["$state_coefficients"])
        n_states = len(rho_data)
        state_coefficients = np.zeros(n_states, dtype=np.cdouble)
        for line in sc_data:
            i, sc = line.split()
            state_coefficients[int(i)] = complex(sc)
        ps.state_coefficients = state_coefficients
    
    if "$mo_coefficients" in input_data:
        mo_data = remove_comments_and_blank_lines(input_data["$mo_coefficients"])
        n_rows, n_cols = [int(x) for x in mo_data[0].split()]
        mo_coefficients = np.zeros((n_rows, n_cols), dtype=np.double)
        for i, row in enumerate(mo_data[1:]):
            mo_coefficients[i] = [float(x) for x in row.split()]
        ps.current_mo_coefficients = mo_coefficients

    if "$ci_coefficients" in input_data:
        ci_data = remove_comments_and_blank_lines(input_data["$ci_coefficients"])
        n_dim1, n_dim2, n_dim3 = [int(x) for x in ci_data[0].split()]
        ci_coefficients = np.array([float(x) for row in ci_data[1:] for x in row.split()])
        ps.current_ci_coefficients = np.reshape(ci_coefficients, (n_dim1, n_dim2, n_dim3))

    # $frequency_data
    if "$frequency_data" in input_data:
        frequency_lines = remove_comments_and_blank_lines(
            input_data["$frequency_data"])
        for line in frequency_lines:
            data = line.split()
            try:
                ps.frequencies.append(
                    float(data.pop(0)), en.FrequencyUnit.RECIP_CM)
                ps.reduced_masses.append(
                    float(data.pop(0)), en.MassUnit.AMU)
                ps.force_constants.append(
                    float(data.pop(0)),
                    en.ForceConstantUnit.MILLIDYNE_PER_ANGSTROM)
                current_displacements = list()
                for _ in range(ps.number_solute_atoms):
                    x = float(data.pop(0))
                    y = float(data.pop(0))
                    z = float(data.pop(0))
                    current_displacements.append((x, y, z))
                ps.mode_displacements.append(current_displacements)
            except (IndexError, ValueError):
                raise InputError("Couldn't interpret $frequency_data section.")

    # $solvent_frequency_data
    if "$solvent_frequency_data" in input_data:
        solvent_frequency_lines = remove_comments_and_blank_lines(
            input_data["$solvent_frequency_data"])
        name = solvent_frequency_lines.pop(0).strip()
        if any(x.isspace() for x in name):
            raise InputError("Couldn't interpret $solvent_frequency_data "
                             "section.")
        frequencies = containers.Frequencies()
        reduced_masses = containers.Masses()
        force_constants = containers.ForceConstants()
        mode_displacements = list()  # mode[frequency index][atom index][xyz]
        for line in solvent_frequency_lines:
            data = line.split()
            try:
                if len(data) == 1:
                    ps.solvent_frequencies[name] = frequencies
                    ps.solvent_reduced_masses[name] = reduced_masses
                    ps.solvent_force_constants[name] = force_constants
                    ps.solvent_mode_displacements[name] = mode_displacements
                    name = data[0]
                    frequencies = containers.Frequencies()
                    mode_displacements = list()
                    force_constants = containers.ForceConstants()
                    reduced_masses = containers.Masses()
                else:
                    frequencies.append(
                        float(data.pop(0)), en.FrequencyUnit.RECIP_CM)
                    reduced_masses.append(
                        float(data.pop(0)), en.MassUnit.AMU)
                    force_constants.append(
                        float(data.pop(0)),
                        en.ForceConstantUnit.MILLIDYNE_PER_ANGSTROM)
                    current_displacements = list()
                    for i in range(0, len(data) // 3, 3):
                        x = float(data.pop(i))
                        y = float(data.pop(i + 1))
                        z = float(data.pop(i + 2))
                        current_displacements.append((x, y, z))
                    mode_displacements.append(current_displacements)
            except (IndexError, ValueError):
                raise InputError("Couldn't interpret $solvent_frequency_data "
                                 "section.")
            ps.solvent_frequencies[name] = frequencies
            ps.solvent_reduced_masses[name] = reduced_masses
            ps.solvent_force_constants[name] = force_constants
            ps.solvent_mode_displacements[name] = mode_displacements

    if "$atom_types" in input_data:
        mol_atom_types = remove_comments_and_blank_lines(
            input_data["$atom_types"]
        )
        atom_types = [t.strip() for t in mol_atom_types]
        ps.molecule_group_types[""] = atom_types

    if "$atom_charges" in input_data:
        mol_atom_charges = remove_comments_and_blank_lines(
            input_data["$atom_charges"]
        )
        atom_charges = [float(q) for q in mol_atom_charges]
        ps.molecule_group_charges[""] = atom_charges
    
    if "$solvent_atom_types" in input_data:
        solvent_atom_types = remove_comments_and_blank_lines(
            input_data["$solvent_atom_types"]
        )
        solvent_type = solvent_atom_types.pop(0).strip()
        atom_types = [t.strip() for t in solvent_atom_types]
        ps.molecule_group_types[solvent_type] = atom_types
    
    if "$solvent_atom_charges" in input_data:
        solvent_charges = remove_comments_and_blank_lines(
            input_data["$solvent_atom_charges"]
        )
        solvent_type = solvent_charges.pop(0).strip()
        atom_charges = [float(q) for q in solvent_charges]
        ps.molecule_group_charges[solvent_type] = atom_charges

    # level of theory
    if ps.api_id is en.API.AARONTOOLS:
        parse_aarontools_theory(ps, input_data)
    elif ps.api_id is en.API.MILO:
        parse_milo_theory(ps, input_data)
    elif ps.api_id is en.API.ASE:
        parse_ase_options(ps, input_data)

    # Pull job name from output file name
    try:
        name = os.readlink('/proc/self/fd/1').split('/')[-1].split('.')[0]
    except FileNotFoundError:
        name = "MiloJob"
    ps.job_name = name

    # Final error checking
    error_checker.check_program_state(ps)
    for hdlr in log.handlers:
        hdlr.flush()


def parse_milo_theory(ps: ProgramState, input_data: dict):
    """grab info milo needs to make input files"""


    # $gaussian_footer
    # Comments are not taken out
    if "$gaussian_footer" in input_data:
        ps.gaussian_footer = "".join(input_data["$gaussian_footer"])

    # $gaussian_template
    # Comments are not taken out
    if "$gaussian_template" in input_data:
        ps.gaussian_template = input_data["$gaussian_template"]

    if "$bagel_template" in input_data:
        ps.bagel_template = input_data["$bagel_template"]


def to_closing_quote(word):
    """
    :param str word: string to read until the next quote it found
    first character of word is assumed to be a quote (" or '), and
    this returns a substring from the second character until the next
    instance of the first character of the word
    :return: substring of word, or None if no other quotes are found
    """
    out = ""
    for letter in word[1:]:
        if letter == word[0]:
            break
        out += letter
    else:
        return None
    
    return out

def get_value_from_type(word, dtype):
    if dtype == "int":
         word = int(word)
    elif dtype == "float":
            word = float(word)
    elif dtype == "str":
        # it's already a string
        pass
    elif dtype == "complex":
        word = complex(word)
    elif dtype == "bool":
        word == bool(word)
    elif dtype.startswith("list"):
        dtype_inner = dtype[4:-1].casefold().strip()
        if dtype_inner == "int":
            word = [int(x) for x in word.split(",")]
        elif dtype_inner == "float":
            word = [float(x) for x in word.split(",")]
        elif dtype_inner == "str":
            word = [x for x in word.split(",")]
        elif dtype_inner == "complex":
            word = [complex(x) for x in word.split(",")]
        elif dtype_inner == "bool":
            word = [bool(x) for x in word.split(",")]
        else:
            raise InputError("unrecognized variable type for %s (%s)" % (word, dtype))
    else:
        raise InputError("unrecognized variable type for %s (%s)" % (word, dtype))
    
    return word

def parse_ase_options(ps: ProgramState, input_data: dict):
    ase_data = input_data["$ase"]
    ase_tokens = [line.split(maxsplit=1) for line in ase_data]
    for token in ase_tokens:
        token[1] = token[1].strip()
        if token[0] == "calculator":
            ps.ase_calculator = token[1]
        elif token[0].casefold() == "calculator_positional":
            # if it's quoted, grab just the stuff inside quotes
            if token[1].startswith("\"") or token[1].startswith("'"):
                word = to_closing_quote(token[1])
                if word is None:
                    raise InputError("no closing quote on %s" % token[1])
                rest_of_token = token[1][len(word) + 2:]
            else:
                # no quotes, just split on whitespace
                try:
                    word, rest_of_token = token[1].split(maxsplit=1)
                except ValueError:
                    word = token[1]
                    rest_of_token = ""

            dtype = rest_of_token.strip().casefold()
            if dtype:
                value = get_value_from_type(word, dtype)
            else:
                value = word

            ps.ase_args.append(value)
        
        elif token[0] == "calculator_keyword":
            try:
                keyword, word = token[1].split(maxsplit=1)
            except ValueError:
                raise InputError("expected calculator_keyword     keyword  value\ngot %s %s" % (token[0], token[1]))
            if keyword in ps.ase_kwargs:
                raise InputError("calculator_keyword %s has already been used (%s and %s)" % (
                    (keyword, ps.ase_kwargs[keyword], word)
                ))
            if word.startswith("\"") or word.startswith("'"):
                option = to_closing_quote(word)
                rest_of_option = word[len(option) + 2:]
            else:
                try:
                    option, rest_of_option = word.split(maxsplit=1)
                except ValueError:
                    option = word
                    rest_of_option = ""
            
            dtype = rest_of_option.strip().casefold()
            if dtype:
                value = get_value_from_type(option, dtype)
            else:
                value = word

            ps.ase_kwargs[keyword] = value

        elif token[0] == "fairchem_keyword":
            try:
                keyword, word = token[1].split(maxsplit=1)
            except ValueError:
                raise InputError("expected fairchem_keyword     keyword  value\ngot %s %s" % (token[0], token[1]))
            if keyword in ps.fairchem_kwargs:
                raise InputError("fairchem_keyword %s has already been used (%s and %s)" % (
                    (keyword, ps.fairchem_kwargs[keyword], word)
                ))
            if word.startswith("\"") or word.startswith("'"):
                option = to_closing_quote(word)
                rest_of_option = word[len(option) + 2:]
            else:
                try:
                    option, rest_of_option = word.split(maxsplit=1)
                except ValueError:
                    option = word
                    rest_of_option = ""
            
            dtype = rest_of_option.strip().casefold()
            if dtype:
                value = get_value_from_type(option, dtype)
            else:
                value = word

            ps.fairchem_kwargs[keyword] = value
        
        elif token[0] == "fairchem_pretrained_mlip":
            ps.fairchem_mlip = token[1].strip()
        
        else:
            raise InputError("invalid ASE option: %s" % token)

def parse_aarontools_theory(ps: ProgramState, input_data: dict):
    """creates an AaronTools Theory() using info in input_data and adds it the ps"""
    two_layer = [
        GAUSSIAN_ROUTE,
        GAUSSIAN_HIGH_ROUTE,
        GAUSSIAN_MEDIUM_ROUTE,
        GAUSSIAN_LOW_ROUTE,
        GAUSSIAN_PRE_ROUTE,
        GAUSSIAN_MM,
        ORCA_BLOCKS,
        PSI4_JOB,
        QCHEM_REM,
        QCHEM_SETTINGS,
        XTB_COMMAND_LINE,
        XTB_CONTROL_BLOCKS,
    ]
    one_layer = [
        GAUSSIAN_COMMENT,
        GAUSSIAN_POST,
        GAUSSIAN_MM_PARAMS,
        GAUSSIAN_ONIOM,
        GAUSSIAN_CONNECTIVITY,
        ORCA_COMMENT,
        ORCA_ROUTE,
        PSI4_AFTER_JOB,
        PSI4_BEFORE_GEOM,
        PSI4_COMMENT,
        QCHEM_COMMENT,
    ]
    theory_kwargs = {
        "method": str,
        "high_method": str,
        "medium_method": str,
        "low_method": str,
        "charge": int,
        "multiplicity": int,
        "grid": str,
        "empirical_dispersion": str,
    }

    for theory_data in input_data["$theory"]:
        kwargs = dict()
        basis = []
        high_basis = []
        medium_basis = []
        low_basis = []
        ecp = []
        high_ecp = []
        medium_ecp = []
        low_ecp = []
        solvent = None
        theory_data = remove_comments_and_blank_lines(theory_data)
        state = None
        theory_tokens = [line.split(maxsplit=1) for line in theory_data]
    
        for token in theory_tokens:
            known_kwarg = False
            # known_kwarg must be set to True if the theory keyword is valid
            # i.e. one we know about
            # if it is False after checking for everything we know about,
            # an error will be thrown
            if token[0].casefold() == "state":
                # state is theory for a specific state
                if state is not None:
                    raise InputError("state was specified twice in the same $theory section")
                state = int(token[1])
                known_kwarg = True
                continue
           
            if any(token[0].casefold() == "%sroute" % layer for layer in ["", "high_", "medium_", "low_"]):
                # route, high_route, medium_route, and low_route
                # these can be input using the same style as Gaussian and need to
                # be parsed into a dict
                # e.g. route  nosymm scf=(xqc,maxcycles=500) would turn into
                # kwargs["route"] = {"nosymm": [], "scf": ["xqc", "maxcycles=500"]}
                # the input file builder might add some options, which is why
                # it needs to be parsed into individual keywords and options
                kwargs.setdefault(token[0].casefold(), {})
                kw = ""
                options = ""
                reading_kw = True
                read_kw = False
                i = 0
                while i < len(token[1]):
                    letter = token[1][i]
                    # tabs, commas, spaces, and forward slashes are valid delimiters
                    # we don't check forward slashes because that seems to mess with IOps
                    if kw and reading_kw and letter in "\t, ":
                        read_kw = True
                    elif letter == "=" and reading_kw and kw.casefold() != "field":
                        reading_kw = False
                        read_kw = True
                        parenthesis_count = 0
                        i += 1
                        while i < len(token[1]):
                            letter = token[1][i]
                            if letter == "(":
                                parenthesis_count += 1
                            if letter == ")":
                                parenthesis_count -= 1
                            if letter in "\t, " and parenthesis_count == 0:
                                break
                            options += letter
                            i += 1
                        read_kw = True
                        if options.startswith("(") and options.endswith(")"):
                            options = options[1:-1]
                    elif letter == "(" and reading_kw:
                        reading_kw = False
                        read_kw = True
                        # to_closing is a helper function from AaronTools
                        # it basically does the same thing the previous
                        # elif block does with counting left and right 
                        # parentheses and returns the stuff in
                        # parentheses
                        options = to_closing(token[i:], "(")
                        i += len(options)
                        options = options[1:-1]
                        read_kw = True
                    elif reading_kw:
                        kw += letter
                    
                    i += 1
                    
                    if read_kw or i == len(token[1]):
                        kw = kw.strip()
                        kwargs[token[0].casefold()].setdefault(kw, [])
                    
                        if options:
                            # some solvents have commas
                            # it doesn't really matter, but this tries to keep
                            # the solvent name together
                            if kw.casefold() == "scrf":
                                for sol_name in _KNOWN_GAUSSIAN_SOLVENTS:
                                    sol_name = re.search("solvent=(%s)" % sol_name, options, re.IGNORECASE)
                                    if sol_name:
                                        kwargs[token[0].casefold()][kw].append(sol_name.group(0))
                                        options = options.replace(sol_name.group(0), "")
                                        options = options.replace(",,", ",")
                                        options = options.strip(",")
                                        break
                            # from the gaussian manual:
                            # Spaces, tabs, commas, or forward slashes can be used in any combination
                            # to separate items within a line. Multiple spaces are treated as a single delimiter.
                            options = [x for x in re.split(r"[\t,]|\s{2,}", options) if x]
                            kwargs[token[0].casefold()][kw].extend(options)
                        read_kw = False
                        reading_kw = True
                        kw = ""
                        options = ""

                known_kwarg = True
                continue

            for option in two_layer:
                if token[0].casefold() == option:
                    value = token[1].split(maxsplit=1)
                    kwargs.setdefault(option, dict())
                    kwargs[option].setdefault(value[0], [])
                    kwargs[option][value[0]].append(value[1])
                    known_kwarg = True
                    break
            
            if known_kwarg:
                continue
            
            for option in one_layer:
                if token[0].casefold() == option:
                    kwargs.setdefault(option, [])
                    kwargs[option].append(token[1])
                    known_kwarg = True
                    break
            
            if known_kwarg:
                continue
            
            for option in theory_kwargs:
                if token[0].casefold() == option:
                    if option in kwargs:
                        raise InputError("duplicate keyword: %s" % option)
                    kwargs[option] = theory_kwargs[option](token[1])
                    known_kwarg = True
                    break
        
            if known_kwarg:
                continue
    
            if token[0].casefold() in ["basis", "high_basis", "medium_basis", "low_basis"]:
                basis_sets = BasisSet.parse_basis_str(token[1], cls=Basis)
                layer = None
                if "high" in token[0].casefold():
                    layer = "H"
                    high_basis.extend(basis_sets)
                if "medium" in token[0].casefold():
                    layer = "M"
                    medium_basis.extend(basis_sets)
                if "low" in token[0].casefold():
                    layer = "L"
                    low_basis.extend(basis_sets)
                if layer:
                    for b in basis_sets:
                        b.oniom_layer = layer
                else:
                    basis.extend(basis_sets)
                known_kwarg = True
    
            if known_kwarg:
                continue
            if token[0].casefold() in ["ecp", "high_ecp", "medium_ecp", "low_ecp"]:
                ecps = BasisSet.parse_basis_str(token[1], cls=ECP)
                layer = None
                if "high" in token[0].casefold():
                    layer = "H"
                    high_ecp.extend(ecps)
                if "medium" in token[0].casefold():
                    layer = "M"
                    medium_ecp.extend(ecps)
                if "low" in token[0].casefold():
                    layer = "L"
                    low_ecp.extend(ecps)
                if layer:
                    for b in ecps:
                        b.oniom_layer = layer
                else:
                    ecp.extend(ecps)
                known_kwarg = True
    
            if token[0].casefold() == "implicit_solvent":
                if solvent is not None:
                    raise InputError("duplicate entries for: implicit_solvent")
                solvent_info = token[1].split()
                if solvent_info[0].casefold() == "gas":
                    continue
                if len(solvent_info) != 2:
                    raise InputError("solvent setting should be 'solvent     model   name'")
                solvent = ImplicitSolvent(*solvent_info)
                known_kwarg = True
    
            if not known_kwarg:
                raise InputError("unknown theory setting: %s" % token[0])
 
        if not ecp:
            ecp = None
        basis_set = BasisSet(basis=basis, ecp=ecp) if basis else None 
        high_basis_set = BasisSet(basis=high_basis, ecp=high_ecp) if high_basis else None 
        medium_basis_set = BasisSet(basis=medium_basis, ecp=medium_ecp) if medium_basis else None 
        low_basis_set = BasisSet(basis=low_basis, ecp=low_ecp)
        # make sure kwarg matches program and each other
        # e.g. no link0 in orca, and no link0 with simple
        # comments use the same kwarg for all programs, so don't check those
        kwarg_type = None
        kwarg_types = {
            GAUSSIAN_POST: en.ProgramID.GAUSSIAN,
            GAUSSIAN_PRE_ROUTE: en.ProgramID.GAUSSIAN,
            GAUSSIAN_ROUTE: en.ProgramID.GAUSSIAN,
            GAUSSIAN_HIGH_ROUTE: en.ProgramID.GAUSSIAN,
            GAUSSIAN_MEDIUM_ROUTE: en.ProgramID.GAUSSIAN,
            GAUSSIAN_LOW_ROUTE: en.ProgramID.GAUSSIAN,
            GAUSSIAN_MM: en.ProgramID.GAUSSIAN,
            GAUSSIAN_ONIOM: en.ProgramID.GAUSSIAN,
            GAUSSIAN_MM_PARAMS: en.ProgramID.GAUSSIAN,
            GAUSSIAN_CONNECTIVITY: en.ProgramID.GAUSSIAN,
            ORCA_BLOCKS: en.ProgramID.ORCA,
            ORCA_ROUTE: en.ProgramID.ORCA,
            PSI4_AFTER_JOB: en.ProgramID.PSI4,
            PSI4_BEFORE_GEOM: en.ProgramID.PSI4,
            PSI4_JOB: en.ProgramID.PSI4,
            PSI4_SETTINGS: en.ProgramID.PSI4,
            QCHEM_REM: en.ProgramID.QCHEM,
            QCHEM_SETTINGS: en.ProgramID.QCHEM,
            XTB_COMMAND_LINE: en.ProgramID.XTB,
            XTB_CONTROL_BLOCKS: en.ProgramID.XTB,
        }
        for kw in kwargs:
            try:
                if kwarg_types[kw] != ps.program_id:
                    raise InputError("program is %s, but %s is for %s" % (
                        ps.program_id, kw, kwarg_types[kw]
                    ))
            except KeyError:
                pass
        theory = Theory(
            basis=basis_set,
            high_basis=high_basis_set,
            medium_basis=medium_basis_set,
            low_basis=low_basis_set,
            solvent=solvent,
            **kwargs
        )
        theory.charge = ps.charge
        theory.multiplicity = ps.multiplicity
        
        if not ps.theory:
            ps.theory = theory
        if state is not None:
            ps.state_theory[state] = theory

    for option in one_layer:
        section = "$%s" % option
        if section not in input_data:
            continue

        theory = ps.theory
        for item in input_data[section]:
            theory.kwargs.setdefault(option, list())
            state = re.search(r"state\s+(\d+)", item)
            if state:
                theory = ps.state_theories[state]
                continue
            else:
                theory.kwargs[option].append(item.strip())

    for option in two_layer:
        if option == "blocks":
            continue

        section = "$%s" % option
        if section not in input_data:
            continue


def remove_comments_and_blank_lines(input):
    """Return list of stripped lines without comments (#) or blank lines."""
    comments_gone = [line.split('#', maxsplit=1)[0].strip() for line in input]
    return [line for line in comments_gone if line]
