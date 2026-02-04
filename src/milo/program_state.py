#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Store data used throughout the simulation."""

import logging
from copy import deepcopy
import re

import numpy as np

from milo import containers
from milo import enumerations as en
from milo import random_number_generator as rng
from milo import solvent_structure_inputs as ssi

try:
    from AaronTools.atoms import Atom
    from AaronTools.oniomatoms import OniomAtom
    from AaronTools.geometry import Geometry
    from AaronTools.theory import Theory
    from AaronTools.utils.utils import combine_dicts
    WITH_AARONTOOLS = True
except (ImportError, ModuleNotFoundError):
    WITH_AARONTOOLS = False

class ProgramState:
    """Contain all the data used throughout the simulation."""

    def __init__(self):
        """Create all variables and set some to default values."""
        # Basic job data
        self.job_name = None
        self.multiplicity = None
        self.charge = None
        self.charge_spin_line = None
        self.atoms = list()
        self.molecule_groups = list()
        self.molecule_group_names = dict()  # index of molecule_groups to name
        self.molecule_group_charges = dict()
        self.molecule_group_types = dict()
        self.number_solute_atoms = None
        self.current_step = 0  # current_step is 0 for the first step
        self.first_step = True # first step is used to determine how to propagate with verlet
        self.step_size = containers.Time(0.75, en.TimeUnit.FEMTOSECOND)
        self.max_steps = None  # If None, no limit
        self.temperature = 298.15  # kelvin
        self.oniom_high = ""
        self.oniom_medium = ""
        self.oniom_low = ""
        self.link_atoms = []
        self.link_charges = []
        self.link_types = []
        self.link_bonds = []
        self.link_elements = []
        self.frozen = en.Partition.DEFAULT
        self.learning_rate = 1.0
        self.momentum_ratio = 0.1
        self.max_step_size = 0.25
        self.theory = None
        self.state_theory = dict()
        self.allow_scf_guess = False
        self.generate_connectivity_table = False
        self.remove_files = False
        self.print_info = list()
        self.other_info = dict()
        self.ignore_huge_forces = False
        self.add_force_job = True

        # things for the milo API
        self.oniom_high_indexes = set()
        self.gaussian_header = None  # "m06 6-31g(d,p)"
        self.gaussian_footer = None
        self.gaussian_template = list()
        self.bagel_template = list()

        # things needed for the ase API
        self.calculator = None
        self.ase_args = list()
        self.ase_kwargs = dict()
        self.fairchem_mlip = None
        self.fairchem_kwargs = dict()

        # enums for job control
        self.job_type = en.JobType.TRAJECTORY
        self.propagation_algorithm = en.PropagationAlgorithm.VELOCITY_VERLET

        # Initial velocity
        # translations
        self.translations = en.Partition.DEFAULT
        self.translational_energy_scalar = 1
        # rotations
        self.rotations = en.Partition.DEFAULT
        self.rotational_sampling = en.RotationalSampling.SYMMETRIC_TOP
        self.rotational_energy_scalar = 1
        # vibrations
        self.vibrations = en.Partition.DEFAULT
        self.vibrational_sampling = en.VibrationalSampling.QUASICLASSICAL
        self.vibrational_energy_scalar = 1
        self.phase_direction = en.PhaseDirection.RANDOM
        self.phase = None  # (1, 2)
        self.fixed_mode_directions = dict()  # maps mode number to 1 or -1
        self.fixed_vibrational_quanta = dict()  # maps mode number to quanta

        # Data added to at every time step
        self.structures = list()
        self.velocities = list()
        self.forces = list()
        self.accelerations = list()

        # Energies stored at every time step
        self.potential_energies = list()
        self.kinetic_energies = list()
        self.translationl_energies = list()
        # only used when len(molecule_groups) > 1
        self.solvent_kinetic_energies = list()
        self.solvent_translational_energies = list()

        # Frequency data
        self.frequencies = containers.Frequencies()
        self.reduced_masses = containers.Masses()
        self.force_constants = containers.ForceConstants()
        self.mode_displacements = list()  # [frequency index][atom index][xyz]
        # Solvent frequency data (dictionaries map name to data)
        self.solvent_frequencies = dict()  # name -> Frequencies()
        self.solvent_reduced_masses = dict()  # name -> Masses()
        self.solvent_force_constants = dict()  # name -> ForceConstants()
        self.solvent_mode_displacements = dict()  # name -> list()

        # Random Number Generation
        self.random = rng.RandomNumberGenerator()

        # Program information
        self.program_id = en.ProgramID.GAUSSIAN
        self.api_id = en.API.AARONTOOLS
        self.processor_count = None
        self.memory_amount = None

        # General solvent information
        self.boundary_side_length = None  # angstroms, None means no boundary
        self.boundary_shape = en.BoundaryShape.SPHERE

        # Solvent packing information
        self.solvent_structure_inputs = ssi.solvent_structure_inputs
        self.packmol_tolerance = 2.8
        self.solvent_packer = en.SolventPacker.PACKMOL
        self.solvents_to_pack = list()  # list of tuples: (name, number)

        # Flags to track what molecules groups crossed boundaries
        # (x_neg, x_pos, y_neg, y_pos, z_neg, z_pos)
        # True when outside boundary, false when inside boundary
        self.outside_boundary_flags = list()
        
        # temperature coupling
        self.thermostat_id = en.ThermostatID.NONE
        self.temperature_coupling_time = containers.Time(500, unit=en.TimeUnit.FEMTOSECOND)
        self.reference_temperature = self.temperature
        self.temperature_coupling_frequency = 1
        self.temperatures = list()

        # energy perturbation things
        self.sampling_bias_id = en.SamplingBias.NONE
        self.collective_variable = None
        self.bias_forces = list()
        self.bias_energies = list()
        # metadynamics things
        self.gaussian_biases = list()
        self.sample_bais = None
        self.deposition_stride = 50
        self.gaussian_height = containers.Energy(0.1, unit=en.EnergyUnit.KCAL_PER_MOLE)
        self.gaussian_width = 0.1
        # umbrella sampling things
        self.umbrella_constants = list()
        self.umbrella_centers = list()
        # constraint things
        self.constraints = []


        ########################
        # Spin Mix
        self.spinmixmethod = en.SpinMixMethod.NONE
        self.state_multiplicities = None
        self.state_coefficients = list()
        self.state_S2s = dict()
        self.coupling_matrix = None
        self.state_forces = list()
        self.state_energies = list()
        self.continue_excited_calculation_post_flip = True
        self.flip_threshold = None
        ########################

        # surface hopping data
        self.nacmes = []
        self.socmes = []
        self.current_electronic_state = 0
        self.initial_electronic_state = 0 # ground state
        self.number_of_electronic_states = 1
        self.intersystem_crossing = False
        self.number_of_basis_functions = None
        self.number_of_alpha_occupied = None
        self.number_of_alpha_virtual = None
        self.current_mo_coefficients = None
        self.previous_mo_coefficients = None
        self.current_ci_coefficients = None
        self.previous_ci_coefficients = None
        self.atomic_orbital_overlap = None
        self.electronic_propagation_steps = 20
        self.electronic_propagation_type = "coefficient"
        self.decoherence_correction = None
        self.ecd_parameter = containers.Energy(0.1, en.EnergyUnit.HARTREE)
        self.rho = np.zeros(
            (
                self.number_of_electronic_states,
                self.number_of_electronic_states,
            ),
            dtype=np.cdouble
        )
        self.spin_has_flipped = False

        self.end_conditions = []

    @property
    def number_atoms(self):
        return len(self.atoms)

    def setup_milo(self):
        """processes input options used by the milo API"""
        if self.oniom_high:
            for word in self.oniom_high.split(","):
                word = word.strip()
                if re.search(r"\d+-\d+", word):
                    low, high = sorted([int(i) for i in word.split("-")])
                    for i in range(low, high + 1):
                        self.oniom_high_indexes.add(i - 1)

                elif "-" not in word and word.isdigit():
                    self.oniom_high_indexes.add(int(word) - 1)
                
                elif word.casefold() == "solute":
                    for i, mol_group in enumerate(self.molecule_groups):
                        try:
                            name = self.molecule_group_names[i]
                        except KeyError:
                            name = ""
                        if name == "" or name.casefold() == "solute":
                            for j in mol_group:
                                self.oniom_high_indexes.add(j)
                        
                elif word.casefold() == "solvent":
                    for i, mol_group in enumerate(self.molecule_groups):
                        try:
                            name = self.molecule_group_names[i]
                        except KeyError:
                            name = ""
                        if name != "" and name.casefold() != "solute":
                            for j in mol_group:
                                self.oniom_high_indexes.add(j)
                        
                else:
                    raise RuntimeError("oniom high layer must be given as a list of integers, or as 'solute' or 'solvent'")
        
        # check if any indices don't correspond to atoms
        for i in self.oniom_high_indexes:
            if i < 0:
                raise RuntimeError("oniom high indices must be positive integers, got %i" % (i + 1))
            try:
                self.atoms[i]
            except IndexError:
                raise RuntimeError(
                    "oniom_high list included %i which does not correspond to an atom (there are %i atoms)" % 
                    (i + 1, len(self.atoms))
                )

    def setup_theory(self):
        """takes input settings and turns them into AaronTools Theorys"""
        log = logging.getLogger()
        self.theory.processors = self.processor_count
        self.theory.memory = self.memory_amount
        """sets up AaronTools Theory"""
        def _setup_theory(theory, program_state, layers, mult):
            if self.add_force_job:
                self.theory.job_type = "force"
            charge = program_state.charge
            if charge is not None:
                if layers:
                    mult = [mult for i in range(0, layers + 1)]
                    charge = [charge for i in range(0, layers + 1)]
                theory.multiplicity = mult
                theory.charge = charge
            else:
                charge_mult = program_state.charge_spin_line.split()
                theory.charge = []
                for i in range(0, len(charge_mult), 2):
                    charge = charge_mult[i]
                    mult = charge_mult[i + 1]
                    theory.charge.append(charge)
                    theory.multiplicity.append(mult)

            if theory.basis:
                theory.basis.refresh_elements(program_state.geometry)

            if program_state.processor_count:
                theory.processors = program_state.processor_count
            if program_state.memory_amount:
                theory.memory = program_state.memory_amount

            log.debug("setup connectivity: %s" %  program_state.generate_connectivity_table)
            if program_state.generate_connectivity_table:
                if program_state.program_id == en.ProgramID.GAUSSIAN:
                    conntable = []
                    program_state.geometry.refresh_connected()
                    ndx = {a: i for i, a in enumerate(program_state.geometry.atoms)}
                    for i, a in enumerate(program_state.geometry.atoms):
                        con = " %5i" % (i + 1)
                        for neighbor in a.connected:
                            j = ndx[neighbor]
                            if j < i:
                                continue
                            con += " %5i" % (j + 1)
                            bo = float(a.bond_order(neighbor))
                            con += " %.1f" % bo
                        conntable.append(con)
                    theory.kwargs.setdefault("connectivity", [])
                    theory.kwargs["connectivity"].extend(conntable)
                    theory.kwargs.setdefault("route", {})
                    theory.kwargs["route"].setdefault("geom", [])
                    theory.kwargs = combine_dicts(  
                        theory.kwargs,
                        {"route": {"geom": ["connectivity"]}}
                    )
                else:
                    raise NotImplementedError("can only generate connectivity tables for Gaussian")
        

        self.geometry = Geometry(
            [Atom(a.symbol, np.zeros(3), name=str(i+1)) for i, a in enumerate(self.atoms)],
            refresh_ranks=False,
            refresh_connected=False,
        )
        self.geometry.coords = self.structures[-1].as_angstrom()
        for ndx in self.molecule_groups[0]:
            self.geometry.atoms[ndx].tags.add("solute")
        for group in self.molecule_groups[1:]:
            for ndx in group:
                self.geometry.atoms[ndx].tags.add("solvent")

        if self.molecule_group_charges:
            for i, mol_group in enumerate(self.molecule_groups):
                try:
                    name = self.molecule_group_names[i]
                except KeyError:
                    name = ""
                for j, q in zip(mol_group, self.molecule_group_charges[name]):
                    atom = self.geometry.atoms[j]
                    if not isinstance(atom, OniomAtom):
                        self.geometry.atoms[j] = OniomAtom(
                            element=self.geometry.atoms[j].element,
                            coords=self.geometry.atoms[j].coords,
                            name=self.geometry.atoms[j].name,
                        )
                    self.geometry.atoms[j].charge = q
                    self.geometry.atoms[j].tags.update(atom.tags)

        if self.molecule_group_types:
            for i, mol_group in enumerate(self.molecule_groups):
                try:
                    name = self.molecule_group_names[i]
                except KeyError:
                    name = ""
                for j, t in zip(mol_group, self.molecule_group_types[name]):
                    atom = self.geometry.atoms[j]
                    if not isinstance(atom, OniomAtom):
                        self.geometry.atoms[j] = OniomAtom(
                            element=atom.element,
                            coords=atom.coords,
                            name=atom.name,
                        )
                    self.geometry.atoms[j].atomtype = t
                    self.geometry.atoms[j].tags.update(atom.tags)
       
        layers = sum(getattr(self.theory, x) is not None for x in [
            "high_method",
            "medium_method",
            "low_method",
        ])
        
        _setup_theory(self.theory, self, layers, self.multiplicity)

        if layers:
            for i, atom in enumerate(self.geometry.atoms):
                if not isinstance(atom, OniomAtom):
                    self.geometry.atoms[i] = OniomAtom(
                        element=atom.element,
                        coords=atom.coords,
                        name=str(i+1),
                        charge=getattr(atom, "charge", ""),
                        atomtype=getattr(atom, "atomtype", ""),
                    )
                    self.geometry.atoms[i].tags.update(atom.tags)
            
            high_atoms = self.geometry.find(self.oniom_high)
            for atom in high_atoms:
                atom.layer = "H"

            if self.oniom_medium:
                medium_atoms = self.geometry.find(self.oniom_medium)
                for atom in medium_atoms:
                    if atom.layer:
                        raise RuntimeError("atom %s is in multiple ONIOM layers" % atom.name)
                    atom.layer = "M"
    
            if self.oniom_low:
                low_atoms = self.geometry.find(self.oniom_low)
                for atom in low_atoms:
                    if atom.layer:
                        raise RuntimeError("atom %s is in multiple ONIOM layers" % atom.name)
                    atom.layer = "L"
            
            layer_order = {"H": 3, "M": 2, "L": 1}
            # if no link bonds were given, check to see if there are any
            # and add them if needed
            determined_connected = False
            if not self.link_bonds:
                link_atoms = self.geometry.find(self.link_atoms)
                for atom in link_atoms:
                    atom.link_info["element"] = "H"
                    if not atom.connected and not determined_connected:
                        self.geometry.refresh_connected()
                        determined_connected = True
                    for neighbor in atom.connected:
                        if neighbor.layer != atom.layer and layer_order[atom.layer] < layer_order[neighbor.layer]:
                            atom.link_info["connected"] = neighbor.name

            else:
                for bond in self.link_bonds:
                    atoms = self.geometry.find(bond)
                    if len(atoms) != 2:
                        raise RuntimeError(
                            "atoms must be given in comma-separated pairs for link_bonds (got %s)\n" % bond + \
                            "e.g. 'link_bonds 1,40 30,41' defines the bond between 1 and 40 to\n"
                            "involve a link atom, and the bond between 30 and 41 to involve a link atom"
                        )
                    atom1, atom2 = atoms
                    if layer_order[atom1.layer] < layer_order[atom2.layer]:
                        atom1.link_info["connected"] = atom2.name
                        atom1.link_info["element"] = "H"
                    if layer_order[atom2.layer] < layer_order[atom1.layer]:
                        atom2.link_info["connected"] = atom1.name
                        atom2.link_info["element"] = "H"

            if self.link_charges:
                for (i, charge) in self.link_charges:
                    atoms = self.geometry.find(i)
                    for atom in atoms:
                        atom.link_info["charge"] = charge

            if self.link_types:
                for (i, atom_type) in self.link_types:
                    atoms = self.geometry.find(i)
                    for atom in atoms:
                        atom.link_info["atomtype"] = atom_type

            if self.link_elements:
                for (i, element) in self.link_elements:
                    atoms = self.geometry.find(i)
                    for atom in atoms:
                        atom.link_info["element"] = element

            if not all(atom.layer for atom in self.geometry.atoms):
                raise RuntimeError(
                    "there are atoms not in an ONIOM layer:%s\n" % ", ".join(
                        [atom.name for atom in self.geometry.atoms if not atom.layer]
                    )
                )

        if self.state_multiplicities:
            for i, mult in enumerate(self.state_multiplicities):
                try:
                    theory = self.state_theory[i]
                    for kw in self.theory.kwargs:
                        if kw not in theory.kwargs:
                            theory.kwargs[kw] = self.theory.kwargs[kw]
                except KeyError:
                    theory = self.theory.copy()
                    self.state_theory[i] = theory
                
                _setup_theory(theory, self, layers, mult)

    def append_structure(self, structure):
        """Safely append structure, accounting for frozen molecule groups."""
        if not self.frozen:
            self.structures.append(structure)
        else:
            previous_structure = self.structures[-1]
            for group_index in self.frozen:
                for atom_index in self.molecule_groups[group_index]:
                    x, y, z = previous_structure.as_angstrom(atom_index)
                    structure.alter(atom_index, x, y, z,
                                    en.DistanceUnit.ANGSTROM)
            self.structures.append(structure)

    def get_molecule_group_COM(self, molecule_group, time_step=-1):
        """
        Return the center of mass position of the atoms in the group.

        molecule_group is the list of atom indices that correspond to a single
        molecule. For example, [11, 12, 13]. It is NOT the index of the list in
        self.molecule_groups.
        """
        total_mass = 0
        x_COM = 0
        y_COM = 0
        z_COM = 0

        for atom_index in molecule_group:
            x, y, z = self.structures[time_step].as_angstrom(atom_index)
            mass = self.atoms[atom_index].mass
            total_mass += mass
            x_COM += mass * x
            y_COM += mass * y
            z_COM += mass * z

        x_COM = x_COM / total_mass
        y_COM = y_COM / total_mass
        z_COM = z_COM / total_mass

        position_COM = containers.Positions()
        position_COM.append(x_COM, y_COM, z_COM, en.DistanceUnit.ANGSTROM)
        return position_COM

    def get_molecule_group_COM_velocity(self, molecule_group, time_step=-1):
        """
        Return the center of mass velocity of the atoms in the group.

        molecule_group is the list of atom indices that correspond to a single
        molecule. For example, [11, 12, 13]. It is NOT the index of the list in
        self.molecule_groups.
        """
        total_mass = 0
        x_COM_vel = 0
        y_COM_vel = 0
        z_COM_vel = 0

        for atom_index in molecule_group:
            x, y, z = self.velocities[time_step].as_meter_per_sec(atom_index)
            mass = self.atoms[atom_index].mass
            total_mass += mass
            x_COM_vel += mass * x
            y_COM_vel += mass * y
            z_COM_vel += mass * z

        x_COM_vel = x_COM_vel / total_mass
        y_COM_vel = y_COM_vel / total_mass
        z_COM_vel = z_COM_vel / total_mass

        velocity_COM = containers.Velocities()
        velocity_COM.append(x_COM_vel, y_COM_vel, z_COM_vel,
                            en.VelocityUnit.METER_PER_SEC)
        return velocity_COM

    def set_boundary_flags(self):
        """Set flags for each molecule group if COM is outside box."""
        if self.boundary_side_length is None:
            self.outside_boundary_flags = [
                [False] * 6 for _ in range(len(self.molecule_groups))]
            return

        self.outside_boundary_flags = list()

        for molecule_group in self.molecule_groups:
            if not molecule_group:
                if self.boundary_shape == en.BoundaryShape.CUBE:
                    self.outside_boundary_flags.append([False] * 6)
                elif self.boundary_shape == en.BoundaryShape.SPHERE:
                    self.outside_boundary_flags.append(False)
                continue
            COM = self.get_molecule_group_COM(molecule_group, -1)
            x, y, z = COM.as_angstrom(0)

            if self.boundary_shape == en.BoundaryShape.CUBE:
                x_neg = (x < -1 * self.boundary_side_length / 2)
                x_pos = (x > self.boundary_side_length / 2)
                y_neg = (y < -1 * self.boundary_side_length / 2)
                y_pos = (y > self.boundary_side_length / 2)
                z_neg = (z < -1 * self.boundary_side_length / 2)
                z_pos = (z > self.boundary_side_length / 2)
    
                self.outside_boundary_flags.append(
                    [x_neg, x_pos, y_neg, y_pos, z_neg, z_pos]
                )
            
            elif self.boundary_shape == en.BoundaryShape.RECTANGLE:
                x_neg = (x < -1 * self.boundary_side_length[0] / 2)
                x_pos = (x > self.boundary_side_length[0] / 2)
                y_neg = (y < -1 * self.boundary_side_length[1] / 2)
                y_pos = (y > self.boundary_side_length[1] / 2)
                z_neg = (z < -1 * self.boundary_side_length[2] / 2)
                z_pos = (z > self.boundary_side_length[2] / 2)
    
                self.outside_boundary_flags.append(
                    [x_neg, x_pos, y_neg, y_pos, z_neg, z_pos]
                )
            
            elif self.boundary_shape == en.BoundaryShape.SPHERE:
                r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
                self.outside_boundary_flags.append(
                    r > self.boundary_side_length
                )
            
            elif self.boundary_shape == en.BoundaryShape.ELLIPSOID:
                r = (
                    x ** 2 / self.boundary_side_length[0] ** 2 +
                    y ** 2 / self.boundary_side_length[1] ** 2 +
                    z ** 2 / self.boundary_side_length[2] ** 2
                )
                self.outside_boundary_flags.append(r > 1)
            
            elif self.boundary_shape == en.BoundaryShape.CYLINDER:
                r = np.sqrt(y ** 2 + z ** 2)
                outside_circle = r > self.boundary_side_length[0]
                outside_top = x > self.boundary_side_length[1] / 2
                outside_bottom = x < -self.boundary_side_length[1] / 2
                self.outside_boundary_flags.append([
                    outside_circle,
                    outside_top,
                    outside_bottom,
                ])

    def get_COM_translated_structure(self, time_step=-1, update_ps=False):
        """
        Translate COM across boundaries for molecule group if flagged.

        If self.boundary_side_length is None, it returns the unmodified
        structure.

        This uses the molecule_group_outside_boundary_flags from program state.
        If the flag is set, every atom in the molecule_group will be translated
        across the cube boundary by the difference between the COM and the cube
        edge. When the COM is outside the boundary, this puts the molecule back
        inside. When the COM is inside the boundary, this will put the molecule
        outside the cube.
        """
        if self.boundary_side_length is None:
            return self.structures[time_step]

        if update_ps:
            structure = self.structures[time_step]
        else:
            structure = deepcopy(self.structures[time_step])

        for boundary_flags, molecule_group in zip(self.outside_boundary_flags,
                                                  self.molecule_groups):
            if not molecule_group:
                continue
            
            if (
                self.boundary_shape == en.BoundaryShape.CUBE
                and any(boundary_flags)
            ):

                border_neg = -0.5 * self.boundary_side_length
                border_pos = 0.5 * self.boundary_side_length

                x_neg, x_pos, y_neg, y_pos, z_neg, z_pos = boundary_flags
    
                COM = self.get_molecule_group_COM(molecule_group, time_step)
                x_COM, y_COM, z_COM = COM.as_angstrom(0)
    
                if x_neg:
                    delta = -2 * (x_COM - border_neg)
                    for atom_index in molecule_group:
                        old_x, y, z = structure.as_angstrom(atom_index)
                        new_x = old_x + delta
                        structure.alter(atom_index, new_x, y, z,
                                        en.DistanceUnit.ANGSTROM)
                if x_pos:
                    delta = -2 * (x_COM - border_pos)
                    for atom_index in molecule_group:
                        old_x, y, z = structure.as_angstrom(atom_index)
                        new_x = old_x + delta
                        structure.alter(atom_index, new_x, y, z,
                                        en.DistanceUnit.ANGSTROM)
                if y_neg:
                    delta = -2 * (y_COM - border_neg)
                    for atom_index in molecule_group:
                        x, old_y, z = structure.as_angstrom(atom_index)
                        new_y = old_y + delta
                        structure.alter(atom_index, x, new_y, z,
                                        en.DistanceUnit.ANGSTROM)
                if y_pos:
                    delta = -2 * (y_COM - border_pos)
                    for atom_index in molecule_group:
                        x, old_y, z = structure.as_angstrom(atom_index)
                        new_y = old_y + delta
                        structure.alter(atom_index, x, new_y, z,
                                        en.DistanceUnit.ANGSTROM)
                if z_neg:
                    delta = -2 * (z_COM - border_neg)
                    for atom_index in molecule_group:
                        x, y, old_z = structure.as_angstrom(atom_index)
                        new_z = old_z + delta
                        structure.alter(atom_index, x, y, new_z,
                                        en.DistanceUnit.ANGSTROM)
                if z_pos:
                    delta = -2 * (z_COM - border_pos)
                    for atom_index in molecule_group:
                        x, y, old_z = structure.as_angstrom(atom_index)
                        new_z = old_z + delta
                        structure.alter(atom_index, x, y, new_z,
                                        en.DistanceUnit.ANGSTROM)

            elif (
                self.boundary_shape == en.BoundaryShape.RECTANGLE
                and any(boundary_flags)
            ):

                x_border_neg = -0.5 * self.boundary_side_length[0]
                x_border_pos = 0.5 * self.boundary_side_length[0]
                y_border_neg = -0.5 * self.boundary_side_length[1]
                y_border_pos = 0.5 * self.boundary_side_length[1]
                z_border_neg = -0.5 * self.boundary_side_length[2]
                z_border_pos = 0.5 * self.boundary_side_length[2]

                x_neg, x_pos, y_neg, y_pos, z_neg, z_pos = boundary_flags
    
                COM = self.get_molecule_group_COM(molecule_group, time_step)
                x_COM, y_COM, z_COM = COM.as_angstrom(0)
    
                if x_neg:
                    delta = -2 * (x_COM - x_border_neg)
                    for atom_index in molecule_group:
                        old_x, y, z = structure.as_angstrom(atom_index)
                        new_x = old_x + delta
                        structure.alter(atom_index, new_x, y, z,
                                        en.DistanceUnit.ANGSTROM)
                if x_pos:
                    delta = -2 * (x_COM - x_border_pos)
                    for atom_index in molecule_group:
                        old_x, y, z = structure.as_angstrom(atom_index)
                        new_x = old_x + delta
                        structure.alter(atom_index, new_x, y, z,
                                        en.DistanceUnit.ANGSTROM)
                if y_neg:
                    delta = -2 * (y_COM - y_border_neg)
                    for atom_index in molecule_group:
                        x, old_y, z = structure.as_angstrom(atom_index)
                        new_y = old_y + delta
                        structure.alter(atom_index, x, new_y, z,
                                        en.DistanceUnit.ANGSTROM)
                if y_pos:
                    delta = -2 * (y_COM - y_border_pos)
                    for atom_index in molecule_group:
                        x, old_y, z = structure.as_angstrom(atom_index)
                        new_y = old_y + delta
                        structure.alter(atom_index, x, new_y, z,
                                        en.DistanceUnit.ANGSTROM)
                if z_neg:
                    delta = -2 * (z_COM - z_border_neg)
                    for atom_index in molecule_group:
                        x, y, old_z = structure.as_angstrom(atom_index)
                        new_z = old_z + delta
                        structure.alter(atom_index, x, y, new_z,
                                        en.DistanceUnit.ANGSTROM)
                if z_pos:
                    delta = -2 * (z_COM - z_border_pos)
                    for atom_index in molecule_group:
                        x, y, old_z = structure.as_angstrom(atom_index)
                        new_z = old_z + delta
                        structure.alter(atom_index, x, y, new_z,
                                        en.DistanceUnit.ANGSTROM)
            
            elif (
                self.boundary_shape == en.BoundaryShape.CYLINDER
                and any(boundary_flags)
            ):
                outside_circle, outside_top, outside_bottom = boundary_flags
    
                COM = self.get_molecule_group_COM(molecule_group, time_step)
                x_COM, y_COM, z_COM = COM.as_angstrom(0)
    
                if outside_top:
                    delta = -2 * (x_COM - self.boundary_side_length[1] / 2)
                    for atom_index in molecule_group:
                        old_x, y, z = structure.as_angstrom(atom_index)
                        new_x = old_x + delta
                        structure.alter(atom_index, new_x, y, z,
                                        en.DistanceUnit.ANGSTROM)
                
                if outside_bottom:
                    delta = -2 * (x_COM + self.boundary_side_length[1] / 2)
                    for atom_index in molecule_group:
                        old_x, y, z = structure.as_angstrom(atom_index)
                        new_x = old_x + delta
                        structure.alter(atom_index, new_x, y, z,
                                        en.DistanceUnit.ANGSTROM)
            
                if outside_circle:
                    r_vec = np.array([0, y_COM, z_COM])
                    r_unit = r_vec / np.linalg.norm(r_vec)
                    mag = np.linalg.norm(r_vec) - self.boundary_side_length[0]
                    delta = -2 * mag * r_unit
                    for atom_index in molecule_group:
                        x, old_y, old_z = structure.as_angstrom(atom_index)
                        structure.alter(
                            atom_index,
                            x,
                            old_y + delta[1],
                            old_z + delta[2],
                            en.DistanceUnit.ANGSTROM,
                        )
            
            elif (
                self.boundary_shape == en.BoundaryShape.SPHERE
                and boundary_flags
            ):
                COM = self.get_molecule_group_COM(molecule_group, time_step)
                x_COM, y_COM, z_COM = COM.as_angstrom(0)
                r_vec = np.array([x_COM, y_COM, z_COM])
                r_unit = r_vec / np.linalg.norm(r_vec)
                mag = np.linalg.norm(r_vec) - self.boundary_side_length
                delta = -2 * mag * r_unit
                for atom_index in molecule_group:
                    old_x, old_y, old_z = structure.as_angstrom(atom_index)
                    structure.alter(
                        atom_index,
                        old_x + delta[0],
                        old_y + delta[1],
                        old_z + delta[2],
                        en.DistanceUnit.ANGSTROM,
                    )
            
            elif (
                self.boundary_shape == en.BoundaryShape.ELLIPSOID
                and boundary_flags
            ):
                COM = self.get_molecule_group_COM(molecule_group, time_step)
                x_COM, y_COM, z_COM = COM.as_angstrom(0)
                r_vec = np.array([
                    x_COM / self.boundary_side_length[0],
                    y_COM / self.boundary_side_length[1],
                    z_COM / self.boundary_side_length[2]
                ])
                r_unit = r_vec / np.linalg.norm(r_vec)
                mag = np.linalg.norm(r_vec) - 1
                delta = -2 * mag * r_unit
                delta[0] *= self.boundary_side_length[0]
                delta[1] *= self.boundary_side_length[1]
                delta[2] *= self.boundary_side_length[2]
                for atom_index in molecule_group:
                    old_x, old_y, old_z = structure.as_angstrom(atom_index)
                    structure.alter(
                        atom_index,
                        old_x + delta[0],
                        old_y + delta[1],
                        old_z + delta[2],
                        en.DistanceUnit.ANGSTROM,
                    )
            
        return structure

    def get_COM_corrected_velocities(self, update_ps=False):
        """
        Reflect COM velocity after boundary cross.

        If self.boundary_side_length is None, it returns the unmodified
        velocities.
        """
        # in general, new velocity v_out is
        # v_out = v_in - 2 * dot(r_perp, v_in) * r_perp
        # where v_in is the velocity the molecule's center of
        # mass has when is crosses the boundary
        # r_perp is the unit vector perpendicular to the surface
        # where the molecule exited
        if self.boundary_side_length is None:
            return self.velocities[-1]

        if update_ps:
            velocities = self.velocities[-1]
        else:
            velocities = deepcopy(self.velocities[-1])

        for boundary_flags, molecule_group in zip(self.outside_boundary_flags,
                                                  self.molecule_groups):
            if not molecule_group:
                continue
            
            if (
                self.boundary_shape == en.BoundaryShape.CUBE
                and any(boundary_flags)
            ):
                print("at least one molecule crossed the boundary")
                x_neg, x_pos, y_neg, y_pos, z_neg, z_pos = boundary_flags
                COM = self.get_molecule_group_COM_velocity(molecule_group)
                x_COM, y_COM, z_COM = COM.as_meter_per_sec(0)
    
                if x_neg or x_pos:
                    delta = -2 * x_COM
                    for atom_index in molecule_group:
                        old_x, y, z = velocities.as_meter_per_sec(atom_index)
                        new_x = old_x + delta
                        velocities.alter(atom_index, new_x, y, z,
                                        en.VelocityUnit.METER_PER_SEC)
                if y_neg or y_pos:
                    delta = -2 * y_COM
                    for atom_index in molecule_group:
                        x, old_y, z = velocities.as_meter_per_sec(atom_index)
                        new_y = old_y + delta
                        velocities.alter(atom_index, x, new_y, z,
                                        en.VelocityUnit.METER_PER_SEC)
                if z_neg or z_pos:
                    delta = -2 * z_COM
                    for atom_index in molecule_group:
                        x, y, old_z = velocities.as_meter_per_sec(atom_index)
                        new_z = old_z + delta
                        velocities.alter(atom_index, x, y, new_z,
                                        en.VelocityUnit.METER_PER_SEC)
            
            elif (
                self.boundary_shape == en.BoundaryShape.RECTANGLE
                and any(boundary_flags)
            ):
                print("at least one molecule crossed the boundary")
                x_neg, x_pos, y_neg, y_pos, z_neg, z_pos = boundary_flags
                COM = self.get_molecule_group_COM_velocity(molecule_group)
                x_COM, y_COM, z_COM = COM.as_meter_per_sec(0)
    
                if x_neg or x_pos:
                    delta = -2 * x_COM
                    for atom_index in molecule_group:
                        old_x, y, z = velocities.as_meter_per_sec(atom_index)
                        new_x = old_x + delta
                        velocities.alter(atom_index, new_x, y, z,
                                        en.VelocityUnit.METER_PER_SEC)
                if y_neg or y_pos:
                    delta = -2 * y_COM
                    for atom_index in molecule_group:
                        x, old_y, z = velocities.as_meter_per_sec(atom_index)
                        new_y = old_y + delta
                        velocities.alter(atom_index, x, new_y, z,
                                        en.VelocityUnit.METER_PER_SEC)
                if z_neg or z_pos:
                    delta = -2 * z_COM
                    for atom_index in molecule_group:
                        x, y, old_z = velocities.as_meter_per_sec(atom_index)
                        new_z = old_z + delta
                        velocities.alter(atom_index, x, y, new_z,
                                        en.VelocityUnit.METER_PER_SEC)
            
            elif (
                self.boundary_shape == en.BoundaryShape.CYLINDER
                and any(boundary_flags)
            ):
                print("at least one molecule crossed the boundary")
                outside_circle, outside_top, outside_bottom = boundary_flags
                COM = self.get_molecule_group_COM_velocity(molecule_group)
                x_COM, y_COM, z_COM = COM.as_meter_per_sec(0)
    
                if outside_bottom or outside_top:
                    delta = -2 * x_COM
                    for atom_index in molecule_group:
                        old_x, y, z = velocities.as_meter_per_sec(atom_index)
                        new_x = old_x + delta
                        velocities.alter(atom_index, new_x, y, z,
                                        en.VelocityUnit.METER_PER_SEC)
                
                if outside_circle:
                    COM = self.get_molecule_group_COM(molecule_group, -1)
                    x, y, z = COM.as_angstrom(0)
                    com_vec = np.array([0, y, z])
                    com_unit = com_vec / np.linalg.norm(com_vec)
                    vel_vec = np.array([0, y_COM, z_COM])
                    ovl = np.dot(com_unit, vel_vec)
                    delta = -2 * ovl * com_unit
                    for atom_index in molecule_group:
                        x, y, z = velocities.as_meter_per_sec(atom_index)
                        velocities.alter(
                            atom_index,
                            x,
                            y + delta[1],
                            z + delta[2],
                            en.VelocityUnit.METER_PER_SEC
                        )

            elif (
                self.boundary_shape == en.BoundaryShape.SPHERE
                and boundary_flags
            ):
                print("at least one molecule crossed the boundary")
                COM = self.get_molecule_group_COM_velocity(molecule_group)
                x_COM, y_COM, z_COM = COM.as_meter_per_sec(0)
                COM = self.get_molecule_group_COM(molecule_group, -1)
                x, y, z = COM.as_angstrom(0)
                com_vec = np.array([x, y, z])
                com_unit = com_vec / np.linalg.norm(com_vec)
                vel_vec = np.array([x_COM, y_COM, z_COM])
                ovl = np.dot(com_unit, vel_vec)
                delta = -2 * ovl * com_unit
                for atom_index in molecule_group:
                    old_x, old_y, old_z = velocities.as_meter_per_sec(atom_index)
                    velocities.alter(
                        atom_index,
                        old_x + delta[0],
                        old_y + delta[1],
                        old_z + delta[2],
                        en.VelocityUnit.METER_PER_SEC,
                    )

            elif (
                self.boundary_shape == en.BoundaryShape.ELLIPSOID
                and boundary_flags
            ):
                print("at least one molecule crossed the boundary")
                COM = self.get_molecule_group_COM_velocity(molecule_group)
                x_COM, y_COM, z_COM = COM.as_meter_per_sec(0)
                COM = self.get_molecule_group_COM(molecule_group, -1)
                x, y, z = COM.as_angstrom(0)
                perp_vec = 2 * np.array([
                    x / self.boundary_side_length[0] ** 2,
                    y / self.boundary_side_length[1] ** 2,
                    z / self.boundary_side_length[2] ** 2
                ])
                perp_unit = perp_vec / np.linalg.norm(perp_vec)
                vel_vec = np.array([
                    x_COM,
                    y_COM,
                    z_COM
                ])
                ovl = np.dot(perp_unit, vel_vec)
                delta = -2 * ovl * perp_unit

                for atom_index in molecule_group:
                    old_x, old_y, old_z = velocities.as_meter_per_sec(atom_index)
                    velocities.alter(
                        atom_index,
                        old_x + delta[0],
                        old_y + delta[1],
                        old_z + delta[2],
                        en.VelocityUnit.METER_PER_SEC,
                    )
                    old_x, old_y, old_z = velocities.as_meter_per_sec(atom_index)

        return velocities

    def set_partitions(self):
        """
        Replace en.Partitions with lists of indexes of molecule groups.

        For example:
        en.Partition.NONE    -->  []
        en.Partition.ALL     -->  [0, 1, 2, ... ]
        en.Partition.SOLUTE  -->  [0]
        en.Partition.SOLVENT -->  [1, 2, ... ]

        self.translation, self.rotations, and self.vibrations must be set after
        input parsing and possible solvent packing. The behavior of
        en.Partition.DEFAULT is dependent on job type (trajectory vs
        equilibration).
        """
        if isinstance(self.translations, en.Partition):
            if self.translations is en.Partition.DEFAULT:
                if self.job_type is en.JobType.TRAJECTORY:
                    self.translations = en.Partition.NONE
                elif self.job_type is en.JobType.EQUILIBRATION:
                    self.translations = en.Partition.SOLVENT

            if self.translations is en.Partition.ALL:
                self.translations = list(range(len(self.molecule_groups)))
            elif self.translations is en.Partition.NONE:
                self.translations = []
            elif self.translations is en.Partition.SOLVENT:
                self.translations = list(range(1, len(self.molecule_groups)))
            elif self.translations is en.Partition.SOLUTE:
                self.translations = [0]

        if isinstance(self.rotations, en.Partition):
            if self.rotations is en.Partition.DEFAULT:
                if self.job_type is en.JobType.TRAJECTORY:
                    self.rotations = en.Partition.NONE
                elif self.job_type is en.JobType.EQUILIBRATION:
                    self.rotations = en.Partition.SOLVENT

            if self.rotations is en.Partition.ALL:
                self.rotations = list(range(len(self.molecule_groups)))
            elif self.rotations is en.Partition.NONE:
                self.rotations = []
            elif self.rotations is en.Partition.SOLVENT:
                self.rotations = list(range(1, len(self.molecule_groups)))
            elif self.rotations is en.Partition.SOLUTE:
                self.rotations = [0]

        if isinstance(self.vibrations, en.Partition):
            if self.vibrations is en.Partition.DEFAULT:
                if self.job_type is en.JobType.TRAJECTORY:
                    self.vibrations = en.Partition.SOLUTE
                elif self.job_type is en.JobType.EQUILIBRATION:
                    self.vibrations = en.Partition.SOLVENT

            if self.vibrations is en.Partition.ALL:
                self.vibrations = list(range(len(self.molecule_groups)))
            elif self.vibrations is en.Partition.NONE:
                self.vibrations = []
            elif self.vibrations is en.Partition.SOLVENT:
                self.vibrations = list(range(1, len(self.molecule_groups)))
            elif self.vibrations is en.Partition.SOLUTE:
                self.vibrations = [0]

        if isinstance(self.frozen, en.Partition):
            if self.frozen is en.Partition.DEFAULT:
                if self.job_type is en.JobType.TRAJECTORY:
                    self.frozen = en.Partition.NONE
                elif self.job_type is en.JobType.EQUILIBRATION:
                    self.frozen = en.Partition.SOLUTE

            if self.frozen is en.Partition.ALL:
                self.frozen = list(range(len(self.molecule_groups)))
            elif self.frozen is en.Partition.NONE:
                self.frozen = []
            elif self.frozen is en.Partition.SOLVENT:
                self.frozen = list(range(1, len(self.molecule_groups)))
            elif self.frozen is en.Partition.SOLUTE:
                self.frozen = [0]
