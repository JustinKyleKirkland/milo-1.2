#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""."""

import os

from milo import atom
from milo import enumerations as en
from milo import exceptions
from milo import output_handler


def get_program_handler(ps):
    """Return the configured solvent packing program handler."""
    if ps.solvent_packer is en.SolventPacker.PACKMOL:
        return PackmolHandler
    else:
        raise ValueError(f"Unknown solvent packing program "
                         f"{ps.solvent_packer}")


class SolventPackingHandler:
    """."""

    solvent_command = ""


class PackmolHandler(SolventPackingHandler):
    """."""

    solvent_command = "packmol"

    @classmethod
    def generate_packed_structure(cls, ps):
        """Add packed structure to program state."""
        input_file_name = "packmol_structure.inp"
        output_file_name = "packmol_structure.xyz"
        cls._call_packmol(input_file_name, output_file_name, ps)
        cls._parse_xyz(output_file_name, ps)

    @classmethod
    def _call_packmol(cls, input_file_name, output_file_name, ps):
        """Write Packmol input files and start Packmol job."""
        cls._prepare_input_files(input_file_name, output_file_name, ps)

        # Prevent packmol from printing to output file
        packmol_log = "packmol_" + ps.job_name + ".out"
        os.system(f"packmol < {input_file_name} > {packmol_log}")

    @classmethod
    def _prepare_input_files(cls, input_file_name, output_file_name, ps):
        """Write input files for a packmol calculation."""
        for solvent_name, _ in ps.solvents_to_pack:
            ps.solvent_structure_inputs[solvent_name].write_xyz(
                "packmol_" + solvent_name + ".xyz")

        output_handler.write_xyz_file(ps, "packmol_solute.xyz")

        with open(input_file_name, 'w') as packmol_file:  # PackMol input file
            packmol_file.write(f"tolerance {ps.packmol_tolerance}\n")
            packmol_file.write("filetype xyz\n")
            packmol_file.write(f"output {output_file_name}\n")
            # Packmol seed must be 4 byte int, [-2147483648 to 2147483647]
            seed = ps.random.seed
            if seed < -2147483648 or seed > 2147483647:
                seed = str(seed)[-9:]
            packmol_file.write(f"seed {seed}\n\n")

            packmol_file.write("structure packmol_solute.xyz\n")
            packmol_file.write("  number 1\n")
            packmol_file.write("  fixed 0. 0. 0. 0. 0. 0.\n")
            packmol_file.write("end structure\n\n")

            for solvent_name, number in ps.solvents_to_pack:
                packmol_file.write(f"structure packmol_{solvent_name}.xyz\n")
                packmol_file.write(f"  number {number}\n")
                if ps.boundary_shape == en.BoundaryShape.CUBE:
                    coord = ps.boundary_side_length / 2
                    packmol_file.write(
                        f"  inside box -{coord} -{coord} -{coord} {coord} {coord} {coord}\n"
                    )
                elif ps.boundary_shape == en.BoundaryShape.SPHERE:
                    coord = ps.boundary_side_length
                    packmol_file.write(
                        f"  inside sphere 0.0 0.0 0.0 {coord}\n"
                    )
                elif ps.boundary_shape == en.BoundaryShape.ELLIPSOID:
                    a, b, c = ps.boundary_side_length
                    packmol_file.write(
                        f"  inside ellipsoid 0.0 0.0 0.0 {a} {b} {c} 1\n"
                    )
                elif ps.boundary_shape == en.BoundaryShape.RECTANGLE:
                    x, y, z = ps.boundary_side_length
                    x /= 2
                    y /= 2
                    z /= 2
                    packmol_file.write(
                        f"  inside box -{x} -{y} -{z} {x} {y} {z}\n"
                    )
                elif ps.boundary_shape == en.BoundaryShape.CYLINDER:
                    r, h = ps.boundary_side_length
                    bottom = h / 2
                    packmol_file.write(
                        f"  inside cylinder -{bottom} 0.0 0.0   1.0 0.0 0.0   {r} {h}\n"
                    )
                packmol_file.write("end structure\n\n")

    @classmethod
    def _parse_xyz(cls, output_file_name, ps):
        """Parse position data into program state from given output file."""
        # Update molecule_groups and molecule_group_names
        atom_index = ps.number_atoms
        group_index = len(ps.molecule_groups)
        
        try:
            with open(output_file_name) as output_file:
                new_number_atoms = int(next(output_file, None))
                next(output_file, None)  # Advance past comment line in .xyz
                for _ in range(ps.number_atoms):
                    next(output_file, None)  # Advance past solute coordinates
                for line in output_file:
                    symbol, x, y, z = line.split()
                    ps.atoms.append(atom.Atom.from_symbol(symbol))
                    ps.structures[0].append(float(x), float(y), float(z),
                                            en.DistanceUnit.ANGSTROM)
        except FileNotFoundError:
            raise exceptions.SolventPackingProgramError(
                "Packmol was not able to create an output file. Please check "
                "that packmol is in your system PATH.")
        except ValueError:
            raise exceptions.SolventPackingProgramError(
                "The Packmol output (packed_structure.xyz) is not valid...")

        # ps.number_atoms = new_number_atoms
        for name, number in ps.solvents_to_pack:
            for _ in range(number):
                molecule_group = list()
                for _ in range(len(ps.solvent_structure_inputs[name])):
                    molecule_group.append(atom_index)
                    atom_index += 1
                ps.molecule_groups.append(molecule_group)
                ps.molecule_group_names[group_index] = name
                group_index += 1
