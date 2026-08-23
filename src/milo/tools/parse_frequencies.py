#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create a Milo input file from a frequency calculation.

It must be a Gaussian 09 or 16 high-precision frequency calculation. You
request this with '# freq=(hpmodes) ... '.
"""

import argparse
import sys
import re
from warnings import warn

from milo import atom
from milo import containers
from milo import enumerations as en
from milo import exceptions
from milo import output_handler as out
from milo.program_state import ProgramState
from AaronTools.fileIO import FileReader, read_types
from AaronTools.geometry import Geometry
from AaronTools.theory import Theory, Method, TDDFTJob
from AaronTools.theory.implicit_solvent import _KNOWN_GAUSSIAN_SOLVENTS

import numpy as np

def main():
    """Parse frequency file and print to new Milo input."""
    parser = argparse.ArgumentParser(
        description="Make a Milo input file "
        "from a high-precision Gaussian frequency"
        " calculation.\n"
    )
    
    parser.add_argument(
        'freq_out',
        nargs='?',
        type=str,
        default=sys.stdin,
        help="Frequency calculation file. <stdin> by default."
    )
    parser.add_argument(
        "-if", "--input-format",
        type=str,
        default=None,
        choices=read_types,
        dest="input_format",
        help="file format of input - xyz is assumed if input is stdin"
    )
    parser.add_argument(
        "--no-recenter",
        action="store_true",
        default=False,
        dest="no_recenter",
        help="do not move the input structure's centroid to the origin"
    )
    parser.add_argument(
        'new_input_file',
        nargs='?',
        type=argparse.FileType('w'),
        default=sys.stdout,
        help="New Milo input file. <stdout> by default."
    )
    
    args = parser.parse_args()
    ps = ProgramState()
    try:
        # Input
        if isinstance(args.freq_out, str):
            if args.input_format is not None:
                infile = FileReader((
                    args.freq_out,
                    args.input_format,
                    None,
                ),
                    just_geom=False,
                )
            else:
                infile = FileReader(args.freq_out, just_geom=False)
        else:
            if args.input_format is None:
                args.input_format = "log"
            infile = FileReader((
                "from stdin",
                args.input_format,
                args.freq_out
            ))
        
        try:
            ps.theory = infile["theory"]
        except KeyError:
            warn("level of theory was not parsed from input file")
            ps.theory = Theory()
        
        # get rid of most job types (e.g. optimization or frequency)
        if ps.theory.job_type:
            ps.theory.job_type = [job for job in ps.theory.job_type if not isinstance(job, TDDFTJob)]

        # deleting the job type doesn't get rid of misc options
        # like if it's an optimization job, and there's opt=noeigentest
        # the opt=noeigentest would end up in the kwargs
        # we need to get rid of those too
        if infile["file_type"] == "log" and "route" in ps.theory.kwargs:
            del_keywords = []
            for option in ps.theory.kwargs["route"]:
                if option.casefold() == "opt":
                    del_keywords.append(option)
                if option.casefold() == "freq":
                    del_keywords.append(option)
            for option in del_keywords:
                del ps.theory.kwargs["route"][option]

        try:
            freq = infile["frequency"]
            if infile["file_type"] == "log" and not infile["hpmodes"]:
                raise exceptions.InputError(
                    "Must be high-precision frequency "
                    "calculation. Use 'freq=hpmodes'."
                )
        except KeyError:
            raise exceptions.InputError("frequencies could not be parsed from input file")
        
        # parse_gaussian_isotope_data(args.freq_out, ps)

        # Output
        sys.stdout = args.new_input_file
        print("$comment")
        print("  Frequency and molecule data from", infile["name"])
        print("$end")
        print()

        print("$theory")
        out.print_theory(ps.theory, header=False)
        print("$end")
        print()

        print("$molecule")
        if isinstance(infile["charge"], int):
            print("  %i %i" % (infile["charge"], infile["multiplicity"]))
        else:
            for q, s in zip(infile["charge"], infile["multiplicity"]):
                print("  %i %i" % (q, s), end="")
            print()
        geom = Geometry(infile)
        if not args.no_recenter:
            geom.coords -= geom.COM()
        for atom in geom.atoms:
            print("%2s    %10.5f %10.5f %10.5f" % (
                atom.element, *atom.coords
            ))
        print("$end")
        print()


        if infile["file_type"] == "log":
            try:
                # NOTE: might not be the best for orca
                # Orca seems to print average atomic masses instead of
                # e.g. mass of the most abundant/stable isotope
                # The manual indicates that they use the most abundant
                # or most stable isotope, but this does not appear to
                # be the masses that are printed to the output file
                # Maybe we should just use the masses stored in milo
                # in these cases?
                isotope_data = "$isotope\n"
                for i, atom in enumerate(infile["atoms"]):
                    isotope_data += "%3i %11.5f\n" % (i + 1, atom._mass)
                isotope_data += "$end\n"
                print(isotope_data)
            except TypeError:
                warn("isotope data was not parsed from the input file")
                pass
        
        print("$frequency_data")
        for mode in freq.data:
            data = "    %.4f  " % mode.frequency
            data += "%.4f  " % mode.red_mass
            data += "%.4f" % mode.forcek
            for displacement in mode.vector:
                data += "  %.5f  %.5f  %.5f" % tuple(displacement)
        
            print(data)
        print("$end")
        print()

    except Exception as e:
        print("Oh no! It looks like there was an error!")
        print("Error message:", e)
        print("\nPython error details:")
        raise


def parse_gaussian_header(input_iterable, ps: ProgramState):
    """
    Parse gaussian_header from frequency file.

    Looking for:
        ******************************************
        ------------------------------
        # opt freq=hpmodes m062x/3-21g
        ------------------------------
    Result:
        gaussian_header = 'm062x/3-21g'
    """
    past_warning = False
    lines = list()
    for line in input_iterable:
        if "*****" in line:
            past_warning = True
        if past_warning and "-----" in line:
            for next_line in input_iterable:
                if "-----" in next_line:
                    break
                lines.append(next_line[1:].strip("\n"))
            clean_line = "".join(lines).strip()
            if "hpmodes" not in clean_line.casefold():
                raise exceptions.InputError("Must be high-precision frequency "
                                            "calculation. Use 'freq=hpmodes'.")
            tokens = clean_line.split()
            tokens = [x for x in tokens if "#" not in x
                      and "opt" not in x.casefold()
                      and "freq" not in x.casefold()]
            theory = Theory()
            route = {}
            for t in tokens:
                print(t)
                invalid = Method.sanity_check_method(t.split("/")[0], "gaussian") and "oniom" not in t.casefold()
                # invalid method, add as route keyword
                if invalid:
                    match = re.match(r"([\S]+)(?:=\(([\S]+)\)|=([\S]+))?", t)
                    key = match.group(1)
                    if match.group(2):
                        options = match.group(2)
                    elif match.group(3):
                        options = match.group(3)
                    else:
                        options = None
                    route.setdefault(key, [])
                    print(options)
                    if options:
                        # try to keep solvent names together
                        if key.casefold() == "scrf":
                            for sol_name in _KNOWN_GAUSSIAN_SOLVENTS:
                                sol_name = re.search("solvent=(%s)" % sol_name, options, re.IGNORECASE)
                                if sol_name:
                                    route[key].append(sol_name.group(0))
                                    options = options.replace(sol_name.group(0), "")
                                    options = options.replace(",,", ",")
                                    options = options.strip(",")
                                    break
                        route[key].extend(options.split(","))

                else:
                    if "oniom" in t.casefold():
                        methods = t.split(":")
                        for m, layer in zip(methods, "high_", "medium_", "low_"):
                            setattr(theory, "%smethod" % layer, m)
                    else:
                        theory.method = t.split("/")[0]
                        try:
                            theory.basis = t.split("/")[1]
                        except IndexError:
                            pass

            ps.theory = theory

            return
    raise exceptions.InputError("Error parsing gaussian_header.")


def parse_gaussian_charge_spin(input_iterable, ps: ProgramState):
    """
    Parse charge and spin multiplicity from frequency file.

    Looking for:
         ---------------------------------------------
         Symbolic Z-matrix:
         Charge =  0 Multiplicity = 1
         O                    -0.19334  -0.19871   0.
    """
    for line in input_iterable:
        if "Charge =" in line:
            ps.charge = int(line.split()[2])
            ps.multiplicity = int(line.split()[5])
            return
    raise exceptions.InputError("Error parsing charge and spin multiplicity.")


def parse_gaussian_molecule_data(input_iterable, ps: ProgramState):
    """
    Parse molecule data from frequency file.

    Will pull the last "Standard orientation:" in the log file, or the last
    "Input orientation:" if there is no "Standard orientation:" (for example,
    if the nosymm keyword is used).

    Looking for:
                                 Standard orientation:
         ---------------------------------------------------------------------
         Center     Atomic      Atomic             Coordinates (Angstroms)
         Number     Number       Type             X           Y           Z
         ---------------------------------------------------------------------
    """
    for line in input_iterable:
        if "Harmonic frequencies (cm**-1)" in line:
            return
        if "Input orientation:" in line or "Standard orientation:" in line:
            positions = containers.Positions()
            for coordinate_line in input_iterable:
                if ("Rotational constants" in coordinate_line
                        or "Distance matrix" in coordinate_line):
                    break
                coordinates = coordinate_line.split()
                if coordinates[0].isnumeric():
                    x = float(coordinates[3])
                    y = float(coordinates[4])
                    z = float(coordinates[5])
                    positions.append(x, y, z, en.DistanceUnit.ANGSTROM)
            ps.structures.append(positions)
    raise exceptions.InputError("Error parsing molecule data.")


def parse_gaussian_frequency_data(input_iterable, ps: ProgramState):
    """
    Parse frequency data from frequency file.

    Will pull the first time they are listed (with high-precision).

    Looking for:
               Frequencies ---  1682.1354 3524.4296 3668.7401
            Reduced masses ---     1.0895    1.0389    1.0827
           Force constants ---     1.8163    7.6032    8.5864
            IR Intensities ---    52.8486    4.2243    0.3831
         Coord Atom Element:
           1     1     8         -0.00000   0.00000  -0.00000
           2     1     8          0.00000  -0.00000  -0.07070
           3     1     8         -0.07382   0.04553  -0.00000
           1     2     1          0.00000   0.00000   0.00000
           2     2     1          0.39258   0.60700   0.56106
           3     2     1          0.58580  -0.36126  -0.42745
           1     3     1          0.00000  -0.00000   0.00000
           2     3     1         -0.39258  -0.60700   0.56106
           3     3     1          0.58580  -0.36126   0.42745
           Harmonic frequencies (cm**-1), IR intensities (KM/Mole), Raman scatt
           activities (A**4/AMU), depolarization ratios for plane and unpolariz
    """
    has_started = False
    for line in input_iterable:
        if "Frequencies ---" in line:
            has_started = True
            for frequency in line.split()[2:]:
                ps.frequencies.append(
                    float(frequency), en.FrequencyUnit.RECIP_CM)
        elif "Reduced masses ---" in line:
            for reduced_mass in line.split()[3:]:
                ps.reduced_masses\
                    .append(float(reduced_mass), en.MassUnit.AMU)
        elif "Force constants ---" in line:
            for force_constant in line.split()[3:]:
                ps.force_constants.append(
                    float(force_constant),
                    en.ForceConstantUnit.MILLIDYNE_PER_ANGSTROM)
        elif "Coord Atom Element:" in line:
            data_in_columns = list()
            for coordinate_line in input_iterable:
                if ("Harmonic frequencies (cm**-1)" in coordinate_line
                        or "                    " in coordinate_line):
                    break
                data_in_columns.append(coordinate_line.split()[3:])
            data_in_rows = list(zip(*data_in_columns))
            for frequency in data_in_rows:
                ps.mode_displacements.append(list())
                for x, y, z in zip(*[iter(frequency)] * 3):
                    ps.mode_displacements[-1].append(
                        (float(x), float(y), float(z)))
        elif has_started and "activities (A**4/AMU)" in line:
            return
    raise exceptions.InputError("Error parsing frequency data.")


def parse_gaussian_isotope_data(input_iterable, ps: ProgramState):
    """
    Parse isotope and atomic number data from frequency file.

    Looking for:
         -------------------
         - Thermochemistry -
         -------------------
         Temperature   298.150 Kelvin.  Pressure   1.00000 Atm.
         Atom     1 has atomic number  8 and mass  15.99491
         Atom     2 has atomic number  1 and mass   1.00783
         Atom     3 has atomic number  1 and mass   1.00783
         Molecular mass:    18.01056 amu.
    """
    for line in input_iterable:
        if "Thermochemistry" in line:
            atoms = list()
            for mass_line in input_iterable:
                if "Molecular mass" in mass_line:
                    break
                split_line = mass_line.split()
                if split_line[0] == "Atom":
                    atomic_number = int(split_line[5])
                    atoms.append(atom.Atom.from_atomic_number(atomic_number))
                    atoms[-1].change_mass(split_line[8])
            ps.atoms = atoms
            return
    raise exceptions.InputError("Error parsing isotope data.")


def get_frequency_data_section(ps: ProgramState):
    """Print $frequencies section with data from ps."""
    section = list()
    for frequency, reduced_mass, force_constant, mode_displacement in zip(
            ps.frequencies.as_recip_cm(),
            ps.reduced_masses.as_amu(),
            ps.force_constants.as_millidyne_per_angstrom(),
            ps.mode_displacements):
        section.append(f"   {frequency:10.4f} {reduced_mass:7.4f} "
                       f"{force_constant:7.4f}")
        for x, y, z in mode_displacement:
            section.append(f"  {x:8.5f} {y:8.5f} {z:8.5f}")
        section.append("\n")
    section.pop()
    return "".join(section)


if __name__ == "__main__":
    main()

