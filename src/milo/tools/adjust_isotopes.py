#!/usr/bin/env python

import sys
import argparse
import logging

import numpy as np
from scipy.linalg import null_space

from milo.input_parsing import input_parser
from milo.program_state import ProgramState
from milo import scientific_constants as sc
from milo.atom import default_from_symbol

def main():
    """Parse old Milo output and print to new Milo input to continue MD."""
    parser = argparse.ArgumentParser(
        description="Rewrite a milo input file with modified frequencies and isotopes",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        'milo_input',
        type=str,
        default=sys.stdin,
        help="Milo output file. <stdin> by default.",
    )
    parser.add_argument(
        '-o', '--output',
        dest="new_input_file",
        type=str,
        default=False,
        help="New Milo input file. <stdout> by default."
    )
    parser.add_argument(
        '-i', '--isotope',
        action="append",
        type=str,
        default=[],
        required=True,
        help="isotope substitution instructions, e.g.\n" + \
        "'-i 2=D' will turn atom 2 (1-indexed) into deuterium\n" + \
        "'-i 7=100' will give atom 7 a mass of 100 amu"
    )

    args = parser.parse_args()
   
    print(args)

    if isinstance(args.milo_input, str):
        old_input = open(args.milo_input, "r")
    else:
        old_input = args.milo_input

    data = old_input.readlines()
    if old_input is not sys.stdin:
        old_input.close()

    ps = ProgramState()

    input_parser.parse_input(data, ps, printLevel=logging.WARNING)

    new_masses = [atom.mass for atom in ps.atoms]
    for change in args.isotope:
        ndx, mass = change.split("=")
        ndx = int(ndx) - 1
        try:
            new_masses[ndx] = float(mass)
        except ValueError:
            new_masses[ndx] = default_from_symbol[mass][2]

    # ps.frequencies = containers.Frequencies()
    # ps.reduced_masses = containers.Masses()
    # ps.force_constants = containers.ForceConstants()
    # ps.mode_displacements = list()  # [frequency index][atom index][xyz]
    
    freq = ps.frequencies.as_recip_cm()
    # lambda_i = 4 * freq^2 * pi^2 * c^2
    freq *= 4 * np.abs(freq) * (np.pi * sc.c_CM_PER_SEC) ** 2
    mode_vectors = np.zeros((3 * len(ps.atoms), 3 * len(ps.atoms)))
    for i, disp in enumerate(ps.mode_displacements):
        for k, atom_disp in enumerate(disp):
            for j in range(0, 3):
                mode_vectors[i][3 * k + j] = atom_disp[j]

        mode_vectors[i] # /= np.linalg.norm(mode_vectors)

    # null = null_space(mode_vectors)
    # mode_vectors[len(ps.mode_displacements):] = null.T

    print(freq)
    freq = np.append(freq, np.zeros(3 * len(ps.atoms) - len(ps.mode_displacements)))
    freq = np.diag(freq)

    # adjust mass weighting
    hess = np.matmul(mode_vectors.T, freq)
    hess = np.matmul(hess, mode_vectors)
    for i, atom1 in enumerate(ps.atoms):
        hess[3 * i: 3 * (i + 1), 3 * i: 3 * (i + 1)] *= (atom1.mass / new_masses[i])
        for j, atom2 in enumerate(ps.atoms[:i]):
            hess[3 * i: 3 * (i + 1), 3 * j: 3 * (j + 1)] *= np.sqrt(atom1.mass * atom2.mass)
            hess[3 * j: 3 * (j + 1), 3 * i: 3 * (i + 1)] *= np.sqrt(atom1.mass * atom2.mass)
            hess[3 * i: 3 * (i + 1), 3 * j: 3 * (j + 1)] /= np.sqrt(new_masses[i] * new_masses[j])
            hess[3 * j: 3 * (j + 1), 3 * i: 3 * (i + 1)] /= np.sqrt(new_masses[i] * new_masses[j])

    vals, vecs = np.linalg.eigh(hess)
   
    print(np.diagonal(freq))
    print(vals)
    print(vecs)

    frequencies = []
    red_masses = []
    force_k = []
    displacements = []
    n_low = 0
    for i in range(0, len(vals)):
        print(i)
        if abs(vals[i]) < 1e-14:
            n_low += 1
            continue
        sign = np.sign(vals[i])
        new_freq = sign * np.sqrt(abs(vals[i]))
        new_freq /= (2 * np.pi * sc.c_CM_PER_SEC)
        print(new_freq)

        frequencies.append(new_freq)
        displacements.append(vecs[i])
        red_mass = 0
        for j in range(0, len(ps.atoms)):
            red_mass += new_masses[j] * sum(vecs[i][3 * j: 3 * (j + 1)] ** 2)
        print(red_mass)

    # for row in cart:
    #     for number in row:
    #         print("%9.2e " % number, end="")
    #     print()

if __name__ == "__main__":
    main()
