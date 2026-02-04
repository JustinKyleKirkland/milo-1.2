from milo import containers
from milo import enumerations as en
from milo.program_state import ProgramState
from milo import scientific_constants as sc

import numpy as np


def get_sample_bias(ps: ProgramState):
    if ps.sampling_bias_id is en.SamplingBias.NONE:
        return None
    if ps.sampling_bias_id is en.SamplingBias.METADYNAMICS:
        return Metadynamics(ps)
    if ps.sampling_bias_id is en.SamplingBias.UMBRELLA:
        return UmbrellaSampling(ps)
    raise NotImplementedError


class CollectiveVariable:
    atom_hint = None
    sign = 1

    def __repr__(self):
        return "Generic collective variable"

    def value(self, coords):
        raise NotImplementedError

    def bias_energy(self, position, biases):
        """override for custom bias potential"""
        raise NotImplementedError

    def gaussian_bias_energy(self, value, biases):
        E = 0
        for gau in biases:
            center, height, width = gau
            E += height * np.exp(-((center - value) ** 2) / (2 * width))

        return E

    def harmonic_bias_energy(self, value, center, force_constant):
        return 0.5 * force_constant * (center - value) ** 2

    def gradient(self, coords, biases, dq=1e-3):
        """
        determines the gradient of the bias potential using finite differences
        """
        out = np.zeros(len(coords), 3)
        s0 = self.value(coords)
        E0 = self.bias_energy(s0, biases)

        if self.atom_hint:
            for i in self.atom_hint:
                for j in range(0, 3):
                    coords[i][j] += dq
                    si = self.value(coords)
                    Ei = self.bias_energy(si, biases)
                    coords[i][j] -= dq
                    out[i][j] += (Ei - E0) / dq
        else:
            for i in range(0, len(coords)):
                for j in range(0, 3):
                    coords[i][j] += dq
                    si = self.value(coords)
                    Ei = self.bias_energy(si, biases)
                    coords[i][j] -= dq
                    out[i][j] += (Ei - E0) / dq

        out /= sc.ANGSTROM_TO_METER

        return self.sign * out


class BondLengths(CollectiveVariable):
    def __init__(self, bonds, signs, sign=1):
        self.bonds = [b.copy() for b in bonds]
        self.signs = signs.copy()
        self.sign = sign

    def __repr__(self):
        out = "bonds "
        for bond, sign in zip(self.bonds, self.signs):
            if self.sign * sign < 0:
                out += "-"
            elif out:
                out += "+"
            out += "%i,%i" % tuple(a + 1 for a in bond)
        return out

    def value(self, coords):
        if not isinstance(coords, np.ndarray):
            coords = np.array(coords)
        out = 0
        for sign, bond in zip(self.signs, self.bonds):
            x1 = coords[bond[0]]
            x2 = coords[bond[1]]
            dv = x2 - x1
            r = np.sqrt(sum(dv ** 2))
            out += sign * r
        return out

    def gaussian_gradient(self, coords, biases):
        """returns dE/dx array for a gaussian (metadynamics) potential bias
        coords - current xyz coordinates of all atoms (Angstroms)
        biases - list of (center, height, width) of several gaussian functions
                 center should be Angstroms, height should be J, and width 
                 should be Angstroms^2
        """
        s0 = self.value(coords)
        out = np.zeros((len(coords), 3))
        for sign, bond in zip(self.signs, self.bonds):
            v_ij = coords[bond[1]] - coords[bond[0]]
            r_ij = np.sqrt(sum(v_ij ** 2))
            e_ij = v_ij / r_ij
            for (center, height, width) in biases:
                # bias energy in J
                bias_energy = height * np.exp(-(center - s0) ** 2 / (2 * width))
                # force is derivative of bias energy wrt Cartesian coordinates
                force_a = bias_energy * (center - s0) * e_ij / width
                force_a /= sc.ANGSTROM_TO_METER
                force_b = -force_a
                out[bond[0]] += sign * force_a
                out[bond[1]] += sign * force_b

        return self.sign * out

    def harmonic_gradient(self, coords, center, force_constant):
        """returns dE/dx array for a harmonic (umbrella) potential bias
        coords - xyz coordinates of all atoms (Angstroms)
        center - value of self.value() that the harmonic potential is
                 centered on
        force_constant - harmonic force constant in J/A^2
        """
        s0 = self.value(coords)
        out = np.zeros((len(coords), 3))
        for sign, bond in zip(self.signs, self.bonds):
            v_ij = coords[bond[1]] - coords[bond[0]]
            r_ij = np.sqrt(sum(v_ij ** 2))
            e_ij = v_ij / r_ij
            force_a = e_ij * force_constant * (s0 - center)
            force_a /= sc.ANGSTROM_TO_METER
            out[bond[0]] += sign * force_a
            out[bond[1]] -= sign * force_a

        return self.sign * out

class CentroidDistance(CollectiveVariable):
    def __init__(self, com1, com2):
        self.com1 = np.array(com1, dtype=int)
        self.com2 = np.array(com2, dtype=int)

    def __repr__(self):
        out = "com_distance %s - %s" % (
            ",".join(["%i" % (i + 1) for i in self.com1]),
            ",".join(["%i" % (i + 1) for i in self.com2]),
        )
        return out

    def value(self, coords):
        if not isinstance(coords, np.ndarray):
            coords = np.array(coords)
        out = 0
        x1 = np.mean(coords[self.com1, :], axis=0)
        x2 = np.mean(coords[self.com2, :], axis=0)
        dv = x2 - x1
        r = np.sqrt(sum(dv ** 2))
        return r

    def gaussian_gradient(self, coords, biases):
        """returns dE/dx array for a gaussian (metadynamics) potential bias
        coords - current xyz coordinates of all atoms (Angstroms)
        biases - list of (center, height, width) of several gaussian functions
                 center should be Angstroms, height should be J, and width 
                 should be Angstroms^2
        """
        s0 = self.value(coords)
        x1 = np.mean(coords[self.com1, :], axis=0)
        x2 = np.mean(coords[self.com2, :], axis=0)
        out = np.zeros((len(coords), 3))
        v_ij = x2 - x1
        r_ij = np.sqrt(sum(v_ij ** 2))
        e_ij = v_ij / r_ij
        for (center, height, width) in biases:
            # bias energy in J
            bias_energy = height * np.exp(-(center - s0) ** 2 / (2 * width))
            # force is derivative of bias energy wrt Cartesian coordinates
            force_a = bias_energy * (center - s0) * e_ij / width
            force_a /= sc.ANGSTROM_TO_METER
            out[self.com1, :] += force_a
            out[self.com2, :] -= force_a

        return out

    def harmonic_gradient(self, coords, center, force_constant):
        """returns dE/dx array for a harmonic (umbrella) potential bias
        coords - xyz coordinates of all atoms (Angstroms)
        center - value of self.value() that the harmonic potential is
                 centered on
        force_constant - harmonic force constant in J/A^2
        """
        s0 = self.value(coords)
        out = np.zeros((len(coords), 3))
        x1 = np.mean(coords[self.com1, :], axis=0)
        x2 = np.mean(coords[self.com2, :], axis=0)
        v_ij = x2 - x1
        r_ij = np.sqrt(sum(v_ij ** 2))
        e_ij = v_ij / r_ij
        force_a = e_ij * force_constant * (s0 - center)
        force_a /= sc.ANGSTROM_TO_METER
        out[self.com1, :] += force_a
        out[self.com2, :] -= force_a

        return self.sign * out


class EnergyBias:
    def __init__(self, program_state):
        pass

    def adjust_forces(self, program_state):
        raise NotImplementedError


class Metadynamics(EnergyBias):
    def __init__(self, ps: ProgramState):
        self.gaussians = []
        for gau in ps.gaussian_biases:
            center, height, width = gau
            height *= sc.KCAL_PER_MOLE_TO_JOULE
            self.gaussians.append([center, height, width])

        try:
            assert len(ps.collective_variable) == 1
        except AssertionError:
            raise NotImplementedError(
                "metadynamics currently only supports one collective variable"
            )

        var = ps.collective_variable[0]
        if var[0] == "bonds":
            atoms = var[1]
            signs = var[2]
            self.collective_variable = [BondLengths(atoms, signs, 1)]
        elif var[0] == "centroid_distance":
            atoms1 = var[1]
            atoms2 = var[2]
            self.collective_variable = [CentroidDistance(atoms1, atoms2)]
        else:
            raise NotImplementedError

    def print_bias_potentials(self):
        out = "  Energy bias potentials (E_i = W_i * exp(-(C_i-s)^2 / (2 * sigma_i)))\n"
        out += "      C_i    |     W_i    |   sigma_i  |\n"
        for gau in self.gaussians:
            center, height, width = gau
            out += "  %10.5f | %10.5f | %10.5f |\n" % (
                center,
                height * sc.JOULE_TO_KCAL_PER_MOLE,
                width,
            )

        print(out)

    def adjust_forces(self, program_state):
        coords = np.array(program_state.structures[-1].as_angstrom())
        force_adjustment = np.zeros((program_state.number_atoms, 3))
        s = self.collective_variable[0].value(coords)
        # every deposition_stride steps, add another gaussian
        if program_state.current_step % program_state.deposition_stride == 0:
            self.gaussians.append([
                s,
                program_state.gaussian_height.as_joule(),
                program_state.gaussian_width ** 2,
            ])
            self.print_bias_potentials()

        force_adjustment = self.collective_variable[0].gaussian_gradient(coords, self.gaussians)
        bias_energy = self.collective_variable[0].gaussian_bias_energy(s, self.gaussians)

        bias_forces = containers.Forces()
        for dF in force_adjustment:
            bias_forces.append(*dF, en.ForceUnit.NEWTON)
        program_state.bias_forces.append(bias_forces)
        program_state.forces[-1] = bias_forces + program_state.forces[-1]
        program_state.bias_energies.append(containers.Energy(bias_energy))
        program_state.potential_energies[-1] = (
            program_state.potential_energies[-1] +
            program_state.bias_energies[-1]
        )


class UmbrellaSampling(EnergyBias):
    def __init__(self, program_state):
        self.collective_variable = list()
        self.harmonics = list()
        for center, force_constant, var in zip(
            program_state.umbrella_centers,
            program_state.umbrella_constants,
            program_state.collective_variable
        ):
            force_constant *= sc.KCAL_PER_MOLE_TO_JOULE
            self.harmonics.append([center, force_constant])
            if var[0] == "bonds":
                atoms = var[1]
                signs = var[2]
                self.collective_variable.append(BondLengths(atoms, signs, 1))
            elif var[0] == "centroid_distance":
                atoms1 = var[1]
                atoms2 = var[2]
                self.collective_variable.append(CentroidDistance(atoms1, atoms2))
            else:
                raise NotImplementedError

    def adjust_forces(self, program_state):
        coords = np.array(program_state.structures[-1].as_angstrom())
        force_adjustment = np.zeros((program_state.number_atoms, 3))
        bias_energy = 0
        for coord, bias in zip(self.collective_variable, self.harmonics):
            s = coord.value(coords)
            bias_energy += coord.harmonic_bias_energy(s, bias[0], bias[1])
            force_adjustment += coord.harmonic_gradient(
                coords, bias[0], bias[1],
            )

        bias_forces = containers.Forces()
        for dF in force_adjustment:
            bias_forces.append(*dF, en.ForceUnit.NEWTON)
        program_state.bias_forces.append(bias_forces)
        program_state.forces[-1] = bias_forces + program_state.forces[-1]
        program_state.bias_energies.append(containers.Energy(bias_energy))
        program_state.potential_energies[-1] = (
            program_state.potential_energies[-1] +
            program_state.bias_energies[-1]
        )


