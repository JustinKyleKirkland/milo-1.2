#!/usr/bin/env python

from milo import enumerations as en
from milo import scientific_constants as sc
from milo.program_state import ProgramState

import numpy as np


def get_thermostat(ps: ProgramState):
    if ps.thermostat_id is en.ThermostatID.NONE:
        return
    if ps.thermostat_id is en.ThermostatID.BERENDSEN:
        return BerendsenThermostat()
    if ps.thermostat_id is en.ThermostatID.STOCHASTIC:
        return StochasticRescaling()
    raise NotImplementedError
    

class Thermostat:
    """
    Adjusts velocities to sample at an average temperature
    
    see https://manual.gromacs.org/current/reference-manual/algorithms/molecular-dynamics.html
    
    the instantaneous temperature is given by:
        T = 2 * E_kin / (k * N_df)
    where E_kin is the kinetic energy, k is the Boltzmann constant,
    and N_df is the degrees of freedom:
        N_df = 3 * N - N_c - N_com
    where N is the number of particles in the system,
    N_c is the number of constraints, and N_com is the center 
    of mass motion (6 if subtracting out COM translation and 
    rotation about the COM)
    NOTE: Milo currently does not subtract out COM motion
    """
    def get_kinetic_energy(self, program_state):
        masses = np.array([atom.mass * sc.AMU_TO_KG for atom in program_state.atoms])
        velocities = np.array(program_state.velocities[-1].as_meter_per_sec())
        if program_state.constraints:
            # this sets the velocities of constrained (but not frozen) atoms
            # to zero for the prupose of calculating KE
            # for more general constraints (e.g. a future implementation
            # of internal coordinate restraints), you'd need to calculate
            # the Wilson B matrix. AaronTools internal_coordinate has a
            # method for this
            constrained = np.zeros(3 * len(program_state.atoms))
            structure = program_state.structures[-1].as_angstrom()
            for con in program_state.constraints:
                s_vec = con.s_vector(structure)
                if len(s_vec.shape) == 2:
                    for row in s_vec:
                        constrained = np.max([constrained, row], axis=0)
                else:
                    constrained = np.max([constrained, s_vec], axis=0)
            constrained = np.reshape(constrained, (len(program_state.atoms), 3))
            velocities[np.nonzero(constrained)] = 0
        KE = sum(masses * np.sum(velocities ** 2, axis=1)) / 2
        return KE 

    def get_degrees_of_freedom(self, program_state):
        # 3 * the number of atoms
        # -3 for every atom that is frozen, as it cannot have velocity
        N_df = 3 * program_state.number_atoms
        constrained = np.zeros(3 * len(program_state.atoms))
        if program_state.constraints:
            structure = program_state.structures[-1].as_angstrom()
            for con in program_state.constraints:
                s_vec = con.s_vector(structure)
                if len(s_vec.shape) == 2:
                    for row in s_vec:
                        constrained = np.max([constrained, row], axis=0)
                else:
                    constrained = np.max([constrained, s_vec], axis=0)

            N_df -= np.sum(constrained)
            # print("reduced degrees of freedom by", np.sum(constrained), "due to constraints")
        
        # TODO don't double count frozen and constrained
        N_c = 0
        for group_index in program_state.frozen:
            N_c += 3 * len(program_state.molecule_groups[group_index])
        if N_c:
            print("reduced degrees of freedom by", N_c, "due to frozen molecules")
        N_df -= N_c
        return N_df

    def get_temperature(self, program_state):
        KE = self.get_kinetic_energy(program_state)
        N_df = self.get_degrees_of_freedom(program_state)
        T = 2 * KE / (sc.k_JOULE_PER_KELVIN * N_df)
        return T

    def correct_velocities(self, program_state):
        """
        adjust the velocities according to the thermostat algorithm
        """
        raise NotImplementedError
        

class BerendsenThermostat(Thermostat):
    """
    Berendsen thermostat
    the change in temperature with respect to time is given by:
        dT/dt = (T_ref - T) / tau
    where T is the current temperature and tau is a time constant
    that governs the rate of temperature change
    Because of how strongly this thermostate can suppress changes in
    kinetic energy, it will not produce a canonical ensemble
    it is recommeneded to only use this for a first pass at equilibrating
    a canonical ensemble before using a more rigorous thermostat to
    properly acquire a canonical ensemble, or no thermostat for a 
    microcanonical ensemble
    """
    def adjust_velocities(self, program_state):
        temperature = self.get_temperature(program_state)
        program_state.temperatures.append(temperature)
        n_tc = program_state.temperature_coupling_frequency
        if program_state.current_step % n_tc != 0:
            return
        velocities = program_state.velocities[-1].as_meter_per_sec()
        dt = program_state.step_size.as_second()
        tau = program_state.temperature_coupling_time.as_second()
        ref_T = program_state.reference_temperature
        # scale velocities by this amount
        v_scale = np.sqrt(
            1 + n_tc * dt * (
                ref_T / temperature - 1
            ) / tau
        )
        
        for i in range(0, program_state.number_atoms):
            old_v = velocities[i]
            new_v = [v_scale * q for q in old_v]
            program_state.velocities[-1].alter(
                i, *new_v, en.VelocityUnit.METER_PER_SEC
            )


class StochasticRescaling(Thermostat):
    """
    Bussi-Donadio-Parrinello stochastic velocity rescaling thermostat
    This is basically Berendsen's thermostat plus some Gaussian noise
    to allow for proper sampling of a canonical ensemble
    When far from the target temperature, the Berendsen portion will quickly
    move the system towards the target temperature
    When close to the target, there are fluctuations in the temperature due
    to a Wiener noise term, allowing it to properly sample a canonical ensemble
    kinetic energy is adjusted by dK:
        dK = (K_ref - K) * (dt / tau) + 2 * sqrt(K_ref * K / N_df * tau) * dW
    where K_ref is the kinetic energy target based on the user-supplied
    target temperature, K is the current kinetic energy, dt is the time step
    size, tau the thermostat's time constant, N_df is the degrees of freedom,
    and dW is a Wiener process (dW ~ N(0, 1))
    
    see DOI: 10.1063/1.2408420 for details
    """

    def adjust_velocities(self, program_state):
        temperature = self.get_temperature(program_state)
        program_state.temperatures.append(temperature)
       
        # only rescale velocities every n_tc steps
        n_tc = program_state.temperature_coupling_frequency
        if program_state.current_step % n_tc != 0:
            return
        
        KE = self.get_kinetic_energy(program_state)
        N_df = self.get_degrees_of_freedom(program_state)
        ref_T = program_state.reference_temperature
        # goal KE based on the reference temperature
        target_KE = 0.5 * N_df * ref_T * sc.k_JOULE_PER_KELVIN

        dt = program_state.step_size.as_second()
        tau = program_state.temperature_coupling_time.as_second()
       
        # berendsen part of the KE change
        dK = (target_KE - KE) * (n_tc * dt / tau)

        # stochastic part of the KE change
        dW = np.sqrt(n_tc * dt) * program_state.random.gauss(0, 1)
        stochastic_dK = 2 * np.sqrt(KE * target_KE / (N_df * tau)) * dW
        dK += stochastic_dK

        # scale velocities by this amount
        v_scale = np.sqrt(1 + dK / KE)
        
        velocities = program_state.velocities[-1].as_meter_per_sec()
        for i in range(0, program_state.number_atoms):
            old_v = velocities[i]
            new_v = [v_scale * q for q in old_v]
            program_state.velocities[-1].alter(
                i, *new_v, en.VelocityUnit.METER_PER_SEC
            )

        
