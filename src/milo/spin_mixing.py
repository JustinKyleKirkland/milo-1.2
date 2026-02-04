#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Serves as the main."""

from logging import getLogger

from milo import enumerations as enums
from milo import containers
from milo.scientific_constants import (
    ELECTRONVOLT_TO_JOULE,
    JOULE_TO_HARTREE,
    AMU_TO_KG,
    WAVENUMBER_TO_HARTREE,
)
import numpy as np


def calculate_multistate_forces(program_state):
    """Run state1 and state2 and generate mixed energies and forces"""
    log = getLogger()

    if program_state.spinmixmethod == enums.SpinMixMethod.NSSMM:
        n_states = len(program_state.state_multiplicities)
        hess = np.zeros((n_states, n_states))
        for i in range(0, n_states):
            hess[i, i] = program_state.state_energies[-1][i].as_hartree()
            for j in range(0, i):
                hess[i, j] = program_state.coupling_matrix[i][j]
                hess[j, i] = hess[i, j]

        w, v = np.linalg.eigh(hess)
        min_energy = w[0]
        coeffs = v[:, 0] ** 2
        program_state.state_coefficients.append(coeffs.tolist())
        program_state.potential_energies.append(
            containers.Energy(min_energy, enums.EnergyUnit.HARTREE)
        )
        mixed_force = 0 * program_state.state_forces[-1][0]
        for i in range(0, n_states):
            mixed_force += coeffs[i] * program_state.state_forces[-1][i]
        
        program_state.forces.append(mixed_force)


    elif program_state.spinmixmethod == enums.SpinMixMethod.SINGLE_FLIP:
        if not program_state.spin_has_flipped:
            current_energies = program_state.state_energies[-1]
            energy_diff = current_energies[1] - current_energies[0]
            flip_spin = energy_diff < program_state.flip_threshold
            program_state.spin_has_flipped = flip_spin
            if flip_spin:
                log.info("accepting hop from state %i to %i" % (1, 0))

        if program_state.spin_has_flipped:
            program_state.potential_energies.append(program_state.state_energies[-1][1])
            program_state.forces.append(program_state.state_forces[-1][1])
        else:
            program_state.potential_energies.append(program_state.state_energies[-1][0])
            program_state.forces.append(program_state.state_forces[-1][0])
            

    elif program_state.spinmixmethod == enums.SpinMixMethod.CFSSH:
        running_state = program_state.current_electronic_state
        if len(program_state.state_energies) < 2:
            program_state.forces.append(program_state.state_forces[-1][running_state])
            program_state.potential_energies.append(program_state.state_energies[-1][running_state])
            return
        
        n_states = len(program_state.state_multiplicities)
        
        # propagate electronic coefficients
        current_nrgs = program_state.state_energies[-1]
        prev_nrgs = program_state.state_energies[-2]
        program_state.state_coefficients = rk4_coeff(
            n_states,
            program_state.state_multiplicities,
            program_state.electronic_propagation_steps,
            program_state.step_size.as_atomic(),
            np.array([current_nrgs[state].as_hartree() for state in sorted(current_nrgs.keys())]),
            np.array([prev_nrgs[state].as_hartree() for state in sorted(prev_nrgs.keys())]),
            program_state.coupling_matrix,
            program_state.state_coefficients,
        )
        
        print("state coefficients")
        print(program_state.state_coefficients)
        
        for i in range(0, n_states):
            for j in range(0, n_states):
                program_state.rho[i, j] = np.conj(
                    program_state.state_coefficients[i]
                ) * program_state.state_coefficients[j]

        # determine whether we hop

        print('rho')
        print(program_state.rho)

        state_probability = np.zeros(n_states)
        cummulative_probability = np.zeros(n_states + 1)
        accumulator = 0

        for i_state in range(0, n_states):
            if i_state == running_state:
                cummulative_probability[i_state + 1] = accumulator
                continue
            if program_state.state_multiplicities[i_state] != program_state.state_multiplicities[running_state]:
                # """""SOC"""""
                # extra quotes because we're using constant coupling
                coupling = -(
                    program_state.rho.imag[running_state, i_state] * \
                    program_state.coupling_matrix[running_state][i_state]
                )
            else:
                # """""NAC"""""
                coupling = (
                    program_state.rho.real[running_state, i_state] * \
                    program_state.coupling_matrix[running_state][i_state]
                )

            state_probability[i_state] = 2 * coupling * program_state.step_size.as_atomic()
            state_probability[i_state] /= program_state.rho.real[running_state, running_state]

            print("hopping probability terms", coupling, program_state.step_size.as_atomic(), program_state.rho.real[running_state, running_state])
            if state_probability[i_state] < 0:
                state_probability[i_state] = 0
            accumulator += state_probability[i_state]
            cummulative_probability[i_state + 1] = accumulator
        
        total_probability = sum(state_probability)
        if total_probability > 1:
            state_probability /= total_probability
            cummulative_probability /= total_probability

        log.debug("total probabilities %f" % total_probability)
        log.info(
            "normalized hopping probabilities:\n%s" % (
                "\n".join("%i->%i: %f" % (
                    running_state, i, state_probability[i]
                ) for i in range(0, program_state.number_of_electronic_states))
            )
        )

        random_number = program_state.random.uniform()
        for i_state in range(0, n_states):
            if i_state == running_state:
                continue
            if (
                random_number > cummulative_probability[i_state] and
                random_number <= cummulative_probability[i_state + 1]
            ):
                # probability condition is met, but we still need to ensure energy is conserved
                # determine if current PE + KE < new PE
                # if so, this is a 'frustrated' hop, and the state does not change
                current_kinetic = 0
                for i in range(0, program_state.number_atoms):
                    mass = program_state.atoms[i].mass
                    velocity = program_state.velocities[-1].as_meter_per_sec(index=i)
                    current_kinetic += mass * np.dot(velocity, velocity)
                current_kinetic /= 2
                current_kinetic *= AMU_TO_KG
                current_potential = program_state.state_energies[-1][running_state].as_joule()
                target_potential = program_state.state_energies[-1][i_state].as_joule()
                log.debug("%e %e %e" % (current_kinetic, current_potential, target_potential))
                # i_state is higher in energy than the current state's PE + KE
                # do not hop
                if current_kinetic + current_potential - target_potential <= 0:
                    log.info(
                        "frustrated hop from state %i to %i" % (running_state, i_state),
                    )
                    continue
                # hop
                program_state.previous_electronic_state = program_state.current_electronic_state
                program_state.current_electronic_state = i_state
                log.info("accepting hop from state %i to %i" % (running_state, i_state))

                target_kinetic = current_kinetic + current_potential - target_potential
                velocity_scale_factor = np.sqrt(target_kinetic / current_kinetic)
                log.info("scaling velocities by %.2f" % velocity_scale_factor)
                new_velocities = containers.Velocities()
                for i in range(0, program_state.number_atoms):
                    old_velocity = program_state.velocities[-1].as_meter_per_sec(index=i)
                    new_velocity = [velocity_scale_factor * v for v in old_velocity]
                    new_velocities.append(*new_velocity, enums.VelocityUnit.METER_PER_SEC)
                program_state.velocities[-1] = new_velocities
                
                # decoherence
                # IDC
                if program_state.decoherence_correction == "instantaneous":
                    program_state.rho = np.zeros(
                        (n_states, n_states), dtype=np.cdouble,
                    )
                    program_state.rho[i_state, i_state] = 1. + 0.j

                    program_state.state_coefficients = np.zeros(n_states, dtype=np.cdouble)
                    program_state.state_coefficients[i_state] = 1. + 0.j

                print("new state coefficients")
                print(program_state.state_coefficients)

                break

        running_state = program_state.current_electronic_state
        program_state.forces.append(program_state.state_forces[-1][running_state])
        program_state.potential_energies.append(program_state.state_energies[-1][running_state])


def cdot(n_states, state_multiplicities, eenergy, coupling, coefficients):
    nac_term = np.zeros(n_states, dtype=np.cdouble)
    soc_term = np.zeros(n_states, dtype=np.cdouble)
    
    for i in range(0, n_states):
        for j in range(0, n_states):
            if i == j:
                continue
            if state_multiplicities[i] == state_multiplicities[j]:
                nac_term += np.cdouble(coupling[i][j]) * coefficients[j]
            else:
                soc_term += np.cdouble(coupling[i][j]) * coefficients[j]

    return -1.0j * coefficients * (eenergy - eenergy[0]) - nac_term - 1.0j * soc_term
    

def rk4_coeff(
    n_states,
    state_multiplicities,
    propagation_steps,
    dt,
    current_energies,
    previous_energies,
    coupling,
    current_coefficients,
):
    coef = np.array([x for x in current_coefficients], dtype=np.cdouble)
    eenergy = np.zeros(n_states, dtype=np.cdouble)
    frac = 1 / propagation_steps
    edt = dt * frac

    print("propagating states")
    for e_step in range(0, propagation_steps):
        for i in range(0, n_states):
            eenergy[i] = previous_energies[i] + (current_energies[i] - previous_energies[i]) * e_step * frac

        c_dot = cdot(n_states, state_multiplicities, eenergy, coupling, coef)
        
        k1 = edt * c_dot
        kfunction = 0.5 * k1
        coeff_new = current_coefficients + kfunction

        c_dot = cdot(n_states, state_multiplicities, eenergy, coupling, coeff_new)

        k2 = edt * c_dot
        kfunction = (np.sqrt(2.) - 1) * k1 / 2 + (1 - np.sqrt(2) / 2) * k2
        coeff_new = current_coefficients + kfunction

        c_dot = cdot(n_states, state_multiplicities, eenergy, coupling, coeff_new)

        k3 = edt * c_dot
        kfunction = -np.sqrt(2) * k2 / 2 + (1 + np.sqrt(2) / 2) * k3
        coeff_new = coef + kfunction

        c_dot = cdot(n_states, state_multiplicities, eenergy, coupling, coeff_new)

        k4 = edt * c_dot
        variation = (k1 + (2 - np.sqrt(2)) * k2 + (2 + np.sqrt(2)) * k3 + k4) / 6
        coeff_new = coef + variation

        norm = np.real(np.vdot(coeff_new, coeff_new))
        coef = coeff_new / np.sqrt(norm)
        print(e_step, eenergy, coef, coeff_new)

    return coef




























