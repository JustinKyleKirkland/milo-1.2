"""Electronic propagation for the constant coupling surface hopping method."""

import numpy as np
import pytest

from milo.spin_mixing import cdot, rk4_coeff


# three states, the third has a different multiplicity so it couples via SOC
MULTIPLICITIES = [1, 1, 3]
COUPLING = [
    [0.00, 0.01, 0.02],
    [0.01, 0.00, 0.03],
    [0.02, 0.03, 0.00],
]
ENERGIES = np.array([0.0, 0.1, 0.2], dtype=np.cdouble)


class TestCdot:
    def test_coupling_does_not_leak_across_states(self):
        """Each state must only receive its own coupling terms.

        Regression test: the accumulators were vectors but were incremented
        with `nac_term += scalar`, which added every coupling term to every
        state. The symptom was an identical value in all three elements.
        """
        coefficients = np.array([1, 0, 0], dtype=np.cdouble)
        result = cdot(3, MULTIPLICITIES, ENERGIES, COUPLING, coefficients)

        # only state 0 is populated, so state 0 receives nothing back
        assert result[0] == pytest.approx(0.0)
        assert len(set(np.round(result, 12))) == 3, "all elements are identical"

    def test_matches_hand_calculation(self):
        """c = (1, 0, 0), so only j = 0 contributes to each element."""
        coefficients = np.array([1, 0, 0], dtype=np.cdouble)
        result = cdot(3, MULTIPLICITIES, ENERGIES, COUPLING, coefficients)

        # state 1 shares a multiplicity with state 0, so it is an NAC term
        # state 2 does not, so it is an SOC term and carries the -1j factor
        expected = (
            -1.0j * coefficients * (ENERGIES - ENERGIES[0])
            - np.array([0, COUPLING[1][0], 0])
            - 1.0j * np.array([0, 0, COUPLING[2][0]])
        )
        assert result == pytest.approx(expected)

    def test_uncoupled_states_only_accumulate_phase(self):
        """With no coupling, cdot reduces to the energy phase term."""
        zero_coupling = [[0.0] * 3 for _ in range(3)]
        coefficients = np.array([0.6, 0.8, 0.0], dtype=np.cdouble)
        result = cdot(3, MULTIPLICITIES, ENERGIES, zero_coupling, coefficients)
        expected = -1.0j * coefficients * (ENERGIES - ENERGIES[0])
        assert result == pytest.approx(expected)


class TestRk4Coeff:
    @pytest.mark.parametrize("steps", [1, 2, 5, 20, 50])
    def test_norm_is_conserved(self, steps):
        start = np.array([1, 0, 0], dtype=np.cdouble)
        out = rk4_coeff(3, MULTIPLICITIES, steps, 41.34, ENERGIES, ENERGIES, COUPLING, start)
        assert np.vdot(out, out).real == pytest.approx(1.0, abs=1e-10)

    def test_uncoupled_propagation_matches_analytic_solution(self):
        """With no coupling the ODE has a closed form.

        c_i(t) = c_i(0) * exp(-i * (E_i - E_0) * t)

        Regression test: the second and third Runge Kutta stages were built
        from the coefficients passed into the function rather than the
        running value, so every substep after the first used stale
        amplitudes and the result drifted from the analytic answer.
        """
        zero_coupling = [[0.0] * 3 for _ in range(3)]
        start = np.array([0.6, 0.8, 0.0], dtype=np.cdouble)
        dt = 41.34

        out = rk4_coeff(3, MULTIPLICITIES, 20, dt, ENERGIES, ENERGIES, zero_coupling, start)
        analytic = start * np.exp(-1.0j * (ENERGIES - ENERGIES[0]) * dt)
        # the stale variant lands about 1.5 away from the analytic answer,
        # so this bound is loose for a correct integrator and far out of
        # reach for a broken one
        assert np.abs(out - analytic).max() < 1e-3

    def test_refining_substeps_reduces_error(self):
        """Error must fall steeply as the substep count rises.

        A fourth order integrator gains roughly 16x per doubling. The stale
        variant sat near a constant error of 1.5 no matter how many substeps
        it was given, so any real convergence rules it out.
        """
        zero_coupling = [[0.0] * 3 for _ in range(3)]
        start = np.array([0.6, 0.8, 0.0], dtype=np.cdouble)
        dt = 41.34
        analytic = start * np.exp(-1.0j * (ENERGIES - ENERGIES[0]) * dt)

        def error(steps):
            out = rk4_coeff(
                3,
                MULTIPLICITIES,
                steps,
                dt,
                ENERGIES,
                ENERGIES,
                zero_coupling,
                start,
            )
            return np.abs(out - analytic).max()

        coarse, fine = error(20), error(40)
        assert fine < coarse / 10

    def test_accepts_a_plain_list_of_coefficients(self):
        """Restart files hand this function a list, not an array."""
        out = rk4_coeff(
            3,
            MULTIPLICITIES,
            5,
            41.34,
            ENERGIES,
            ENERGIES,
            COUPLING,
            [1 + 0j, 0j, 0j],
        )
        assert np.vdot(out, out).real == pytest.approx(1.0, abs=1e-10)
