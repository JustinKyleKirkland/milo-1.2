"""Decoherence corrections applied after a surface hop."""

import numpy as np
import pytest

from milo import containers
from milo import enumerations as en
from milo.atom import Atom
from milo.electronic_structure_program_handler import (
    NumericalNonAdiabaticSurfaceHopHandler,
)
from milo.program_state import ProgramState


N_STATES = 3
RUNNING_STATE = 0


def build_state(propagation_type="coefficient", running_phase=0.0):
    """A program state with three states and a moving atom."""
    ps = ProgramState()
    ps.executable = None
    ps.number_of_electronic_states = N_STATES
    ps.current_electronic_state = RUNNING_STATE
    ps.decoherence_correction = "energy-based"
    ps.electronic_propagation_type = propagation_type
    ps.step_size = containers.Time(1.0, en.TimeUnit.FEMTOSECOND)
    ps.ecd_parameter = containers.Energy(0.1, en.EnergyUnit.HARTREE)

    ps.atoms = [Atom.from_symbol("H")]
    velocities = containers.Velocities()
    velocities.append(5.0e3, 0.0, 0.0, en.VelocityUnit.METER_PER_SEC)
    ps.velocities = [velocities]

    # 0.05 Eh between neighbouring states
    ps.state_energies = [
        {i: containers.Energy(0.05 * i, en.EnergyUnit.HARTREE) for i in range(N_STATES)}
    ]

    amplitudes = np.array(
        [np.sqrt(0.5) * np.exp(1j * running_phase), np.sqrt(0.3), np.sqrt(0.2)],
        dtype=np.cdouble,
    )
    ps.state_coefficients = amplitudes.copy()
    ps.rho = np.outer(amplitudes.conjugate(), amplitudes)
    return ps


def populations(ps):
    return np.abs(ps.state_coefficients) ** 2


class TestEnergyBasedDecoherence:
    def test_off_state_populations_shrink(self):
        """The correction must actually damp the non running states.

        Regression test: tau was built from Planck's constant in J s while
        the energies were in hartree, giving tau near 1e-32. The damping
        factor was then exp(tau), which rounds to exactly 1.0, so the
        correction did nothing at all.
        """
        ps = build_state()
        before = populations(ps)
        NumericalNonAdiabaticSurfaceHopHandler(ps)._decohere(ps)
        after = populations(ps)

        for i in range(N_STATES):
            if i == RUNNING_STATE:
                continue
            assert after[i] < before[i], f"state {i} was not damped"

    def test_running_state_population_grows(self):
        ps = build_state()
        before = populations(ps)
        NumericalNonAdiabaticSurfaceHopHandler(ps)._decohere(ps)
        after = populations(ps)
        assert after[RUNNING_STATE] > before[RUNNING_STATE]

    def test_total_population_is_conserved(self):
        ps = build_state()
        NumericalNonAdiabaticSurfaceHopHandler(ps)._decohere(ps)
        assert populations(ps).sum() == pytest.approx(1.0, abs=1e-12)

    def test_running_state_phase_is_preserved(self):
        """The running amplitude is rescaled, not overwritten.

        Regression test: this assigned `sqrt(...)` to the running amplitude
        instead of multiplying by it, which discarded both its magnitude and
        its complex phase.
        """
        phase = 0.9
        ps = build_state(running_phase=phase)
        NumericalNonAdiabaticSurfaceHopHandler(ps)._decohere(ps)
        assert np.angle(ps.state_coefficients[RUNNING_STATE]) == pytest.approx(phase, abs=1e-9)

    def test_a_wider_energy_gap_decoheres_faster(self):
        """tau is inversely proportional to the energy gap."""
        near = build_state()
        far = build_state()
        far.state_energies = [
            {i: containers.Energy(0.5 * i, en.EnergyUnit.HARTREE) for i in range(N_STATES)}
        ]
        NumericalNonAdiabaticSurfaceHopHandler(near)._decohere(near)
        NumericalNonAdiabaticSurfaceHopHandler(far)._decohere(far)
        assert populations(far)[1] < populations(near)[1]

    def test_density_propagation_conserves_trace(self):
        ps = build_state(propagation_type="density")
        NumericalNonAdiabaticSurfaceHopHandler(ps)._decohere(ps)
        assert np.trace(ps.rho).real == pytest.approx(1.0, abs=1e-12)

    def test_instantaneous_correction_collapses_to_running_state(self):
        ps = build_state()
        ps.decoherence_correction = "instantaneous"
        NumericalNonAdiabaticSurfaceHopHandler(ps)._decohere(ps)
        assert populations(ps)[RUNNING_STATE] == pytest.approx(1.0)
        assert ps.rho[RUNNING_STATE, RUNNING_STATE] == pytest.approx(1.0)

    def test_no_correction_leaves_state_untouched(self):
        ps = build_state()
        ps.decoherence_correction = None
        before = ps.state_coefficients.copy()
        NumericalNonAdiabaticSurfaceHopHandler(ps)._decohere(ps)
        assert ps.state_coefficients == pytest.approx(before)
