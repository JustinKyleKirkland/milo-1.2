"""Seeded reproducibility of the shared random number generator."""

import pytest

from milo.random_number_generator import RandomNumberGenerator


class TestSeeding:
    def test_same_seed_gives_the_same_stream(self):
        a = RandomNumberGenerator(seed=12345)
        b = RandomNumberGenerator(seed=12345)
        assert [a.uniform() for _ in range(20)] == [b.uniform() for _ in range(20)]

    def test_different_seeds_diverge(self):
        a = RandomNumberGenerator(seed=1)
        b = RandomNumberGenerator(seed=2)
        assert [a.uniform() for _ in range(20)] != [b.uniform() for _ in range(20)]

    def test_a_seed_is_generated_when_none_is_given(self):
        rng = RandomNumberGenerator()
        assert isinstance(rng.seed, int)
        assert rng.seed > 0

    def test_reset_seed_restarts_the_stream(self):
        rng = RandomNumberGenerator(seed=999)
        first = [rng.uniform() for _ in range(5)]
        rng.reset_seed(seed=999)
        assert [rng.uniform() for _ in range(5)] == first


class TestDistributions:
    def test_uniform_is_in_range(self):
        rng = RandomNumberGenerator(seed=7)
        assert all(0.0 <= rng.uniform() < 1.0 for _ in range(500))

    def test_one_or_neg_one_returns_only_those_values(self):
        rng = RandomNumberGenerator(seed=7)
        draws = [rng.one_or_neg_one() for _ in range(500)]
        assert set(draws) == {1, -1}

    def test_one_or_neg_one_is_roughly_balanced(self):
        rng = RandomNumberGenerator(seed=7)
        draws = [rng.one_or_neg_one() for _ in range(4000)]
        assert abs(sum(draws)) < 400

    def test_gauss_has_about_the_requested_moments(self):
        rng = RandomNumberGenerator(seed=7)
        draws = [rng.gauss(5.0, 2.0) for _ in range(20000)]
        mean = sum(draws) / len(draws)
        var = sum((d - mean) ** 2 for d in draws) / len(draws)
        assert mean == pytest.approx(5.0, abs=0.1)
        assert var**0.5 == pytest.approx(2.0, abs=0.1)

    def test_rejection_sample_stays_in_bounds(self):
        rng = RandomNumberGenerator(seed=7)
        for _ in range(200):
            x = rng.rejection_sample(lambda v: 1.0 - abs(v), -1.0, 1.0, 1.0)
            assert -1.0 <= x <= 1.0


class TestVibrationalQuantumNumber:
    def test_quantum_numbers_are_non_negative_integers(self):
        rng = RandomNumberGenerator(seed=7)
        draws = [rng.vibrational_quantum_number(1000.0, 298.15) for _ in range(200)]
        assert all(isinstance(v, int) and v >= 0 for v in draws)

    def test_a_stiff_mode_stays_in_the_ground_state(self):
        """A 4000 cm^-1 mode is far above kT at room temperature."""
        rng = RandomNumberGenerator(seed=7)
        draws = [rng.vibrational_quantum_number(4000.0, 298.15) for _ in range(200)]
        assert set(draws) == {0}

    def test_a_soft_mode_is_excited_more_often(self):
        rng = RandomNumberGenerator(seed=7)
        soft = [rng.vibrational_quantum_number(50.0, 298.15) for _ in range(300)]
        stiff = [rng.vibrational_quantum_number(2000.0, 298.15) for _ in range(300)]
        assert sum(soft) > sum(stiff)
