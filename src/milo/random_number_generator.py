#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Provide extended functionality from standard random."""

import math
import os
import random

from milo import scientific_constants as sc


class RandomNumberGenerator():
    """
    Provide extended functionality from standard random.

    This was created to ensure that all random calls throughout the program
    used the same seed, which could then be output to allow reproducibility
    between different runs.
    """

    def __init__(self, seed=None):
        """
        Create object from seed, generating new seed if seed is 0 or not given.

        The seed it used to initialize a random.Random() object. If the seed is
        0 or not given, a new seed will be generated. It will first attempt to
        generate the seed from os.urandom (which is platform dependent but
        usually pulls from /dev/random/). If this fails due to a
        NotImplementedError, it will create a seed using system time and the
        process id.
        """
        self.seed = seed
        if self.seed is None:
            try:
                self.seed = int.from_bytes(
                    os.urandom(5), byteorder='big', signed=False)
            except NotImplementedError:
                import time
                current_time = str(int(time.time()))
                process_id = str(os.getpid())
                self.seed = int(process_id
                                + current_time[-(12 - len(process_id)):])
        self.rng = random.Random(self.seed)

    def reset_seed(self, seed=None):
        """Reset the seed and create a new random.Random() object with it."""
        self.__init__(seed=seed)

    def uniform(self):
        """Return a uniformly distributed random number between 0 and 1."""
        return self.rng.random()

    def gauss(self, mu, sigma):
        """Return random value from given Gaussian distribution."""
        return self.rng.gauss(mu, sigma)

    def one_or_neg_one(self):
        """Return one or negative one randomly with equal probability."""
        if self.rng.random() >= 0.5:
            return 1
        return -1

    def rejection_sample(self, pdf, x_min, x_max, y_max):
        """Sample from the pdf using the rejection method."""
        while True:
            x = self.rng.uniform(x_min, x_max)
            y = self.rng.uniform(0, y_max)
            if y < pdf(x):
                return x

    def sample_infinite_discrete(self, pdf, start=0, step=1):
        """Sample from the infinte, discrete pdf directly."""
        u = self.rng.random()
        cumulative_probability = pdf(start)
        x = start
        while u > cumulative_probability:
            x += step
            cumulative_probability += pdf(x)
        return x

    def vibrational_quantum_number(self, freq, T):
        """
        Give a vibrational quantum number given the frequency and temperature.

        The frequency should be in reciprocal centimeters (cm^-1), and the
        temperature should be in kelvin.

        The probability of a molecule having the vibrational quantum number v:
        P(v) = exp(-E(v)/kT) / q
        with:
        E(v) = v * freq
        q = 1 / (1 - exp(-freq/kT))

        Note: These calculations use energy relative to the ground state, not
        the potential energy minimum, which is why zero point energy (ZPE) does
        not have to be explicitly included.
        """
        exponent = -freq * sc.RECIP_CM_TO_JOULE / (sc.k_JOULE_PER_KELVIN * T)

        def pdf(v):
            q = 1 / (1 - math.exp(exponent))
            return math.exp(v * exponent) / q

        return self.sample_infinite_discrete(pdf)
