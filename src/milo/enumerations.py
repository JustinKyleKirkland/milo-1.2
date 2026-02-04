#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Declare all enumerations.

Quick reference: https://docs.python.org/3/library/enum.html
Enums declared in alphabetical order

Suggested usage:
from milo import enumerations as en
my_var = en.ProgramID.GAUSSIAN
"""

from enum import Enum


class AccelerationUnit(Enum):
    """Define enum for different units used to measure acceleration."""

    METER_PER_SEC_SQRD = 1


class AngleUnit(Enum):
    """Define enum for different units to measure angles."""

    RADIANS = 1
    DEGREES = 2


class BoundaryType(Enum):
    NONE = 0
    HARD = 1
    SOFT = 2 # unused


class DistanceUnit(Enum):
    """Define enum for different units used to measure distance."""

    ANGSTROM = 1
    BOHR = 2
    METER = 3


class EnergyUnit(Enum):
    """Define enum for different units to measure energy."""

    JOULE = 1
    KCAL_PER_MOLE = 2
    MILLIDYNE_ANGSTROM = 3
    HARTREE = 4
    ELECTRONVOLT = 5


class ForceConstantUnit(Enum):
    """Define enum for different units to measure force constants."""

    NEWTON_PER_METER = 1
    MILLIDYNE_PER_ANGSTROM = 2


class ForceUnit(Enum):
    """Define enum for different units to measure force."""

    NEWTON = 1
    DYNE = 2
    MILLIDYNE = 3
    HARTREE_PER_BOHR = 4
    EV_PER_ANG = 5


class FrequencyUnit(Enum):
    """Define enum for different units to measure frequency."""

    RECIP_CM = 1


class JobType(Enum):
    """Define enum for different jobs which can be run."""

    TRAJECTORY = 1
    EQUILIBRATION = 2


class MassUnit(Enum):
    """Define enum for different units to measure mass."""

    AMU = 1
    KILOGRAM = 2
    GRAM = 3


class Partition(Enum):
    """
    Define enum for labeling which part of the system get modified.

    "ALL" refers to each molecule group.
    "SOLVENT" refers to each molecule group besides the first.
    "SOLUTE" refers to only the first molecule group.
    The nebulous "DEFAULT" value allows decisions to be made after the job_type
    is guaranteed to be set correctly. The main purpose is to allow different
    defaults for equilibration and trajectory jobs.
    """

    ALL = 1
    NONE = 2
    SOLVENT = 3
    SOLUTE = 4
    DEFAULT = 5


class PhaseDirection(Enum):
    """Define enum for possible phase directions."""

    BRING_TOGETHER = 1
    PUSH_APART = 2
    RANDOM = 3


class PressureUnit(Enum):
    """enum for pressure units"""
    Pascal = 1
    Bar = 2
    Atmospheres = 3


class CompressibilityUnit(Enum):
    """enum for compressibility units"""
    PER_PASCAL = 1


class ProgramID(Enum):
    """Define enum for electronic strucutre programs."""

    GAUSSIAN = 0
    ORCA = 1
    PSI4 = 2
    QCHEM = 3
    XTB = 4
    BAGEL = 5


class API(Enum):
    """enum for API"""
    
    AARONTOOLS = 0
    MILO = 1
    ASE = 2


class PropagationAlgorithm(Enum):
    """Define enum for force propagation algorithms."""

    VERLET = 1
    VELOCITY_VERLET = 2
    STEEPEST_DESCENT = 3


class RotationalSampling(Enum):
    """Define enum for how to sample rotational energy."""

    EQUIPARTITION = 1
    SYMMETRIC_TOP = 2


class SolventPacker(Enum):
    """Define enum for solvent packing handler programs."""

    PACKMOL = 1


class ThermostatID(Enum):
    """Define enum for different thermostat algorithms"""
    NONE = 0
    BERENDSEN = 1
    STOCHASTIC = 2


class TimeUnit(Enum):
    """Define enum for different units to measure time."""

    SECOND = 1
    FEMTOSECOND = 2


class VelocityUnit(Enum):
    """Define enum for different units to measure velocity."""

    METER_PER_SEC = 1
    ANGSTROM_PER_FS = 2
    ANGSTROM_PER_SEC = 3


class VibrationalSampling(Enum):
    """Define enum for how to sample vibrations."""

    QUASICLASSICAL = 1
    CLASSICAL = 2


class SamplingBias(Enum):
    """enum for sampling biases"""
    NONE = 0
    METADYNAMICS = 1
    UMBRELLA = 2


class SpinMixMethod(Enum):
    """Define enum for spin mix method"""
    
    NONE = 1
    SINGLE_FLIP = 2
    NSSMM = 3
    FSSH = 4
    CFSSH = 5


class BoundaryShape(Enum):
    """boundary shape"""
    CUBE = 1
    SPHERE = 2
    ELLIPSOID = 3
    CYLINDER = 4
    RECTANGLE = 5
