"""Every module must import with only numpy and scipy present.

AaronTools is an optional submodule and the electronic structure programs
are external binaries, so neither is available in CI. Import failures here
usually mean a module level import escaped its try/except guard.
"""

import importlib

import pytest

MODULES = [
    "milo",
    "milo.atom",
    "milo.containers",
    "milo.electronic_structure_program_handler",
    "milo.energy_biasing",
    "milo.energy_calculator",
    "milo.enumerations",
    "milo.exceptions",
    "milo.force_propagation_handler",
    "milo.input_parsing.error_checker",
    "milo.input_parsing.input_parser",
    "milo.input_parsing.job_parameters",
    "milo.main",
    "milo.output_handler",
    "milo.program_state",
    "milo.random_number_generator",
    "milo.scientific_constants",
    "milo.solvent_packing_handler",
    "milo.solvent_structure_inputs",
    "milo.spin_mixing",
    "milo.thermostats",
    "milo.velocity_sampling",
    "milo.velocity_sampling.rotations",
    "milo.velocity_sampling.translations",
    "milo.velocity_sampling.vibrations",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    importlib.import_module(module)


def test_version_is_exposed():
    import milo

    assert isinstance(milo.__version__, str)
    assert milo.__version__.count(".") == 2
