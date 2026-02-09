from setuptools import setup, Extension
from Cython.Build import cythonize
from glob import glob
from os import path
import numpy as np

sourcefiles_1 = [
    "./src/unixmilo/mqc/el_prop/el_propagator.pyx",
    "./src/unixmilo/mqc/el_prop/rk4.pyx",
]
sourcefiles_2 = [
    "./src/unixmilo/qm/cioverlap/cioverlap.pyx",
    "./src/unixmilo/qm/cioverlap/tdnac.c"
]
extensions = [
    Extension(
        name="unixmilo.el_propagator",
        sources=sourcefiles_1,
        include_dirs=[np.get_include()],
        define_macros=[
            ("NPY_NO_DEPRECATED_API","NPY_1_7_API_VERSION"),
        ],
    ),
    Extension(
        name="unixmilo.cioverlap",
        sources=sourcefiles_2,
        include_dirs=[np.get_include()],
        define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
    ),
]

script_files = []
for fname in glob("src/AaronTools/bin/*.py", recursive=True):
    if path.isfile(fname):
        script_files += [fname]

for fname in glob("src/milo/tools/*.py", recursive=True):
    if path.isfile(fname):
        script_files += [fname]

for fname in glob("src/milo/tools/*.sh", recursive=True):
    if path.isfile(fname):
        script_files += [fname]

setup_args = {
    "ext_modules": cythonize(extensions),
    "package_dir": {
        "milo": "src/milo",
        "milo.input_parsing": "src/milo/input_parsing",
        "milo.velocity_sampling": "src/milo/velocity_sampling",
        "unixmilo": "src/unixmilo",
        "AaronTools": "src/AaronTools",
        "AaronTools.theory": "src/AaronTools/theory",
        "AaronTools.test": "src/AaronTools/test",
        "AaronTools.utils": "src/AaronTools/utils",
    },
    "scripts": script_files,
    "include_package_data": True,
    "package_data": {
        "AaronTools": [
            "Substituents/*", 
            "Ligands/*", 
            "coordination_complex/*/*/*.csv", 
            "coordination_complex/README.txt", 
            "Rings/*",
            "calculated_bond_lengths.json",
            "LICENSE",
            "config.ini",
        ],
        "AaronTools.test": [
            "test_files/*",
            "test_files/*/*",
            "ref_files/*",
            "ref_files/*/*",
        ],
        "AaronTools.utils": [
            "quad_grids/*",
        ],
        "AaronTools.theory" : [
            "valid_basis_sets/*",
            "valid_methods/*",
        ],
        "unixmilo": [
        	"mqc/el_prop/*.pyx",
        	"mqc/el_prop/*.c",
        	"mqc/el_prop/*.h",
        	"qm/cioverlap/*.pyx",
        	"qm/cioverlap/*.c",
        	"qm/cioverlap/*.h",
        ],
        "milo": [
            "Milo 1.2.0 User Manual.pdf",
        ],
    }
}

setup(**setup_args)
