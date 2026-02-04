#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Define a dictionary the matches string names to the structure.

All structures are optimized at the M062X/6-31G(d,p) level of theory.
"""

from milo import atom
from milo import containers
from milo import enumerations as en


class SolventStructureInput:
    """Holds data for single solvent molecule."""
    def __init__(self, name, atoms, structure):
        self.name = name
        self.atoms = atoms
        self.structure = structure

    def __len__(self):
        return len(self.atoms)

    @classmethod
    def from_xyz_string(cls, xyz):
        """Create data from xyz (as string) in solvent_structure_inputs."""
        name = None
        atoms = list()
        structure = containers.Positions()
        for line in xyz.split("\n"):
            data = line.split()
            if len(data) == 1:
                name = data[0]
            elif len(data) == 4:
                symbol, x, y, z = data
                atoms.append(atom.Atom.from_symbol(symbol))
                structure.append(float(x), float(y), float(z),
                                 en.DistanceUnit.ANGSTROM)
        if not name:
            raise NotImplementedError
        return cls(name, atoms, structure)

    def write_xyz(self, file_name=None):
        """Write an xyz file of the solvent molecule."""
        if file_name is None:
            file_name = self.name + ".xyz"
        with open(file_name, "w") as xyz_file:
            xyz_file.write(f"{len(self.atoms)}\n")
            xyz_file.write(f"{self.name}\n")
            for atom_, (x, y, z) in zip(self.atoms,
                                        self.structure.as_angstrom()):
                xyz_file.write(f"{atom_.symbol} {x:15.6f} {y:15.6f}"
                               f"{z:15.6f}\n")


# Matches names to SolventStructureInput objects
solvent_structure_inputs = dict()


acetonitrile = SolventStructureInput.from_xyz_string(
    """acetonitrile
    C   -1.180607     -0.000192      0.000115
    C    0.281223      0.000788     -0.000549
    N    1.436082     -0.000361      0.000234
    H   -1.552020      0.750238      0.699601
    H   -1.552752      0.229962     -0.999331
    H   -1.551498     -0.981245      0.300695""")
solvent_structure_inputs["acetonitrile"] = acetonitrile

benzene = SolventStructureInput.from_xyz_string(
    """benzene
    C    0.000000      0.000000      1.392720
    H    0.000000      0.000000      2.478147
    C    0.000000      1.206144      0.696377
    H    0.000000      2.146141      1.239070
    C    0.000000      1.206144     -0.696377
    H    0.000000      2.146141     -1.239070
    C    0.000000      0.000000     -1.392720
    H    0.000000      0.000000     -2.478147
    C   -0.000000     -1.206144     -0.696377
    H   -0.000000     -2.146141     -1.239070
    C   -0.000000     -1.206144      0.696377
    H   -0.000000     -2.146141      1.239070""")
solvent_structure_inputs["benzene"] = benzene

dichloromethane = SolventStructureInput.from_xyz_string(
    """dichloromethane
    Cl   0.000000      1.477371     -0.216367
    C   -0.000000     -0.000000      0.766411
    Cl  -0.000000     -1.477371     -0.216367
    H   -0.897399      0.000000      1.379010
    H    0.897399     -0.000000      1.379010""")
solvent_structure_inputs["dichloromethane"] = dichloromethane

dimethyl_sulfoxide = SolventStructureInput.from_xyz_string(
    """dimethyl_sulfoxide
    C    1.346335     -0.807585      0.182179
    S    0.000003      0.235362     -0.444017
    C   -1.346380     -0.807510      0.182183
    O    0.000050      1.487161      0.387214
    H    2.282243     -0.303910     -0.061507
    H    1.315607     -1.789404     -0.295023
    H    1.249074     -0.893067      1.266726
    H   -1.315772     -1.789286     -0.295114
    H   -2.282256     -0.303726     -0.061406
    H   -1.249074     -0.893108      1.266717""")
solvent_structure_inputs["dimethyl_sulfoxide"] = dimethyl_sulfoxide

dimethyl_formamide = SolventStructureInput.from_xyz_string(
    """dimethyl_formamide
    C   -0.408697      1.424947     -0.000119
    C   -1.591652     -0.749057     -0.000235
    C    0.860496     -0.650824      0.000091
    O    1.941441     -0.099241     -0.000237
    N   -0.345634     -0.021003      0.001007
    H    0.611558      1.806348     -0.002643
    H   -0.938483      1.785330     -0.888914
    H   -0.934868      1.787497      0.889948
    H   -1.390108     -1.822491      0.000174
    H   -2.187474     -0.506723      0.887299
    H   -2.185286     -0.507290     -0.889437
    H    0.751689     -1.752126     -0.000005""")
solvent_structure_inputs["dimethyl_formamide"] = dimethyl_formamide

ethyl_acetate = SolventStructureInput.from_xyz_string(
    """ethyl_acetate
    C    1.031331      0.088377      0.010420
    C    2.261639     -0.781915      0.000042
    C   -1.327947      0.427067      0.001042
    C   -2.621786     -0.389777     -0.000958
    H    3.152089     -0.153290     -0.003958
    H    2.263459     -1.410068      0.891042
    H    2.259511     -1.412168     -0.888958
    H   -1.294703      1.053103      0.893042
    H   -1.293804      1.057127     -0.886958
    H   -3.477074      0.285898      0.000042
    H   -2.655030     -1.015813     -0.891958
    H   -2.654930     -1.019811      0.888042
    O    1.143064      1.291572     -0.000958
    O   -0.187931     -0.472508      0.000042""")
solvent_structure_inputs["ethyl_acetate"] = ethyl_acetate

methane = SolventStructureInput.from_xyz_string(
    """methane
    C    0.000000      0.000000      0.000000
    H    0.629528      0.629528      0.629528
    H   -0.629528     -0.629528      0.629528
    H   -0.629528      0.629528     -0.629528
    H    0.629528     -0.629528     -0.629528""")
solvent_structure_inputs["methane"] = methane

tetrahydrofuran = SolventStructureInput.from_xyz_string(
    """tetrahydrofuran
    C   -0.771461      1.014983     -0.048030
    C   -1.124219     -0.469587      0.159125
    O   -0.001768     -1.193112     -0.304937
    C    1.121246     -0.473640      0.163730
    C    0.776444      1.010531     -0.054064
    H   -1.188897      1.644287      0.740624
    H   -1.160016      1.374168     -1.003066
    H   -1.999339     -0.801384     -0.402727
    H   -1.292125     -0.678086      1.227785
    H    1.998655     -0.812670     -0.390177
    H    1.280332     -0.677262      1.234766
    H    1.158975      1.356495     -1.016432
    H    1.204504      1.645630      0.724152""")
solvent_structure_inputs["tetrahydrofuran"] = tetrahydrofuran

toluene = SolventStructureInput.from_xyz_string(
    """toluene
    C    2.417492      0.000587      0.009056
    C    0.910043      0.001713     -0.011091
    C    0.193542      1.200161     -0.008501
    C   -1.198567      1.201849      0.002038
    C   -1.898448     -0.001194      0.007939
    C   -1.195720     -1.203364      0.002153
    C    0.195611     -1.198949     -0.008491
    H    2.820298      0.920175     -0.421973
    H    2.794322     -0.076731      1.034206
    H    2.820407     -0.845458     -0.553303
    H    0.734699      2.142802     -0.016757
    H   -1.736542      2.144439      0.001701
    H   -2.983627     -0.002496      0.013059
    H   -1.732230     -2.147113      0.001617
    H    0.738957     -2.140437     -0.017164""")
solvent_structure_inputs["toluene"] = toluene
