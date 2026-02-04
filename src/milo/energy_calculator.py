"""."""

from milo import containers
from milo import enumerations as en
from milo import scientific_constants as sc


def kinetic_energy(velocities, atoms):
    """Return total kinetic energy by KE = 0.5 m v^2."""
    if isinstance(velocities, containers.Velocities):
        velocities = velocities.as_meter_per_sec()

    masses = [atom.mass * sc.AMU_TO_KG for atom in atoms]

    kinetic_energy_sum = 0
    for (x, y, z), mass in zip(velocities, masses):
        kinetic_energy_sum += 0.5 * mass * (x**2 + y**2 + z**2)
    return containers.Energy(kinetic_energy_sum, en.EnergyUnit.JOULE)


def translational_energy(ps, molecule_group):
    if molecule_group:
        COM_vel = ps.get_molecule_group_COM_velocity(molecule_group)
        x, y, z = COM_vel.as_meter_per_sec(0)
        mass = sum(ps.atoms[i].mass for i in molecule_group) * sc.AMU_TO_KG
        return containers.Energy(0.5 * mass * (x**2 + y**2 + z**2),
                                 en.EnergyUnit.JOULE)
    else:
        return containers.Energy(0, en.EnergyUnit.JOULE)


def calculate_kinetic_energies(ps):
    """Store kinetic energies in program state."""
    total_kinetic = kinetic_energy(ps.velocities[-1], ps.atoms)
    ps.kinetic_energies.append(total_kinetic)

    total_translational = sum(
        (translational_energy(ps, group) for group in ps.molecule_groups),
        containers.Energy(0, en.EnergyUnit.JOULE))
    ps.translationl_energies.append(total_translational)

    if len(ps.molecule_groups) > 1:
        solute_velocities = [ps.velocities[-1].as_meter_per_sec(i)
                             for i in ps.molecule_groups[0]]
        solute_atoms = [ps.atoms[i] for i in ps.molecule_groups[0]]
        solute_kinetic = kinetic_energy(solute_velocities, solute_atoms)

        solute_translational = translational_energy(ps, ps.molecule_groups[0])

        ps.solvent_kinetic_energies.append(total_kinetic - solute_kinetic)
        ps.solvent_translational_energies.append(
            total_translational - solute_translational)
