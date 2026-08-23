#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Handle calling ESPs and parsing output."""

import os
import re
import shutil
import struct
import subprocess
from sys import platform
from time import perf_counter
from logging import getLogger
import importlib

import numpy as np

from scipy.special import factorial2
from scipy.spatial import distance_matrix

from milo import containers
from milo import enumerations as en
from milo import exceptions
from milo.program_state import ProgramState
from milo.scientific_constants import (
    ELECTRONVOLT_TO_JOULE,
    JOULE_TO_HARTREE,
    AMU_TO_KG,
    WAVENUMBER_TO_HARTREE,
)

try:
    from AaronTools.fileIO import FileReader
    from AaronTools.geometry import Geometry
    from AaronTools.theory import ForceJob, TDDFTJob, suggested_fix
    WITH_AARONTOOLS = True
except (ImportError, ModuleNotFoundError) as e:
    WITH_AARONTOOLS = False
    _aarontools_error = e

try:
    from unixmilo.cioverlap import wf_overlap
    from unixmilo.el_propagator import el_run
    WITH_UNIXMD = True
except ModuleNotFoundError:
    WITH_UNIXMD = False



def get_program_handler(program_state, nonadiabatic=False, spinorbit=False):
    """Return the configured electronic structure program handler."""
    if not nonadiabatic and spinorbit:
        raise NotImplementedError(
            "cannot do spin orbit coupled surface hopping without nonadiabatic"
        )
    if nonadiabatic and not WITH_UNIXMD:
        raise NotImplementedError("cannot run nonadiabatic calculations without UNIX-MD")
    
    if program_state.api_id is en.API.AARONTOOLS:
        if not WITH_AARONTOOLS:
            raise RuntimeError(
                "unable to use AaronTools API - AaronTools could not be imported:\n%s"
                % _aarontools_error
            )
        
        if program_state.program_id is en.ProgramID.GAUSSIAN:
            if spinorbit:
                raise NotImplementedError("SOC is not available from Gaussian with TD-DFT")
            if nonadiabatic:
                return GaussianSurfaceHopHandler(program_state)
            return GaussianHandler(program_state)
    
        elif program_state.program_id is en.ProgramID.ORCA:
            if nonadiabatic:
                return ORCASurfaceHopHandler(program_state)
            return ORCAHandler(program_state)
    
        elif program_state.program_id is en.ProgramID.QCHEM:
            if not nonadiabatic:
                return QChemHandler(program_state)
            raise NotImplementedError("nonadiabatic dynamics not currently supported with Q-Chem")
    
        elif program_state.program_id is en.ProgramID.XTB:
            if not nonadiabatic:
                return XTBHandler(program_state)
            raise NotImplementedError("nonadiabatic dynamics not currently supported with xTB")
    
        elif program_state.program_id is en.ProgramID.PSI4:
            if not nonadiabatic:
                return Psi4Handler(program_state)
            raise NotImplementedError("nonadiabatic dynamics not currently supported with Psi4")

        raise NotImplementedError(f'Unknown electronic structure program for AaronTools'
                        f'"{program_state.program_id}"')
    
    elif program_state.api_id is en.API.MILO:
        if nonadiabatic or spinorbit:
            raise NotImplementedError("milo interface does not handle nonadiabatic or SOC")
        
        if program_state.program_id is en.ProgramID.GAUSSIAN:
            return MiloGaussianHandler(program_state)

        if program_state.program_id is en.ProgramID.BAGEL:
            return MiloBagelHandler(program_state)

        raise NotImplementedError(f'Unknown electronic structure program for milo API'
                        f'"{program_state.program_id}"')

    elif program_state.api_id is en.API.ASE:
        if nonadiabatic or spinorbit:
            raise NotImplementedError("ASE interface does not currently handle nonadiabatic or SOC")
        
        return ASEHandler(program_state)

        

class ProgramHandler:
    def __init__(self, program_state):
        self.executable = program_state.executable

    def generate_forces(self, ps: ProgramState, state=None, *args, **kwargs):
        """overwrite this method to return forces"""
        raise NotImplementedError

    @staticmethod
    def remove_files(*args):
        for f in args:
            try:
                os.remove(f)
            except FileNotFoundError:
                pass


class GaussianHandler(ProgramHandler):
    """Handler for Gaussian 16 and Gaussian 09"""

    def generate_forces(self, ps: ProgramState, state=None, energy_only=False, tries=1):
        """Preform computation and append forces to list in program state."""
        if state is not None:
            job_name = f"gaussian_{ps.current_step}_{state}"
        else:
            job_name = f"gaussian_{ps.current_step}"

        # we will try to run the job
        # if it errors, we will try to fix the issue by changing
        # some settings that shouldn't affect the model chemistry
        # e.g., an SCF error will prompt us to add scf=(xqc) to
        # the route
        # if there's no defined fix, just error out so the user
        # can look at it
        # none of these fixes change the structure or significantly
        # change the level of theory
        if tries < 1:
            raise RuntimeError("number of tries must be at least 1")
        for i in range(0, tries):
            log_file = self.call_gaussian(
                job_name, ps, state=state,
            )
            try:
                out_data = self.parse_forces(log_file, ps, state=state)
                if out_data is not None:
                    # there is an error
                    # only job should be ForceJob, except for FSSH
                    # loop just in case
                    for job in ps.theory.job_type:
                        try:
                            # use the fix by default from now on
                            ps.theory = job.resolve_error(out_data["error"], ps.theory, "gaussian")
                            break
                        # you get a NotImplementedError if AaronTools doesn't
                        # know how to fix the error for this QM software
                        except NotImplementedError:
                            continue
                    else:
                        # if we don't know how to fix the error, quit
                        fix = suggested_fix(out_data["error"])
                        if fix is not None:
                            log = getLogger()
                            log.info(fix)
                        raise exceptions.ElectronicStructureProgramError(
                            "Gaussian force calculation log file was not valid. Gaussian "
                            "returned an error or could not be called correctly."
                        )
                
                else:
                    if ps.remove_files:
                        self.remove_files(f"{job_name}.com", f"{job_name}.log")
                    break

            except Exception as e:
                raise e

    def call_gaussian(self, job_name, ps: ProgramState, state=None):
        """Call Gaussian and return a string with the name of the log file."""
        job_com_file = f"{job_name}.com"
        job_log_file = f"{job_name}.log"
        self.prepare_com_file(job_com_file, ps, state=state)
        args = [self.executable, job_com_file, job_log_file]
        kwargs = dict()
        if platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.Popen(
            args,
            **kwargs,
        )
        proc.communicate()
        return job_log_file

    @staticmethod
    def prepare_com_file(
        file_name,
        ps: ProgramState,
        state=None,
    ):
        """Prepare a .com file for a Gaussian run."""
        ps.geometry.coords = ps.structures[-1].as_angstrom()
        kwargs = dict()
        chk_file = "checkpoint.chk"
        theory = ps.theory
        if state is not None:
            chk_file = "checkpoint_%i.chk" % state
            theory = ps.state_theory[state]

        if ps.allow_scf_guess:
            kwargs["link0"] = {"chk": [chk_file]}
        
        ps.geometry.write(outfile=file_name, theory=theory, **kwargs)
        
        # setup guess for subsequent iterations
        if not ps.first_step and ps.allow_scf_guess:
            theory.kwargs.setdefault("route", dict())
            # remove anything they were using as a guess
            # replace with guess=read
            try:
                del theory.kwargs["guess"]
            except KeyError:
                pass
            theory.kwargs["route"]["guess"] = ["read"]

    def parse_forces(self, log_file_name, ps: ProgramState, state=None):
        """Parse forces into program state from the given log file."""
        log = getLogger()
        fr = FileReader(log_file_name, just_geom=False)
        if not fr["finished"]:
            try:
                log.error("Error: " + fr["error_msg"])
                return fr
            except (KeyError, AttributeError):
                pass
            raise exceptions.ElectronicStructureProgramError(
                "Gaussian force calculation log file was not valid. Gaussian "
                "returned an error or could not be called correctly.")

        forces = containers.Forces()
        for i, fv in enumerate(fr["forces"]):
            forces.append(*fv, en.ForceUnit.HARTREE_PER_BOHR)
            if any(i in ps.molecule_groups[j] for j in ps.frozen):
                continue
            force_mag = np.linalg.norm(fv)
            if force_mag > 1 and not ps.ignore_huge_forces:
                raise RuntimeError(
                    f"extreme force detected ({force_mag} Eh/a0)\n" \
                    "this is likely the result of either an erroneous\n" \
                    "Gaussian issue, or a bad structure\n"
                    "If you believe this is a Gaussian issue, simply restart\n" \
                    "the MD run" \
                )
        if state is not None:
            ps.state_energies[-1][state] = containers.Energy(fr["energy"], en.EnergyUnit.HARTREE)
            ps.state_forces[-1][state] = forces
            try:
                ps.state_S2s[state] = fr["S^2 before"]
            except (AttributeError, KeyError):
                pass
        else:
            ps.potential_energies.append(
                containers.Energy(fr["energy"], en.EnergyUnit.HARTREE)
            )
            ps.forces.append(forces)


        
        for key in ps.print_info:
            try:
                fr[key]
                if state is not None:
                    ps.other_info.setdefault(key, dict())
                    ps.other_info[key][state] = fr[key]
                else:
                    ps.other_info[key] = fr[key]
            except (KeyError, AttributeError):
                log.warning("data not found: %s" % key)
                try:
                    del ps.other_info[key]
                except KeyError:
                    pass

        del fr


class ORCAHandler(ProgramHandler):
    """for running ORCA jobs"""
    def generate_forces(self, ps: ProgramState, state=None, energy_only=False, tries=3):
        """Preform computation and append forces to list in program state."""
        if state is not None:
            job_name = f"orca_{ps.current_step}_{state}"
        else:
            job_name = f"orca_{ps.current_step}"
        
        for i in range(0, tries):
            out_file = self.call_orca(
                job_name, ps, state=state,
            )
            try:
                out_data = self.parse_forces(out_file, ps, state=state)
                if out_data is not None:
                    # there is an error
                    # only job should be ForceJob, except for FSSH
                    # loop just in case
                    for job in ps.theory.job_type:
                        try:
                            # use the fix by default from now on
                            theory = job.resolve_error(out_data["error"], ps.theory, "orca")
                            # theory might be changed in-place
                            if theory:
                                ps.theory = theory
                            break
                        # you get a NotImplementedError if AaronTools doesn't
                        # know how to fix the error for this QM software
                        except NotImplementedError:
                            continue
                    else:
                        # if we don't know how to fix the error, quit
                        fix = suggested_fix(out_data["error"])
                        if fix is not None:
                            log = getLogger()
                            log.info(fix)
                        raise exceptions.ElectronicStructureProgramError(
                            "ORCA force calculation out file was not valid. ORCA "
                            "returned an error or could not be called correctly."
                        )
                
                else:
                    if ps.remove_files:
                        self.remove_files(
                            f"{job_name}.inp",
                            f"{job_name}.out",
                            f"{job_name}.densities",
                            f"{job_name}_property.txt",
                            f"{job_name}.property.txt",
                            f"{job_name}.gbw",
                            f"{job_name}.engrad",
                            f"{job_name}.bibtex",
                            f"{job_name}.densitiesinfo",
                            f"{job_name}.ges",
                        )
                    break
            
            except Exception as e:
                raise e

    def call_orca(self, job_name, ps: ProgramState, state=None):
        """Call ORCA and return a string with the name of the out file."""
        job_inp_file = f"{job_name}.inp"
        job_out_file = f"{job_name}.out"
        self.prepare_inp_file(job_inp_file, ps, state=state)
        args = [self.executable, job_inp_file]
        kwargs = {"stdout": open(job_out_file, "w")}
        if platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.Popen(
            args,
            **kwargs,
        )
        proc.communicate()
        kwargs["stdout"].close()
        
        try:
            if ps.allow_scf_guess:
                gbw_file = "checkpoint.gbw"
                if state is not None:
                    gbw_file = "checkpoint_%i.gbw" % state
                shutil.move("%s.gbw" % job_name, gbw_file)
        except FileNotFoundError:
            pass
        
        return job_out_file

    @staticmethod
    def prepare_inp_file(file_name, ps: ProgramState, state=None):
        """Prepare a .inp file for a ORCA run."""
        log = getLogger()
        ps.geometry.coords = ps.structures[-1].as_angstrom()
        kwargs = dict()
        gbw_file = "checkpoint.gbw"
        if state is not None:
            log.debug("preparing input file for state %i" % state)
        theory = ps.theory
        if state is not None:
            theory = ps.state_theory[state]
            gbw_file = "checkpoint_%i.gbw" % state

        if state is not None:
            log.debug("state %i has multiplicity %i" % (state, theory.multiplicity))

        ps.geometry.write(outfile=file_name, theory=theory, **kwargs)
        
        # setup guess for subsequent iterations
        if ps.first_step and ps.allow_scf_guess:
            theory.kwargs.setdefault("blocks", dict())
            theory.kwargs["blocks"].setdefault("scf", [])
            # remove anything they were using as a guess
            # replace with guess=read
            theory.kwargs["blocks"]["scf"].extend([
                "guess MORead",
                "MOInp \"%s\"" % gbw_file,
            ])

    def parse_forces(self, out_file_name, ps: ProgramState, state=None):
        """Parse forces into program state from the given .out file."""
        log = getLogger()
        if state is not None:
            log.debug("reading output for state %i" % state)
        fr = FileReader(out_file_name, just_geom=False)
        # if not fr["finished"]:
        #     try:
        #         log.error("Error: " + fr["error_msg"])
        #     except (KeyError, AttributeError):
        #         pass
        #     raise exceptions.ElectronicStructureProgramError(
        #         "ORCA force calculation log file was not valid. ORCA "
        #         "returned an error or could not be called correctly.")

        forces = containers.Forces()
        # for qm/mm jobs, orca prints the qm forces as well
        # as the qm/mm forces (similar for energies)
        # we want the qm/mm forces if they are present
        force_keys = ["forces (QM/MM)", "forces (MM)", "forces"]
        for fk in force_keys:
            try:
                fr[fk]
                break
            except (KeyError, AttributeError):
                continue
        else:
            # no forces found - if there's an error, we will try to fix
            # and retry
            return fr

        for fv in fr[fk]:
            forces.append(*fv, en.ForceUnit.HARTREE_PER_BOHR)
        
        energy_keys = ["energy (QM/MM)", "energy (MM)", "energy"]
        for ek in energy_keys:
            try:
                fr[ek]
                break
            except (KeyError, AttributeError):
                continue
        
        if state is not None:
            ps.state_energies[-1][state] = containers.Energy(
                fr[ek], en.EnergyUnit.HARTREE
            )
            ps.state_forces[-1][state] = forces
            try:
                ps.state_S2s[state] = fr["S^2 before"]
            except (AttributeError, KeyError):
                pass
        else:
            ps.potential_energies.append(
                containers.Energy(fr[ek], en.EnergyUnit.HARTREE)
            )
            ps.forces.append(forces)

        for key in ps.print_info:
            try:
                fr[key]
                if state is not None:
                    ps.other_info.setdefault(key, dict())
                    ps.other_info[key][state] = fr[key]
                else:
                    ps.other_info[key] = fr[key]
            except (KeyError, AttributeError):
                try:
                    del ps.other_info[key]
                except KeyError:
                    pass
                log.warning("data not found: %s" % key)

        del fr


class QChemHandler(ProgramHandler):
    """handler for Q-Chem."""

    def generate_forces(self, ps: ProgramState, state=None, energy_only=False):
        """Preform computation and append forces to list in program state."""
        if state is not None:
            job_name = f"qchem_{ps.current_step}_{state}"
        else:
            job_name = f"qchem_{ps.current_step}"
        out_file = self.call_qchem(
            job_name, ps, state=state,
        )
        self.parse_forces(out_file, ps, state=state)
        if ps.remove_files:
            self.remove_files(
                f"{job_name}.inq",
                f"{job_name}.out",
                f"{job_name}.densities",
                f"{job_name}_property.txt",
            )

    def call_qchem(self, job_name, program_state, state=None, debug=False):
        """Call Q-Chem and return a string with the name of the log file."""
        log = getLogger()
        job_inp_file = f"{job_name}.inq"
        job_out_file = f"{job_name}.qout"
        self._prepare_inq_file(
            job_inp_file,
            program_state,
            state=state,
        )
        args = [
            self.executable,
            "-nt",
            "%i" % int(program_state.theory.processors),
            job_inp_file,
            job_out_file
        ]
        kwargs = {"stdout": subprocess.DEVNULL}
        if platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        log.debug("executing %s\n" % " ".join(args))
        proc = subprocess.Popen(
            args,
            **kwargs,
        )
        proc.communicate()
        log.debug("done executing %s\n" % " ".join(args))

        return job_out_file

    @staticmethod
    def _prepare_inq_file(file_name, program_state, state=None):
        """Prepare a .inq file for an Q-Chem run."""
        program_state.geometry.coords = program_state.structures[-1].as_angstrom()
        theory = program_state.theory
        if state is not None:
            theory.multiplicty = program_state.state_multiplicities[state]
        program_state.geometry.write(
            outfile=file_name,
            theory=theory,
            style="qchem",
            rem={"SYM_IGNORE": "TRUE"},
        )

    @staticmethod
    def parse_forces(out_file_name, program_state, state=None):
        """Parse forces into program_state from the given out file."""
        log = getLogger()
        fr = FileReader(out_file_name, just_geom=False)
        if not fr["finished"]:
            try:
                log.error("Error: " + fr["error_msg"])
            except (KeyError, AttributeError):
                pass
            raise exceptions.ElectronicStructureProgramError(
                "Q-Chem force calculation out file was not valid. Q-Chem "
                "returned an error or could not be called correctly."
            )

        forces = containers.Forces()
        for fv in fr["forces"]:
            forces.append(*fv, en.ForceUnit.HARTREE_PER_BOHR)
        if state is not None:
            program_state.state_energies[-1][state] = containers.Energy(
                fr["energy"], en.EnergyUnit.HARTREE
            )
            program_state.state_forces[-1][state] = forces
            try:
                program_state.state_S2s[state] = fr["S^2 before"]
            except (AttributeError, KeyError):
                pass
        else:
            program_state.potential_energies.append(
                containers.Energy(fr["energy"], en.EnergyUnit.HARTREE)
            )
            program_state.forces.append(forces)

        for key in program_state.print_info:
            try:
                fr[key]
                if state is not None:
                    program_state.other_info.setdefault(key, dict())
                    program_state.other_info[key][state] = fr[key]
                else:
                    program_state.other_info[key] = fr[key]
            except (KeyError, AttributeError):
                try:
                    del program_state.other_info[key]
                except KeyError:
                    pass
                log.warning("data not found: %s" % key)

        del fr


class Psi4Handler(ProgramHandler):
    """handler for Psi4."""

    def generate_forces(self, ps: ProgramState, state=None, energy_only=False):
        """Preform computation and append forces to list in program state."""
        if state is not None:
            job_name = f"psi4_{ps.current_step}_{state}"
        else:
            job_name = f"psi4_{ps.current_step}"
        out_file = self.call_psi4(
            job_name, ps, state=state,
        )
        self.parse_forces(out_file, ps, state=state)
        if ps.remove_files:
            self.remove_files(
                f"{job_name}.in",
                f"{job_name}.out",
            )

    def call_psi4(self, job_name, program_state, state=None, debug=False):
        """Call psi4 and return a string with the name of the output file."""
        log = getLogger()
        job_inp_file = f"{job_name}.in"
        job_out_file = f"{job_name}.out"
        self._prepare_in_file(
            job_inp_file,
            program_state,
            state=state,
        )
        args = [
            self.executable,
            job_inp_file,
            job_out_file
        ]
        kwargs = {"stdout": subprocess.DEVNULL}
        if platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        log.debug("executing %s\n" % " ".join(args))
        proc = subprocess.Popen(
            args,
            **kwargs,
        )
        proc.communicate()
        log.debug("done executing %s\n" % " ".join(args))

        return job_out_file

    @staticmethod
    def _prepare_in_file(file_name, program_state, state=None):
        """Prepare a .in file for a Psi4 step."""
        program_state.geometry.coords = program_state.structures[-1].as_angstrom()
        theory = program_state.theory
        if state is not None:
            theory.multiplicty = program_state.state_multiplicities[state]
        program_state.geometry.write(
            outfile=file_name,
            theory=theory,
            style="psi4",
        )

    @staticmethod
    def parse_forces(out_file_name, program_state, state=None):
        """Parse forces into program_state from the given out file."""
        log = getLogger()
        fr = FileReader(out_file_name, just_geom=False)
        if not fr["finished"]:
            try:
                log.error("Error: " + fr["error_msg"])
            except (KeyError, AttributeError):
                pass
            raise exceptions.ElectronicStructureProgramError(
                "Psi4 force calculation out file was not valid. Psi4 "
                "returned an error or could not be called correctly."
            )

        forces = containers.Forces()
        for fv in fr["forces"]:
            forces.append(*fv, en.ForceUnit.HARTREE_PER_BOHR)
        if state is not None:
            program_state.state_energies[-1][state] = containers.Energy(
                fr["energy"], en.EnergyUnit.HARTREE
            )
            program_state.state_forces[-1][state] = forces
            try:
                program_state.state_S2s[state] = fr["S^2 before"]
            except (AttributeError, KeyError):
                pass
        else:
            program_state.potential_energies.append(
                containers.Energy(fr["energy"], en.EnergyUnit.HARTREE)
            )
            program_state.forces.append(forces)

        for key in program_state.print_info:
            try:
                fr[key]
                if state is not None:
                    program_state.other_info.setdefault(key, dict())
                    program_state.other_info[key][state] = fr[key]
                else:
                    program_state.other_info[key] = fr[key]
            except (KeyError, AttributeError):
                try:
                    del program_state.other_info[key]
                except KeyError:
                    pass
                log.warning("data not found: %s" % key)

        del fr


class XTBHandler(ProgramHandler):
    """for running xTB jobs"""
    def generate_forces(self, ps: ProgramState, state=None):
        """Preform computation and append forces to list in program state."""
        if state is not None:
            job_name = f"xtb_{ps.current_step}_{state}"
        else:
            job_name = f"xtb_{ps.current_step}"
        out_file = self.call_xtb(
            job_name, ps, state=state,
        )
        self.parse_forces(out_file, ps, state=state)
        if ps.remove_files:
            self.remove_files(
                f"{job_name}.xc",
                f"{job_name}.out",
                f"{job_name}.xyz",
            )

    def call_xtb(self, job_name, ps: ProgramState, state=None):
        """Call xtb and return a string with the name of the out file."""
        log = getLogger()
        job_out_file = f"{job_name}.out"
        geometry = ps.geometry
        geometry.coords = ps.structures[-1].as_angstrom()
        theory = ps.theory
        if state is not None:
            theory.multiplicty = ps.state_multiplicities[state]
        args, warnings = theory.get_xtb_cmd(return_warnings=False, split_words=True)
        args[0] = self.executable
        for i, arg in enumerate(args):
            args[i] = arg.replace("{{ name }}", job_name)
        geometry.write(outfile=job_name, theory=theory, style="xtb")
        kwargs = {"stdout": open(job_out_file, "w")}
        if platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        log.debug(" ".join(args))
        proc = subprocess.Popen(
            args,
            **kwargs,
        )
        proc.communicate()
        kwargs["stdout"].close()
        return job_out_file

    def parse_forces(self, out_file_name, ps: ProgramState, state=None):
        """Parse forces into program state from the given output file."""
        log = getLogger()
        fr = FileReader(out_file_name, just_geom=False)
        if fr["error"]:
            try:
                log.error("Error: " + fr["error_msg"])
            except (KeyError, AttributeError):
                pass
            raise exceptions.ElectronicStructureProgramError(
                "xTB force calculation log file was not valid. xTB "
                "returned an error or could not be called correctly.")

        forces = containers.Forces()
        with open("gradient", "r") as f:
            f.readline() # $grad
            info = f.readline() # misc. data
            nrg = float(info.split("|")[0].split("=")[-1])
            for i in ps.atoms:
                f.readline() # structure
            for i in ps.atoms:
                # forces
                info = [-float(x) for x in f.readline().split()]
                forces.append(*info, en.ForceUnit.HARTREE_PER_BOHR)
        if state is not None:
            ps.state_energies[-1][state] = containers.Energy(nrg, en.EnergyUnit.HARTREE)
            ps.state_forces[-1][state] = forces
            try:
                ps.state_S2s[state] = fr["S^2 before"]
            except (AttributeError, KeyError):
                pass
        else:
            ps.potential_energies.append(
                containers.Energy(nrg, en.EnergyUnit.HARTREE)
            )
            ps.forces.append(forces)

        for key in ps.print_info:
            try:
                fr[key]
                if state is not None:
                    ps.other_info.setdefault(key, dict())
                    ps.other_info[key][state] = fr[key]
                else:
                    ps.other_info[key] = fr[key]
            except (KeyError, AttributeError):
                try:
                    del ps.other_info[key]
                except KeyError:
                    pass
                log.warning("data not found: %s" % key)

        del fr


class NumericalNonAdiabaticSurfaceHopHandler(ProgramHandler):
    """general handler for nonadiabatic dynamics with numerical NAC calculations"""

    def _propagate_electronic(self, program_state):
        """
        propagate wavefunction
        """
        log = getLogger()
        log.debug("propagating electronic wavefunction...")
        start = perf_counter()
        el_run(
            program_state,
            program_state.electronic_propagation_type,
        )
        stop = perf_counter()
        log = getLogger()
        log.debug("took %.2f seconds" % (stop - start))

    def _scale_velocities(self, program_state):
        """scale velocities to conserve energy after hopping"""
        current_kinetic = 0
        for i in range(0, program_state.number_atoms):
            mass = program_state.atoms[i].mass
            velocity = program_state.velocities[-1].as_meter_per_sec(index=i)
            current_kinetic += mass * np.dot(velocity, velocity)
        current_kinetic /= 2
        current_kinetic *= AMU_TO_KG
        # current_electronic_state has already been moved to previous_electronic_state
        current_potential = program_state.state_energies[-1][program_state.previous_electronic_state].as_joule()
        target_potential = program_state.state_energies[-1][program_state.current_electronic_state].as_joule()
        target_kinetic = current_kinetic + current_potential - target_potential
        scale_factor = np.sqrt(target_kinetic / current_kinetic)
        log = getLogger()
        log.info("scaling velocities by %.2f" % scale_factor)
        new_velocities = containers.Velocities()
        for i in range(0, program_state.number_atoms):
            old_velocity = program_state.velocities[-1].as_meter_per_sec(index=i)
            new_velocity = [scale_factor * v for v in old_velocity]
            new_velocities.append(*new_velocity, en.VelocityUnit.METER_PER_SEC)
        program_state.velocities[-1] = new_velocities

    def _decohere(self, program_state):
        """apply decoherence correction"""
        current_state = program_state.current_electronic_state
        number_of_states = program_state.number_of_electronic_states
        # IDC
        if program_state.decoherence_correction == "instantaneous":
            program_state.rho = np.zeros(
                (number_of_states, number_of_states), dtype=np.cdouble,
            )
            program_state.rho[current_state, current_state] = 1. + 0.j

            program_state.state_coefficients = np.zeros(number_of_states, dtype=np.cdouble)
            program_state.state_coefficients[current_state] = 1. + 0.j

        # EDC
        elif program_state.decoherence_correction == "energy-based":

            current_kinetic = 0
            for i in range(0, program_state.number_atoms):
                mass = program_state.atoms[i].mass
                velocity = program_state.velocities[-1].as_meter_per_sec(index=i)
                current_kinetic += mass * np.dot(velocity, velocity)
            current_kinetic /= 2
            current_kinetic *= AMU_TO_KG
            current_kinetic *= JOULE_TO_HARTREE

            # atomic units throughout, so hbar is 1
            dt = program_state.step_size.as_atomic()
            tau = np.zeros(number_of_states)
            # amplitude damping factor exp(-dt / 2 tau_i)
            # the running state is not damped, it is renormalized below
            exp_tau = np.ones(number_of_states)
            for i in range(0, number_of_states):
                if i == program_state.current_electronic_state:
                    continue
                nrg_difference = abs(
                    program_state.state_energies[-1][i].as_hartree() -
                    program_state.state_energies[-1][current_state].as_hartree()
                )
                tau[i] = (
                    1 + program_state.ecd_parameter.as_hartree() / current_kinetic
                ) / nrg_difference
                exp_tau[i] = np.exp(-dt / (2 * tau[i]))

            rho_update = 1.
            if program_state.electronic_propagation_type == "coefficient":
                for i_state in range(0, number_of_states):
                    if i_state != current_state:
                        program_state.state_coefficients[i_state] *= exp_tau[i_state]
                        rho_update -= (
                            program_state.state_coefficients[i_state].conjugate() *
                            program_state.state_coefficients[i_state]
                        )

                program_state.state_coefficients[current_state] *= np.sqrt(
                    rho_update / program_state.rho[current_state, current_state]
                )

                for i_state in range(0, number_of_states):
                    for j_state in range(i_state, number_of_states):
                        program_state.rho[i_state, j_state] = (
                            program_state.state_coefficients[i_state].conjugate() *
                            program_state.state_coefficients[j_state]
                        )
                        program_state.rho[j_state, i_state] = (
                            program_state.rho[i_state, j_state].conjugate()
                        )

            elif program_state.electronic_propagation_type == "density":
                old_rho_running_state = program_state.rho[current_state, current_state]
                for i_state in range(number_of_states):
                    for j_state in range(i_state, number_of_states):
                        program_state.rho[i_state, j_state] *= exp_tau[i_state] * exp_tau[j_state]
                        program_state.rho[j_state, i_state] = (
                            program_state.rho[i_state, j_state].conjugate()
                        )

                    if i_state != current_state:
                        rho_update -= program_state.rho[i_state, i_state]

                for i_state in range(number_of_states):
                    program_state.rho[i_state, current_state] *= np.sqrt(
                        rho_update / old_rho_running_state
                    )
                    program_state.rho[current_state, i_state] *= np.sqrt(
                        rho_update / old_rho_running_state
                    )

        # if there is not decoherence correction, do nothing

    def _check_hop(self, program_state):
        """
        determine if the simulation should hop surfaces
        """

        log = getLogger()
        # calculate probability of hopping to a state
        state_probability = np.zeros(program_state.number_of_electronic_states)
        cummulative_probability = np.zeros(program_state.number_of_electronic_states + 1)
        running_state = program_state.current_electronic_state

        accumulator = 0.
        for i_state in range(0, program_state.number_of_electronic_states):
            if i_state == running_state:
                cummulative_probability[i_state + 1] = accumulator
                continue
            soc_term = 0
            nac_term = program_state.rho.real[i_state, running_state] * \
                program_state.nacmes[-1][i_state, running_state]

            if program_state.intersystem_crossing:
                soc_term = program_state.rho.imag[i_state, running_state] * \
                    program_state.socmes[-1][i_state, running_state]
                # see equation 8 in https://doi.org/10.1063/1.4894849
                # the formula has hbar, but hbar is 1 in atomic units

            # # normalize based on multiplicities
            # # this is only needed for multireference methods
            # if program_state.intersystem_crossing:
            #     running_multiplicity = program_state.multiplicity
            #     i_state_multiplicity = program_state.multiplicity
            #     if running_state > program_state.number_of_electronic_states // 2:
            #         running_multiplicity += 2
            #     if i_state > program_state.number_of_electronic_states // 2:
            #         i_state_multiplicity += 2
            #     log.debug("running state mult %i i state mult %i" % (running_multiplicity, i_state_multiplicity))
            #     soc_term *= (
            #         min(running_multiplicity, i_state_multiplicity) /
            #         max(running_multiplicity, i_state_multiplicity)
            #     )

            state_probability[i_state] = (
                2 * (nac_term - soc_term) * program_state.step_size.as_atomic()
            )
            state_probability[i_state] /= program_state.rho.real[running_state, running_state]
            
            if state_probability[i_state] < 0:
                state_probability[i_state] = 0
            accumulator += state_probability[i_state]
            cummulative_probability[i_state + 1] = accumulator
        total_probability = cummulative_probability[program_state.number_of_electronic_states]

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
        for i_state in range(0, program_state.number_of_electronic_states):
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
                current_potential = program_state.potential_energies[-1].as_joule()
                target_potential = program_state.state_energies[-1][i_state].as_joule()
                log.debug("%e %e %e" % (current_kinetic, current_potential, target_potential))
                if current_kinetic + current_potential - target_potential <= 0:
                    log.info(
                        "frustrated hop from state %i to %i" % (running_state, i_state),
                    )
                    continue
                program_state.previous_electronic_state = program_state.current_electronic_state
                program_state.current_electronic_state = i_state
                log.info("accepting hop from state %i to %i" % (running_state, i_state))
                return True

        return False

    def _compute_nacme(self, program_state):
        nacme = np.zeros(
            (program_state.number_of_electronic_states, program_state.number_of_electronic_states),
            dtype=np.double
        )
        wf_overlap(
            program_state,
            program_state.step_size.as_atomic(),
            nacme,
        )
        return nacme


class GaussianSurfaceHopHandler(NumericalNonAdiabaticSurfaceHopHandler):
    """handler for Gaussian 16 and 09 with Unix-MD surface hopping algorithms"""
    def __init__(self, executable):
        self.executable = executable
        gaussian_root, gaussian_exe = os.path.split(executable)
        gaussian_name, extension = os.path.splitext(gaussian_exe)
        # rwfdump should be in the same place as the gaussian executable
        # if g09/g16 is in the $PATH, so is rwfdump
        self.rwfdump = os.path.join(gaussian_root, "rwfdump" + extension)

    def generate_forces(self, program_state, **kwargs):
        """
        Preform computation and append forces to list in program state.
        also determines if the state should change using Unix-MD
        """

        start = perf_counter()
        # fix up the theory to read SCF orbitals from
        # the previous iteration
        # this might help with SCF convergence issues
        if not hasattr(program_state, "force_theory"):
            force_theory = program_state.theory.copy()
            force_theory.add_kwargs(
                link0={
                    "chk": ["force_job.chk"],
                    "rwf": ["single.rwf"],
                },
                route={"NoSymm": []},
            )
        else:
            force_theory = program_state.force_theory

        if (
            program_state.allow_scf_guess and
            os.path.exists("force_job.chk") and
            "guess" not in force_theory.kwargs["route"]
        ):
            force_theory.add_kwargs(
                route={"guess": ["read"]},
            )
            program_state.force_theory = force_theory

        force_theory.job_type = [
            ForceJob(),
            TDDFTJob(
                program_state.number_of_electronic_states - 1,
                root_of_interest=program_state.current_electronic_state,
            ),
        ]
        
        program_state.geometry.coords = program_state.structures[-1].as_angstrom()
        # run force and excited state computation
        force_log_file = self._run_job(
            f"_{program_state.current_step}_force",
            program_state.geometry,
            force_theory,
            retry=3,
        )
        forces, energy, state_energy = self._grab_data(force_log_file, program_state)
        program_state.state_energies.append(state_energy)
        program_state.forces.append(forces)

        self._compute_overlaps(program_state)

        # need to have a dx/dt before we can calculate the NAC
        # so we don't do it the first iteration
        if program_state.current_step > 0:
            # surface hopping calculation
            # calculate overlap with the wavefunction from the previous
            # iteration
            # TODO: decoherence
            program_state.nacmes.append(self._compute_nacme(program_state))

            self._propagate_electronic(program_state)
            hop = self._check_hop(program_state)
            if hop:
                self._decohere(program_state)
                self._scale_velocities(program_state)
                force_theory.job_type = [
                    ForceJob(),
                    TDDFTJob(
                        program_state.number_of_electronic_states - 1,
                        root_of_interest=program_state.current_electronic_state,
                    ),
                ]
                # run force and excited state computation
                force_log_file = self._run_job(
                    f"_{program_state.current_step}_force",
                    program_state.geometry,
                    force_theory,
                )
                # state energies shouldn't change, but force and energy would
                forces, energy, _ = self._grab_data(force_log_file, program_state)

        else:
            program_state.nacmes.append(np.zeros(
                (
                    program_state.number_of_electronic_states,
                    program_state.number_of_electronic_states
                ), dtype=np.double
            ))

        program_state.forces[-1] = forces
        program_state.potential_energies.append(energy)

        return True

    def _compute_overlaps(self, program_state):
        """
        compute atomic orbital overlap and overlap between wavefunctions
        from this iteration and the previous one
        """
        if not hasattr(program_state, "overlap_theory"):
            overlap_theory = program_state.theory.copy()
            # XXX: do we need to account for center of mass motion/rotation?
            # kill job after link 302 (overlap integral + some others)
            # and ignore that atoms are very close together
            overlap_theory.add_kwargs(
                link0={"rwf": ["overlap.rwf"], "kjob": ["l302"]},
                route={"NoSymm": [], "IOp": ["2/12=3"]},
            )
            overlap_theory.job_type = "energy"
            # double the molecules, double the charge
            overlap_theory.charge *= 2
            # make a combined structure with the structure from this iteration and
            program_state.overlap_theory = overlap_theory
        else:
            overlap_theory = program_state.overlap_theory

        # coefficients from the previous iteration are needed for NAC
        # and propagating the wave function
        program_state.previous_mo_coefficients = program_state.current_mo_coefficients
        program_state.previous_ci_coefficients = program_state.current_ci_coefficients

        if program_state.previous_mo_coefficients is not None:
            # the structure from the previous iteration
            prev_mol = program_state.geometry.copy()
            prev_mol.coords = program_state.structures[-2].as_angstrom()
            overlap_mol = Geometry([*program_state.geometry.atoms, *prev_mol.atoms])
            overlap_rwf = self._run_job(
                f"_{program_state.current_step}_overlap",
                overlap_mol,
                overlap_theory,
            )
            ao_overlap = self._read_ao_overlap(
                "overlap.rwf",
                program_state.number_of_basis_functions
            )
            # we only care about the overlap between the current AOs with the previous AOs
            # the upper left quadrant is the overlap of the current iteration overlap only
            # the lower right quadrant is the previous iteration overlap only
            dim = program_state.number_of_basis_functions
            program_state.atomic_orbital_overlap = ao_overlap[:dim, dim:]

        program_state.current_mo_coefficients = self._read_mo_coeff("single.rwf")
        program_state.current_mo_coefficients = program_state.current_mo_coefficients[
            program_state.number_of_frozen_core:program_state.number_of_basis_functions
        ]
        program_state.current_ci_coefficients = np.zeros((
            program_state.number_of_electronic_states,
            program_state.number_of_alpha_occupied,
            program_state.number_of_alpha_virtual
        ))
        program_state.current_ci_coefficients[1:] = self._read_ci_coeff(
            "single.rwf",
            program_state.number_of_electronic_states - 1,
            program_state.number_of_alpha_occupied,
            program_state.number_of_alpha_virtual,
        )

    def _run_rwfdump(self, rwf_file, output_file, code, debug=False):
        """
        runs `rwfdump rwf_file output file code`
        e.g. `rwfdump some.rwf ao_overlap.dat 514R`
        """
        log = getLogger()
        args = [self.rwfdump, rwf_file, output_file, code]
        kwargs = dict()
        if platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        log.debug("executing %s\n" % " ".join(args))
        proc = subprocess.Popen(
            args,
            **kwargs,
        )
        proc.communicate()
        log.debug("done executing %s\n" % " ".join(args))

        return True

    def _read_mo_coeff(self, rwf_file):
        """runs rwfdump and reads molecular orbital coefficients matrix"""
        self._run_rwfdump(rwf_file, "mo_coeff.dat", "524R")
        values = self._read_rwf_output("mo_coeff.dat")

        dim = np.sqrt(len(values))
        if dim % 1 != 0:
            raise RuntimeError("unexpected length of MO coefficient array: %i" % len(values))
        dim = int(dim)
        mo_coeff = np.reshape(values, (dim, dim))

        return mo_coeff

    def _read_ci_coeff(self, rwf_file, num_roots, num_occupied, num_virtual):
        """runs rwfdump and reads XY coefficients"""
        self._run_rwfdump(rwf_file, "ci_coeff.dat", "635R")

        # excited state coefficients are num_occupied x num_virtual
        # Gaussian calculates 4x more roots than requested
        # x2 for spin degrees of freedom
        # x2 for root solutions
        # I guess there's other stuff in the file that we don't need to read
        num_used_coeff = np.prod([4, num_roots, 2, 2, num_occupied, num_virtual])
        values = self._read_rwf_output("ci_coeff.dat", limit=num_used_coeff + 12)
        # I guess the first 12 values are all zero and we don't need them
        values = values[12:]

        x_plus_y, x_minus_y = np.reshape(values, (2, 4 * num_roots, 2, -1))
        x = 0.5 * (x_plus_y + x_minus_y)

        # removes beta coefficients
        x = x[:num_roots, 0, :]
        return x.reshape(-1, num_occupied, num_virtual)

    def _read_ao_overlap(self, rwf_file, num_basis):
        """runs rwfdump and reads atomic orbital overlap matrix"""
        self._run_rwfdump(rwf_file, "ao_overlap.dat", "514R")

        # ao_overlap is only a triangle of the full matrix
        values = self._read_rwf_output("ao_overlap.dat")
        # this has the AOs from the previous iteration
        # and the current iteration, so 2x the basis functions
        ao_overlap_dim = 2 * num_basis
        # start with array of zeros and fill the upper triangle
        ao_overlap = np.zeros((ao_overlap_dim, ao_overlap_dim))
        ao_overlap[np.tril_indices(ao_overlap_dim)] = values
        # when we fill the lower triangle by adding the transpose, it will
        # also double the diagonal, which we don't want
        # XXX we probably don't need to do this, as we only use one quadrant
        # of the AO overlap
        ao_overlap = ao_overlap + ao_overlap.T
        ao_overlap[np.diag_indices(ao_overlap_dim)] *= 0.5
        return ao_overlap

    @staticmethod
    def _read_rwf_output(filename, limit=None):
        """
        read values from filename and return a vector of the values
        limit: only read this many values
        """
        values = []
        with open(filename, "r") as f:
            # output starts with other data
            line = f.readline()
            while not line.startswith(" Dump of file") and line:
                line = f.readline()

            if not line:
                raise RuntimeError("could not read rwf file: %s" % filename)

            # read the actual data
            line = f.readline()
            while line:
                # D = 10^, but python uses e for 10^
                values.extend([
                    float(x.replace("D", "e")) if "D" in x else float(x.replace("-", "e-"))
                    for x in line.split()
                ])
                if limit and len(values) >= limit:
                    return values[:limit]
                line = f.readline()

        return values

    def _run_job(self, job_name, molecule, theory, debug=False, retry=False):
        """Call Gaussian and return a string with the name of the log file."""
        log = getLogger()
        job_com_file = f"{job_name}.com"
        job_log_file = f"{job_name}.log"
        self._prepare_com_file(
            job_com_file,
            molecule,
            theory,
        )
        args = [self.executable, job_com_file, job_log_file]
        kwargs = dict()
        if platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        log.debug("executing %s\n" % " ".join(args))
        proc = subprocess.Popen(
            args,
            **kwargs,
        )
        proc.communicate()
        log.debug("done executing %s\n" % " ".join(args))

        # SCF errors seem to be common
        # try to resolve errors automatically
        # AaronTools will request the XQC SCF algorithm if the SCF does not converge
        if retry:
            fr = FileReader(job_log_file, just_geom=False)
            if fr["error"]:
                log.warning("encountered a gaussian error:\n %s\nattempting to resolve" % fr["error_msg"])
                new_theory = theory.copy()
                fix_attempted = False
                for job in theory.job_type:
                    try:
                        new_theory = job.resolve_error(
                            fr["error"], new_theory, "gaussian",
                        )
                        fix_attempted = True
                    except NotImplementedError:
                        pass

                if fix_attempted:
                    new_theory.remove_kwargs(route={"guess": ["read"]})
                    new_theory.add_kwargs(route={"guess": ["harris"]})

                    old_header = theory.make_header(
                        geom=molecule, style="gaussian"
                    )
                    new_header = new_theory.make_header(
                        geom=molecule, style="gaussian"
                    )
                    log.info("trying a potential fix")
                    log.info("============ OLD HEADER ============")
                    log.info(old_header)
                    log.info("============ NEW HEADER ============")
                    log.info(new_header)

                    log.warning("%i retries will remain" % (retry - 1))

                    self._run_job(
                        job_name,
                        molecule,
                        new_theory,
                        retry=retry - 1,
                        debug=debug
                    )
                else:
                    log.warning("error could not be resolved")

        return job_log_file

    @staticmethod
    def _prepare_com_file(file_name, molecule, theory):
        """Prepare a .com file for a Gaussian run."""
        molecule.write(
            outfile=file_name,
            theory=theory,
            style="gaussian",
        )

    @staticmethod
    def _grab_data(log_file_name, program_state):
        """Parse forces into program_state from the given log file."""
        log = getLogger()
        fr = FileReader(log_file_name, just_geom=False)
        if not fr["finished"]:
            raise exceptions.ElectronicStructureProgramError(
                "Gaussian force calculation log file was not valid. Gaussian "
                "returned an error or could not be called correctly."
            )

        forces = containers.Forces()

        state_nrg = []
        state_nrg.append(containers.Energy(fr["energy"], en.EnergyUnit.HARTREE))
        # state energy is ground state energy + excitation energy
        for i_state in range(1, program_state.number_of_electronic_states):
            nrg = fr["energy"] + (
                JOULE_TO_HARTREE * ELECTRONVOLT_TO_JOULE * \
                fr["uv_vis"].data[i_state - 1].excitation_energy
            )

            state_nrg.append(containers.Energy(nrg, en.EnergyUnit.HARTREE))

        energy = state_nrg[program_state.current_electronic_state]

        for v in fr["forces"]:
            forces.append(*v, en.ForceUnit.HARTREE_PER_BOHR)
        program_state.number_of_basis_functions = fr["n_basis"]
        program_state.number_of_frozen_core = fr["n_frozen"]
        program_state.number_of_alpha_occupied = fr["n_occupied_alpha"]
        program_state.number_of_alpha_virtual = fr["n_virtual_alpha"]
        program_state.number_of_beta_occupied = fr["n_occupied_beta"]
        program_state.number_of_beta_virtual = fr["n_virtual_beta"]
        program_state.orb_final = (fr["n_occupied_alpha"] + fr["n_virtual_alpha"]) * np.ones(1, dtype=np.int32)

        for key in program_state.print_info:
            try:
                program_state.other_info[key] = fr[key]
            except (KeyError, AttributeError):
                try:
                    del program_state.other_info[key]
                except KeyError:
                    pass
                log.warning("data not found: %s" % key)

        del fr

        return forces, energy, state_nrg


class ORCASurfaceHopHandler(NumericalNonAdiabaticSurfaceHopHandler):
    """handler for ORCA with Unix-MD surface hopping algorithms"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # we calculate the AO overlap instead of reading it
        self.basis = None
        self.shells = []
        self.npao = None
        self.ncao = None
        # the code I have for calculating the AO overlap is for
        # cartesian basis functions, so we need to map those to
        # basis functions with pure angular momentum (ORCA <= 5
        # only uses pure basis functions)
        # these arrays map cartesian to pure in the order ORCA uses
        # up to i orbitals
        # some common constants in the mapping:
        r2 = np.sqrt(2)
        r3 = np.sqrt(3)
        r5 = np.sqrt(5)
        r10 = r2 * r5
        r14 = np.sqrt(14)
        r15 = r3 * r5
        r21 = np.sqrt(21)
        r35 = np.sqrt(35)
        r63 = r3 * r21
        r70 = r2 * r35
        r105 = r3 * r35
        r154 = np.sqrt(154)
        r210 = r3 * r70
        r462 = r3 * r154

        # s
        s = np.ones((1, 1))
        # p: px, py, pz -> pz, px, py
        p = np.array([
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 0],
        ])
        # d
        # x2, xy, xz, y2, yz, z2 ->
        #   1.5 z2 - 0.5 x2 - 0.5 yz - 0.5 z2),
        #   xz
        #   yz
        #   sqrt(3) * x2 / 2 - sqrt(3) * y2 / 2
        #   xy
        d = np.array([
            [-1 / 2, 0, 0, -1 / 2, 0, 1],
            [0, 0, r3, 0, 0, 0],
            [0, 0, 0, 0, r3, 0],
            [np.sqrt(3) / 2, 0, 0, -np.sqrt(3) / 2, 0, 0],
            [0, r3, 0, 0, 0, 0],
        ])
        # f
        # x3, x2y, x2z, xy2, xyz, xz2, y3, y2z, yz2, z3 ->
        #   5 z3 / 2 - 3 (x2z + y2z + z3) / 2
        #   sqrt(3) * (5 xz2 - (x3 + xy2 + xz2)) / (2 * sqrt(2))
        #   sqrt(3) * (5 yz2 - (x2y + y3 + yz2)) / (2 * sqrt(2))
        #   sqrt(15) * (x2z - y2z) / 2
        #   sqrt(15) * xyz
        #   sqrt(5) * (3 xy2 -x3) / (2 * sqrt(2))
        #   sqrt(5) * (y3 -3 x2y) / (2 * np.sqrt(2))
        f = np.zeros((7, 10))
        f[0, 2] = -3. / 2
        f[0, 7] = -3. / 2
        f[0, 9] = 1

        f[1, 0] = -r3 / (2 * r2)
        f[1, 3] = -r3 / (2 * r2)
        f[1, 5] = 2 * r3 / r2

        f[2, 1] = -r3 / (2 * r2)
        f[2, 6] = -r3 / (2 * r2)
        f[2, 8] = 2 * r3 / r2

        f[3, 2] = r15 / 2
        f[3, 7] = -r15 / 2

        f[4, 4] = r15

        f[5, 0] = -r5 / (2 * r2)
        f[5, 3] = 3 * r5 / (2 * r2)

        f[6, 1] = -3 * r5 / (2 * r2)
        f[6, 6] = r5 / (2 * r2)
        # g
        # x4 x3y x3z x2y2 x2yz x2z2 xy3 xy2z xyz2 xz3 y4 y3z y2z2 yz3 z4
        #   (35 z4 - 30 (x2z2 + y2z2 + z4) + 3 (
        #       x4 + 2 x2y2 + 2 x2z2 + y4 + 2 y2z2 + z4
        #   )) / 8
        #   sqrt(10) * (7 xz3 - 3 (x3z + xy2z + xz3)) / 4
        #   sqrt(10) * (7 yz3 - 3 (x2yz + y3z + yz3)) / 4
        #   sqrt(5) * (7 x2z2 - (x4 + x2y2 + x2z2) - 7 y2z2 + x2y2 + y4 + y2z2) / 4
        #   sqrt(5) * (7 xyz2 - (x3y + xy3 + xyz2)) / 2
        #   -sqrt(70) * (x3z - 3 xy2z) / 4
        #   -sqrt(70) * (3 x2yz - y3z) / 4
        #   -sqrt(35) * (x4 - 3 x2y2 - 3 x2y2 + y4) / 8
        #   -sqrt(35) * (x3y - xy3) / 2
        g = np.zeros((9, 15))
        g[0, 0] = 3 / 8
        g[0, 3] = 3 / 4
        g[0, 5] = -3
        g[0, 10] = 3 / 8
        g[0, 12] = -3
        g[0, 14] = 1

        g[1, 9] = r10
        g[1, 2] = -3 * r10 / 4
        g[1, 7] = -3 * r10 / 4

        g[2, 13] = r10
        g[2, 4] = -3 * r10 / 4
        g[2, 11] = -3 * r10 / 4

        g[3, 5] = 3 * r5 / 2
        g[3, 0] = -r5 / 4
        g[3, 12] = -3 * r5 / 2
        g[3, 10] = r5 / 4

        g[4, 8] = 3 * r5
        g[4, 1] = -r5 / 2
        g[4, 6] = -r5 / 2

        g[5, 2] = -r70 / 4
        g[5, 7] = 3 * r70 / 4

        g[6, 4] = -3 * r70 / 4
        g[6, 11] = r70 / 4

        g[7, 0] = -r35 / 8
        g[7, 3] = 3 * r35 / 4
        g[7, 10] = -r35 / 8

        g[8, 1] = -r35 / 2
        g[8, 6] = r35 / 2
        # h
        # x5 x4y x4z x3y2 x3yz x3z2 x2y3 x2y2z x2yz2 x2z3 xy4 xy3z xy2z2 xyz3 xz4 y5 y4z y3z2 y2z3 yz4 z5 ->
        #  0    (63 z5 - 70 (x2z3 + y2z3 + z5) + 15 (
        #           x4z + 2 x2y2z + 2 x2z3 + y4z + 2 y2z3 + z5
        #       )) / 8
        #  1    sqrt(15) (21 xz4 - 14 (x3z2 + xy2z2 + xz4) + (
        #           x5+ 2 x3y2 + 2 x3z2 + xy4 + 2 xy2z2 + xz4
        #       )) / 8
        #  2    sqrt(15) (21 yz4 - 14 (x2yz2 + y3z2 + yz4) + (
        #           x4y + 2 x2y3 + 2 x2yz2 + y5 + 2 y3z2 + yz4
        #       )) / 8
        #  3    sqrt(105) (3 x2z3 - (x4z + x2y2z + x2z3) - 3 y2z3 + (x2y2z + y4z + y2z3)) / 4
        #  4    sqrt(105) (3 xyz3 - (x3yz + xy3z + xyz3)) / 2
        #  5    -35 (9 x3z2 - (x5 + x3y2 + x3z2) - 27 xy2z2 + 3 (x3y2 + xy4 + xy2z2)) / (8 sqrt(70))
        #  6    -35 (27 x2yz2  - 3 (x4y + x2y3 + x2yz2) - 9 y3z2 + (x2y3 + y5 + y3z2)) / (8 sqrt(70))
        #  7    -105 (x4z - 6 x2y2z + y4z) / (8 * sqrt(35))
        #  8    -105 (x3yz - xy3z) / (2 sqrt(35))
        #  9    21 (x5 - 10 x3y2 + 5 xy4) / (8 sqrt(14))
        # 10    21 (5 x4y - 10 x2y3 + y5) / (8 sqrt(14))
        h = np.zeros((11, 21))
        h[0, 2] = 15 / 8
        h[0, 7] = 30 / 8
        h[0, 9] = -5
        h[0, 16] = 15 / 8
        h[0, 18] = -5
        h[0, 20] = 1

        h[1, 0] = r15 / 8
        h[1, 3] = r15 / 4
        h[1, 5] = -3 * r15 / 2
        h[1, 10] = r15 / 8
        h[1, 12] = -3 * r15 / 2
        h[1, 14] = r15

        h[2, 1] = r15 / 8
        h[2, 6] = r15 / 4
        h[2, 8] = -3 * r15 / 2
        h[2, 15] = r15 / 8
        h[2, 17] = -3 * r15 / 2
        h[2, 19] = r15

        h[3, 9] = r105 / 2
        h[3, 2] = -r105 / 4
        h[3, 18] = -r105 / 2
        h[3, 16] = r105 / 4

        h[4, 13] = r105
        h[4, 4] = -r105 / 2
        h[4, 11] = -r105 / 2

        h[5, 5] = -35 / r70
        h[5, 0] = 35 / (8 * r70)
        h[5, 3] = -35 / (4 * r70)
        h[5, 12] = 105 / r70
        h[5, 10] = -105 / (8 * r70)

        h[6, 8] = -105 / r70
        h[6, 1] = 105 / (8 * r70)
        h[6, 6] = 35 / (4 * r70)
        h[6, 17] = 35 / r70
        h[6, 15] = -35 / (8 * r70)

        h[7, 2] = -105 / (8 * r35)
        h[7, 7] = -6 * -105 / (8 * r35)
        h[7, 16] = -105 / (8 * r35)

        h[8, 4] = -105 / (2 * r35)
        h[8, 11] = 105 / (2 * r35)

        h[9, 0] = 21 / (8 * r14)
        h[9, 3] = -105 / (4 * r14)
        h[9, 10] = 105 / (8 * r14)

        h[10, 1] = 105 / (8 * r14)
        h[10, 6] = -105 / (4 * r14)
        h[10, 15] = 21 / (8 * r14)
        # i
        #  0   1   2    3    4    5    6     7     8    9   10    11     12
        # x6 x5y x5z x4y2 x4yz x4z2 x3y3 x3y2z x3yz2 x3z3 x2y4 x2y3z x2y2z2
        #    13   14  15   16    17    18   19  20 21  22   23   24   25
        # x2yz3 x2z4 xy5 xy4z xy3z2 xy2z3 xyz4 xz5 y6 y5z y4z2 y3z3 y2z4
        #  26 27
        # yz5 z6 ->
        #  0 (231 z6 - 315 (x2z4 + y2z4 + z6) + 105 (
        #       x4z2 + 2 x2y2z2 + 2 x2z4 + y4z2 + 2 y2z4 + z6
        #    ) - 5 (
        #       x6 + 3 x4y2 + 3 x4z2 + 3 x2y4 + 6 x2y2z2 + 3 x2z4 + y6 + 3 y4z2 + 3 y2z4 + z6
        #    )) / 16
        #  1 sqrt(21) (33 xz5 - 30 (x3z3 + xy2z3 + xz5) + 5 (
        #       x5z + 2 x3y2z + 2 x3z3 + xy4z + 2 xy2z3 + xz5
        #    )) / 8
        #  2 sqrt(21) (33 yz5 - 30 (x2yz3 + y3z3 + yz5) + 5 (
        #       x4yz + 2 x2y3z + 2 x2yz3 + y5z + 2 y3z3 + yz5
        #    )) / 8
        #  3 105 (33 x2z4 - 18 (x4z2 + x2y2z2 + x2z4) + (
        #       x6 + 2 x4y2 + 2 x4z2 + x2y4 + 2 x2y2z2 + x2z4
        #    ) - 33 y2z4 + 18 (x2y2z2 + y4z2 + y2z4) - (
        #       x4y2 + 2 x2y4 + 2 x2y2z2 + y6 + 2 y4z2 + y2z4
        #    ))/ (16 sqrt(210))
        #  4 105 (33 xyz4 - 18 (x3yz2 + xy3z2 + xyz4) + x5y + 2 x3y3 + 2 x3yz2 + xy5 + 2 xy3z2 + xyz4) / (8 * sqrt(210))
        #  5 -105 (11 x3z3 - 3 (x5z + x3y2z + x3z3) - 33 xy2z3 + 9 (x3y2z + xy4z + xy2z3)) / (8 sqrt(210))
        #  6 -105 (33 x2yz3 - 9 (x4yz + x2y3z + x2yz3) - 11 y3z3 + 3 (x2y3z + y5z + y3z3)) / (8 sqrt(210))
        #  7 -sqrt(63) (11 x4z2 - (x6 + x4y2 + x4z2) - 66 x2y2z2 + 6 (x4y2 + x2y4 + x2y2z2) + 11 y4z2 - (x2y4 + y6 + y4z2)) / 16
        #  8 -sqrt(63) (11 x3yz2 - (x5y + x3y3 + x3yz2) - 11 xy3z2 + (x3y3 + xy5 + xy3z2)) / 4
        #  9 231 (x5z - 10 x3y2z + 5 xy4z) / (8 sqrt(154))
        # 10 231 (5 x4yz - 10 x2y3z + y5z) / (8 sqrt(154))
        # 11 231 (x6 - 15 x4y2 + 15 x2y4 - y6) / (16 sqrt(462))
        # 12 231 (6 x5y - 20 x3y3 + 6 xy5) / (16 sqrt(462))
        i = np.zeros((13, 28))
        i[0, 0] = -5 / 16
        i[0, 3] = -15 / 16
        i[0, 5] = 90 / 16
        i[0, 10] = -15 / 16
        i[0, 12] = 180 / 16
        i[0, 14] = -120 / 16
        i[0, 21] = -5 / 16
        i[0, 23] = 90 / 16
        i[0, 25] = -120 / 16
        i[0, 27] = 1

        i[1, 2] = 5 * r21 / 8
        i[1, 7] = 10 * r21 / 8
        i[1, 9] = -20 * r21 / 8
        i[1, 16] = 5 * r21 / 8
        i[1, 18] = -20 * r21 / 8
        i[1, 20] = r21

        i[2, 4] = 5 * r21 / 8
        i[2, 11] = 10 * r21 / 8
        i[2, 13] = -20 * r21 / 8
        i[2, 22] = 5 * r21 / 8
        i[2, 24] = -20 * r21 / 8
        i[2, 26] = r21

        i[3, 0] = 105 / (16 * r210)
        i[3, 3] = 105 / (16 * r210)
        i[3, 5] = -105 / r210
        i[3, 10] = -105 / (16 * r210)
        i[3, 14] = 105 / r210
        i[3, 21] = -105 / (16 * r210)
        i[3, 23] = 105 / r210
        i[3, 25] = -105 / r210

        i[4, 1] = 105 / (8 * r210)
        i[4, 6] = 2 * 105 / (8 * r210)
        i[4, 8] = -16 * 105 / (8 * r210)
        i[4, 15] = 105 / (8 * r210)
        i[4, 17] = -16 * 105 / (8 * r210)
        i[4, 19] = 16 * 105 / (8 * r210)

        i[5, 2] = -3 * -105 / (8 * r210)
        i[5, 7] = 6 * -105 / (8 * r210)
        i[5, 9] = 8 * -105 / (8 * r210)
        i[5, 16] = 9 * -105 / (8 * r210)
        i[5, 18] = -24 * -105 / (8 * r210)

        i[6, 4] = -9 * -105 / (8 * r210)
        i[6, 11] = -6 * -105 / (8 * r210)
        i[6, 13] = 24 * -105 / (8 * r210)
        i[6, 22] = 3 * -105 / (8 * r210)
        i[6, 24] = -8 * -105 / (8 * r210)

        i[7, 0] = -1 * -r63 / 16
        i[7, 3] = 5 * -r63 / 16
        i[7, 5] = 10 * -r63 / 16
        i[7, 10] = 5 * -r63 / 16
        i[7, 12] = -60 * -r63 / 16
        i[7, 21] = -1 * -r63 / 16
        i[7, 23] = 10 * -r63 / 16

        i[8, 8] = -5 * r63 / 2
        i[8, 1] = r63 / 4
        i[8, 17] = 5 * r63 / 2
        i[8, 15] = -r63 / 4

        i[9, 2] = 231 / (8 * r154)
        i[9, 7] = -1155 / (4 * r154)
        i[9, 16] = 1155 / (8 * r154)

        i[10, 4] = 5 * 231 / (8 * r154)
        i[10, 11] = -10 * 231 / (8 * r154)
        i[10, 22] = 231 / (8 * r154)

        i[11, 0] = 231 / (16 * r462)
        i[11, 3] = -3465 / (16 * r462)
        i[11, 10] = 3465 / (16 * r462)
        i[11, 21] = -231 / (16 * r462)

        i[12, 1] = 6 * 231 / (16 * r462)
        i[12, 6] = -20 * 231 / (16 * r462)
        i[12, 15] = 6 * 231 / (16 * r462)

        self.map_cart_2_pure = {
            "s": s, "p": p, "d": d, "f": f, "g": g, "h": h, "i": i,
        }

    def generate_forces(self, program_state, **kwargs):
        """Preform computation and append forces to list in program state."""
        """
        Preform computation and append forces to list in program state.
        also determines if the state should change using Unix-MD
        """
        log = getLogger()

        start = perf_counter()

        job_name = f"orca_{program_state.current_step}_force"

        program_state.previous_ci_coefficients = program_state.current_ci_coefficients
        program_state.previous_mo_coefficients = program_state.current_mo_coefficients

        # print MO coefficients to output
        if not hasattr(program_state, "force_theory"):
            force_theory = program_state.theory.copy()
            force_theory.add_kwargs(
                simple=[
                    "PrintMOs",
                ],
            )
            if program_state.intersystem_crossing:
                force_theory.add_kwargs(
                    blocks={"tddft": ["DoSOC true"]},
                )
            program_state.force_theory = force_theory
        else:
            force_theory = program_state.force_theory

        if program_state.intersystem_crossing:
            # if you request 5 roots and SOC, orca will do 5 same spin and
            # 5 flipped spin roots
            # always have 1 state for ground state
            # we want the user to request 5 states and get: the GS, 2 same spin,
            # and 2 flipped spin states
            n_states = int((program_state.number_of_electronic_states - 1) / 2)
        else:
            n_states = program_state.number_of_electronic_states - 1

        force_theory.job_type = [
            ForceJob(),
            TDDFTJob(
                n_states,
                root_of_interest=program_state.current_electronic_state,
            ),
        ]
        # we need the basis set to calculate AO overlap
        if self.basis is None:
            force_theory = force_theory.copy()
            force_theory.add_kwargs(
                simple=["PrintBasis"],
            )
        
        program_state.geometry.coords = program_state.structures[-1].as_angstrom()
        # run force and excited state computation
        force_out_file = self._run_job(
            job_name,
            program_state,
            program_state.geometry,
            force_theory,
            retry=3,
        )
        # grab data from output file
        forces, energy, state_energy, mo_coefficients, ci_coefficients, soc = self._grab_data(
            force_out_file, program_state
        )
        if program_state.intersystem_crossing:
            program_state.socmes.append(soc)
        program_state.state_energies.append(state_energy)
        program_state.forces.append(forces)
        program_state.current_mo_coefficients = mo_coefficients
        program_state.current_ci_coefficients = ci_coefficients

        self._compute_overlaps(program_state)

        # need to have a dx/dt before we can calculate the NAC
        # so we don't do it the first iteration
        if program_state.atomic_orbital_overlap is not None:
            # surface hopping calculation
            # calculate overlap with the wavefunction from the previous
            # iteration
            # TODO: decoherence
            program_state.nacmes.append(self._compute_nacme(program_state))

            self._propagate_electronic(program_state)
            hop = self._check_hop(program_state)
            if hop:
                self._decohere(program_state)
                self._scale_velocities(program_state)
                force_theory.job_type = [
                    ForceJob(),
                    TDDFTJob(
                        n_states,
                        root_of_interest=program_state.current_electronic_state,
                    ),
                ]
                # run force and excited state computation
                force_log_file = self._run_job(
                    job_name,
                    program_state,
                    program_state.geometry,
                    force_theory,
                    retry=3,
                )
                # state energies shouldn't change, but force and energy would
                forces, energy, _, _, _, _ = self._grab_data(force_log_file, program_state)

        else:
            program_state.nacmes.append(
                np.zeros(
                    (
                        program_state.number_of_electronic_states,
                        program_state.number_of_electronic_states
                    ), dtype=np.double)
            )

        program_state.forces[-1] = forces
        program_state.potential_energies.append(energy)

        stop = perf_counter()
        log.info("total step computation time: %.2fs" % (stop - start))
       
        if program_state.remove_files:
            self.remove_files(
                f"{job_name}.inp",
                f"{job_name}.out",
                f"{job_name}.densities",
                f"{job_name}_property.txt",
                # f"{job_name}.gbw",
                f"{job_name}.engrad",
                f"{job_name}.cis",
                "orca_%i_force.gbw" % (program_state.current_step - 1),
            )
        
        return True

    def _run_job(self, job_name, program_state, molecule, theory, retry=False, debug=False):
        """Call ORCA and return a string with the name of the log file."""
        log = getLogger()
        job_inp_file = f"orca_{program_state.current_step}_force.inp"
        job_out_file = f"orca_{program_state.current_step}_force.out"
        kwargs = {
            "outfile": job_inp_file,
            "theory": theory,
            "style": "orca",
        }
        checkpoint = "orca_%i_force.gbw" % (program_state.current_step - 1)
        if program_state.allow_scf_guess and os.path.exists(checkpoint):
            kwargs["blocks"] = {
                "scf": ["guess MORead", "MOInp \"%s\"" % checkpoint]
            }

        molecule.write(**kwargs)

        stdout = open(job_out_file, "w")
        args = [self.executable, job_inp_file]
        kwargs = {
            "stdout": stdout,
        }
        if platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        log.debug("executing %s\n" % " ".join(args))
        proc = subprocess.Popen(
            args,
            **kwargs,
        )
        proc.communicate()
        log.debug("done executing %s\n" % " ".join(args))
        stdout.close()

        if retry:
            fr = FileReader(job_out_file, just_geom=False)
            if fr["error"]:
                log.warning("encountered an ORCA error:\n %s\nattempting to resolve" % fr["error_msg"])
                new_theory = theory.copy()
                fix_attempted = False
                for job in theory.job_type:
                    try:
                        new_theory = job.resolve_error(
                            fr["error"], new_theory, "orca",
                        )
                        fix_attempted = True
                    except NotImplementedError:
                        pass

                if fix_attempted:
                    old_header = theory.make_header(
                        geom=molecule, style="orca"
                    )
                    new_header = new_theory.make_header(
                        geom=molecule, style="orca"
                    )
                    log.info("trying a potential fix")
                    log.info("============ OLD HEADER ============")
                    log.info(old_header)
                    log.info("============ NEW HEADER ============")
                    log.info(new_header)

                    log.info("%i retries will remain" % (retry - 1))

                    self._run_job(
                        job_name,
                        program_state,
                        molecule,
                        new_theory,
                        retry=retry - 1,
                        debug=debug
                    )
                else:
                    log.warning("error could not be resolved")

        return job_out_file

    @staticmethod
    def _prepare_inp_file(file_name, molecule, theory):
        """Prepare a .inp file for an ORCA run."""
        molecule.write(
            outfile=file_name,
            theory=theory,
            style="orca",
        )

    def _grab_data(self, out_file_name, program_state):
        """Parse forces into program_state from the given out file."""
        log = getLogger()
        fr = FileReader(out_file_name, just_geom=False)
        if not fr["finished"]:
            raise exceptions.ElectronicStructureProgramError(
                "ORCA force calculation .out file was not valid. ORCA "
                "returned an error or could not be called correctly."
            )

        forces = containers.Forces()

        state_nrg = []
        # energy from ORCA is the ground state energy + CIS root energy
        # subtract off the energy of that root
        dE = 0
        if program_state.current_electronic_state > 0:
            dE = fr["uv_vis"].data[program_state.current_electronic_state - 1].excitation_energy
            dE *= JOULE_TO_HARTREE * ELECTRONVOLT_TO_JOULE
        
        energy_keys = ["energy (QM/MM)", "energy (MM)", "energy"]
        force_keys = ["forces (QM/MM)", "forces (MM)", "forces"]
        for (ek, fk) in zip(energy_keys, force_keys):
            try:
                fr[ek]
                fr[fk]
                break
            except (KeyError, AttributeError):
                continue

        state_nrg.append(
            containers.Energy(fr[ek] - dE, en.EnergyUnit.HARTREE)
        )
        # state energy is ground state energy + excitation energy
        for i_state in range(1, program_state.number_of_electronic_states):
            nrg = fr[ek] + (
                JOULE_TO_HARTREE * ELECTRONVOLT_TO_JOULE * \
                fr["uv_vis"].data[i_state - 1].excitation_energy
            ) - dE
            state_nrg.append(containers.Energy(nrg, en.EnergyUnit.HARTREE))


        energy = state_nrg[program_state.current_electronic_state]

        for v in fr[fk]:
            forces.append(*v, en.ForceUnit.HARTREE_PER_BOHR)

        if not self.basis:
            self.basis = fr["basis_set_by_ele"]
            self._setup_basis(program_state.geometry.elements)
            program_state.number_of_basis_functions = self.npao

        ci_coefficients = ORCASurfaceHopHandler._read_ci_coefficients(
            program_state, out_file_name
        )
        mo_coefficients = np.array(fr["alpha_coefficients"])

        soc = None
        try:
            soc = fr["soc (cm^-1)"] * WAVENUMBER_TO_HARTREE
        except KeyError:
            pass

        for key in program_state.print_info:
            try:
                program_state.other_info[key] = fr[key]
            except (KeyError, AttributeError):
                try:
                    del program_state.other_info[key]
                except KeyError:
                    pass
                log.warning("data not found: %s" % key)

        del fr

        return forces, energy, state_nrg, mo_coefficients, ci_coefficients, soc

    def _setup_basis(self, element_list):
        """sets up the basis set"""
        # number of pure and cartesian basis functions
        self.npao = 0
        self.ncao = 0

        # shell type to number of functions and angular momentum
        type_to_nfunc_am = {
            "s": {"n_func":  1, "n_cart_func":  1, "l": 0},
            "p": {"n_func":  3, "n_cart_func":  3, "l": 1},
            "d": {"n_func":  5, "n_cart_func":  6, "l": 2},
            "f": {"n_func":  7, "n_cart_func": 10, "l": 3},
            "g": {"n_func":  9, "n_cart_func": 15, "l": 4},
            "h": {"n_func": 11, "n_cart_func": 21, "l": 5},
            "i": {"n_func": 13, "n_cart_func": 28, "l": 6},
        }
        for i, element in enumerate(element_list):
            # basis information might be stored based on the index of the atom
            # if using a split basis where an element can have different
            # basis sets
            # otherwise, info is per-element
            try:
                shell = self.basis[i]
            except KeyError:
                shell = self.basis[element]

            for shell_type, n_prim, exponents, con_coef in shell:
                shell_type = shell_type.casefold()
                self.npao += type_to_nfunc_am[shell_type]["n_func"]
                self.ncao += type_to_nfunc_am[shell_type]["n_cart_func"]
                exponents = np.array(exponents)
                l_total = type_to_nfunc_am[shell_type]["l"]
                # basis set might not be normalized
                # n is a normalization factor
                n = np.sqrt((2 * exponents) ** (l_total + 3 / 2)) / (np.pi ** (3. / 4))
                n *= np.sqrt(2 ** l_total / max(1, factorial2(2 * l_total - 1)))

                self.shells.append({
                    "type": shell_type,
                    "exp": exponents,
                    "coef": n * np.array(con_coef),
                    "nprim": n_prim,
                    # angular momentum for x, y, and z (e.g., [2, 0, 0] for dx^2)
                    "l": [self._angular_momentum(l_total, j) for j in range(
                        0, type_to_nfunc_am[shell_type]["n_cart_func"]
                    )],
                    "l_total": l_total,
                    "atom_ndx": i,
                    "n_pure": type_to_nfunc_am[shell_type]["n_func"],
                    "n_cartesian": type_to_nfunc_am[shell_type]["n_cart_func"],
                    "map": self.map_cart_2_pure[shell_type],
                })

    @staticmethod
    def _read_ci_coefficients(program_state, out_file_name):
        """read CI coefficients from the .cis file"""
        basename, ext = os.path.splitext(out_file_name)
        cis_file = basename + ".cis"

        # TODO: CI coefficients are printed to the output file in ORCA 5
        # use %tddft TPrint 0.0
        """
        Read binary CI vector file from ORCA.
            Adapted from TheoDORE 1.7.1, Authors: S. Mai, F. Plasser
            https://sourceforge.net/p/theodore-qc
        """
        # actually adapted from https://github.com/eljost/pysisyphus b/c I
        # can't find where this is in the TheoDORE code
        cis_handle = open(cis_file, "rb")

        # the header consists of 9 4-byte integers, the first 5
        # of which give useful info.
        nvec  = struct.unpack('i', cis_handle.read(4))[0]
        # header array contains:
        # [0] index of first alpha occ,  is equal to number of frozen alphas
        # [1] index of last  alpha occ
        # [2] index of first alpha virt
        # [3] index of last  alpha virt, header[3]+1 is equal to number of bfs
        # [4] index of first beta  occ,  for restricted equal to -1
        # [5] index of last  beta  occ,  for restricted equal to -1
        # [6] index of first beta  virt, for restricted equal to -1
        # [7] index of last  beta  virt, for restricted equal to -1
        header = [struct.unpack('i', cis_handle.read(4))[0]
                for i in range(8)]

        if any([flag != -1 for flag in header[4:8]]):
            raise RuntimeError("_read_ci_coefficients: no support for unrestricted MOs")

        nfrzc = header[0]
        program_state.number_of_frozen_core = nfrzc
        nocc = header[1] + 1
        program_state.number_of_alpha_occupied = nocc
        nact = nocc - nfrzc
        nmo  = header[3] + 1
        nvir = nmo - header[2]
        program_state.number_of_alpha_virtual = nvir
        lenci = nact * nvir
        program_state.orb_ini = nfrzc * np.ones(1, dtype=np.int32)
        program_state.orb_final = (
            program_state.number_of_alpha_occupied + program_state.number_of_alpha_virtual
        ) * np.ones(1, dtype=np.int32)

        # Loop over states. For non-TDA order is: X+Y of 1, X-Y of 1,
        # X+Y of 2, X-Y of 2, ...
        prevroot = -1
        coeffs = [np.zeros((nocc, nvir))]
        for ivec in range(nvec):
            # header of each vector
            # contains 6 4-byte ints, then 1 8-byte double, then 8 byte unknown
            nele, d1, mult, d2, iroot, d3 = struct.unpack('iiiiii', cis_handle.read(24))
            ene,d3 = struct.unpack('dd', cis_handle.read(16))
            # then comes nact * nvirt 8-byte doubles with the coefficients
            coeff = struct.unpack(lenci * 'd', cis_handle.read(8 * lenci))
            coeff = np.array(coeff).reshape(-1, nvir)
            # create full array, i.e nocc x nvirt
            coeff_full = np.zeros((nocc, nvir))
            coeff_full[nfrzc:] = coeff

            # in this case, we have a non-TDA state!
            # and we need to compute (prevvector+currentvector)/2 = X vector
            if prevroot == iroot:
                x_plus_y = coeffs[-1]
                x_minus_y = coeff_full
                x = 0.5 * (x_plus_y + x_minus_y)
                coeffs[-1] = x
            else:
                coeffs.append(coeff_full)

            prevroot = iroot
        cis_handle.close()
        return np.array(coeffs)

    def _compute_overlaps(self, program_state):
        """
        compute atomic orbital overlap and overlap between wavefunctions
        from this iteration and the previous one
        """
        if len(program_state.structures) > 1:
            # make a combined structure with the structure from this iteration and
            # the structure from the previous iteration
            prev_mol = program_state.geometry.copy()
            ao_overlap = self._calculate_ao_overlap(
                program_state.structures[-1].as_bohr(),
                program_state.structures[-2].as_bohr(),
            )
            program_state.atomic_orbital_overlap = ao_overlap

    def _calculate_ao_overlap(self, current_coordinates, previous_coordinates):
        """
        calculates atomic orbital overlap matrix between
        the two sets of coordinates
        """
        current_coordinates = np.array(current_coordinates)
        previous_coordinates = np.array(previous_coordinates)
        # calculating Scart is basically copy-pasted from CHEM 8950
        # I have done some performance improvements
        S = np.zeros((self.npao, self.npao))

        distances = distance_matrix(current_coordinates, previous_coordinates)

        # calculate cartesian overlap, then map it to overlap of spherical basis functions
        # ii and jj are the starting indices for each spherical shell
        ii = 0
        for i, shell_a in enumerate(self.shells):
            coords_a = current_coordinates[shell_a["atom_ndx"]]
            jj = 0
            # the overlap matrix is symmretric, so we only need the lower triangle
            for j, shell_b in enumerate(self.shells[:i + 1]):
                r2 = distances[shell_a["atom_ndx"], shell_b["atom_ndx"]] ** 2
                coords_b = previous_coordinates[shell_b["atom_ndx"]]
                # overlap matrix of each angular momentum term in this pair of shells
                Scart_mini = np.zeros((shell_a["n_cartesian"], shell_b["n_cartesian"]))
                # go through each pair of primitives
                for k in range(0, shell_a["nprim"]):
                    for l in range(0, shell_b["nprim"]):
                        alpha = shell_a["exp"][k] + shell_b["exp"][l]

                        P_x = self._P(
                            coords_a, coords_b,
                            shell_a["exp"][k], shell_b["exp"][l],
                        )
                        Pa = P_x - coords_a
                        Pb = P_x - coords_b

                        # the _os_recurrence subroutine gives the unnormalized overlap
                        # along each dimension
                        x, y, z = self._os_recurrence(
                            Pa, Pb,
                            alpha,
                            shell_a["l_total"], shell_b["l_total"],
                        )
                        # normalization for OS result
                        ex = shell_a["exp"][k] * shell_b["exp"][l] / alpha
                        ss = (np.pi / alpha) ** (3. / 2)
                        ss *= np.exp(-ex * r2)
                        ca = shell_a["coef"][k]
                        cb = shell_b["coef"][l]
                        norm = ss * ca * cb
                        # go through each pair of angular momenta
                        for li, l_a in enumerate(shell_a["l"]):
                            # li and lj are offsets for the angular momentum within the shell
                            for lj, l_b in enumerate(shell_b["l"]):
                                # the blocks along the diagonal are symmetric
                                if i == j and li < lj:
                                    continue
                                # calculate product of the overlap for just x, y, and z
                                sq = 1
                                for o, q in enumerate([x, y, z]):
                                    sq *= q[l_a[o], l_b[o]]
                                Scart_mini[li, lj] += norm * sq
                                # blocks on diagonal are symmetric
                                if i == j:
                                    Scart_mini[lj, li] = Scart_mini[li, lj]

                # map to spherical
                b_mapped = np.dot(Scart_mini, shell_b["map"].T)
                ab_mapped = np.dot(shell_a["map"], b_mapped)
                S[ii:ii + shell_a["n_pure"], jj:jj + shell_b["n_pure"]] = ab_mapped
                # overlap matrix is symmetric
                S[jj:jj + shell_b["n_pure"], ii:ii + shell_a["n_pure"]] = ab_mapped.T

                jj += shell_b["n_pure"]
            ii += shell_a["n_pure"]

        return S

    @staticmethod
    def _P(A, B, exp_a, exp_b):
        """calculate P, a term used for OS recurrence"""
        return (exp_a * A + exp_b * B) / (exp_a + exp_b)

    @staticmethod
    def _angular_momentum(mam, relative_ndx):
        """determines x y and z angular momentum for the ith basis function"""
        # determine x y and z am in the same order as psi4
        # we used psi4 for CHEM 8950
        k = 0
        for x in range(mam, -1, -1):
            for y in range(mam-x, -1, -1):
                z = mam - x - y
                if k == relative_ndx:
                    return np.array([x, y, z])
                else:
                    k += 1

    @staticmethod
    def _os_recurrence(PA, PB, alpha, AMa, AMb):
        """
        Obara-Saika recurrence relationship to calculate overlap
        of two AOs (a|b)
        results will need to be normalized
        https://doi.org/10.1063/1.450106
        """
        # basically copy-pasted from an assignment for Dr. Turney's CHEM 8950
        # the recurrence relationship is for cartesian GTOs (e.g., 6d)
        overlap = np.zeros((3, AMa + 1, AMb + 1))
        overlap[:, 0, 0] = 1

        alpha_n = np.arange(0, max(AMa, AMb) + 1) / (2 * alpha)

        for k in range(0, 3):
            for i in range(0, AMa + 1):
                for j in range(0, AMb + 1):
                    if j > 0:
                        overlap[k, i, j] = PB[k] * overlap[k, i, j - 1]
                        if i > 0:
                            overlap[k, i, j] += alpha_n[i] * overlap[k, i - 1, j - 1]
                        if j > 1:
                            overlap[k, i, j] += alpha_n[j - 1] * overlap[k, i, j - 2]
                    elif i > 0:
                        overlap[k, i, j] = PA[k] * overlap[k, i - 1, j]
                        if i > 1:
                            overlap[k, i, j] += alpha_n[i - 1] * overlap[k, i - 2, j]

        return overlap


class MiloGaussianHandler(ProgramHandler):
    """Handler for Gaussian16Handler and Gaussian09Handler."""

    def generate_forces(self, ps: ProgramState):
        """Preform computation and append forces to list in program state."""
        route_section = f"# force {ps.gaussian_header}"
        log_file = self.call_gaussian(
            route_section, f"gaussian_{ps.current_step}", ps)
        self.parse_forces(log_file, ps)
        if ps.remove_files:
            self.remove_files(f"gaussian_{ps.current_step}")

    @classmethod
    def remove_files(cls, job_name):
        job_com_file = f"{job_name}.com"
        job_log_file = f"{job_name}.log"
        os.remove(job_com_file)
        os.remove(job_log_file)

    def call_gaussian(self, route_section, job_name, ps: ProgramState):
        """Call Gaussian and return a string with the name of the log file."""
        job_com_file = f"{job_name}.com"
        job_log_file = f"{job_name}.log"
        self.prepare_com_file(job_com_file, route_section, ps)
        os.system(f"{self.executable} < {job_com_file} > {job_log_file}")
        return job_log_file

    @staticmethod
    def prepare_com_file(file_name, route_section, ps: ProgramState):
        """Prepare a .com file for a Gaussian run."""
        with open(file_name, 'w') as com_file:
            if ps.gaussian_template:
                structure = ps.structures[-1].as_angstrom()
                for line in ps.gaussian_template:
                    if "%SPIN%" in line:
                        line = line.replace("%SPIN%", ps.multiplicity)
                    if "%XYZ%" in line:
                        x, y, z = structure.pop(0)
                        coords = f"{x:10.6f} {y:10.6f} {z:10.6f}"
                        line = line.replace("%XYZ%", coords)
                    com_file.write(line)
            else:
                if ps.processor_count is not None:
                    com_file.write(f"%nprocshared={ps.processor_count}\n")
                if ps.memory_amount is not None:
                    com_file.write(f"%mem={ps.memory_amount}gb\n")
                com_file.write(f"{route_section}\n\n")
                com_file.write(f"Calculation for time step: "
                               f"{ps.current_step}\n\n")
                if ps.charge_spin_line is not None:
                    com_file.write(f"{ps.charge_spin_line}\n")
                else:
                    com_file.write(f" {ps.charge} {ps.multiplicity}\n")
                for i, (atom, (x, y, z)) in enumerate(zip(
                        ps.atoms, ps.structures[-1].as_angstrom())):
                    com_file.write(f"  {atom.symbol:2} {x:10.6f} {y:10.6f} "
                                   f"{z:10.6f}")
                    # Add 'H' or 'M' to the end of the coords if using ONIOM
                    if ps.oniom_high_indexes:
                        if i in ps.oniom_high_indexes:
                            com_file.write(" H")
                        else:
                            com_file.write(" M")
                    com_file.write("\n")
                com_file.write("\n")
                if ps.gaussian_footer is not None:
                    com_file.write(ps.gaussian_footer)
                com_file.write("\n\n")

    @classmethod
    def parse_forces(cls, log_file_name, ps: ProgramState):
        """Parse forces into program state from the given log file."""
        if not cls.is_log_good(log_file_name):
            raise exceptions.ElectronicStructureProgramError(
                "Gaussian force calculation log file was not valid. Gaussian "
                "returned an error or could not be called correctly.")
        forces = containers.Forces()
        energy = 0
        with open(log_file_name) as log_file:
            for line in log_file:
                if "SCF Done" in line:
                    energy = float(line.split()[4])
                if "Energy=" in line:
                    energy = float(line.split()[1])
                if "ONIOM: extrapolated energy =" in line:
                    energy = float(line.split()[4])
                if "Forces (Hartrees/Bohr)" in line:
                    for data_line in log_file:
                        tokens = data_line.split()
                        if tokens[0].isnumeric():
                            x, y, z = [float(i) for i in tokens[2:5]]
                            forces.append(
                                x, y, z, en.ForceUnit.HARTREE_PER_BOHR)
                        elif "Cartesian Forces" in data_line:
                            ps.forces.append(forces)
                            ps.potential_energies.append(
                                containers.Energy(energy,
                                                  en.EnergyUnit.HARTREE))
                            return

    @staticmethod
    def is_log_good(log_file_name):
        """Return true if the given log file terminated normally."""
        with open(log_file_name) as log_file:
            for line in log_file:
                if "Normal termination" in line:
                    return True
            else:
                return False


class MiloBagelHandler(ProgramHandler):
    """handler for BAGEL"""

    def __init__(self, program_state):
        self.executable = program_state.executable.split()

    def generate_forces(self, ps: ProgramState, state=None, *args, **kwargs):
        job_name = "bagel_%i" % ps.current_step
        input_file = f"{job_name}.json"
        output_file = f"{job_name}.out"
        self.prepare_input_file(input_file, ps)
        self.call_bagel(job_name, ps)
        self.parse_forces(output_file, ps)

    def call_bagel(self, job_name, ps: ProgramState):
        input_file = f"{job_name}.json"
        output_file = f"{job_name}.out"
        args = [*self.executable]
        args.append(input_file)
        kwargs = {"stdout": open(output_file, "w")}
        if platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.Popen(
            args,
            **kwargs,
        )
        proc.communicate()
        kwargs["stdout"].close()
    
    @staticmethod
    def prepare_input_file(file_name, ps: ProgramState):
        i = 0
        coords = ps.structures[-1].as_angstrom()
        with open(file_name, "w") as f:
            for line in ps.bagel_template:
                if '%XYZ%' in line:
                    line = line.replace('%XYZ%', ", ".join(["%.8f" % q for q in coords[i]]))
                    i += 1
                f.write(line)

    @classmethod
    def parse_forces(cls, out_file_name, ps: ProgramState):
        forces = containers.Forces()
        energy = None
        done = False
        with open(out_file_name) as log_file:
            for line in log_file:
                if re.search(r"\* .+ energy:", line):
                    energy = float(line.split()[-1])
                if "* Nuclear energy gradient" in line:
                    this_force = np.zeros((len(ps.atoms), 3))
                    atom = 0
                    for data_line in log_file:
                        if "Atom" in data_line:
                            atom = int(data_line.split()[-1])
                        for (c, i) in zip("xyz", [0, 1, 2]):
                            if data_line.strip().startswith(c):
                                this_force[atom, i] = -float(data_line.split()[-1])
                                if atom == (len(ps.atoms) - 1) and c == "z":
                                    done = True
                                    break
                        if done:
                            for force in this_force:
                                forces.append(
                                    *force,
                                    en.ForceUnit.HARTREE_PER_BOHR,
                                )
                                ps.forces.append(forces)
                                ps.potential_energies.append(
                                    containers.Energy(
                                        energy,
                                        en.EnergyUnit.HARTREE,
                                    )
                                )

                            break

        if not done:
            raise RuntimeError("could not parse forces from %s" % out_file_name)

    @staticmethod
    def remove_files(*args):
        for f in args:
            try:
                os.remove(f)
            except FileNotFoundError:
                pass


class ASEHandler(ProgramHandler):
    def __init__(self, program_state):
        from ase import Atoms

        self.atoms = Atoms(
            symbols=[a.symbol for a in program_state.atoms],
            positions=program_state.structures[-1].as_angstrom(),
            info={
                "charge": program_state.charge,
                "spin": program_state.multiplicity,
            }
        )
        if program_state.fairchem_mlip:
            from fairchem.core import pretrained_mlip
            predictor = pretrained_mlip.get_predict_unit(
                program_state.fairchem_mlip,
                **program_state.fairchem_kwargs
            )
            program_state.ase_args.insert(0, predictor)

        calc_mod, calc_name = os.path.splitext(program_state.ase_calculator)
        calc_name = calc_name.strip(".")
        
        calc_pkg = importlib.import_module(calc_mod)
        calc_cls = getattr(calc_pkg, calc_name)
        
        calc = calc_cls(*program_state.ase_args, **program_state.ase_kwargs)
        self.atoms.calc = calc

    def generate_forces(self, ps: ProgramState):
        self.atoms.set_positions(ps.structures[-1].as_angstrom())
        nrg = self.atoms.get_potential_energy()
        frc = self.atoms.get_forces()
        ps.potential_energies.append(containers.Energy(nrg, unit=en.EnergyUnit.ELECTRONVOLT))
        forces = containers.Forces()
        for row in frc:
            forces.append(*row, en.ForceUnit.EV_PER_ANG)
        ps.forces.append(forces)


