#!/usr/bin/env python
#
# Author: Jiachen Li
#         Tianyu Zhu
#

"""Periodic ibDET embedding for an insulating KRHF reference.

Build the fragment Hamiltonian and project a fragment self-energy back
to the crystal to evaluate the k-resolved density of states.
"""

from dataclasses import dataclass

import numpy as np
from mpi4py import MPI
from pyscf.lo.iao import reference_mol
from pyscf.pbc.mpitools.mpi_helper import safeBcastInPlace
from pyscf.pbc.scf.khf import KRHF
from pyscf.scf.hf import RHF

from .bath import assemble_cell_eo, get_mf_scell, project_to_embed
from .hamiltonian import make_mf_cas_kpoint
from .natural_orbitals import get_mixed_mp2_dm, make_casno
from .orbitals import get_k_iao_basis, FT_k_to_R, FT_R_to_k


@dataclass(eq=False)
class Embedding:
    """Fragment RHF Hamiltonian and the maps back to its periodic KRHF reference."""

    mf: RHF
    kmf: KRHF
    fragment_coeff: np.ndarray  # Columns in the supercell's local orbital basis
    iao_mo: np.ndarray  # <local orbital | canonical MO> at each k-point

    def get_dos_k(self, omega, eta, sigma):
        """Compute DOS[k, frequency] in states per hartree.

        omega and eta are in hartree. sigma[iw] is the retarded self-energy
        in the orthonormal fragment basis of mf.get_hcore().
        """
        kmf = self.kmf
        coeff = self.fragment_coeff
        omega, sigma = np.asarray(omega), np.asarray(sigma)
        norb = coeff.shape[1]
        if omega.ndim != 1 or sigma.shape != (omega.size, norb, norb):
            raise ValueError('Expected one fragment self-energy matrix per frequency')
        nao = kmf.cell.nao_nr()
        energies = np.asarray(kmf.mo_energy)
        dos = np.empty((len(kmf.kpts), len(omega)))
        for iw, w in enumerate(omega):
            # The first column of cell blocks contains each assigned element once.
            stripe = coeff @ (sigma[iw] @ coeff[:nao].T)
            sigma_k = FT_R_to_k(kmf.cell, kmf.kpts, stripe, stripe_only=True)
            g0_diag = 1 / (w + 1j * eta - energies)
            g0 = (self.iao_mo * g0_diag[:, None, :]) @ self.iao_mo.conj().transpose(0, 2, 1)
            gf = np.linalg.inv(np.linalg.inv(g0) - sigma_k)
            dos[:, iw] = -np.trace(gf, axis1=1, axis2=2).imag / np.pi
        return dos

    density_of_states = get_dos_k


def make_embedding(kmf, minao, nocc, nvir, extra_virtual=15):
    """Build a single-cell ibDET Hamiltonian from a converged insulating KRHF.

    minao specifies the minimal atomic basis for the intrinsic atomic orbitals.
    nocc and nvir give the requested occupied and virtual fragment sizes after
    static, dynamical, and one-index MP2 bath selection. Call on all MPI ranks
    with shared density-fitting integrals accessible through kmf.with_df.
    """
    cell, kpts = kmf.cell, kmf.kpts
    iao_k, iao_mo = get_k_iao_basis(kmf, minao)
    safeBcastInPlace(MPI.COMM_WORLD, iao_k)
    safeBcastInPlace(MPI.COMM_WORLD, iao_mo)
    super_mf, overlap = get_mf_scell(kmf)
    nocc_super = np.count_nonzero(super_mf.mo_occ)
    iao_r = FT_k_to_R(cell, kpts, iao_k[0]).real
    to_iao = iao_r.T @ overlap
    iao_mo_r = to_iao @ super_mf.mo_coeff
    nminimal = reference_mol(cell, minao).nao_nr()
    bath = assemble_cell_eo(kmf, iao_k[0], iao_mo[0], nminimal)

    def project(orbitals, threshold):
        return project_to_embed(kmf, orbitals, iao_mo_r, iao_r, nocc_super, threshold)

    ao_proj, iao_proj, k_proj, nel = project(bath, 0.01)
    initial = make_mf_cas_kpoint(kmf, nel, k_proj, iao_k, iao_proj, integrals=False)
    density_args = (kmf, super_mf, initial, ao_proj, iao_k, iao_r[None], overlap)
    occupied = get_mixed_mp2_dm(*density_args, occupied=True)
    virtual = get_mixed_mp2_dm(*density_args, occupied=False)
    add_occ = add_vir = 10
    for _ in range(10):
        occ = make_casno(*occupied, add_occ, virtual=False)
        vir = make_casno(*virtual, add_vir, virtual=True, extra_virtual=extra_virtual)
        expanded = np.column_stack((bath, to_iao @ np.column_stack((occ, vir))))
        _, coeff_r, coeff_k, nel = project(expanded, 0.05)
        actual_occ = nel // 2
        actual_vir = coeff_r.shape[-1] - actual_occ
        if (actual_occ, actual_vir) == (nocc, nvir):
            mf = make_mf_cas_kpoint(kmf, nel, coeff_k, iao_k, coeff_r, integrals=True)
            return Embedding(mf, kmf, coeff_r[0], iao_mo[0])
        add_occ += nocc - actual_occ
        add_vir += nvir - actual_vir
        if min(add_occ, add_vir) <= 0:
            raise ValueError(f'Requested bath is too small for this cell ({actual_occ}o/{actual_vir}v)')
    raise RuntimeError('Could not construct the requested embedding size')


# Original public entry point.
build_embedding = make_embedding
