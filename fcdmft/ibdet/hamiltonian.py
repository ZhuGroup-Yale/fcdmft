#!/usr/bin/env python
# Adapted from the Zhu group ibDMFT implementation (GPL-3.0).
#
# Author: Jiachen Li
#         Tianyu Zhu
#

"""Restricted Hartree-Fock Hamiltonian in the fragment basis.

Project the periodic Fock matrix and form the fragment core Hamiltonian
from the density and transformed two-electron integrals.
"""

import numpy as np
import scipy.linalg
from mpi4py import MPI
from pyscf import ao2mo, gto, scf
from pyscf.pbc.mpitools.mpi_helper import safeBcastInPlace
from .integrals import get_emb_eri


def make_mf_cas_kpoint(kmf, nelectron, coeff_k, iao_k, coeff_r, integrals):
    """Project the canonical KRHF Fock matrix into orthogonal fragment orbitals."""
    overlap = np.asarray(kmf.get_ovlp())
    # T[k] = <canonical orbital k | fragment orbital>. The Fourier
    # coefficients already contain the normalization of the k-point sum.
    transform = np.asarray(kmf.mo_coeff).conj().transpose(0, 2, 1) @ overlap @ coeff_k[0]

    def project_diagonal(values):
        matrix = sum(t.conj().T @ (v[:, None] * t) for t, v in zip(transform, values))
        if np.max(abs(matrix.imag)) > 1e-4:
            raise ValueError('Expected a real supercell matrix')
        return matrix.real

    fock = project_diagonal(kmf.mo_energy)
    mol = gto.M(verbose=0)
    mol.nelectron = nelectron
    mol.max_memory = kmf.max_memory
    mol.incore_anyway = True
    mf = scf.RHF(mol)
    mf.mo_energy, mf.mo_coeff = scipy.linalg.eigh(fock)
    safeBcastInPlace(MPI.COMM_WORLD, mf.mo_coeff)
    mf.mo_occ = mf.get_occ()
    if integrals:
        norb = fock.shape[0]
        eri = get_emb_eri(kmf, iao_k, (coeff_r, coeff_r))
        mf._eri = ao2mo.restore(8, eri, norb)
        density = project_diagonal(kmf.mo_occ)
        vj, vk = scf.hf.dot_eri_dm(mf._eri, density, hermi=1)
        hcore = fock - vj + 0.5 * vk
        mf.get_hcore = lambda *args: hcore
        mf.get_ovlp = lambda *args: np.eye(norb)
    return mf
