#!/usr/bin/env python
# Adapted from the Zhu group ibDMFT implementation (GPL-3.0).
#
# Author: Jiachen Li
#         Tianyu Zhu
#

"""Static and dynamical bath orbitals for a primitive-cell fragment.

Construct the bath from the KRHF density and resolvent, then project
occupied and virtual supercell orbitals into the augmented fragment.
"""

import numpy as np
from scipy import linalg
from mpi4py import MPI
from pyscf.pbc import scf
from pyscf.pbc.tools import k2gamma
from pyscf.pbc.mpitools.mpi_helper import safeBcastInPlace
from .orbitals import k_to_supercell, coefficients_to_k


def get_mf_scell(kmf):
    """Diagonalize the real supercell Fock matrix in the AO overlap metric."""
    cell, kpts = kmf.cell, kmf.kpts
    supercell, _ = k2gamma.get_phase(cell, kpts)
    mf = scf.RHF(supercell)
    sc = np.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts)) @ kmf.mo_coeff
    energies = np.asarray(kmf.mo_energy)
    fock_k = np.asarray([c @ np.diag(e) @ c.conj().T for c, e in zip(sc, energies)])
    fock = k_to_supercell(cell, kpts, fock_k)
    if np.max(abs(fock.imag)) > 1e-6:
        raise ValueError('Expected a real supercell Fock matrix')
    overlap = supercell.pbc_intor('int1e_ovlp')
    mf.mo_energy, mf.mo_coeff = linalg.eigh(fock.real, overlap)
    safeBcastInPlace(MPI.COMM_WORLD, mf.mo_coeff)
    mf.mo_occ = np.asarray(kmf.mo_occ).ravel()[np.argsort(energies, axis=None)]
    return mf, overlap


def cell_bath(kmf, iao_k, iao_mo, nminimal):
    """Augment the first cell with DMET bath and frequency-dependent orbitals."""
    cell, kpts = kmf.cell, kmf.kpts
    nao = cell.nao_nr()
    occ = np.asarray(kmf.mo_occ) / 2
    energies = np.asarray(kmf.mo_energy)
    def stripe(diagonal):
        matrix = (iao_mo * diagonal[:, None, :]) @ iao_mo.conj().transpose(0, 2, 1)
        return k_to_supercell(cell, kpts, matrix, stripe_only=True)[nao:, :nminimal]

    # For an insulating KRHF reference the one-spin density is the occupied projector.
    # Form the density in the production order before taking the SVD.
    # Singular vectors near the relative cutoff are sensitive to roundoff.
    sc = np.asarray(kmf.get_ovlp()) @ iao_k
    density = np.asarray(kmf.make_rdm1())
    density_iao = np.asarray([c.conj().T @ d @ c for c, d in zip(sc, density)])
    real_density = k_to_supercell(cell, kpts, density_iao, stripe_only=True).real
    static = linalg.orth(real_density[nao:, :nminimal] * 0.5, rcond=1e-12)
    low, high = energies[occ == 1].max() - 0.3, energies[occ == 0].min() + 0.3
    width = 0.03
    frequencies = np.linspace(low, high, int((high - low) / width) + 1)
    parts = [static]
    for freq in frequencies:
        resolvent = 1 / (freq + 1j * width - energies)
        parts.extend((width * stripe(occ * resolvent).imag,
                      width * stripe((1 - occ) * resolvent).imag))
    return linalg.block_diag(np.eye(nao), np.column_stack(parts))


def project_to_embed(kmf, bath, iao_mo, iao_r, nocc, threshold):
    """Select occupied and virtual supercell orbitals by their bath overlap."""
    amplitudes = iao_mo.T @ bath
    def select(mos, weights):
        values, vectors = linalg.eigh(weights @ weights.T)
        coeff = np.ascontiguousarray(mos @ vectors[:, values > threshold][:, ::-1])
        safeBcastInPlace(MPI.COMM_WORLD, coeff)
        return coeff

    occupied = select(iao_mo[:, :nocc], amplitudes[:nocc])
    virtual = select(iao_mo[:, nocc:], amplitudes[nocc:])
    coeff = np.column_stack((occupied, virtual))
    ao = iao_r @ coeff
    kcoeff = coefficients_to_k(kmf.cell, kmf.kpts, ao)
    return ao[None], coeff[None], kcoeff[None], 2 * occupied.shape[1]
