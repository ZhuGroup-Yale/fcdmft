#!/usr/bin/env python
# Adapted from the Zhu group ibDMFT implementation (GPL-3.0).
#
# Author: Jiachen Li
#         Tianyu Zhu
#

"""Local orbital bases and Fourier transforms for periodic ibDET.

Construct intrinsic atomic orbitals and transform matrices and orbital
coefficients between the k-point and supercell representations.
"""

import numpy as np
from pyscf.lib import einsum
from pyscf.pbc.tools import k2gamma
from libdmet.basis_transform import make_basis
from libdmet.system import lattice


def k_to_supercell(cell, kpts, mat_k, stripe_only=False):
    """Transform k-point matrices to the supercell, or just its first cell column."""
    _, phase = k2gamma.get_phase(cell, kpts)
    nk, nao, _ = mat_k.shape
    if stripe_only:
        stripe = (1.0 / np.sqrt(nk)) * einsum('Rk, kij -> Rij', phase, mat_k)
        return stripe.reshape(nk * nao, nao)
    matrix = einsum('Rk, kij, Sk -> RiSj', phase, mat_k, phase.conj())
    return matrix.reshape(nk * nao, nk * nao)


def supercell_to_k(cell, kpts, mat_R, stripe_only=False):
    """Transform a supercell matrix or its first cell column back to k-points."""
    _, phase = k2gamma.get_phase(cell, kpts)
    nk, nao = len(kpts), cell.nao_nr()
    if stripe_only:
        stripe = mat_R.reshape(nk, nao, nao)
        return np.sqrt(nk) * einsum('Rk, Rij -> kij', phase.conj(), stripe)
    matrix = mat_R.reshape(nk, nao, nk, nao)
    return einsum('Rk, RiSj, Sk -> kij', phase.conj(), matrix, phase)


def coefficients_to_k(cell, kpts, mat_R):
    """Fourier transform the AO rows of supercell orbital coefficients."""
    _, phase = k2gamma.get_phase(cell, kpts)
    coefficients = mat_R.reshape(len(kpts), cell.nao_nr(), -1)
    return einsum('Rk, Rui -> kui', phase.conj(), coefficients)


def get_k_iao_basis(kmf, minao):
    """Return AO-to-IAO and IAO-to-canonical transformations on the k mesh."""
    cell, kpts = kmf.cell, kmf.kpts
    lat = lattice.Lattice(cell, k2gamma.kpts_to_kmesh(cell, kpts))
    lat.kpts = kpts
    iao = make_basis.get_C_ao_lo_iao(lat, kmf, minao=minao)
    iao_mo = iao.conj().transpose(0, 2, 1) @ kmf.get_ovlp() @ kmf.mo_coeff
    return iao[None], iao_mo[None]
