#!/usr/bin/env python
# Adapted from the Zhu group ibDMFT implementation (GPL-3.0).
#
# Author: Jiachen Li
#         Tianyu Zhu
#

"""One-index MP2 natural orbitals for an ibDET bath.

Build occupied and virtual density matrices with one supercell index
and select orbitals to enlarge the fragment.
"""

import numpy as np
from mpi4py import MPI
from pyscf.lib import einsum
from pyscf.pbc.mpitools.mpi_helper import safeBcastInPlace
from .integrals import embedding_eri


def mixed_density(kmf, super_mf, initial, ao_proj, iao_k, iao_r, overlap, occupied):
    """Correlate one supercell index with three fragment indices.

    For the occupied bath use (Ia|jb), with I a supercell occupied orbital.
    For the virtual bath use (iA|jb), with A a supercell virtual orbital.
    """
    nimp = np.count_nonzero(initial.mo_occ)
    nsuper = np.count_nonzero(super_mf.mo_occ)
    mol_orbitals = ao_proj[0] @ initial.mo_coeff
    occ, vir = mol_orbitals[:, :nimp], mol_orbitals[:, nimp:]
    eps_o, eps_v = initial.mo_energy[:nimp], initial.mo_energy[nimp:]
    if occupied:
        left_o, left_v = super_mf.mo_coeff[:, :nsuper], vir
        left_eo, left_ev = super_mf.mo_energy[:nsuper], eps_v
    else:
        left_o, left_v = occ, super_mf.mo_coeff[:, nsuper:]
        left_eo, left_ev = eps_o, super_mf.mo_energy[nsuper:]
    if np.linalg.norm(left_o.T @ overlap @ left_v) > 1e-4:
        raise ValueError('Mixed occupied and virtual orbitals are not orthogonal')

    to_iao = iao_r[0].T @ overlap
    def pair(o, v):
        return ((to_iao @ o)[None], (to_iao @ v)[None])

    integrals = embedding_eri(kmf, iao_k, pair(left_o, left_v), pair(occ, vir))
    denom_left = left_eo[:, None] - left_ev
    denom_right = eps_o[:, None] - eps_v
    t = integrals / (denom_left[:, :, None, None] + denom_right)
    if occupied:
        block = -2 * einsum('Iakb,Jakb->IJ', t, t) + einsum('Iakb,Jbka->IJ', t, t)
        density = 2 * np.eye(len(left_eo)) + block + block.T
        return left_o, left_eo, density
    block = 2 * einsum('iAjc,iBjc->AB', t, t) - einsum('iAjc,jBic->AB', t, t)
    return left_v, left_ev, block + block.T


def select_natural_orbitals(ao, energies, dm, count, virtual, extra_virtual=0):
    """Select natural orbitals and diagonalize the Fock matrix within them."""
    if extra_virtual:
        # The production selection adds the low-lying canonical weight on each cycle.
        count_extra = min(extra_virtual, len(dm))
        idx = np.arange(count_extra)
        dm[idx, idx] += 1.0 / count_extra
    _, vectors = np.linalg.eigh(dm)
    selected = vectors[:, ::-1][:, :count] if virtual else vectors[:, :count]
    fock = selected.T @ (energies[:, None] * selected)
    _, rotation = np.linalg.eigh(fock)
    result = np.ascontiguousarray(ao @ selected @ rotation)
    safeBcastInPlace(MPI.COMM_WORLD, result)
    return result
