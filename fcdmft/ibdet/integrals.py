#!/usr/bin/env python
# Adapted from the Zhu group ibDMFT implementation (GPL-3.0).
#
# Author: Jiachen Li
#         Tianyu Zhu
#

"""Density-fitted two-electron integrals for periodic fragments.

Transform the three-index factors to fragment orbitals and sum their
contributions over momentum transfers across MPI ranks.
"""

import h5py
import numpy as np
from scipy.linalg.blas import zgemm
from mpi4py import MPI
from pyscf import lib
from pyscf.ao2mo import _ao2mo
from pyscf.ao2mo.incore import _conc_mos
from pyscf.pbc.mpitools.mpi_helper import safeAllreduceInPlace
from libdmet.basis_transform.eri_transform import get_basis_k
from libdmet.system.lattice import get_phase_R2k


def get_naoaux(df):
    """Largest retained auxiliary dimension among the stored k-point pairs."""
    with h5py.File(df._cderi, 'r') as handle:
        def dimension(pair):
            block = next(iter(pair.values())) if isinstance(pair, h5py.Group) else pair
            return block.shape[0]

        return max(dimension(pair) for pair in handle['j3c'].values())


def embedding_eri(kmf, iao_k, left, right=None):
    """Transform density-fitting factors for (pq|rs) and sum over momentum transfer.

    Each pair contains two supercell orbital coefficient matrices in the IAO
    basis, with a leading restricted-spin axis. Omit right for (pq|pq).
    """
    df = kmf.with_df
    nk = len(kmf.kpts)
    nao = kmf.cell.nao_nr()
    phase = get_phase_R2k(kmf.cell, kmf.kpts)
    naux = get_naoaux(df)

    def kcoeff(coeff):
        real_space = coeff.reshape(1, nk, nao, -1)
        return (iao_k @ get_basis_k(real_space, phase))[0] / nk**0.75

    def factor(block, pair, i, j):
        mos, indices = _conc_mos(pair[0][i], pair[1][j])[2:]
        return _ao2mo.r_e2(block, mos, indices, tao=[], ao_loc=None)

    pair = tuple(kcoeff(c) for c in left)
    other = tuple(kcoeff(c) for c in right) if right is not None else pair
    dims = tuple(c.shape[-1] for c in (*pair, *other))
    # zgemm accumulates into the output directly to avoid a second ERI tensor.
    eri = np.zeros((dims[0]*dims[1], dims[2]*dims[3]), dtype=complex)
    scaled = kmf.cell.get_scaled_kpts(kmf.kpts)
    scaled -= scaled[0]
    comm = MPI.COMM_WORLD
    with df.cderi_array() as integrals:
        for transfer in range(comm.rank, nk, comm.size):
            first = np.zeros((naux, eri.shape[0]), dtype=complex)
            second = first if right is None else np.zeros((naux, eri.shape[1]), dtype=complex)
            for i, ki in enumerate(kmf.kpts):
                delta = scaled - scaled[i] + scaled[transfer]
                matches = np.flatnonzero(np.max(abs(delta - np.rint(delta)), axis=1) < 1e-6)
                j, = matches
                block = integrals.load(ki, kmf.kpts[j])
                if block.shape[-1] == nao * (nao + 1) // 2:
                    block = lib.unpack_tril(block)
                block = block.reshape(-1, nao**2).astype(complex, copy=False)
                first[:len(block)] += factor(block, pair, i, j)
                if right is not None:
                    second[:len(block)] += factor(block, other, i, j)
            zgemm(1.0, second.T, first.T, beta=1.0, c=eri.T, trans_b=2, overwrite_c=True)
    safeAllreduceInPlace(comm, eri)
    return eri.real.reshape(dims)
