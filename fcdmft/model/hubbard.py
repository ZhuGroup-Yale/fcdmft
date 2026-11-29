'''Nearest-neighbor Hubbard models in an orthonormal cluster-site basis.'''

import numpy as np


def _onsite_eri(U, nimp):
    eri = np.zeros((nimp,) * 4)
    sites = np.arange(nimp)
    eri[sites, sites, sites, sites] = U
    return eri


def _chain_hopping(nimp, nk, t):
    if nimp < 1 or nk < 1 or nk % nimp:
        raise ValueError(f'Mesh size {nk} must be a positive multiple of cluster size {nimp}')
    ncells = nk // nimp
    phase = np.exp(-2j * np.pi * np.arange(ncells) / ncells)
    h = np.zeros((ncells, nimp, nimp), dtype=complex)
    sites = np.arange(nimp - 1)
    h[:, sites, sites + 1] = h[:, sites + 1, sites] = -t
    # Only the bond through the supercell boundary carries a Bloch phase.
    h[:, -1, 0] -= t * phase
    h[:, 0, -1] -= t * phase.conj()
    return h


def _dispersion(nk, t):
    if nk < 1:
        raise ValueError('Mesh size must be positive')
    # Single-site meshes in potato-model end at the zone boundary.
    k = (np.arange(1, nk + 1) - nk / 2) * (2 * np.pi / nk)
    return -2 * t * np.cos(k)


def get_hubbard_1d_ints(U, nimp=1, nkx=100, t=1.0):
    '''Return hcore_k and onsite ERIs for a periodic chain with hopping -t.

    nkx counts sites of the full lattice. The hopping shape is
    (nkx // nimp, nimp, nimp) and the ERI shape is (nimp,) * 4.
    '''
    h = _dispersion(nkx, t)[:, None, None] if nimp == 1 else _chain_hopping(nimp, nkx, t)
    return h, _onsite_eri(U, nimp)


def get_hubbard_2d_ints(U, nx=1, ny=1, nkx=10, nky=10, t=1.0):
    '''Return hcore_k and onsite ERIs for a periodic square lattice.

    (nx, ny) tiles the (nkx, nky) lattice. Cluster site (x, y) has index
    x * ny + y. Each k matrix acts on these nx * ny sites.
    '''
    nimp = nx * ny
    if nx == ny == 1:
        h = _dispersion(nkx, t)[None, :] + _dispersion(nky, t)[:, None]
    else:
        hx = np.kron(_chain_hopping(nx, nkx, t), np.eye(ny))
        hy = np.kron(np.eye(nx), _chain_hopping(ny, nky, t))
        h = hx[:, None] + hy[None, :]
    return h.reshape(-1, nimp, nimp), _onsite_eri(U, nimp)
