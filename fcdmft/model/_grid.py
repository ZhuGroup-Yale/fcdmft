"""Frequency grids for finite-bath models."""

import numpy as np

from fcdmft.dmft.bath import _get_linear_freqs, _get_log_freqs, _get_scaled_legendre_roots


def get_bath_grid(disc_type, nbath, wl, wh, log_exp=1.5, log_subdivisions=1):
    '''Real-frequency nodes and quadrature weights for nbath bath energies.

    Direct discretization uses interval boundaries. The mixed grid resolves
    the central tenth of the energy window logarithmically.
    '''
    if nbath < 1 or wh <= wl:
        raise ValueError('The bath needs at least one energy and wl < wh')
    if disc_type == 'gauss':
        return _get_scaled_legendre_roots(wl, wh, nbath)
    if disc_type == 'linear':
        if nbath == 1:
            return np.array([(wl + wh) / 2]), np.array([wh - wl])
        return _get_linear_freqs(wl, wh, nbath)
    if disc_type in ('direct', 'opt'):
        return np.linspace(wl, wh, 3 * nbath + 1), None
    if disc_type not in ('log', 'mix'):
        raise ValueError(f'Unknown bath discretization {disc_type!r}')
    if log_exp <= 1:
        raise ValueError('log_exp must be greater than one')
    nw = log_subdivisions * nbath + 1
    if disc_type == 'log':
        if nw == 2:
            return np.array([wl, wh]), None
        return _get_log_freqs(wl, wh, nw, expo=log_exp), None
    mid = (wl + wh) / 2
    half = (wh - wl) * 0.05
    nwing = nw // 4
    if nwing == 0:
        return np.linspace(wl, wh, nw), None
    center = _get_log_freqs(mid - half, mid + half, nw - 2*nwing, expo=log_exp)
    return np.r_[np.linspace(wl, mid-half, nwing+1)[:-1], center,
                 np.linspace(mid+half, wh, nwing+1)[1:]], None
