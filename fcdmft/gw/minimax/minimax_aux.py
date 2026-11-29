"""Auxiliary-temperature F grids for continuous-frequency RPA integration.

``beta_aux`` is a numerical resolution parameter, NOT the inverse SCF
smearing. Occupations are never changed. Normal calls use certified tables
with NumPy only; arbitrary-precision generation requires explicit opt-in.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .finite_temperature import (
    F_FREQUENCY,
    MinimaxQuadrature,
    _cache_filename,
    load_grid,
    save_grid,
)
from .minimax_tables import load_tabulated_quadrature, validate_tabulated_grid


def active_band_energy_span(mo_energy, mo_coeff, mo_occ):
    """Global active-band span for molecular, spin, and/or k-point arrays.

    The last energy/occupation axis is MO; the last two coefficient axes
    are AO, MO.  Leading axes (including ragged lists of spin/k blocks)
    are traversed together, without inferring spin from an axis of size 2.
    Only identically zero, unoccupied MO columns are excluded.  This removes
    PySCF's linear-dependence padding without discarding small real orbitals.
    """
    bounds = []

    def visit(energy, coeff, occ):
        try:
            energy_array = np.asarray(energy)
        except ValueError:  # Unequal numbers of MOs in different blocks.
            energy_array = None
        if energy_array is not None and energy_array.ndim == 1 and energy_array.dtype != object:
            if np.iscomplexobj(energy_array) or np.iscomplexobj(occ):
                raise ValueError('Orbital energies and occupations must be real')
            energies = np.asarray(energy_array, dtype=float)
            occupations = np.asarray(occ, dtype=float)
            coefficients = np.asarray(coeff)
            if (occupations.shape != energies.shape or coefficients.ndim != 2
                    or coefficients.shape[1] != energies.size):
                raise ValueError('Expected consistent MO energy/occupation and AO-by-MO coefficient arrays')
            if not all(np.all(np.isfinite(v)) for v in (energies, occupations, coefficients)):
                raise ValueError('Band data must be finite, including padding sentinels')
            active = np.any(coefficients != 0, axis=0)
            if np.any(occupations[~active] != 0):
                raise ValueError('A zero MO coefficient column cannot have a nonzero occupation')
            if np.any(active):
                bounds.append((float(np.min(energies[active])), float(np.max(energies[active]))))
            return
        try:
            size = len(energy)
            if size == 0 or len(coeff) != size or len(occ) != size:
                raise ValueError('Leading spin/k-point dimensions must match')
        except TypeError as exc:
            raise ValueError('Expected MO arrays with matching spin/k-point dimensions') from exc
        for index in range(size):
            visit(energy[index], coeff[index], occ[index])

    visit(mo_energy, mo_coeff, mo_occ)
    if not bounds:
        raise ValueError('There are no nonzero MO coefficient columns')
    span = max(high for _, high in bounds) - min(low for low, _ in bounds)
    if not math.isfinite(span):
        raise ValueError('The active band-energy span must be finite')
    return span


def _checked_grid(grid, nw, x_max):
    if (not isinstance(grid, MinimaxQuadrature) or grid.family != F_FREQUENCY
            or grid.order != nw or float(grid.x_max) != float(x_max)):
        raise ValueError('Cached auxiliary minimax grid does not match the requested family/order/cutoff')
    if not grid.certificate.passed or not grid.certificate.float64_ok:
        raise ValueError('Auxiliary minimax integration requires a certified float64-safe grid')
    return validate_tabulated_grid(grid)


@lru_cache(maxsize=128)
def _generated_grid(nw, x_max, dps):
    try:
        from ._aux_minimax_remez import generate_aux_quadrature
    except ImportError as exc:
        if exc.name != 'mpmath':
            raise
        raise ImportError("Auxiliary minimax generation requires mpmath: pip install 'fcdmft[minimax]'") from exc

    return _checked_grid(generate_aux_quadrature(nw, x_max, dps=dps), nw, x_max)


def get_frequency_aux_minimax_grid(
    nw, mo_energy, mo_coeff, mo_occ, beta_aux=24000.0, *,
    e_max=None, cache_dir=None, dps=80, mode='table', table_path=None, return_info=False,
):
    """Return positive float64 frequencies/weights for RPA's dnu integral.

    Accepts RPA, URPA, KRPA and KURPA orbital layouts, including nested lists.
    By default E_max is the global active-band span.  An explicit ``e_max``
    (Ha) must cover that span. Select a certified table covering
    [0, beta_aux * E_max], then return
    ``freqs = omega_star / beta_aux`` and ``wts = pi * gamma_star / beta_aux``.
    These are the weights expected by fcdmft's existing continuous-frequency
    RPA integrators, not bosonic Matsubara weights.

    ``nw`` defaults to 30 if None. Requests must be within 1..100 points and
    0 < beta_aux * E_max <= 1.2e7 AND covered by an available table. Missing
    orders/cutoffs fail clearly, without changing order or generating a grid.
    Beyond the original v1 envelope (30 points,
    1e6), each grid retains its explicit experimental flag and must pass the
    unchanged high-precision and float64 certificates.  Order and beta_aux
    convergence of the RPA energy remain the caller's responsibility.

    ``mode='table'`` (default) uses an exact cache when present, otherwise the
    smallest tabulated upper cutoff. Dimensionless nodes/weights are NOT
    stretched to the requested cutoff. ``table_path`` (or
    FCDMFT_MINIMAX_TABLE) selects a custom catalog instead of the bundled one.
    ``return_info=True`` adds a third return value containing the requested
    cutoff, actual table cutoff, certificate error bounds and provenance.

    ``mode='generate'`` explicitly requests the old exact-cutoff generation
    path, intended for offline preparation. Only this mode can write a cache
    via ``cache_dir`` (or FCDMFT_AUX_MINIMAX_CACHE). Generation can be expensive;
    it is never a silent fallback during an RPA calculation.
    """
    nw = 30 if nw is None else nw
    if isinstance(nw, (bool, np.bool_)) or not isinstance(nw, (int, np.integer)) or not 1 <= nw <= 100:
        raise ValueError('nw must be an integer between 1 and 100')
    if isinstance(beta_aux, (bool, np.bool_)) or not math.isfinite(beta_aux) or beta_aux <= 0:
        raise ValueError('beta_aux must be finite and positive, in inverse Hartree')
    if isinstance(dps, (bool, np.bool_)) or not isinstance(dps, (int, np.integer)) or dps < 40:
        raise ValueError('dps must be an integer of at least 40')
    if mode not in ('table', 'generate'):
        raise ValueError("mode must be 'table' or 'generate'")
    if mode == 'generate' and table_path is not None:
        raise ValueError('table_path is only used in table mode')
    span = active_band_energy_span(mo_energy, mo_coeff, mo_occ)
    e_max = span if e_max is None else float(e_max)
    if not math.isfinite(e_max) or e_max <= 0 or e_max < span:
        raise ValueError('e_max must be positive and cover the active band-energy span (Hartree)')
    x_max = float(beta_aux) * e_max
    if not math.isfinite(x_max) or not 0 < x_max <= 1.2e7:
        raise ValueError('Auxiliary minimax grids require 0 < beta_aux * e_max <= 1.2e7')
    cutoff = format(x_max, '.17g')
    cache_dir = cache_dir if cache_dir is not None else os.environ.get('FCDMFT_AUX_MINIMAX_CACHE')
    path = Path(cache_dir).expanduser() / _cache_filename(F_FREQUENCY, int(nw), cutoff) if cache_dir else None
    if path is not None and path.exists():
        grid = _checked_grid(load_grid(path), int(nw), cutoff)
        source = 'exact_cache'
    elif mode == 'generate':
        grid = _generated_grid(int(nw), cutoff, int(dps))
        source = 'generated'
        if path is not None:
            save_grid(grid, path)
    else:
        grid, info = load_tabulated_quadrature(
            F_FREQUENCY, int(nw), x_max, table_path=table_path, return_info=True)
        source = 'table'
    if source != 'table':
        info = {'family': grid.family, 'order': grid.order, 'requested_x_max': x_max,
                'table_x_max': float(grid.x_max), 'worst_case_error': grid.worst_case_error,
                'float64_error_bound': grid.certificate.float64_limit,
                'experimental': grid.experimental,
                'cache_path': str(path) if path is not None else None}
    info.update(source=source, beta_aux=float(beta_aux), requested_e_max=e_max,
                covered_e_max=float(grid.x_max) / beta_aux)
    freqs = grid.nodes_float64 / beta_aux
    wts = math.pi * grid.weights_float64 / beta_aux
    if (not np.all(np.isfinite(freqs)) or not np.all(freqs > 0) or not np.all(np.diff(freqs) > 0)
            or not np.all(np.isfinite(wts)) or not np.all(wts > 0)):
        raise ValueError('Invalid auxiliary minimax frequencies or weights after scaling')
    return (freqs, wts, info) if return_info else (freqs, wts)
