"""Auxiliary F-grid orbital layouts, public wrapper and molecular dispatch."""

import ast
import builtins
import inspect
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fcdmft.gw.minimax import minimax_aux as aux
from fcdmft.gw.minimax.finite_temperature import (
    F_FREQUENCY,
    _cache_filename,
    load_grid,
    save_grid,
)


@pytest.fixture
def grid():
    return load_grid(Path(__file__).with_name('data') / 'finite_temperature_v1_set_n4_x100.json').fermionic_frequency


@pytest.fixture
def orbitals():
    return np.array([-1., 0., 1., 3.]), np.eye(4), np.array([2., 1.2, 0.8, 0.])


@pytest.mark.parametrize('leading', [(), (2,), (3,), (2, 3), (2, 2)])
def test_molecular_spin_kpoint_and_spin_kpoint_layouts(leading, orbitals, grid, monkeypatch):
    energy, coeff, occ = orbitals
    data = tuple(np.broadcast_to(a, leading + a.shape).copy() for a in (energy, coeff, occ))
    saved = tuple(a.copy() for a in data)
    assert aux.active_band_energy_span(*data) == 4

    def generate(nw, cutoff, dps):
        assert (nw, cutoff, dps) == (4, '100', 80)
        return grid

    monkeypatch.setattr(aux, '_generated_grid', generate)
    freqs, weights = aux.get_frequency_aux_minimax_grid(4, *data, beta_aux=25., mode='generate')
    np.testing.assert_array_equal(freqs, grid.nodes_float64 / 25.)
    np.testing.assert_array_equal(weights, np.pi * grid.weights_float64 / 25.)
    for a, b in zip(data, saved):
        np.testing.assert_array_equal(a, b)


def test_global_span_includes_cross_k_transitions():
    # Each local span is 1, but cross-k differences require a cutoff of 11.
    e = [[-5., -4.], [5., 6.]]
    assert aux.active_band_energy_span(e, [np.eye(2)] * 2, [[2., 0.]] * 2) == 11.


def test_ragged_spin_and_kpoint_lists():
    e = [[[-2., 1.], [-1., 0., 3.]], [[-4., 2.], [-2., 0., 4.]]]
    c = [[np.eye(2), np.eye(3)], [np.eye(2), np.eye(3)]]
    o = [[[1., 0.], [1., 0.5, 0.]], [[1., 0.], [1., 0.2, 0.]]]
    assert aux.active_band_energy_span(e, c, o) == 8.


def test_exact_padding_only():
    e, c, o = np.array([-10., 2., 1e30]), np.eye(3, dtype=complex), np.array([2., 0., 0.])
    c[:, -1] = 0
    assert aux.active_band_energy_span(e, c, o) == 12
    c[0, -1] = 1e-200j
    assert aux.active_band_energy_span(e, c, o) == 1e30
    c[:, -1] = 0
    o[-1] = 1e-200
    with pytest.raises(ValueError, match='nonzero occupation'):
        aux.active_band_energy_span(e, c, o)


@pytest.mark.parametrize('args', [
    ([1., 2.], np.eye(3), [2., 0.]),
    ([1., 2.], np.eye(2), [[2., 0.]]),
    ([[1., 2.]], [np.eye(2)] * 2, [[2., 0.]]),
    ([1., np.inf], np.eye(2), [2., 0.]),
    ([1., 2.], [[np.nan, 0.], [0., 1.]], [2., 0.]),
    ([1., 2.], np.eye(2), [np.nan, 0.]),
    ([1. + 1j, 2.], np.eye(2), [2., 0.]),
    ([1., 2.], np.zeros((2, 2)), [0., 0.]),
    (1., np.eye(1), [2.]),
    ([], [], []),
])
def test_invalid_orbital_layouts(args):
    with pytest.raises(ValueError):
        aux.active_band_energy_span(*args)


@pytest.mark.parametrize('kwargs', [
    {'nw': 0}, {'nw': 101}, {'nw': 2.5}, {'nw': True},
    {'beta_aux': 0}, {'beta_aux': -1}, {'beta_aux': np.inf}, {'beta_aux': np.nan},
    {'e_max': 0}, {'e_max': 3.9}, {'e_max': np.inf},
    {'beta_aux': 1e8}, {'dps': 10}, {'dps': 80.5}, {'dps': True},
])
def test_invalid_generation_inputs(kwargs, orbitals):
    args = {'nw': 4, 'beta_aux': 25., **kwargs}
    with pytest.raises(ValueError):
        aux.get_frequency_aux_minimax_grid(mo_energy=orbitals[0], mo_coeff=orbitals[1], mo_occ=orbitals[2], **args)


def test_zero_span_requires_explicit_positive_cutoff(grid, monkeypatch):
    data = ([0., 0.], np.eye(2), [2., 0.])
    with pytest.raises(ValueError, match='e_max'):
        aux.get_frequency_aux_minimax_grid(4, *data)
    monkeypatch.setattr(aux, '_generated_grid', lambda *args: grid)
    f, _ = aux.get_frequency_aux_minimax_grid(4, *data, beta_aux=25., e_max=4., mode='generate')
    np.testing.assert_array_equal(f, grid.nodes_float64 / 25.)


def test_default_auxiliary_beta_and_order(orbitals, monkeypatch):
    def capture(nw, cutoff, dps):
        assert (nw, cutoff, dps) == (30, '96000', 80)
        raise RuntimeError('arguments checked')
    monkeypatch.setattr(aux, '_generated_grid', capture)
    with pytest.raises(RuntimeError, match='arguments checked'):
        aux.get_frequency_aux_minimax_grid(None, *orbitals, mode='generate')
    assert inspect.signature(aux.get_frequency_aux_minimax_grid).parameters['beta_aux'].default == 24000.
    assert 'beta' not in inspect.signature(aux.get_frequency_aux_minimax_grid).parameters


def test_cache_and_environment_without_mpmath(grid, orbitals, tmp_path, monkeypatch):
    path = tmp_path / _cache_filename(F_FREQUENCY, 4, '100')
    save_grid(grid, path)
    original_import = builtins.__import__
    def reject(name, *args, **kwargs):
        if name.startswith(('mpmath', 'pyscf', 'mpi4py', 'scipy')) or '_aux_minimax_remez' in name:
            raise AssertionError('Cached grid requires only NumPy')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', reject)
    monkeypatch.setenv('FCDMFT_AUX_MINIMAX_CACHE', str(tmp_path))
    f, w = aux.get_frequency_aux_minimax_grid(4, *orbitals, beta_aux=25.)
    np.testing.assert_array_equal(f, grid.nodes_float64 / 25.)
    np.testing.assert_array_equal(w, np.pi * grid.weights_float64 / 25.)
    f[:] = 0
    assert np.all(aux.get_frequency_aux_minimax_grid(4, *orbitals, beta_aux=25.)[0] > 0)


def test_cache_miss_writes_only_selected_directory(grid, orbitals, tmp_path, monkeypatch):
    monkeypatch.setattr(aux, '_generated_grid', lambda *args: grid)
    aux.get_frequency_aux_minimax_grid(4, *orbitals, beta_aux=25., cache_dir=tmp_path, mode='generate')
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and load_grid(files[0]) == grid


def test_invalid_cache_not_silently_regenerated(grid, orbitals, tmp_path, monkeypatch):
    path = tmp_path / _cache_filename(F_FREQUENCY, 4, '100')
    save_grid(replace(grid, certificate=replace(grid.certificate, passed=False)), path)
    monkeypatch.setattr(aux, '_generated_grid', lambda *args: pytest.fail('must not regenerate bad cache'))
    with pytest.raises(ValueError, match='certified'):
        aux.get_frequency_aux_minimax_grid(4, *orbitals, beta_aux=25., cache_dir=tmp_path)
    # A valid SHA-256 does not excuse the wrong grid identity.
    save_grid(replace(grid, x_max='99'), path)
    with pytest.raises(ValueError, match='does not match'):
        aux.get_frequency_aux_minimax_grid(4, *orbitals, beta_aux=25., cache_dir=tmp_path)


def _molecular_get_grids():
    """Exercise the actual method locally even without the optional PySCF stack."""
    path = Path(__file__).parents[3] / 'rpa' / 'mol' / 'rpa.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RPA')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_grids')
    namespace = {'np': np, 'get_frequency_aux_minimax_grid': aux.get_frequency_aux_minimax_grid,
                 '_mo_energy_without_core': lambda r, e: e[r.get_frozen_mask()],
                 '_mo_without_core': lambda r, c: c[:, r.get_frozen_mask()]}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)  # noqa: S102 -- trusted source under test
    return namespace['get_grids'], namespace


def test_molecular_frozen_core_dispatch_and_explicit_coefficients(orbitals):
    method, namespace = _molecular_get_grids()
    energy, coeff, occ = orbitals
    mask = np.array([False, True, True, True])
    rpa = SimpleNamespace(grids_alg='aux_minimax', beta_aux=24000.,
                          _scf=SimpleNamespace(mo_energy=energy, mo_coeff=coeff, mo_occ=occ, sigma=0.05),
                          get_frozen_mask=lambda: mask)
    def capture(nw, e, c, o, beta_aux):
        assert nw == 30 and beta_aux == 24000.
        np.testing.assert_array_equal(e, energy[mask])
        np.testing.assert_array_equal(c, coeff[:, mask])
        np.testing.assert_array_equal(o, occ[mask])
        return 'frequencies', 'weights'
    namespace['get_frequency_aux_minimax_grid'] = capture
    assert method(rpa) == ('frequencies', 'weights')
    assert method(rpa, mo_energy=energy[mask], mo_coeff=coeff[:, mask], mo_occ=occ[mask]) == ('frequencies', 'weights')
    assert rpa._scf.sigma == 0.05


def test_existing_grid_dispatch_unchanged(orbitals):
    method, namespace = _molecular_get_grids()
    energy, _, _ = orbitals
    rpa = SimpleNamespace(grids_alg='legendre', nocc=2,
                          _scf=SimpleNamespace(mo_energy=energy), get_frozen_mask=lambda: np.ones(4, dtype=bool))
    namespace['_get_scaled_legendre_roots'] = lambda nw: ('legendre', nw)
    namespace['get_frequency_minimax_grid'] = lambda nw, ratio: ('minimax', (nw, ratio))
    assert method(rpa) == ('legendre', 40)
    assert method(rpa, alg='minimax') == ('minimax', (30, 4.))


def test_real_generation_and_cache_roundtrip(tmp_path):
    data = ([0., 1.], np.eye(2), [2., 0.])
    freqs, weights = aux.get_frequency_aux_minimax_grid(1, *data, beta_aux=10., cache_dir=tmp_path, mode='generate')
    q = load_grid(next(tmp_path.iterdir()))
    assert q.certificate.passed and q.certificate.float64_ok
    for x in [0.1, 1., 5., 10.]:
        e = x / 10
        value = np.dot(weights, e / (e * e + freqs * freqs))
        assert abs(value - np.pi * np.tanh(x / 2) / 2) <= np.pi * float(q.worst_case_error) + 1e-14
