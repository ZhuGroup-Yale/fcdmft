"""Auxiliary-grid dispatch in molecular and periodic RPA drivers.

Source-method tests also run without PySCF/MPI. The optional real-class
tests exercise the installed frozen-orbital helpers without an SCF run.
"""

import ast
import importlib
import io
import time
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

DRIVERS = {
    'rpa': ('mol/rpa.py', 'RPA', ()),
    'urpa': ('mol/urpa.py', 'URPA', (2,)),
    'krpa': ('pbc/krpa.py', 'KRPA', (3,)),
    'kurpa': ('pbc/kurpa.py', 'KURPA', (2, 3)),
}


def _source(driver, method=None):
    relative, name, _ = DRIVERS[driver]
    path = Path(__file__).parents[3] / 'rpa' / relative
    tree = ast.parse(path.read_text())
    if method is None:
        return path, next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'kernel')
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    return path, next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method)


def _compile(driver, method=None, **namespace):
    path, node = _source(driver, method)
    namespace = {'np': np, 'time': time, **namespace}
    original = namespace.get(node.name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)  # noqa: S102 -- trusted source under test
    function = namespace[node.name]
    if original is not None:
        namespace[node.name] = original  # A class kernel calls the module kernel.
    return function


def _orbitals(driver, frozen=False):
    leading = DRIVERS[driver][2]
    e = np.broadcast_to([-7., -1., 1., 3.], leading + (4,)).copy()
    c = np.broadcast_to(np.eye(4, dtype=complex), leading + (4, 4)).copy()
    occ = [2., 2., 0., 0.] if driver in ('rpa', 'krpa') else [1., 1., 0., 0.]
    o = np.broadcast_to(occ, leading + (4,)).copy()
    mask = np.array([not frozen, True, True, True])
    return (e, c, o), (e[..., mask], c[..., mask], o[..., mask]), np.broadcast_to(mask, e.shape).copy()


def _source_grids(driver):
    return _compile(
        driver, 'get_grids', get_frequency_aux_minimax_grid=aux.get_frequency_aux_minimax_grid,
        _mo_energy_without_core=lambda r, e: r.active[0],
        _mo_without_core=lambda r, c: r.active[1],
        _mo_energy_frozen=lambda r, e: r.active[0],
        _mo_frozen=lambda r, c: r.active[1],
        _mo_occ_frozen=lambda r, o: r.active[2],
        _get_scaled_legendre_roots=lambda n: ('legendre', n),
        get_frequency_minimax_grid=lambda n, ratio: ('minimax', (n, ratio)),
    )


def _fake_rpa(driver, frozen=False):
    full, active, mask = _orbitals(driver, frozen)
    rpa = SimpleNamespace(
        _scf=SimpleNamespace(mo_energy=full[0], mo_coeff=full[1], mo_occ=full[2], sigma=0.05),
        active=active, get_frozen_mask=lambda: mask, frozen=1 if frozen else None,
        grids_alg='aux_minimax', beta_aux=25. if frozen else 10.,
        nocc=(2, 2) if driver in ('urpa', 'kurpa') else 2, nkpts=3,
    )
    return rpa


@pytest.fixture
def cache(tmp_path, monkeypatch):
    q = load_grid(Path(__file__).with_name('data') / 'finite_temperature_v1_set_n4_x100.json').fermionic_frequency
    save_grid(q, tmp_path / _cache_filename(F_FREQUENCY, 4, '100'))
    monkeypatch.setenv('FCDMFT_AUX_MINIMAX_CACHE', str(tmp_path))
    monkeypatch.setattr(aux, '_generated_grid', lambda *args: pytest.fail('Expected an exact cache hit'))
    return q


@pytest.mark.parametrize('driver', DRIVERS)
@pytest.mark.parametrize('explicit', [False, True])
def test_source_selector_cached_grid(driver, explicit, cache):
    rpa = _fake_rpa(driver)
    method = _source_grids(driver)
    kwargs = dict(zip(('mo_energy', 'mo_coeff', 'mo_occ'), rpa.active)) if explicit else {}
    f, w = method(rpa, nw=4, **kwargs)
    np.testing.assert_array_equal(f, cache.nodes_float64 / rpa.beta_aux)
    np.testing.assert_array_equal(w, np.pi * cache.weights_float64 / rpa.beta_aux)
    assert rpa._scf.sigma == 0.05
    np.testing.assert_array_equal(rpa._scf.mo_occ, _orbitals(driver)[0][2])


@pytest.mark.parametrize('driver', ['rpa', 'urpa', 'krpa'])
def test_source_selector_frozen_arrays_match(driver, cache):
    rpa = _fake_rpa(driver, frozen=True)
    f, w = _source_grids(driver)(rpa, nw=4)
    np.testing.assert_array_equal(f, cache.nodes_float64 / 25.)
    np.testing.assert_array_equal(w, np.pi * cache.weights_float64 / 25.)


@pytest.mark.parametrize('driver', DRIVERS)
def test_default_order_and_auxiliary_beta_forwarded(driver, monkeypatch):
    rpa = _fake_rpa(driver)
    rpa.beta_aux = 24000.
    def capture(nw, mo_energy, mo_coeff, mo_occ, beta_aux):
        assert nw == 30 and beta_aux == 24000.
        for actual, expected in zip((mo_energy, mo_coeff, mo_occ), rpa.active):
            np.testing.assert_array_equal(actual, expected)
        return 'frequencies', 'weights'
    method = _source_grids(driver)
    monkeypatch.setitem(method.__globals__, 'get_frequency_aux_minimax_grid', capture)
    assert method(rpa) == ('frequencies', 'weights')


@pytest.mark.parametrize('driver', DRIVERS)
def test_legacy_selectors_unchanged(driver):
    rpa = _fake_rpa(driver)
    method = _source_grids(driver)
    assert method(rpa, alg='legendre') == ('legendre', 40)
    assert method(rpa, alg='legendre', nw=20) == ('legendre', 20)
    assert method(rpa, alg='minimax') == ('minimax', (30, 5.))
    assert method(rpa, alg='minimax', nw=10) == ('minimax', (10, 5.))
    with pytest.raises(NotImplementedError):
        method(rpa, alg='unknown')


@pytest.mark.parametrize('driver', DRIVERS)
def test_explicit_padding_is_handled_by_common_wrapper(driver, cache):
    rpa = _fake_rpa(driver)
    e, c, o = (a.copy() for a in rpa.active)
    e[..., -1] = 1e30
    c[..., -1] = 0
    rpa.beta_aux = 12.5  # Remaining active span is 1 - (-7) = 8 Ha.
    f, _ = _source_grids(driver)(rpa, nw=4, mo_energy=e, mo_coeff=c, mo_occ=o)
    np.testing.assert_array_equal(f, cache.nodes_float64 / 12.5)


def test_kurpa_still_rejects_frozen_orbitals():
    rpa = _fake_rpa('kurpa', frozen=True)
    with pytest.raises(NotImplementedError, match='Frozen orbitals'):
        _source_grids('kurpa')(rpa, nw=4)


@pytest.mark.parametrize('driver', DRIVERS)
@pytest.mark.parametrize('outcore', [False, True])
def test_module_kernel_passes_explicit_coefficients(driver, outcore):
    full, _, _ = _orbitals(driver)
    e, c, _ = full
    frequencies, weights = np.array([1., 2.]), np.array([0.2, 0.3])
    calls = []
    def grids(**kwargs):
        assert kwargs['nw'] == 2 and kwargs['mo_energy'] is e and kwargs['mo_coeff'] is c
        calls.append(kwargs)
        return frequencies, weights
    def correlation(*args):
        assert args[-2] is frequencies and args[-1] is weights
        return -0.1
    logger = SimpleNamespace(DEBUG=5, debug=lambda *args: None)
    function = _compile(driver, logger=logger, rank=0, get_rpa_ecorr=correlation,
                        get_rpa_ecorr_outcore=correlation)
    rpa = SimpleNamespace(frozen=None, get_grids=grids, get_ehf=lambda: -1.,
                          outcore=outcore, _scf=SimpleNamespace(), fc=False, verbose=0)
    if driver in ('rpa', 'urpa'):
        result = function(rpa, e, c, Lpq=object(), nw=2)
    elif driver == 'krpa':
        # Existing positional arguments remain valid; mo_coeff is appended.
        result = function(rpa, e, 2, -1., mo_coeff=c)
    else:
        result = function(rpa, e, c, nw=2, with_e_hf=-1.)
    assert result == (-1.1, -1., -0.1) and len(calls) == 1


@pytest.mark.parametrize('driver', ['urpa', 'krpa', 'kurpa'])
def test_class_kernel_forwards_explicit_coefficients(driver):
    full, _, _ = _orbitals(driver)
    e, c, _ = full
    called = []
    def kernel(rpa, energy, *args, **kwargs):
        assert energy is e
        assert (kwargs['mo_coeff'] if driver == 'krpa' else args[0]) is c
        called.append(True)
        return -1.1, -1., -0.1
    function = _compile(driver, 'kernel', kernel=kernel, rank=0,
                        logger=SimpleNamespace(timer=lambda *args: None),
                        lib=SimpleNamespace(current_memory=lambda: (0., 0.)))
    rpa = SimpleNamespace(dump_flags=lambda: None, nmo=(4, 4), nkpts=3, max_memory=10000,
                          with_df=SimpleNamespace(get_naoaux=lambda: 1))
    function(rpa, mo_energy=e, mo_coeff=c, nw=2)
    assert called == [True]
    assert rpa.e_corr == -0.1


@pytest.mark.parametrize('driver', DRIVERS)
@pytest.mark.parametrize('frozen', [False, True])
def test_real_class_cache_and_frozen_helpers(driver, frozen, cache):
    pytest.importorskip('pyscf')
    pytest.importorskip('mpi4py')
    relative, name, _ = DRIVERS[driver]
    module = importlib.import_module('fcdmft.rpa.' + relative[:-3].replace('/', '.'))
    full, _, _ = _orbitals(driver, frozen)
    e, c, o = full
    mol = SimpleNamespace(verbose=0, stdout=io.StringIO())
    mf = SimpleNamespace(mol=mol, max_memory=10000, mo_energy=e, mo_coeff=c, mo_occ=o,
                         with_df=object(), kpts=np.zeros((3, 3)), sigma=0.05)
    rpa = getattr(module, name)(mf, frozen=1 if frozen else None)
    assert rpa.beta_aux == 24000. and rpa.grids_alg == 'legendre'
    rpa.grids_alg = 'aux_minimax'
    rpa.beta_aux = 25. if frozen else 10.
    if driver == 'kurpa' and frozen:
        with pytest.raises(NotImplementedError, match='Frozen orbitals'):
            rpa.get_grids(nw=4)
        return
    frequencies, weights = rpa.get_grids(nw=4)
    np.testing.assert_array_equal(frequencies, cache.nodes_float64 / rpa.beta_aux)
    np.testing.assert_array_equal(weights, np.pi * cache.weights_float64 / rpa.beta_aux)
    np.testing.assert_array_equal(mf.mo_occ, o)
    assert mf.sigma == 0.05
