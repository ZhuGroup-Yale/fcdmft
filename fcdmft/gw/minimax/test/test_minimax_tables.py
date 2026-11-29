"""Certified covering-table lookup: scaling, integrity, boundaries and no solve."""

import gzip
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fcdmft.gw.minimax import minimax_aux as aux
from fcdmft.gw.minimax import minimax_tables as tables
from fcdmft.gw.minimax.finite_temperature import (
    F_FREQUENCY,
    FAMILIES,
    IA1_TIME,
    _canonical_json,
    load_grid,
)


@pytest.fixture
def catalog(tmp_path):
    data = Path(__file__).with_name('data')
    grids = []
    for cutoff in (10, 100):
        s = load_grid(data / f'finite_temperature_v1_set_n1_x{cutoff}.json')
        grids.extend([s.time, s.bosonic_frequency, s.fermionic_frequency])
    path = tmp_path / 'tables.json.gz'
    tables.write_table_catalog(grids, path)
    return path


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('requested,expected', [(0.01, 10), (10, 10), (10.000001, 100), (100, 100)])
def test_smallest_covering_cutoff(family, requested, expected, catalog):
    q, info = tables.load_tabulated_quadrature(family, 1, requested, table_path=catalog, return_info=True)
    assert float(q.x_max) == expected
    assert info['requested_x_max'] == requested and info['table_x_max'] == expected
    assert q.certificate.passed and len(info['table_sha256']) == 64


def test_adjacent_floating_point_boundary(catalog):
    q = tables.load_tabulated_quadrature(F_FREQUENCY, 1, np.nextafter(10., np.inf), table_path=catalog)
    assert float(q.x_max) == 100  # Never tolerate a cutoff just below the request.


@pytest.mark.parametrize('n,x', [(2, 1), (1, 101)])
def test_missing_table_is_explicit(n, x, catalog):
    with pytest.raises(tables.MinimaxTableUnavailableError, match='No tabulated'):
        tables.load_tabulated_quadrature(F_FREQUENCY, n, x, table_path=catalog)


@pytest.mark.parametrize('n,x', [(True, 1), (1.5, 1), (0, 1), (101, 1),
                                (1, 0), (1, -1), (1, float('nan')), (1, float('inf')), (1, True)])
def test_invalid_requests(n, x, catalog):
    with pytest.raises(ValueError):
        tables.load_tabulated_quadrature(F_FREQUENCY, n, x, table_path=catalog)


def test_aux_scaling_and_no_generation_or_writes(catalog, tmp_path, monkeypatch):
    monkeypatch.setattr(aux, '_generated_grid', lambda *args: pytest.fail('Must not generate'))
    monkeypatch.setenv('FCDMFT_MINIMAX_TABLE', str(catalog))
    monkeypatch.delenv('FCDMFT_AUX_MINIMAX_CACHE', raising=False)
    energy, coeff, occ = np.array([-1., 1.]), np.eye(2), np.array([2., 0.])
    original = [v.copy() for v in (energy, coeff, occ)]
    q = tables.load_tabulated_quadrature(F_FREQUENCY, 1, 20, table_path=catalog)
    missing_cache = tmp_path / 'does-not-exist'
    f, w, info = aux.get_frequency_aux_minimax_grid(
        1, energy, coeff, occ, beta_aux=10, cache_dir=missing_cache, return_info=True)
    np.testing.assert_array_equal(f, q.nodes_float64 / 10)
    np.testing.assert_array_equal(w, np.pi * q.weights_float64 / 10)
    assert info['requested_x_max'] == 20 and info['table_x_max'] == 100
    assert info['beta_aux'] == 10 and info['source'] == 'table'
    assert not missing_cache.exists()
    for a, b in zip(original, (energy, coeff, occ)):
        np.testing.assert_array_equal(a, b)
    # Both requests choose the same dimensionless table; only beta scales it.
    f2, w2 = aux.get_frequency_aux_minimax_grid(1, energy, coeff, occ, beta_aux=20)
    np.testing.assert_array_equal(f2, f / 2)
    np.testing.assert_array_equal(w2, w / 2)
    with pytest.raises(tables.MinimaxTableUnavailableError):
        aux.get_frequency_aux_minimax_grid(2, energy, coeff, occ, beta_aux=10)


def test_three_family_scaling_metadata_and_roundtrip(catalog):
    s, info = tables.load_tabulated_grid_set(1, 5, 4, table_path=catalog, return_info=True)
    assert info['requested_e_max'] == 4 and info['requested_x_max'] == 20
    assert info['table_x_max'] == 100 and s.e_max == 20
    assert s.beta == 5 and float(s.x_max) == 100
    np.testing.assert_array_equal(s.tau, s.time.nodes_float64 * 5)
    np.testing.assert_array_equal(s.sigma, s.time.weights_float64 * 5)
    np.testing.assert_array_equal(s.nu, s.bosonic_frequency.nodes_float64 / 5)
    np.testing.assert_array_equal(s.lambda_, s.bosonic_frequency.weights_float64 / 5)
    np.testing.assert_array_equal(s.omega, s.fermionic_frequency.nodes_float64 / 5)
    np.testing.assert_array_equal(s.gamma, s.fermionic_frequency.weights_float64 / 5)
    assert type(s).from_dict(s.to_dict()) == s


def test_incomplete_family_set_not_mixed(catalog, tmp_path):
    q = tables.load_tabulated_quadrature(F_FREQUENCY, 1, 10, table_path=catalog)
    path = tmp_path / 'only-f.json'
    tables.write_table_catalog([q], path)
    with pytest.raises(tables.MinimaxTableUnavailableError, match='common'):
        tables.load_tabulated_grid_set(1, 1, 1, table_path=path)


def test_catalog_hash_and_version_validation(catalog, tmp_path):
    body = json.loads(gzip.decompress(catalog.read_bytes()))
    body['grids'][0]['nodes'][0] = '0.1234'
    path = tmp_path / 'corrupt.json'
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError, match='SHA-256'):
        tables.load_tabulated_quadrature(IA1_TIME, 1, 1, table_path=path)
    body.pop('sha256')
    body['version'] = 999
    body['sha256'] = hashlib.sha256(_canonical_json(body)).hexdigest()
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError, match='format/version'):
        tables.load_tabulated_quadrature(IA1_TIME, 1, 1, table_path=path)


def test_bad_certificate_and_duplicate_publication_rejected(catalog, tmp_path):
    q = tables.load_tabulated_quadrature(F_FREQUENCY, 1, 1, table_path=catalog)
    bad = replace(q, certificate=replace(q.certificate, alternation=False))
    with pytest.raises(ValueError, match='certified'):
        tables.write_table_catalog([bad], tmp_path / 'bad.json')
    with pytest.raises(ValueError, match='Duplicate'):
        tables.write_table_catalog([q, q], tmp_path / 'duplicate.json')
    # A valid hash/certificate flag cannot excuse changed numerical data.
    bad = replace(q, weights=tuple(str(2 * float(w)) for w in q.weights))
    with pytest.raises(ValueError, match='audit failed'):
        tables.write_table_catalog([bad], tmp_path / 'bad-numbers.json')


def test_deterministic_publication_and_replacement(catalog, tmp_path):
    q = tables.load_tabulated_quadrature(F_FREQUENCY, 1, 1, table_path=catalog)
    paths = [tmp_path / name for name in ('a.json.gz', 'b.json.gz')]
    for p in paths:
        tables.write_table_catalog([q], p)
    assert paths[0].read_bytes() == paths[1].read_bytes()
    assert float(tables.load_tabulated_quadrature(F_FREQUENCY, 1, 1, table_path=paths[0]).x_max) == 10
    q100 = tables.load_tabulated_quadrature(F_FREQUENCY, 1, 100, table_path=catalog)
    tables.write_table_catalog([q100], paths[0])
    assert float(tables.load_tabulated_quadrature(F_FREQUENCY, 1, 1, table_path=paths[0]).x_max) == 100


def test_fresh_process_does_not_import_generator(catalog):
    script = '''
import builtins, sys
original = builtins.__import__
def guarded(name, *a, **k):
    if name.startswith(('mpmath', 'scipy', 'pyscf', 'mpi4py')) or 'remez' in name:
        raise AssertionError('Runtime imported generation/scientific dependency: ' + name)
    return original(name, *a, **k)
builtins.__import__ = guarded
import numpy as np
from fcdmft.gw.minimax import load_tabulated_grid_set
from fcdmft.gw.minimax.minimax_aux import get_frequency_aux_minimax_grid
load_tabulated_grid_set(1, 2, 3, table_path=sys.argv[1])
get_frequency_aux_minimax_grid(1, [-1, 1], np.eye(2), [2, 0], beta_aux=10, table_path=sys.argv[1])
'''
    result = subprocess.run([sys.executable, '-c', script, str(catalog)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_cli_audit_and_missing_path(catalog, tmp_path, capsys):
    assert tables.main(['audit', str(catalog)]) == 0
    assert json.loads(capsys.readouterr().out)['count'] == 6
    with pytest.raises(tables.MinimaxTableUnavailableError, match='not found'):
        tables.load_tabulated_quadrature(F_FREQUENCY, 1, 1, table_path=tmp_path / 'missing')


def test_default_mode_is_table():
    import inspect
    assert inspect.signature(aux.get_frequency_aux_minimax_grid).parameters['mode'].default == 'table'


def test_bundled_catalog_default_rpa_and_float64_audits():
    entries, _, _ = tables._catalog(None)
    assert entries
    for q in entries.values():
        tables.audit_tabulated_grid(q, samples=257)
    q = tables.load_tabulated_quadrature(F_FREQUENCY, 30, 24000 * 4)
    assert q.order == 30 and float(q.x_max) >= 96000
