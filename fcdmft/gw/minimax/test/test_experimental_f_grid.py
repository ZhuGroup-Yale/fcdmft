"""Explicit research-cache support without expanding the public v1 generator."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from fcdmft.gw.minimax.finite_temperature import (
    F_FREQUENCY,
    IA1_TIME,
    MinimaxQuadrature,
    generate_quadrature,
    load_grid,
    save_grid,
)


@pytest.fixture
def f_grid():
    return load_grid(Path(__file__).with_name('data') / 'finite_temperature_v1_set_n4_x100.json').fermionic_frequency


def test_experimental_flag_is_explicit_and_roundtrips(f_grid, tmp_path):
    assert 'experimental' not in f_grid.to_dict()
    experimental = replace(f_grid, experimental=True)
    path = tmp_path / 'research.json'
    digest = save_grid(experimental, path)
    loaded = load_grid(path)
    assert loaded == experimental
    assert loaded.experimental is True
    assert json.loads(path.read_text())['sha256'] == digest
    assert MinimaxQuadrature.from_dict(f_grid.to_dict()).experimental is False


def test_experimental_flag_requires_certificate(f_grid):
    for key in ('passed', 'float64_ok', 'alternation', 'positivity', 'ordering'):
        with pytest.raises(ValueError, match='individual-grid certificate'):
            replace(f_grid, experimental=True, certificate=replace(f_grid.certificate, **{key: False}))
    with pytest.raises(TypeError, match='boolean'):
        replace(f_grid, experimental='true')
    with pytest.raises(ValueError, match='restricted to the F family'):
        replace(f_grid, family=IA1_TIME, experimental=True)


def test_public_v1_generation_envelope_is_unchanged():
    for n, cutoff in ((35, 100), (40, 1e6), (100, 1e6), (4, 1e7), (4, 1.2e7)):
        with pytest.raises(ValueError, match='certified v1 envelope'):
            generate_quadrature(F_FREQUENCY, n, cutoff)


def test_research_envelope_still_has_hard_limits(f_grid):
    with pytest.raises(ValueError, match='order <= 100'):
        replace(f_grid, experimental=True, order=101)
    with pytest.raises(ValueError, match='Dimensionless cutoff'):
        replace(f_grid, experimental=True, x_max='12000001')
    with pytest.raises(ValueError):
        replace(f_grid, x_max='1000001')


def test_research_cutoff_boundary_does_not_bypass_certificate(f_grid):
    # This tests metadata validation only, not the accuracy of a rescaled grid.
    with pytest.raises(ValueError, match='individual-grid certificate'):
        replace(f_grid, experimental=True, x_max='12000000',
                certificate=replace(f_grid.certificate, passed=False))


@pytest.mark.parametrize('order', (41, 45, 100))
def test_research_orders_still_require_matching_data(f_grid, order):
    # Crossing the default envelope does not bypass validation of the data.
    with pytest.raises(ValueError, match='counts must equal order'):
        replace(f_grid, experimental=True, order=order)
