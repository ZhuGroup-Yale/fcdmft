"""Fast validation for the finite-temperature IA1 and F minimax grids."""

import builtins
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fcdmft.gw.minimax.finite_temperature import (
    F_FREQUENCY,
    IA1_BOSONIC_FREQUENCY,
    IA1_TIME,
    FiniteTemperatureGridSet,
    MinimaxConvergenceError,
    MinimaxQuadrature,
    bosonic_basis,
    build_transforms,
    fermionic_basis,
    fermionic_target,
    generate_grid_set,
    generate_quadrature,
    ia1_norm,
    load_grid,
    odd_time_basis,
    quadrature_residual,
    save_grid,
    time_basis,
)


DATA_DIRECTORY = Path(__file__).with_name('data')
REFERENCE_GRID = DATA_DIRECTORY / 'finite_temperature_v1_set_n2_x100.json'
REFERENCE_CASES = {
    (1, 10.0): DATA_DIRECTORY / 'finite_temperature_v1_set_n1_x10.json',
    (1, 100.0): DATA_DIRECTORY / 'finite_temperature_v1_set_n1_x100.json',
    (2, 100.0): REFERENCE_GRID,
    (4, 100.0): DATA_DIRECTORY / 'finite_temperature_v1_set_n4_x100.json',
}


@pytest.fixture(scope='module')
def grid_set():
    result = load_grid(REFERENCE_GRID)
    assert isinstance(result, FiniteTemperatureGridSet)
    return result


@pytest.fixture(scope='module')
def reference_grid_sets():
    return {key: load_grid(path) for key, path in REFERENCE_CASES.items()}


def test_stable_normalized_basis_limits():
    assert ia1_norm(0.0) == 0.25
    assert ia1_norm(1.0e-12) == pytest.approx(0.25, abs=1.0e-16)
    assert ia1_norm(1.0e3) == pytest.approx(2.5e-4, rel=1.0e-15)
    assert time_basis(0.0, 0.2) == 0.5
    assert odd_time_basis(0.0, 0.2) == 0.0
    assert np.isfinite(time_basis(1.0e6, 1.0e-4))
    assert bosonic_basis(0.0, 0.0) == 0.5
    assert bosonic_basis(0.0, 2.0) == 0.0
    assert fermionic_target(0.0) == 0.0
    assert fermionic_target(1.0e3) == 0.5
    assert fermionic_basis(0.0, 2.0) == 0.0

    x = np.array([0.1, 1.0, 20.0])
    direct_norm = np.tanh(x / 2.0) / (4.0 * x) + (1.0 / np.cosh(x / 2.0) ** 2) / 8.0
    assert np.allclose(ia1_norm(x), direct_norm, rtol=2.0e-15, atol=0.0)
    direct_time = 0.5 * np.cosh((x / 2.0) * (1.0 - 0.4)) / np.cosh(x / 2.0)
    assert np.allclose(time_basis(x, 0.2), direct_time, rtol=2.0e-15, atol=0.0)


def test_stationary_ia1_second_derivatives_retain_guard_digits():
    import mpmath as mp

    from fcdmft.gw.minimax._finite_temperature_remez import (
        _ia1_term_second_derivatives,
        _target_and_terms,
    )

    with mp.workdps(70):
        cases = (
            (IA1_TIME, [mp.mpf('0.1')]),
            (IA1_BOSONIC_FREQUENCY, [mp.mpf('0')]),
        )
        for family, nodes in cases:
            for x_value in (
                mp.mpf('0.001'),
                mp.mpf('0.01'),
                mp.mpf('0.04'),
                mp.mpf('2'),
            ):
                target_second, _, term_second = (
                    _ia1_term_second_derivatives(
                        family,
                        x_value,
                        nodes,
                    )
                )
                target_reference = mp.diff(
                    lambda value: _target_and_terms(
                        family,
                        value,
                        nodes,
                    )[3],
                    x_value,
                )
                term_reference = mp.diff(
                    lambda value: _target_and_terms(
                        family,
                        value,
                        nodes,
                    )[4][0],
                    x_value,
                )
                assert abs(
                    target_second - target_reference
                ) < mp.mpf('1e-50')
                assert abs(
                    term_second[0] - term_reference
                ) < mp.mpf('1e-50')


def test_residual_second_derivatives_retain_guard_digits():
    import mpmath as mp

    from fcdmft.gw.minimax._finite_temperature_remez import (
        _residual_derivative,
        _residual_second_derivative,
    )

    cases = (
        (
            IA1_TIME,
            [mp.mpf('0.08'), mp.mpf('0.31')],
            [mp.mpf('0.4'), mp.mpf('0.6')],
        ),
        (
            IA1_BOSONIC_FREQUENCY,
            [mp.mpf('0'), mp.mpf('3.2')],
            [mp.mpf('0.9'), mp.mpf('2.1')],
        ),
        (
            F_FREQUENCY,
            [mp.mpf('1.1'), mp.mpf('4.7')],
            [mp.mpf('0.8'), mp.mpf('3.4')],
        ),
    )
    with mp.workdps(70):
        for family, nodes, weights in cases:
            for x_value in (
                mp.mpf('1e-8'),
                mp.mpf('0.1'),
                mp.mpf('2'),
                mp.mpf('30'),
            ):
                result = _residual_second_derivative(
                    family,
                    x_value,
                    nodes,
                    weights,
                )
                reference = mp.diff(
                    lambda value: _residual_derivative(
                        family,
                        value,
                        nodes,
                        weights,
                    ),
                    x_value,
                )
                assert abs(result - reference) < mp.mpf(
                    '1e-50'
                )


def test_safeguarded_newton_refines_stationary_points(grid_set):
    import mpmath as mp

    from fcdmft.gw.minimax._finite_temperature_remez import (
        _bisect_derivative_root,
    )

    with mp.workdps(70):
        for quadrature in (
            grid_set.time,
            grid_set.bosonic_frequency,
            grid_set.fermionic_frequency,
        ):
            nodes = [
                mp.mpf(value)
                for value in quadrature.nodes
            ]
            weights = [
                mp.mpf(value)
                for value in quadrature.weights
            ]
            extrema = [
                mp.mpf(value)
                for value in quadrature.extrema
            ]
            for index in range(1, len(extrema) - 1):
                expected = extrema[index]
                root = _bisect_derivative_root(
                    quadrature.family,
                    (extrema[index - 1] + expected) / 2,
                    (expected + extrema[index + 1]) / 2,
                    nodes,
                    weights,
                )
                assert abs(root - expected) < mp.mpf(
                    '1e-50'
                ) * max(1, abs(expected))
                seed_root = _bisect_derivative_root(
                    quadrature.family,
                    (extrema[index - 1] + expected) / 2,
                    (expected + extrema[index + 1]) / 2,
                    nodes,
                    weights,
                    digits=30,
                )
                assert abs(seed_root - expected) < mp.mpf(
                    '1e-28'
                ) * max(1, abs(expected))


def test_reference_brackets_refine_seed_extrema(grid_set):
    import mpmath as mp

    from fcdmft.gw.minimax._finite_temperature_remez import (
        _all_extrema,
        _extrema_from_reference_brackets,
    )

    quadrature = grid_set.time
    with mp.workdps(70):
        nodes = [
            mp.mpf(value)
            for value in quadrature.nodes
        ]
        weights = [
            mp.mpf(value)
            for value in quadrature.weights
        ]
        cutoff = mp.mpf(
            quadrature.x_max,
        )
        audited = _all_extrema(
            quadrature.family,
            nodes,
            weights,
            cutoff,
            quadrature.certificate.expected_alternants,
            root_digits=30,
        )
        hinted = _extrema_from_reference_brackets(
            quadrature.family,
            nodes,
            weights,
            cutoff,
            [
                location
                for location, _ in audited
            ],
            len(audited),
            root_digits=30,
        )
        assert hinted is not None
        assert len(hinted) == len(
            audited,
        )
        for (location, value), (
            expected_location,
            expected_value,
        ) in zip(hinted, audited):
            assert abs(
                location - expected_location
            ) < mp.mpf('1e-28') * max(
                1,
                abs(expected_location),
            )
            assert abs(
                value - expected_value
            ) < mp.mpf('1e-28')


def test_stationary_refinement_restores_equioscillation(grid_set):
    import mpmath as mp

    from fcdmft.gw.minimax._finite_temperature_remez import (
        _all_extrema,
        _alternating_candidates,
        _stationary_ia1_bootstrap,
    )

    quadrature = grid_set.bosonic_frequency
    with mp.workdps(70):
        nodes = [
            mp.mpf(value)
            for value in quadrature.nodes
        ]
        nodes[1] *= mp.mpf('1.0000001')
        result = _stationary_ia1_bootstrap(
            quadrature.family,
            nodes,
            [
                mp.mpf(value)
                for value in quadrature.weights
            ],
            [
                mp.mpf(value)
                for value in quadrature.extrema
            ],
            mp.mpf('1e-30'),
            max_iterations=12,
            log_positive_parameters=False,
        )
        extrema = _all_extrema(
            quadrature.family,
            result.nodes,
            result.weights,
            mp.mpf(quadrature.x_max),
            2 * quadrature.order,
            multiplier=2,
        )
        alternating = _alternating_candidates(
            extrema,
            2 * quadrature.order,
        )
        magnitudes = [
            abs(value)
            for _, value in alternating
        ]
        assert len(alternating) == 2 * quadrature.order
        assert (
            max(magnitudes) - min(magnitudes)
        ) / max(magnitudes) < mp.mpf('1e-20')


def test_time_order_homotopy_grows_only_new_lobes(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    profiles = []
    tolerances = []
    iteration_limits = []

    def fake_stationary(
        family,
        nodes,
        weights,
        references,
        tolerance,
        *,
        max_iterations,
        error_scales,
    ):
        assert family == IA1_TIME
        profiles.append(tuple(error_scales))
        tolerances.append(tolerance)
        iteration_limits.append(max_iterations)
        return remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1e-12'),
            references=list(references),
            signs=[
                1 if index % 2 == 0 else -1
                for index in range(len(references))
            ],
            newton_iterations=1,
        )

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )
    monkeypatch.setattr(
        remez,
        '_residual',
        lambda *args, **kwargs: mp.mpf('1e-8'),
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_GROWTH',
        '10',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_INCREMENT',
        '1',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_TOLERANCE_FRACTION',
        '3',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_STAGE_ITERATIONS',
        '1',
    )

    with mp.workdps(60):
        result = (
            remez._stationary_time_order_homotopy(
                [
                    mp.mpf('0.1'),
                    mp.mpf('0.3'),
                ],
                [
                    mp.mpf('0.4'),
                    mp.mpf('0.6'),
                ],
                [
                    mp.mpf('0'),
                    mp.mpf('2'),
                    mp.mpf('4'),
                    mp.mpf('7'),
                    mp.mpf('10'),
                ],
                mp.mpf('1e-6'),
                lobe_indices=(1, 2),
            )
        )

    assert [
        float(value)
        for value in profiles[0]
    ] == pytest.approx(
        [1.0, 1.0e-3, 1.0e-3, 1.0, 1.0],
        rel=0.0,
        abs=1.0e-16,
    )
    assert [
        float(value)
        for value in profiles[-1]
    ] == pytest.approx(
        [1.0] * 5,
        rel=0.0,
        abs=0.0,
    )
    assert all(
        later[1] > earlier[1]
        for earlier, later in zip(
            profiles,
            profiles[1:],
        )
    )
    assert [
        float(value)
        for value in tolerances
    ] == pytest.approx(
        [3.0e-8] * len(profiles),
        rel=1.0e-15,
        abs=0.0,
    )
    assert result.newton_iterations == len(profiles)
    assert iteration_limits[:-1] == [1] * (
        len(iteration_limits) - 1
    )
    assert iteration_limits[-1] == 120


def test_time_order_homotopy_retains_improved_provisional_stage(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    profiles = []

    def fake_stationary(
        family,
        nodes,
        weights,
        references,
        tolerance,
        **kwargs,
    ):
        del family, tolerance
        profiles.append(
            tuple(kwargs["error_scales"])
        )
        result = remez._Iterate(
            nodes=list(nodes),
            weights=(
                [mp.mpf("0.995"), *weights[1:]]
                if len(profiles) == 1
                else list(weights)
            ),
            error=mp.mpf("1e-4"),
            references=list(references),
            signs=[
                1 if index % 2 == 0 else -1
                for index in range(len(references))
            ],
            newton_iterations=1,
        )
        if len(profiles) == 1:
            raise remez._AttemptFailure(
                "synthetic improved stagnation",
                result,
            )
        return result

    monkeypatch.setattr(
        remez,
        "_stationary_ia1_bootstrap",
        fake_stationary,
    )
    monkeypatch.setattr(
        remez,
        "_residual",
        lambda *args, **kwargs: mp.mpf("0.01"),
    )
    monkeypatch.setattr(
        remez,
        "_residual_derivative",
        lambda family, location, nodes, weights: (
            weights[0]
        ),
    )
    monkeypatch.setenv(
        "FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_GROWTH",
        "10",
    )
    monkeypatch.setenv(
        "FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_INCREMENT",
        "1",
    )

    with mp.workdps(60):
        result = (
            remez._stationary_time_order_homotopy(
                [
                    mp.mpf("0.1"),
                    mp.mpf("0.3"),
                ],
                [
                    mp.mpf("1"),
                    mp.mpf("1"),
                ],
                [
                    mp.mpf("0"),
                    mp.mpf("2"),
                    mp.mpf("4"),
                    mp.mpf("7"),
                    mp.mpf("10"),
                ],
                mp.mpf("1e-30"),
                lobe_indices=(1, 2),
            )
        )

    assert len(profiles) > 1
    assert profiles[1][1] > profiles[0][1]
    assert float(result.weights[0]) == pytest.approx(
        0.995,
    )


def test_time_order_homotopy_advances_sub_tolerance_stagnation(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    profiles = []

    def fake_stationary(
        family,
        nodes,
        weights,
        references,
        tolerance,
        **kwargs,
    ):
        del family, tolerance
        profile = tuple(kwargs['error_scales'])
        profiles.append(profile)
        result = remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1e-4'),
            references=list(references),
            signs=[
                1 if index % 2 == 0 else -1
                for index in range(len(references))
            ],
        )
        if profile[1] != 1:
            raise remez._AttemptFailure(
                'synthetic sub-tolerance stagnation',
                result,
            )
        return result

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )
    monkeypatch.setattr(
        remez,
        '_residual',
        lambda *args, **kwargs: mp.mpf('0.01'),
    )
    monkeypatch.setattr(
        remez,
        '_residual_derivative',
        lambda *args, **kwargs: mp.mpf('1'),
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_GROWTH',
        '10',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_INCREMENT',
        '1',
    )

    result = remez._stationary_time_order_homotopy(
        [
            mp.mpf('0.1'),
            mp.mpf('0.3'),
        ],
        [
            mp.mpf('1'),
            mp.mpf('1'),
        ],
        [
            mp.mpf('0'),
            mp.mpf('2'),
            mp.mpf('4'),
            mp.mpf('7'),
            mp.mpf('10'),
        ],
        mp.mpf('2'),
        lobe_indices=(1, 2),
    )

    assert profiles[0][1] == mp.mpf('0.001')
    assert profiles[-1][1] == 1
    assert all(
        later[1] > earlier[1]
        for earlier, later in zip(
            profiles,
            profiles[1:],
        )
    )
    assert result.weights == [
        mp.mpf('1'),
        mp.mpf('1'),
    ]


def test_time_order_homotopy_hands_full_alternant_to_remez(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf('0'),
        mp.mpf('1'),
        mp.mpf('2'),
        mp.mpf('3'),
        mp.mpf('4'),
    ]
    residual_by_reference = {
        location: (
            mp.mpf('0.1')
            if index % 2 == 0
            else mp.mpf('-0.1')
        )
        for index, location in enumerate(references)
    }
    profiles = []

    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: (
            residual_by_reference[x]
        ),
    )
    monkeypatch.setattr(
        remez,
        '_residual_derivative',
        lambda *args: mp.mpf('0'),
    )

    def fake_stationary(
        family,
        nodes,
        weights,
        locations,
        tolerance,
        **kwargs,
    ):
        del family, tolerance
        profile = list(kwargs['error_scales'])
        profiles.append(profile)
        result = remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1'),
            references=list(locations),
            signs=[1, -1, 1, -1, 1],
            newton_iterations=1,
        )
        if profile[1] == 1:
            raise remez._AttemptFailure(
                'synthetic full-profile stagnation',
                result,
            )
        return result

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )
    monkeypatch.setattr(
        remez,
        '_all_extrema',
        lambda *args, **kwargs: [
            (
                location,
                residual_by_reference[location],
            )
            for location in references
        ],
    )
    monkeypatch.setattr(
        remez,
        '_alternating_candidates',
        lambda extrema, expected: list(extrema),
    )

    result = remez._stationary_time_order_homotopy(
        [mp.mpf('0.1'), mp.mpf('0.2')],
        [mp.mpf('1'), mp.mpf('1')],
        references,
        mp.mpf('1e-20'),
        lobe_indices=(1, 2),
    )

    assert profiles[-1] == [mp.mpf('1')] * 5
    assert result.references == references
    assert result.signs == [1, -1, 1, -1, 1]
    assert result.error == mp.mpf('0.1')


def test_time_order_homotopy_backtracks_incomplete_full_step(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf(index)
        for index in range(5)
    ]
    profiles = []
    full_attempts = 0

    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: (
            mp.mpf(
                1
                if references.index(x) % 2 == 0
                else -1
            )
        ),
    )
    monkeypatch.setattr(
        remez,
        '_residual_derivative',
        lambda *args: mp.mpf('0'),
    )

    def fake_stationary(
        family,
        nodes,
        weights,
        locations,
        tolerance,
        **kwargs,
    ):
        nonlocal full_attempts
        del family, tolerance
        profile = list(kwargs['error_scales'])
        profiles.append(profile)
        iterate = remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1'),
            references=list(locations),
            signs=[1, -1, 1, -1, 1],
        )
        if profile[1] == 1:
            full_attempts += 1
            raise remez._AttemptFailure(
                'synthetic incomplete full profile',
                iterate,
            )
        return iterate

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )

    def fake_extrema(*args, **kwargs):
        count = (
            len(references)
            if full_attempts >= 2
            else len(references) - 1
        )
        return [
            (
                location,
                mp.mpf(
                    1 if index % 2 == 0 else -1
                ),
            )
            for index, location in enumerate(
                references[:count],
            )
        ]

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        fake_extrema,
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_SCALE',
        '0.1',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_GROWTH',
        '3',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_INCREMENT',
        '0.2',
    )

    result = remez._stationary_time_order_homotopy(
        [mp.mpf('0.1'), mp.mpf('0.2')],
        [mp.mpf('1'), mp.mpf('1')],
        references,
        mp.mpf('1e-20'),
        lobe_indices=(1, 2),
    )

    first_full = next(
        index
        for index, profile in enumerate(profiles)
        if profile[1] == 1
    )
    assert 0 < profiles[first_full + 1][1] < 1
    assert full_attempts == 2
    assert result.references == references


def test_bosonic_lobe_profile_homotopy_advances_safely(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf('0'),
        mp.mpf('1'),
        mp.mpf('2'),
        mp.mpf('3'),
    ]
    residual_by_reference = dict(
        zip(
            references,
            (
                mp.mpf('1'),
                mp.mpf('-0.5'),
                mp.mpf('0.1'),
                mp.mpf('-0.001'),
            ),
        )
    )
    profiles = []

    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: (
            residual_by_reference[x]
        ),
    )

    def fake_stationary(
        family,
        nodes,
        weights,
        locations,
        tolerance,
        **kwargs,
    ):
        del family, tolerance
        profile = kwargs.get('error_scales')
        assert profile is not None
        profiles.append(list(profile))
        return remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1'),
            references=list(locations),
            signs=[1, -1, 1, -1],
        )

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_BOSONIC_ENDPOINT_HOMOTOPY_GROWTH',
        '1.5',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_BOSONIC_ENDPOINT_HOMOTOPY_INCREMENT',
        '0.05',
    )
    remez._stationary_bosonic_endpoint_homotopy(
        [mp.mpf('0'), mp.mpf('2')],
        [mp.mpf('1'), mp.mpf('1')],
        references,
        mp.mpf('1e-20'),
    )
    assert profiles[0] == [
        mp.mpf('1'),
        mp.mpf('0.5'),
        mp.mpf('0.1'),
        mp.mpf('0.001'),
    ]
    assert profiles[-1] == [mp.mpf('1')] * 4
    for previous, current in zip(
        profiles,
        profiles[1:],
    ):
        for old, new in zip(previous, current):
            assert old <= new <= 1
            assert new <= min(
                mp.mpf('1'),
                old * mp.mpf('1.5'),
                old + mp.mpf('0.05'),
            )


def test_bosonic_lobe_profile_homotopy_backtracks_failed_stage(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf('0'),
        mp.mpf('1'),
        mp.mpf('2'),
        mp.mpf('3'),
    ]
    residual_by_reference = dict(
        zip(
            references,
            (
                mp.mpf('1'),
                mp.mpf('-0.5'),
                mp.mpf('0.1'),
                mp.mpf('-0.001'),
            ),
        )
    )
    profiles = []
    accepted_profile = None

    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: (
            residual_by_reference[x]
        ),
    )

    def fake_stationary(
        family,
        nodes,
        weights,
        locations,
        tolerance,
        **kwargs,
    ):
        nonlocal accepted_profile
        del family, tolerance
        profile = list(kwargs['error_scales'])
        profiles.append(profile)
        if (
            accepted_profile is not None
            and max(
                new / old
                for old, new in zip(
                    accepted_profile,
                    profile,
                )
            )
            > mp.mpf('1.3')
        ):
            raise remez._AttemptFailure(
                'synthetic oversized profile step',
            )
        accepted_profile = profile
        return remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1'),
            references=list(locations),
            signs=[1, -1, 1, -1],
        )

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_BOSONIC_ENDPOINT_HOMOTOPY_GROWTH',
        '1.5',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_BOSONIC_ENDPOINT_HOMOTOPY_INCREMENT',
        '0.05',
    )
    remez._stationary_bosonic_endpoint_homotopy(
        [mp.mpf('0'), mp.mpf('2')],
        [mp.mpf('1'), mp.mpf('1')],
        references,
        mp.mpf('1e-20'),
    )
    assert accepted_profile == [mp.mpf('1')] * 4
    assert any(
        current[index]
        < mp.sqrt(previous[index] * failed[index])
        or mp.almosteq(
            current[index],
            mp.sqrt(previous[index] * failed[index]),
        )
        for previous, failed, current in zip(
            profiles,
            profiles[1:],
            profiles[2:],
        )
        for index in range(len(current))
        if failed[index] > previous[index]
    )


def test_bosonic_boundary_sign_homotopy_flips_only_origin(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf('0'),
        mp.mpf('1'),
        mp.mpf('2'),
        mp.mpf('3'),
    ]
    residual_by_reference = dict(
        zip(
            references,
            (
                mp.mpf('-1'),
                mp.mpf('-0.5'),
                mp.mpf('0.25'),
                mp.mpf('-0.1'),
            ),
        )
    )
    profiles = []
    tolerances = []
    iteration_limits = []

    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: (
            residual_by_reference[x]
        ),
    )
    monkeypatch.setattr(
        remez,
        '_residual_derivative',
        lambda *args: mp.mpf('0'),
    )

    def fake_stationary(
        family,
        nodes,
        weights,
        locations,
        tolerance,
        **kwargs,
    ):
        del family
        assert kwargs['allow_signed_error_scales']
        assert kwargs['log_positive_parameters']
        profile = list(kwargs['error_scales'])
        profiles.append(profile)
        tolerances.append(tolerance)
        iteration_limits.append(
            kwargs['max_iterations']
        )
        return remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1'),
            references=list(locations),
            signs=[1, -1, 1, -1],
        )

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_SIGNED_PROFILE_REGULAR_GROWTH',
        '3',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_SIGNED_PROFILE_REGULAR_INCREMENT',
        '0.2',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_SIGNED_PROFILE_STAGE_ITERATIONS',
        '1',
    )
    with mp.workdps(60):
        result = (
            remez._stationary_bosonic_boundary_sign_homotopy(
                [mp.mpf('0'), mp.mpf('2')],
                [mp.mpf('1'), mp.mpf('1')],
                references,
                mp.mpf('1e-20'),
            )
        )

    assert profiles[0][0] < 0
    assert profiles[1][0] == profiles[0][0] / 2
    assert all(
        mp.almosteq(
            updated,
            min(
                mp.mpf('1'),
                original * 3,
                original + mp.mpf('0.2'),
            ),
        )
        for original, updated in zip(
            profiles[0][1:],
            profiles[1][1:],
        )
    )
    assert any(profile[0] == 0 for profile in profiles)
    assert profiles[-1] == [mp.mpf('1')] * 4
    assert mp.almosteq(
        tolerances[0],
        mp.mpf('1e-2'),
    )
    assert mp.almosteq(
        tolerances[-1],
        mp.mpf('1e-20'),
    )
    assert iteration_limits[:-1] == [1] * (
        len(iteration_limits) - 1
    )
    assert iteration_limits[-1] == 120
    for previous, current in zip(
        profiles,
        profiles[1:],
    ):
        assert current[0] >= previous[0]
        assert all(
            new >= old
            for old, new in zip(
                previous[1:],
                current[1:],
            )
        )
    assert result.references == references


def test_bosonic_endpoint_sign_homotopy_flips_only_cutoff(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf('0'),
        mp.mpf('1'),
        mp.mpf('2'),
        mp.mpf('3'),
    ]
    residual_by_reference = dict(
        zip(
            references,
            (
                mp.mpf('1'),
                mp.mpf('-0.5'),
                mp.mpf('0.25'),
                mp.mpf('0.1'),
            ),
        )
    )
    profiles = []

    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: (
            residual_by_reference[x]
        ),
    )
    monkeypatch.setattr(
        remez,
        '_residual_derivative',
        lambda *args: mp.mpf('0'),
    )

    def fake_stationary(
        family,
        nodes,
        weights,
        locations,
        tolerance,
        **kwargs,
    ):
        del family, tolerance
        assert kwargs['allow_signed_error_scales']
        assert kwargs['log_positive_parameters']
        profile = list(kwargs['error_scales'])
        profiles.append(profile)
        return remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1'),
            references=list(locations),
            signs=[1, -1, 1, -1],
        )

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )
    with mp.workdps(60):
        result = (
            remez._stationary_bosonic_endpoint_sign_homotopy(
                [mp.mpf('0'), mp.mpf('2')],
                [mp.mpf('1'), mp.mpf('1')],
                references,
                mp.mpf('1e-20'),
            )
        )

    assert profiles[0][-1] < 0
    assert profiles[1][-1] == profiles[0][-1] / 2
    assert any(profile[-1] == 0 for profile in profiles)
    assert profiles[-1] == [mp.mpf('1')] * 4
    for previous, current in zip(
        profiles,
        profiles[1:],
    ):
        assert current[-1] >= previous[-1]
        assert all(
            new >= old
            for old, new in zip(
                previous[:-1],
                current[:-1],
            )
        )
    assert result.references == references


def test_bosonic_cutoff_profile_homotopy_opens_extremum_pair(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf(index)
        for index in range(6)
    ]
    residual_by_reference = dict(
        zip(
            references,
            (
                mp.mpf('1'),
                mp.mpf('-0.5'),
                mp.mpf('0.25'),
                mp.mpf('0.1'),
                mp.mpf('-0.05'),
                mp.mpf('-0.025'),
            ),
        )
    )
    profiles = []
    tolerances = []

    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: (
            residual_by_reference[x]
        ),
    )
    monkeypatch.setattr(
        remez,
        '_residual_derivative',
        lambda *args: mp.mpf('0'),
    )

    def fake_stationary(
        family,
        nodes,
        weights,
        locations,
        tolerance,
        **kwargs,
    ):
        del family
        profile = list(kwargs['error_scales'])
        profiles.append(profile)
        tolerances.append(tolerance)
        return remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1'),
            references=list(locations),
            signs=[1, -1, 1, -1, 1, -1],
        )

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )
    with mp.workdps(60):
        aligned, conflicts = (
            remez._ia1_signed_profile_conflicts(
                list(residual_by_reference.values()),
            )
        )
        result = (
            remez._stationary_bosonic_cutoff_profile_homotopy(
                [
                    mp.mpf('0'),
                    mp.mpf('2'),
                    mp.mpf('4'),
                ],
                [mp.mpf('1')] * 3,
                references,
                mp.mpf('1'),
                conflict_indices=conflicts,
            )
        )

    assert all(aligned[index] < 0 for index in conflicts)
    assert conflicts == (3, 4)
    assert all(profiles[0][index] < 0 for index in conflicts)
    assert all(
        any(
            profile[index] == 0
            for profile in profiles
        )
        for index in conflicts
    )
    assert profiles[-1] == [mp.mpf('1')] * 6
    assert mp.almosteq(
        tolerances[0],
        mp.mpf('1e-2'),
    )
    assert tolerances[-1] == mp.mpf('1')
    assert result.references == references


def test_time_cutoff_profile_homotopy_opens_extremum_pair(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf(index)
        for index in range(5)
    ]
    residuals = (
        mp.mpf('1'),
        mp.mpf('-0.5'),
        mp.mpf('-0.25'),
        mp.mpf('0.1'),
        mp.mpf('0.05'),
    )
    residual_by_reference = dict(
        zip(references, residuals)
    )
    families = []
    profiles = []

    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: (
            residual_by_reference[x]
        ),
    )
    monkeypatch.setattr(
        remez,
        '_residual_derivative',
        lambda *args: mp.mpf('0'),
    )

    def fake_stationary(
        family,
        nodes,
        weights,
        locations,
        tolerance,
        **kwargs,
    ):
        del tolerance
        families.append(family)
        profiles.append(
            list(kwargs['error_scales'])
        )
        return remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1'),
            references=list(locations),
            signs=[1, -1, 1, -1, 1],
        )

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )
    with mp.workdps(60):
        _, conflicts = (
            remez._ia1_signed_profile_conflicts(
                residuals,
            )
        )
        result = (
            remez._stationary_time_cutoff_profile_homotopy(
                [mp.mpf('0.1'), mp.mpf('0.3')],
                [mp.mpf('0.5'), mp.mpf('0.5')],
                references,
                mp.mpf('1e-20'),
                conflict_indices=conflicts,
            )
        )

    assert conflicts == (2, 3)
    assert all(
        profiles[0][index] < 0
        for index in conflicts
    )
    assert profiles[-1] == [mp.mpf('1')] * 5
    assert set(families) == {IA1_TIME}
    assert result.references == references


def test_tail_cutoff_contraction_preserves_in_range_extrema():
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    previous = SimpleNamespace(
        x_max='10',
        extrema=('0', '2', '4', '6', '8', '10'),
    )
    with mp.workdps(60):
        contracted = (
            remez._tail_contracted_cutoff_references(
                previous,
                mp.mpf('7'),
            )
        )

    assert contracted[:4] == [
        mp.mpf('0'),
        mp.mpf('2'),
        mp.mpf('4'),
        mp.mpf('6'),
    ]
    assert contracted[-1] == mp.mpf('7')
    assert all(
        left < right
        for left, right in zip(
            contracted,
            contracted[1:],
        )
    )


def test_near_complete_extrema_retries_a_denser_mesh(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    multipliers = []

    def fake_extrema(
        family,
        nodes,
        weights,
        x_max,
        expected,
        *,
        multiplier=1,
        root_digits=None,
    ):
        del (
            family,
            nodes,
            weights,
            x_max,
            root_digits,
        )
        multipliers.append(multiplier)
        count = (
            expected
            if multiplier == 4
            else expected - 1
        )
        return [
            (
                mp.mpf(index),
                mp.mpf(1 if index % 2 == 0 else -1),
            )
            for index in range(count)
        ]

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        fake_extrema,
    )
    extrema = remez._near_complete_extrema(
        IA1_TIME,
        [mp.mpf('0.1')],
        [mp.mpf('1')],
        mp.mpf('10'),
        5,
    )

    assert multipliers == [1, 4]
    assert len(extrema) == 5


def test_bosonic_boundary_sign_homotopy_keeps_improving_profile_step(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf('0'),
        mp.mpf('1'),
        mp.mpf('2'),
        mp.mpf('3'),
    ]
    residual_by_reference = dict(
        zip(
            references,
            (
                mp.mpf('-1'),
                mp.mpf('-0.5'),
                mp.mpf('0.25'),
                mp.mpf('-0.1'),
            ),
        )
    )
    profiles = []

    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: (
            residual_by_reference[x]
        ),
    )
    monkeypatch.setattr(
        remez,
        '_residual_derivative',
        lambda *args: mp.mpf('0'),
    )

    def fake_stationary(
        family,
        nodes,
        weights,
        locations,
        tolerance,
        **kwargs,
    ):
        del family, tolerance
        profile = list(kwargs['error_scales'])
        profiles.append(profile)
        result = remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1'),
            references=list(locations),
            signs=[1, -1, 1, -1],
        )
        if len(profiles) == 1:
            next_profile = [
                profile[0] / 2,
                *[
                    min(
                        mp.mpf('1'),
                        value * mp.mpf('1.5'),
                        value + mp.mpf('0.05'),
                    )
                    for value in profile[1:]
                ],
            ]
            for index, (
                location,
                scale,
            ) in enumerate(
                zip(
                    references,
                    next_profile,
                )
            ):
                residual_by_reference[location] = (
                    (1 if index % 2 == 0 else -1)
                    * scale
                )
        elif len(profiles) == 2:
            raise remez._AttemptFailure(
                'synthetic stationary stagnation',
                result,
            )
        return result

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )

    result = (
        remez._stationary_bosonic_boundary_sign_homotopy(
            [mp.mpf('0'), mp.mpf('2')],
            [mp.mpf('1'), mp.mpf('1')],
            references,
            mp.mpf('1e-20'),
        )
    )

    assert profiles[2][0] == profiles[1][0] / 2
    assert profiles[-1] == [mp.mpf('1')] * 4
    assert result.references == references


def test_bosonic_boundary_sign_homotopy_hands_full_alternant_to_remez(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf('0'),
        mp.mpf('1'),
        mp.mpf('2'),
        mp.mpf('3'),
    ]
    residual_by_reference = dict(
        zip(
            references,
            (
                mp.mpf('-1'),
                mp.mpf('-0.5'),
                mp.mpf('0.25'),
                mp.mpf('-0.1'),
            ),
        )
    )
    profiles = []

    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: (
            residual_by_reference[x]
        ),
    )
    monkeypatch.setattr(
        remez,
        '_residual_derivative',
        lambda *args: mp.mpf('0'),
    )

    def fake_stationary(
        family,
        nodes,
        weights,
        locations,
        tolerance,
        **kwargs,
    ):
        del family, tolerance
        profile = list(kwargs['error_scales'])
        profiles.append(profile)
        result = remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1'),
            references=list(locations),
            signs=[1, -1, 1, -1],
            newton_iterations=1,
        )
        if all(value == 1 for value in profile):
            raise remez._AttemptFailure(
                'synthetic full-profile stagnation',
                result,
            )
        return result

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )
    monkeypatch.setattr(
        remez,
        '_all_extrema',
        lambda *args, **kwargs: [
            (
                location,
                (
                    mp.mpf('0.1')
                    if index % 2 == 0
                    else mp.mpf('-0.1')
                ),
            )
            for index, location in enumerate(references)
        ],
    )
    monkeypatch.setattr(
        remez,
        '_alternating_candidates',
        lambda extrema, expected: list(extrema),
    )

    result = (
        remez._stationary_bosonic_boundary_sign_homotopy(
            [mp.mpf('0'), mp.mpf('2')],
            [mp.mpf('1'), mp.mpf('1')],
            references,
            mp.mpf('1e-20'),
        )
    )

    assert profiles[-1] == [mp.mpf('1')] * 4
    assert result.references == references
    assert result.signs == [1, -1, 1, -1]
    assert result.error == mp.mpf('0.1')


def test_signed_profile_backtracks_incomplete_first_full_step(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf(index)
        for index in range(4)
    ]
    residual_by_reference = dict(
        zip(
            references,
            (
                mp.mpf('-1'),
                mp.mpf('-0.5'),
                mp.mpf('0.25'),
                mp.mpf('-0.1'),
            ),
        )
    )
    profiles = []
    full_attempts = 0

    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: (
            residual_by_reference[x]
        ),
    )
    monkeypatch.setattr(
        remez,
        '_residual_derivative',
        lambda *args: mp.mpf('0'),
    )

    def fake_stationary(
        family,
        nodes,
        weights,
        locations,
        tolerance,
        **kwargs,
    ):
        nonlocal full_attempts
        del family, tolerance
        profile = list(kwargs['error_scales'])
        profiles.append(profile)
        iterate = remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1'),
            references=list(locations),
            signs=[1, -1, 1, -1],
        )
        if all(value == 1 for value in profile):
            full_attempts += 1
            raise remez._AttemptFailure(
                'synthetic incomplete full profile',
                iterate,
            )
        return iterate

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )

    def fake_extrema(*args, **kwargs):
        count = (
            len(references)
            if full_attempts >= 2
            else len(references) - 1
        )
        return [
            (
                location,
                mp.mpf(
                    1 if index % 2 == 0 else -1
                ),
            )
            for index, location in enumerate(
                references[:count],
            )
        ]

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        fake_extrema,
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_BOSONIC_BOUNDARY_SIGN_SCALE',
        '0.2',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_SIGNED_PROFILE_REGULAR_GROWTH',
        '3',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_SIGNED_PROFILE_REGULAR_INCREMENT',
        '1',
    )

    result = (
        remez._stationary_bosonic_boundary_sign_homotopy(
            [mp.mpf('0'), mp.mpf('2')],
            [mp.mpf('1'), mp.mpf('1')],
            references,
            mp.mpf('1e-20'),
        )
    )

    first_full = next(
        index
        for index, profile in enumerate(profiles)
        if all(value == 1 for value in profile)
    )
    assert any(
        0 < value < 1
        for value in profiles[first_full + 1]
    )
    assert full_attempts == 2
    assert result.references == references


def test_profile_overshoot_recovers_complete_alternant(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf(index)
        for index in range(4)
    ]
    profiles = []

    def fake_stationary(
        family,
        nodes,
        weights,
        locations,
        tolerance,
        **kwargs,
    ):
        del family, tolerance
        profiles.append(
            list(kwargs['error_scales']),
        )
        return remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1'),
            references=list(locations),
            signs=[1, -1, 1, -1],
            newton_iterations=1,
        )

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )

    def fake_extrema(*args, **kwargs):
        count = (
            len(references)
            if profiles[-1][0] <= 1 / mp.mpf('1.2')
            else len(references) - 1
        )
        return [
            (
                location,
                mp.mpf(
                    1 if index % 2 == 0 else -1
                ),
            )
            for index, location in enumerate(
                references[:count],
            )
        ]

    monkeypatch.setattr(
        remez,
        '_near_complete_extrema',
        fake_extrema,
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_PROFILE_OVERSHOOT',
        '1',
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_PROFILE_OVERSHOOT_FACTORS',
        '1.05,1.2',
    )

    result = (
        remez._stationary_ia1_profile_overshoot(
            remez.IA1_BOSONIC_FREQUENCY,
            [mp.mpf('0'), mp.mpf('2')],
            [mp.mpf('1'), mp.mpf('1')],
            references,
            mp.mpf('1e-20'),
            profile_indices=(1,),
            max_iterations=5,
        )
    )

    assert result is not None
    assert [profile[0] for profile in profiles] == [
        1 / mp.mpf('1.05'),
        1 / mp.mpf('1.2'),
    ]
    assert all(
        profile[1] == 1
        for profile in profiles
    )
    assert result.references == references
    assert result.newton_iterations == 2


def test_unmatched_reference_indices_preserve_order():
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf(value)
        for value in (0, 1, 2, 4, 8)
    ]
    extrema = [
        (references[index], mp.mpf('1'))
        for index in (0, 1, 3, 4)
    ]
    assert remez._unmatched_reference_indices(
        references,
        extrema,
    ) == (2,)


def test_signed_error_scales_require_internal_opt_in():
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    arguments = (
        remez.IA1_BOSONIC_FREQUENCY,
        [mp.mpf('0'), mp.mpf('2')],
        [mp.mpf('1'), mp.mpf('1')],
        [
            mp.mpf('0'),
            mp.mpf('1'),
            mp.mpf('2'),
            mp.mpf('3'),
        ],
        mp.mpf('1e6'),
    )
    profile = [
        mp.mpf('-1'),
        mp.mpf('1'),
        mp.mpf('1'),
        mp.mpf('1'),
    ]
    with pytest.raises(ValueError, match=r'\(0, 1\]'):
        remez._stationary_ia1_bootstrap(
            *arguments,
            error_scales=profile,
        )
    result = remez._stationary_ia1_bootstrap(
        *arguments,
        error_scales=profile,
        allow_signed_error_scales=True,
    )
    assert result.signs[0] == result.signs[1]


def test_variable_projection_recovers_fixed_reference_system(
    grid_set,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    quadrature = grid_set.time
    with mp.workdps(80):
        nodes = [
            mp.mpf(value) * mp.mpf('1.0001')
            for value in quadrature.nodes
        ]
        weights = [
            mp.mpf(value)
            for value in quadrature.weights
        ]
        references = [
            mp.mpf(value)
            for value in quadrature.extrema
        ]
        residuals = [
            remez._residual(
                quadrature.family,
                location,
                nodes,
                weights,
            )
            for location in references
        ]
        signs = [
            1 if value > 0 else -1
            for value in residuals
        ]
        iterate = remez._Iterate(
            nodes=nodes,
            weights=weights,
            error=mp.fsum(
                abs(value)
                for value in residuals
            )
            / len(residuals),
            references=references,
            signs=signs,
        )
        result = (
            remez._variable_projection_fixed_references(
                quadrature.family,
                iterate,
                mp.mpf('1e-45'),
                max_iterations=20,
            )
        )
        merit = max(
            abs(
                remez._residual(
                    quadrature.family,
                    location,
                    result.nodes,
                    result.weights,
                )
                - sign * result.error
            )
            for location, sign in zip(
                references,
                result.signs,
            )
        )
        assert merit < mp.mpf('1e-45')
        assert all(
            value > 0
            for value in result.weights
        )


def test_variable_projection_candidate_screening_policy(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    objective = mp.mpf('1e-20')
    assert remez._variable_projection_candidate_is_decisive(
        'newton',
        mp.mpf('0.5'),
        objective * mp.mpf('0.99'),
        objective,
    )
    assert not remez._variable_projection_candidate_is_decisive(
        'newton',
        mp.mpf('1e-6'),
        objective * mp.mpf('0.999999'),
        objective,
    )
    assert remez._variable_projection_candidate_is_decisive(
        'lm--7',
        mp.mpf('1'),
        objective * mp.mpf('0.5'),
        objective,
    )
    assert remez._variable_projection_candidate_is_microscopic(
        mp.mpf('1e-6'),
        objective * mp.mpf('0.999999'),
        objective,
    )
    assert not remez._variable_projection_candidate_is_microscopic(
        mp.mpf('1e-6'),
        objective * mp.mpf('0.5'),
        objective,
    )
    monkeypatch.delenv(
        'FCDMFT_MINIMAX_VARIABLE_PROJECTION_MIN_IMPROVEMENT',
        raising=False,
    )
    monkeypatch.delenv(
        'FCDMFT_MINIMAX_VARIABLE_PROJECTION_STALL_ITERATIONS',
        raising=False,
    )
    assert remez._variable_projection_candidate_is_weak(
        objective * mp.mpf('0.995'),
        objective,
    )
    assert not remez._variable_projection_candidate_is_weak(
        objective * mp.mpf('0.5'),
        objective,
    )
    assert remez._variable_projection_stall_limit() == 2
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_VARIABLE_PROJECTION_STALL_ITERATIONS',
        '3',
    )
    assert remez._variable_projection_stall_limit() == 3
    assert remez._precision_restart_relative_spread(
        'ia1_time',
        24,
    ) == mp.mpf('2e-2')
    assert remez._precision_restart_relative_spread(
        'ia1_time',
        23,
    ) == mp.mpf('1e-2')
    assert remez._precision_restart_relative_spread(
        'ia1_bosonic_frequency',
        27,
    ) == mp.mpf('2e-2')
    assert remez._AttemptFailure(
        'ordinary failure',
    ).allow_joint_fallback
    assert not remez._AttemptFailure(
        'constraint-limited failure',
        allow_joint_fallback=False,
    ).allow_joint_fallback
    monkeypatch.delenv(
        'FCDMFT_MINIMAX_VARIABLE_PROJECTION',
        raising=False,
    )
    monkeypatch.delenv(
        'FCDMFT_MINIMAX_STATIONARY_STALL_ITERATIONS',
        raising=False,
    )
    assert remez._variable_projection_requested()
    assert remez._stationary_stall_limit(15) == 2
    assert remez._stationary_stall_limit(14) == 5
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_VARIABLE_PROJECTION',
        '0',
    )
    assert not remez._variable_projection_requested()
    assert remez._stationary_stall_limit(15) == 5
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_STATIONARY_STALL_ITERATIONS',
        '3',
    )
    assert remez._stationary_stall_limit(15) == 3


def test_certified_fermi_alternant_recovers_interpolation_cache(
    grid_set,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    quadrature = grid_set.fermionic_frequency
    with mp.workdps(70):
        key = (
            quadrature.order,
            mp.nstr(
                mp.mpf(quadrature.x_max),
                n=mp.mp.dps,
            ),
            mp.mp.dps,
        )
        remez._FERMI_INTERPOLATION_CACHE.pop(
            key,
            None,
        )
        assert (
            remez._cache_fermi_interpolation_from_quadrature(
                quadrature,
            )
        )
        interpolation = [
            mp.mpf(value)
            for value in (
                remez._FERMI_INTERPOLATION_CACHE[
                    key
                ]
            )
        ]
        assert len(interpolation) == 2 * quadrature.order
        assert all(
            0 < value < 1
            for value in interpolation
        )
        assert all(
            right > left
            for left, right in zip(
                interpolation,
                interpolation[1:],
            )
        )

        nodes = [
            mp.mpf(value)
            for value in quadrature.nodes
        ]
        weights = [
            mp.mpf(value)
            for value in quadrature.weights
        ]
        cutoff = mp.mpf(quadrature.x_max)
        residuals = [
            abs(
                remez._residual(
                    F_FREQUENCY,
                    cutoff * mp.sqrt(value),
                    nodes,
                    weights,
                )
            )
            for value in interpolation
        ]
        assert max(residuals) < mp.mpf('1e-55')


def test_bosonic_supplied_alternant_uses_early_stationary(
    grid_set,
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    quadrature = grid_set.bosonic_frequency
    original = remez._stationary_ia1_bootstrap
    calls = []

    def recording_stationary(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        recording_stationary,
    )
    with mp.workdps(70):
        remez._remez_attempt(
            quadrature.family,
            quadrature.order,
            mp.mpf(quadrature.x_max),
            [
                mp.mpf(value)
                for value in quadrature.nodes
            ],
            [
                mp.mpf(value)
                for value in quadrature.weights
            ],
            mp.mpf(quadrature.x_max),
            mp.mpf('1e-30'),
            [
                mp.mpf(value)
                for value in quadrature.extrema
            ],
        )
    assert calls
    assert calls[0] == IA1_BOSONIC_FREQUENCY


def test_supplied_stationary_weights_survive_worse_linear_fit(
    grid_set,
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    quadrature = grid_set.bosonic_frequency
    supplied_weights = [
        mp.mpf(value)
        for value in quadrature.weights
    ]
    captured = {}

    def poor_linear_fit(
        family,
        references,
        signs,
        nodes,
        initial_weights,
    ):
        del (
            family,
            references,
            nodes,
            initial_weights,
        )
        return (
            [mp.mpf('2'), mp.mpf('2')],
            mp.mpf('0.1'),
            list(signs),
        )

    def capture_stationary(
        family,
        nodes,
        weights,
        references,
        tolerance,
        max_iterations,
    ):
        del (
            family,
            nodes,
            references,
            tolerance,
            max_iterations,
        )
        captured['weights'] = list(weights)
        raise RuntimeError('captured')

    monkeypatch.setattr(
        remez,
        '_linear_alternating_start',
        poor_linear_fit,
    )
    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        capture_stationary,
    )
    with mp.workdps(70), pytest.raises(
        RuntimeError,
        match='captured',
    ):
        remez._remez_attempt(
            quadrature.family,
            quadrature.order,
            mp.mpf(quadrature.x_max),
            [
                mp.mpf(value)
                for value in quadrature.nodes
            ],
            supplied_weights,
            mp.mpf(quadrature.x_max),
            mp.mpf('1e-30'),
            [
                mp.mpf(value)
                for value in quadrature.extrema
            ],
        )
    assert captured['weights'] == supplied_weights


def test_stationary_bootstrap_retains_better_supplied_weights(
    grid_set,
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    quadrature = grid_set.bosonic_frequency
    supplied_weights = [
        mp.mpf(value)
        for value in quadrature.weights
    ]

    def poor_linear_fit(
        family,
        references,
        signs,
        nodes,
        initial_weights,
    ):
        del (
            family,
            references,
            nodes,
            initial_weights,
        )
        return (
            [mp.mpf('2'), mp.mpf('2')],
            mp.mpf('0.1'),
            list(signs),
        )

    monkeypatch.setattr(
        remez,
        '_linear_alternating_start',
        poor_linear_fit,
    )
    with mp.workdps(70), pytest.raises(
        remez._AttemptFailure,
    ) as failure:
        remez._stationary_ia1_bootstrap(
            quadrature.family,
            [
                mp.mpf(value)
                for value in quadrature.nodes
            ],
            supplied_weights,
            [
                mp.mpf(value)
                for value in quadrature.extrema
            ],
            mp.mpf('1e-30'),
            max_iterations=0,
        )
    assert failure.value.iterate is not None
    assert (
        failure.value.iterate.weights
        == supplied_weights
    )


def test_high_accuracy_time_split_prioritizes_error_scaled_node():
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    lower = SimpleNamespace(
        nodes=('0.1', '0.3'),
        weights=('0.5', '0.5'),
        extrema=('0', '1', '2', '5', '10'),
        worst_case_error='1e-30',
    )
    with mp.workdps(60):
        starts = remez._split_lower_order_seeds(
            IA1_TIME,
            3,
            lower,
        )
    assert starts
    first_name = starts[0][2]
    assert first_name.startswith('node-split:0:')
    assert mp.mpf(
        first_name.rsplit(':', 1)[1],
    ) < mp.mpf('1e-10')


@pytest.mark.parametrize(
    'value',
    ['0', '1.0001', 'nan'],
)
def test_invalid_internal_nonlinear_tolerance_fraction(
    grid_set,
    monkeypatch,
    value,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    quadrature = grid_set.bosonic_frequency
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_NONLINEAR_TOLERANCE_FRACTION',
        value,
    )
    with mp.workdps(70), pytest.raises(
        ValueError,
        match='NONLINEAR_TOLERANCE_FRACTION',
    ):
        remez._remez_attempt(
            quadrature.family,
            quadrature.order,
            mp.mpf(quadrature.x_max),
            [
                mp.mpf(item)
                for item in quadrature.nodes
            ],
            [
                mp.mpf(item)
                for item in quadrature.weights
            ],
            mp.mpf(quadrature.x_max),
            mp.mpf('1e-30'),
            [
                mp.mpf(item)
                for item in quadrature.extrema
            ],
        )


def test_bosonic_cutoff_bifurcation_opens_outer_lobe(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    baseline_outer_node = mp.mpf('5')

    def fake_extrema(
        family,
        nodes,
        weights,
        x_max,
        expected,
        multiplier=1,
        root_digits=None,
    ):
        del (
            family,
            weights,
            x_max,
            expected,
            multiplier,
            root_digits,
        )
        marker = (
            mp.mpf('2e-20')
            if nodes[-1] > baseline_outer_node
            else mp.mpf('1e-20')
        )
        return [
            (mp.mpf('0'), marker),
            (mp.mpf('2'), -marker),
            (mp.mpf('5'), marker),
            (mp.mpf('10'), -marker),
        ]

    def fake_alternants(extrema, expected):
        if abs(extrema[0][1]) > mp.mpf('1.5e-20'):
            return list(extrema)
        return list(extrema[: expected - 2])

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        fake_extrema,
    )
    monkeypatch.setattr(
        remez,
        '_alternating_candidates',
        fake_alternants,
    )
    with mp.workdps(60):
        starts = (
            remez._bosonic_cutoff_bifurcation_starts(
                [mp.mpf('0'), baseline_outer_node],
                [mp.mpf('1'), mp.mpf('1')],
                mp.mpf('10'),
                'test-cutoff',
            )
        )
    assert len(starts) == 1
    nodes, weights, name, references = starts[0]
    assert nodes[-1] > baseline_outer_node
    assert weights == [mp.mpf('1'), mp.mpf('1')]
    assert name == 'test-cutoff-outer-node-split'
    assert references == [
        mp.mpf('0'),
        mp.mpf('2'),
        mp.mpf('5'),
        mp.mpf('10'),
    ]


def test_time_cutoff_bifurcation_opens_endpoint_lobe(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    baseline_weight = mp.mpf('1')

    def fake_extrema(
        family,
        nodes,
        weights,
        x_max,
        expected,
        multiplier=1,
        root_digits=None,
    ):
        del (
            family,
            nodes,
            x_max,
            expected,
            multiplier,
            root_digits,
        )
        marker = mp.mpf('1e-8')
        endpoint = (
            marker
            if weights[0] < baseline_weight
            else -marker
        )
        return [
            (mp.mpf('0'), marker),
            (mp.mpf('5'), -marker),
            (mp.mpf('10'), endpoint),
        ]

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        fake_extrema,
    )
    with mp.workdps(60):
        starts = remez._time_cutoff_bifurcation_starts(
            [mp.mpf('0.1')],
            [baseline_weight],
            mp.mpf('10'),
            'test-cutoff',
        )
    assert len(starts) == 1
    nodes, weights, name, references = starts[0]
    assert float(nodes[0]) == pytest.approx(
        0.1,
        rel=0.0,
        abs=1.0e-16,
    )
    assert weights[0] < baseline_weight
    assert name == (
        'test-cutoff-endpoint-weight-0-split'
    )
    assert references == [
        mp.mpf('0'),
        mp.mpf('5'),
        mp.mpf('10'),
    ]


def test_bosonic_cutoff_bifurcation_retains_near_complete_lobe(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    baseline_outer_node = mp.mpf('5')

    def fake_extrema(
        family,
        nodes,
        weights,
        x_max,
        expected,
        multiplier=1,
        root_digits=None,
    ):
        del (
            family,
            weights,
            x_max,
            expected,
            multiplier,
            root_digits,
        )
        marker = (
            mp.mpf('2e-20')
            if nodes[-1] > baseline_outer_node
            else mp.mpf('1e-20')
        )
        return [
            (mp.mpf('0'), marker),
            (mp.mpf('2'), -marker),
            (mp.mpf('5'), marker),
            (mp.mpf('10'), marker),
        ]

    def fake_alternants(extrema, expected):
        del expected
        count = (
            3
            if abs(extrema[0][1])
            > mp.mpf('1.5e-20')
            else 2
        )
        return list(extrema[:count])

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        fake_extrema,
    )
    monkeypatch.setattr(
        remez,
        '_alternating_candidates',
        fake_alternants,
    )
    with mp.workdps(60):
        starts = (
            remez._bosonic_cutoff_bifurcation_starts(
                [mp.mpf('0'), baseline_outer_node],
                [mp.mpf('1'), mp.mpf('1')],
                mp.mpf('10'),
                'test-cutoff',
            )
        )
    assert len(starts) == 1
    nodes, weights, name, references = starts[0]
    assert nodes[-1] > baseline_outer_node
    assert weights == [mp.mpf('1'), mp.mpf('1')]
    assert name == (
        'test-cutoff-outer-node-near-split'
    )
    assert references == [
        mp.mpf('0'),
        mp.mpf('2'),
        mp.mpf('5'),
        mp.mpf('10'),
    ]


def test_bosonic_cutoff_bifurcation_retains_near_complete_baseline(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    def fake_extrema(
        family,
        nodes,
        weights,
        x_max,
        expected,
        multiplier=1,
        root_digits=None,
    ):
        del (
            family,
            nodes,
            weights,
            x_max,
            expected,
            multiplier,
            root_digits,
        )
        marker = mp.mpf('1e-20')
        return [
            (mp.mpf('0'), marker),
            (mp.mpf('2'), -marker),
            (mp.mpf('5'), marker),
            (mp.mpf('10'), marker),
        ]

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        fake_extrema,
    )
    monkeypatch.setattr(
        remez,
        '_alternating_candidates',
        lambda extrema, expected: list(
            extrema[: expected - 1]
        ),
    )
    with mp.workdps(60):
        starts = (
            remez._bosonic_cutoff_bifurcation_starts(
                [mp.mpf('0'), mp.mpf('5')],
                [mp.mpf('1'), mp.mpf('1')],
                mp.mpf('10'),
                'test-cutoff',
            )
        )
    assert len(starts) == 1
    nodes, weights, name, references = starts[0]
    assert nodes == [mp.mpf('0'), mp.mpf('5')]
    assert weights == [mp.mpf('1'), mp.mpf('1')]
    assert name == (
        'test-cutoff-outer-baseline-near-split'
    )
    assert references == [
        mp.mpf('0'),
        mp.mpf('2'),
        mp.mpf('5'),
        mp.mpf('10'),
    ]


def test_bosonic_boundary_weight_restores_origin_lobe(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    first_residual = mp.mpf('3e-18')
    zero_node_term = mp.mpf('0.125')
    original_weights = [
        mp.mpf('1'),
        mp.mpf('0.5'),
    ]
    monkeypatch.setattr(
        remez,
        '_all_extrema',
        lambda *args, **kwargs: [
            (mp.mpf('0'), mp.mpf('0')),
            (mp.mpf('2'), first_residual),
        ],
    )
    monkeypatch.setattr(
        remez,
        '_target_and_terms',
        lambda *args, **kwargs: (
            mp.mpf('0'),
            [zero_node_term, mp.mpf('0.25')],
            [],
            [],
            [],
        ),
    )

    with mp.workdps(60):
        adjusted = (
            remez._balance_bosonic_boundary_weight(
                [mp.mpf('0'), mp.mpf('5')],
                original_weights,
                mp.mpf('100'),
                4,
            )
        )

        weight_delta = (
            adjusted[0] - original_weights[0]
        )
        boundary_residual = -weight_delta / 4
        adjusted_first_residual = (
            first_residual
            - weight_delta * zero_node_term
        )
        assert original_weights[0] == 1
        assert mp.almosteq(
            boundary_residual,
            -adjusted_first_residual,
            rel_eps=mp.mpf('1e-50'),
        )
        assert abs(boundary_residual) > 0


def test_bosonic_balanced_bifurcation_searches_interior_poles(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    baseline_interior_node = mp.mpf('2')

    def fake_extrema(
        family,
        nodes,
        weights,
        x_max,
        expected,
        multiplier=1,
        root_digits=None,
    ):
        del (
            family,
            weights,
            x_max,
            multiplier,
            root_digits,
        )
        marker = (
            mp.mpf('2')
            if nodes[1] != baseline_interior_node
            else mp.mpf('1')
        )
        return [
            (
                mp.mpf(index),
                marker * (-1) ** index,
            )
            for index in range(expected)
        ]

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        fake_extrema,
    )
    monkeypatch.setattr(
        remez,
        '_alternating_candidates',
        lambda extrema, expected: (
            list(extrema)
            if abs(extrema[0][1]) > 1
            else list(extrema[: expected - 1])
        ),
    )
    monkeypatch.setattr(
        remez,
        '_bosonic_zero_weight_alternating_start',
        lambda *args: None,
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_DISABLE_BOSONIC_BOUNDARY_SIGN_HOMOTOPY',
        '1',
    )

    with mp.workdps(60):
        starts, best_count = (
            remez._bosonic_balanced_bifurcation_starts(
                [
                    mp.mpf('0'),
                    baseline_interior_node,
                    mp.mpf('5'),
                ],
                [
                    mp.mpf('1'),
                    mp.mpf('0.5'),
                    mp.mpf('0.25'),
                ],
                mp.mpf('100'),
                mp.mpf('1e-12'),
                6,
            )
        )

    assert best_count == 6
    assert len(starts) == 2
    assert all(
        'node-1-split' in start[2]
        for start in starts
    )
    assert all(
        start[0][1] != baseline_interior_node
        for start in starts
    )


def test_bosonic_balanced_bifurcation_mirrors_origin_lobe(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    def fake_extrema(
        family,
        nodes,
        weights,
        x_max,
        expected,
        multiplier=1,
        root_digits=None,
    ):
        del (
            family,
            nodes,
            x_max,
            multiplier,
            root_digits,
        )
        count = (
            expected
            if weights[0] < 1
            else expected - 1
        )
        return [
            (
                mp.mpf(index),
                mp.mpf((-1) ** index),
            )
            for index in range(count)
        ]

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        fake_extrema,
    )

    with mp.workdps(60):
        starts, best_count = (
            remez._bosonic_balanced_bifurcation_starts(
                [
                    mp.mpf('0'),
                    mp.mpf('2'),
                    mp.mpf('5'),
                ],
                [
                    mp.mpf('1.000001'),
                    mp.mpf('0.5'),
                    mp.mpf('0.25'),
                ],
                mp.mpf('100'),
                mp.mpf('1e-12'),
                6,
            )
        )

    assert best_count == 6
    assert len(starts) == 1
    assert float(starts[0][1][0]) == pytest.approx(
        0.999999,
        rel=0.0,
        abs=1.0e-15,
    )
    assert starts[0][2] == (
        'derivative-boundary-mirror-split'
    )
    assert starts[0][3] == [
        mp.mpf(index)
        for index in range(6)
    ]


def test_bosonic_zero_weight_opens_alternating_references(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    intercepts = {
        mp.mpf('0'): mp.mpf('4'),
        mp.mpf('1'): mp.mpf('1'),
        mp.mpf('2'): mp.mpf('3'),
        mp.mpf('3'): mp.mpf('2'),
    }
    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: (
            intercepts[x] - weights[0]
        ),
    )
    monkeypatch.setattr(
        remez,
        '_target_and_terms',
        lambda family, x, nodes: (
            mp.mpf('0'),
            [mp.mpf('1'), mp.mpf('0')],
            [mp.mpf('0'), mp.mpf('0')],
            mp.mpf('0'),
            [mp.mpf('0'), mp.mpf('0')],
        ),
    )

    result = (
        remez._bosonic_zero_weight_alternating_start(
            [mp.mpf('0'), mp.mpf('2')],
            [mp.mpf('1'), mp.mpf('0.5')],
            [
                mp.mpf('0'),
                mp.mpf('1'),
                mp.mpf('2'),
                mp.mpf('3'),
            ],
        )
    )
    assert result is not None
    weights, margin = result
    assert weights[0] == mp.mpf('2.5')
    assert weights[1] == mp.mpf('0.5')
    assert margin == mp.mpf('1') / 3


def test_bosonic_zero_weight_start_precedes_perturbation_scans(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    extrema_calls = 0

    def fake_extrema(*args, **kwargs):
        nonlocal extrema_calls
        del args, kwargs
        extrema_calls += 1
        return [
            (
                mp.mpf(index),
                (-1) ** index * mp.mpf('1e-8'),
            )
            for index in range(5)
        ]

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        fake_extrema,
    )
    monkeypatch.setattr(
        remez,
        '_alternating_candidates',
        lambda extrema, expected: list(extrema),
    )
    monkeypatch.setattr(
        remez,
        '_bosonic_zero_weight_alternating_start',
        lambda nodes, weights, references: (
            [
                mp.mpf('0.75'),
                *list(weights[1:]),
            ],
            mp.mpf('0.2'),
        ),
    )

    starts, best_count = (
        remez._bosonic_balanced_bifurcation_starts(
            [
                mp.mpf('0'),
                mp.mpf('2'),
                mp.mpf('5'),
            ],
            [
                mp.mpf('1'),
                mp.mpf('0.5'),
                mp.mpf('0.25'),
            ],
            mp.mpf('100'),
            mp.mpf('1e-12'),
            6,
        )
    )

    assert extrema_calls == 1
    assert best_count == 5
    assert len(starts) == 1
    assert starts[0][1][0] == mp.mpf('0.75')
    assert starts[0][2] == (
        'derivative-balanced-near:'
        'zero-weight-alternating'
    )
    assert starts[0][3] is not None
    assert len(starts[0][3]) == 6


def test_bosonic_boundary_sign_start_precedes_perturbation_scans(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    extrema_calls = 0
    references = [
        mp.mpf(index)
        for index in range(6)
    ]
    residuals = dict(
        zip(
            references,
            (
                mp.mpf('-1'),
                mp.mpf('-0.5'),
                mp.mpf('0.25'),
                mp.mpf('-0.125'),
                mp.mpf('0.0625'),
                mp.mpf('-0.03125'),
            ),
        )
    )

    def fake_extrema(*args, **kwargs):
        nonlocal extrema_calls
        del args, kwargs
        extrema_calls += 1
        return [
            (
                location,
                residuals[location],
            )
            for location in (
                mp.mpf('0'),
                mp.mpf('2'),
                mp.mpf('3'),
                mp.mpf('4'),
                mp.mpf('5'),
            )
        ]

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        fake_extrema,
    )
    monkeypatch.setattr(
        remez,
        '_alternating_candidates',
        lambda extrema, expected: list(extrema),
    )
    monkeypatch.setattr(
        remez,
        '_split_local_reference_gap',
        lambda extrema, expected: list(references),
    )
    monkeypatch.setattr(
        remez,
        '_bosonic_zero_weight_alternating_start',
        lambda *args: None,
    )
    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: residuals[x],
    )

    starts, best_count = (
        remez._bosonic_balanced_bifurcation_starts(
            [
                mp.mpf('0'),
                mp.mpf('2'),
                mp.mpf('5'),
            ],
            [
                mp.mpf('1'),
                mp.mpf('0.5'),
                mp.mpf('0.25'),
            ],
            mp.mpf('100'),
            mp.mpf('1e-12'),
            6,
        )
    )

    assert extrema_calls == 1
    assert best_count == 5
    assert len(starts) == 1
    assert starts[0][2] == 'derivative-balanced-near'
    assert starts[0][3] == references


def test_bosonic_boundary_sign_start_can_continue_perturbation_scan(
    monkeypatch,
):
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    extrema_calls = 0
    references = [
        mp.mpf(index)
        for index in range(6)
    ]
    residuals = dict(
        zip(
            references,
            (
                mp.mpf('-1'),
                mp.mpf('-0.5'),
                mp.mpf('0.25'),
                mp.mpf('-0.125'),
                mp.mpf('0.0625'),
                mp.mpf('-0.03125'),
            ),
        )
    )

    def fake_extrema(*args, **kwargs):
        nonlocal extrema_calls
        del args, kwargs
        extrema_calls += 1
        count = 5 if extrema_calls == 1 else 6
        return [
            (
                mp.mpf(index),
                (-1) ** index * mp.mpf('1e-8'),
            )
            for index in range(count)
        ]

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        fake_extrema,
    )
    monkeypatch.setattr(
        remez,
        '_alternating_candidates',
        lambda extrema, expected: list(extrema),
    )
    monkeypatch.setattr(
        remez,
        '_split_local_reference_gap',
        lambda extrema, expected: list(references),
    )
    monkeypatch.setattr(
        remez,
        '_bosonic_zero_weight_alternating_start',
        lambda *args: None,
    )
    monkeypatch.setattr(
        remez,
        '_residual',
        lambda family, x, nodes, weights: residuals[x],
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_EXHAUSTIVE_BOSONIC_BIFURCATION',
        '1',
    )

    starts, best_count = (
        remez._bosonic_balanced_bifurcation_starts(
            [
                mp.mpf('0'),
                mp.mpf('2'),
                mp.mpf('5'),
            ],
            [
                mp.mpf('1.000001'),
                mp.mpf('0.5'),
                mp.mpf('0.25'),
            ],
            mp.mpf('100'),
            mp.mpf('1e-12'),
            6,
        )
    )

    assert extrema_calls == 2
    assert best_count == 6
    assert len(starts) == 1
    assert starts[0][2] == (
        'derivative-boundary-mirror-split'
    )


@pytest.mark.parametrize(
    'call',
    [
        lambda: ia1_norm(-1.0),
        lambda: time_basis(1.0, -0.1),
        lambda: time_basis(1.0, 0.6),
        lambda: bosonic_basis(1.0, -1.0),
        lambda: fermionic_basis(-1.0, 1.0),
        lambda: fermionic_basis(1.0, 0.0),
        lambda: generate_quadrature('unknown', 2, 10.0),
        lambda: generate_quadrature(IA1_TIME, 0, 10.0),
        lambda: generate_quadrature(IA1_TIME, 31, 10.0),
        lambda: generate_quadrature(IA1_TIME, 2, 0.0),
        lambda: generate_quadrature(IA1_TIME, 2, 1.0e6 + 1.0),
    ],
)
def test_input_validation(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize(
    'family',
    [
        IA1_TIME,
        IA1_BOSONIC_FREQUENCY,
        F_FREQUENCY,
    ],
)
def test_subunit_dimensionless_cutoff_is_certified(family):
    quadrature = generate_quadrature(
        family,
        1,
        0.5,
        dps=60,
        tol='1e-30',
    )
    assert float(quadrature.x_max) == 0.5
    assert quadrature.certificate.passed


def test_reference_grid_metadata_and_physical_scaling(grid_set):
    assert grid_set.order == 2
    assert float(grid_set.x_max) == 100.0
    assert grid_set.beta == 10.0
    assert grid_set.e_max == 10.0
    assert grid_set.time.family == IA1_TIME
    assert grid_set.bosonic_frequency.family == IA1_BOSONIC_FREQUENCY
    assert grid_set.fermionic_frequency.family == F_FREQUENCY

    assert np.array_equal(
        grid_set.tau,
        10.0 * grid_set.time.nodes_float64,
    )
    assert np.array_equal(
        grid_set.sigma,
        10.0 * grid_set.time.weights_float64,
    )
    assert np.array_equal(
        grid_set.nu,
        grid_set.bosonic_frequency.nodes_float64 / 10.0,
    )
    assert np.array_equal(
        grid_set.lambda_,
        grid_set.bosonic_frequency.weights_float64 / 10.0,
    )
    assert np.array_equal(
        grid_set.omega,
        grid_set.fermionic_frequency.nodes_float64 / 10.0,
    )
    assert np.array_equal(
        grid_set.gamma,
        grid_set.fermionic_frequency.weights_float64 / 10.0,
    )

    rescaled = FiniteTemperatureGridSet(
        time=grid_set.time,
        bosonic_frequency=grid_set.bosonic_frequency,
        fermionic_frequency=grid_set.fermionic_frequency,
        beta=5.0,
        e_max=20.0,
        x_max=grid_set.x_max,
    )
    assert np.allclose(rescaled.tau, 0.5 * grid_set.tau)
    assert np.allclose(rescaled.nu, 2.0 * grid_set.nu)


def test_versioned_cache_round_trip_and_hash(grid_set, tmp_path):
    output = tmp_path / 'grid.json'
    digest = save_grid(grid_set, output)
    assert len(digest) == 64
    loaded = load_grid(output)
    assert loaded.to_dict() == grid_set.to_dict()

    envelope = json.loads(output.read_text(encoding='utf-8'))
    envelope['payload']['data']['beta'] = '11'
    output.write_text(json.dumps(envelope), encoding='utf-8')
    with pytest.raises(ValueError, match='SHA-256'):
        load_grid(output)


def test_generate_grid_set_uses_verified_numpy_only_cache(grid_set, tmp_path):
    cutoff_hash = hashlib.sha256(b'100').hexdigest()[:12]
    members = (
        grid_set.time,
        grid_set.bosonic_frequency,
        grid_set.fermionic_frequency,
    )
    for member in members:
        path = tmp_path / (f'finite_temperature_v1_{member.family}_n2_{cutoff_hash}.json')
        save_grid(member, path)
    loaded = generate_grid_set(
        2,
        beta=10.0,
        e_max=10.0,
        cache_dir=tmp_path,
    )
    assert loaded.to_dict() == grid_set.to_dict()


def test_cached_runtime_and_transforms_do_not_import_mpmath(
    monkeypatch,
):
    original_import = builtins.__import__

    def reject_mpmath(name, *args, **kwargs):
        if name == 'mpmath' or name.startswith('mpmath.'):
            raise AssertionError(
                'cached-grid runtime imported optional mpmath'
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(
        builtins,
        '__import__',
        reject_mpmath,
    )
    loaded = load_grid(REFERENCE_GRID)
    transforms = build_transforms(loaded)
    assert transforms.sample_count > loaded.order


@pytest.mark.parametrize(
    'member',
    ['time', 'bosonic_frequency', 'fermionic_frequency'],
)
def test_reference_certificates_and_uniform_errors(grid_set, member):
    quadrature = getattr(grid_set, member)
    certificate = quadrature.certificate
    assert certificate.passed
    assert certificate.alternation
    assert certificate.positivity
    assert certificate.ordering
    assert certificate.observed_alternants >= certificate.expected_alternants
    assert certificate.float64_ok
    assert certificate.float64_max_error <= certificate.float64_limit
    assert np.all(np.diff(quadrature.nodes_float64) > 0.0)
    assert np.all(quadrature.weights_float64 > 0.0)

    x = np.expm1(np.linspace(0.0, np.log1p(float(quadrature.x_max)), 40000))
    residual = np.asarray(quadrature_residual(quadrature, x))
    reported = float(quadrature.worst_case_error)
    assert np.max(np.abs(residual)) <= reported * (1.0 + 2.0e-11) + 2.0e-15

    extrema_residual = np.asarray(quadrature_residual(quadrature, quadrature.extrema_float64))
    assert np.all(extrema_residual[:-1] * extrema_residual[1:] < 0.0)
    assert np.allclose(
        np.abs(extrema_residual),
        reported,
        rtol=2.0e-11,
        atol=2.0e-15,
    )


def test_small_reference_cases_cover_all_families(reference_grid_sets):
    for (order, cutoff), reference in reference_grid_sets.items():
        assert isinstance(reference, FiniteTemperatureGridSet)
        assert reference.order == order
        assert float(reference.x_max) == cutoff
        for quadrature in (
            reference.time,
            reference.bosonic_frequency,
            reference.fermionic_frequency,
        ):
            assert quadrature.certificate.passed
            assert quadrature.certificate.observed_alternants >= (quadrature.certificate.expected_alternants)
            x = np.expm1(
                np.linspace(
                    0.0,
                    np.log1p(cutoff),
                    12000,
                )
            )
            maximum = np.max(np.abs(quadrature_residual(quadrature, x)))
            assert maximum <= (float(quadrature.worst_case_error) * (1.0 + 3.0e-11) + 3.0e-15)


def test_normalized_objectives_have_no_factor_ambiguity(grid_set):
    x = np.array([0.0, 0.2, 1.0, 7.0, 40.0, 100.0])

    time = grid_set.time
    time_values = time_basis(x[:, None], time.nodes_float64[None, :])
    time_approximation = np.square(time_values) @ time.weights_float64
    assert np.max(np.abs(ia1_norm(x) - time_approximation)) <= float(time.worst_case_error) * (1.0 + 2.0e-12)

    bosonic = grid_set.bosonic_frequency
    bosonic_values = bosonic_basis(x[:, None], bosonic.nodes_float64[None, :])
    bosonic_approximation = np.square(bosonic_values) @ bosonic.weights_float64
    assert np.max(np.abs(ia1_norm(x) - bosonic_approximation)) <= float(bosonic.worst_case_error) * (1.0 + 2.0e-12)
    # Only the zero-frequency basis survives at x=0, fixing lambda_0 near one.
    assert ia1_norm(0.0) - bosonic.weights_float64[0] * 0.25 == pytest.approx(
        quadrature_residual(bosonic, 0.0),
        abs=2.0e-16,
    )

    fermionic = grid_set.fermionic_frequency
    fermionic_values = fermionic_basis(x[:, None], fermionic.nodes_float64[None, :])
    fermionic_approximation = fermionic_values @ fermionic.weights_float64
    assert np.max(np.abs(fermionic_target(x) - fermionic_approximation)) <= float(fermionic.worst_case_error) * (
        1.0 + 2.0e-12
    )


def test_exact_matsubara_identities():
    mp = pytest.importorskip('mpmath')
    with mp.workdps(50):
        for value in ('0.1', '1', '10'):
            x = mp.mpf(value)
            q_f = mp.tanh(x / 2) / 2
            matsubara_f = 2 * mp.nsum(
                lambda index: x / (x * x + ((2 * index + 1) * mp.pi) ** 2),
                [0, mp.inf],
            )
            assert mp.almosteq(q_f, matsubara_f)

            q_a = mp.tanh(x / 2) / (4 * x) + mp.sech(x / 2) ** 2 / 8

            def bosonic(index):
                frequency = 2 * mp.pi * index
                return x * mp.tanh(x / 2) / (x * x + frequency * frequency)

            matsubara_a = bosonic(0) ** 2 + 2 * mp.nsum(
                lambda index: bosonic(index) ** 2,
                [1, mp.inf],
            )
            assert mp.almosteq(q_a, matsubara_a)

            coth_sum = 1 / x**2 + 2 * mp.nsum(
                lambda index: 1 / (x**2 + (2 * mp.pi * index) ** 2),
                [1, mp.inf],
            )
            assert mp.almosteq(coth_sum, mp.coth(x / 2) / (2 * x))


@pytest.mark.parametrize('beta', [1.0, 10.0, 100.0])
def test_scalar_greens_functions_and_density_matrices(grid_set, beta):
    fermionic = grid_set.fermionic_frequency
    dimensionless = np.array([-100.0, -20.0, -1.0, -1.0e-10, 0.0, 1.0e-10, 1.0, 20.0, 100.0])
    energy = dimensionless / beta
    absolute_x = beta * np.abs(energy)
    values = fermionic_basis(
        absolute_x[:, None],
        fermionic.nodes_float64[None, :],
    )
    compressed_tanh = values @ fermionic.weights_float64
    exact_tanh = np.asarray(fermionic_target(absolute_x))
    assert np.max(np.abs(compressed_tanh - exact_tanh)) <= float(fermionic.worst_case_error) * (1.0 + 2.0e-12)

    exact_occupation = 1.0 / (np.exp(np.clip(dimensionless, -700.0, 700.0)) + 1.0)
    compressed_occupation = 0.5 - np.sign(energy) * compressed_tanh
    assert compressed_occupation[dimensionless == 0.0] == 0.5
    assert np.max(np.abs(compressed_occupation - exact_occupation)) <= float(fermionic.worst_case_error) * (
        1.0 + 2.0e-12
    )

    # The even scalar Green's-function Matsubara sum is
    # tanh(beta*E/2)/(2E).  Multiplication by E removes its E=0 limit.
    positive_energy = np.array([1.0e-8, 0.1, 1.0, 20.0, 100.0]) / beta
    omega = fermionic.nodes_float64 / beta
    gamma = fermionic.weights_float64 / beta
    compressed_green_sum = (
        positive_energy[:, None] / (np.square(omega[None, :]) + np.square(positive_energy[:, None])) @ gamma
    )
    exact_green_sum = np.asarray(fermionic_target(beta * positive_energy))
    assert np.max(np.abs(compressed_green_sum - exact_green_sum)) <= float(fermionic.worst_case_error) * (1.0 + 2.0e-12)


def test_random_multipole_gsigma_and_polarizability_models(grid_set):
    rng = np.random.default_rng(712)
    x = np.geomspace(1.0e-8, 100.0, 17)

    fermionic = grid_set.fermionic_frequency
    coefficients = rng.normal(size=x.size)
    exact_gsigma = coefficients @ np.asarray(fermionic_target(x))
    f_values = fermionic_basis(
        x[:, None],
        fermionic.nodes_float64[None, :],
    )
    compressed_gsigma = coefficients @ (f_values @ fermionic.weights_float64)
    f_bound = np.sum(np.abs(coefficients)) * float(fermionic.worst_case_error)
    assert abs(compressed_gsigma - exact_gsigma) <= f_bound * (1.0 + 2.0e-12)

    for quadrature, basis in (
        (grid_set.time, time_basis),
        (grid_set.bosonic_frequency, bosonic_basis),
    ):
        coefficients = rng.normal(size=x.size)
        values = basis(x[:, None], quadrature.nodes_float64[None, :])
        compressed = coefficients @ (np.square(values) @ quadrature.weights_float64)
        exact = coefficients @ np.asarray(ia1_norm(x))
        bound = np.sum(np.abs(coefficients)) * float(quadrature.worst_case_error)
        assert abs(compressed - exact) <= bound * (1.0 + 2.0e-12)


@pytest.mark.parametrize('beta', [1.0, 10.0, 100.0])
def test_physical_scaling_in_random_multipole_models(grid_set, beta):
    rng = np.random.default_rng(923)
    dimensionless_energy = np.geomspace(1.0e-10, 100.0, 23)
    energy = dimensionless_energy / beta
    coefficients = rng.normal(size=dimensionless_energy.size)

    fermionic = grid_set.fermionic_frequency
    omega = fermionic.nodes_float64 / beta
    gamma = fermionic.weights_float64 / beta
    physical_f_values = energy[:, None] / (np.square(energy[:, None]) + np.square(omega[None, :]))
    compressed_f = coefficients @ (physical_f_values @ gamma)
    exact_f = coefficients @ np.asarray(fermionic_target(dimensionless_energy))
    f_bound = np.sum(np.abs(coefficients)) * float(fermionic.worst_case_error)
    assert abs(compressed_f - exact_f) <= f_bound * (1.0 + 3.0e-12)

    time = grid_set.time
    tau = beta * time.nodes_float64
    sigma = beta * time.weights_float64
    physical_time = np.asarray(
        time_basis(
            beta * energy[:, None],
            tau[None, :] / beta,
        )
    )
    compressed_time = coefficients @ (np.square(physical_time) @ sigma) / beta
    exact_time = coefficients @ np.asarray(ia1_norm(dimensionless_energy))
    time_bound = np.sum(np.abs(coefficients)) * float(time.worst_case_error)
    assert abs(compressed_time - exact_time) <= time_bound * (1.0 + 3.0e-12)

    bosonic = grid_set.bosonic_frequency
    nu = bosonic.nodes_float64 / beta
    lambda_ = bosonic.weights_float64 / beta
    tanh_half = np.tanh(beta * energy[:, None] / 2.0)
    physical_bosonic = energy[:, None] * tanh_half / (np.square(energy[:, None]) + np.square(nu[None, :]))
    compressed_bosonic = coefficients @ (np.square(physical_bosonic) @ lambda_) / beta
    exact_bosonic = coefficients @ np.asarray(ia1_norm(dimensionless_energy))
    bosonic_bound = np.sum(np.abs(coefficients)) * float(bosonic.worst_case_error)
    assert abs(compressed_bosonic - exact_bosonic) <= (bosonic_bound * (1.0 + 3.0e-12))


def test_random_two_pole_gsigma_models(reference_grid_sets):
    fermionic = reference_grid_sets[(4, 100.0)].fermionic_frequency
    omega = fermionic.nodes_float64
    gamma = fermionic.weights_float64
    pairs = np.array(
        [
            [0.0, 0.0],
            [1.0e-10, 0.1],
            [0.1, 0.1],
            [0.1, 1.0],
            [1.0, 2.0],
            [-1.0, 2.0],
            [-2.0, -1.0],
            [20.0, 100.0],
            [-20.0, 100.0],
            [100.0, 100.0],
        ]
    )

    def signed_target(value):
        return 0.5 * np.tanh(value / 2.0)

    for first, second in pairs:
        denominator = (first * first + np.square(omega)) * (second * second + np.square(omega))
        compressed = np.sum(gamma * (first * second - np.square(omega)) / denominator)
        if first == second:
            exact = -0.25 / np.cosh(first / 2.0) ** 2
        else:
            exact = (signed_target(first) - signed_target(second)) / (second - first)
        assert compressed == pytest.approx(
            exact,
            abs=2.1 * float(fermionic.worst_case_error),
        )


def test_transform_fits_on_independent_analytic_samples(grid_set):
    transforms = build_transforms(grid_set)
    n = grid_set.order
    for matrix in (
        transforms.bosonic_forward,
        transforms.bosonic_inverse,
        transforms.fermionic_cosine_forward,
        transforms.fermionic_cosine_inverse,
        transforms.fermionic_sine_forward,
        transforms.fermionic_sine_inverse,
    ):
        assert matrix.shape == (n, n)
        assert np.all(np.isfinite(matrix))
    assert all(rank == n for rank in transforms.ranks.values())
    assert all(np.isfinite(value) and value >= 1.0 for value in transforms.condition_numbers.values())

    x = np.expm1(np.linspace(np.log1p(0.03), np.log1p(95.0), 101))
    tau = grid_set.time.nodes_float64
    nu = grid_set.bosonic_frequency.nodes_float64
    omega = grid_set.fermionic_frequency.nodes_float64
    even_time = np.asarray(time_basis(x[:, None], tau[None, :]))
    odd_time = np.asarray(odd_time_basis(x[:, None], tau[None, :]))
    bosonic = np.asarray(bosonic_basis(x[:, None], nu[None, :]))
    cosine = np.asarray(fermionic_basis(x[:, None], omega[None, :]))
    sine = omega[None, :] / (np.square(x[:, None]) + np.square(omega[None, :]))
    checks = {
        'bosonic_forward': (
            even_time,
            bosonic,
            transforms.bosonic_forward,
        ),
        'bosonic_inverse': (
            bosonic,
            even_time,
            transforms.bosonic_inverse,
        ),
        'fermionic_cosine_forward': (
            odd_time,
            cosine,
            transforms.fermionic_cosine_forward,
        ),
        'fermionic_cosine_inverse': (
            cosine,
            odd_time,
            transforms.fermionic_cosine_inverse,
        ),
        'fermionic_sine_forward': (
            even_time,
            sine,
            transforms.fermionic_sine_forward,
        ),
        'fermionic_sine_inverse': (
            sine,
            even_time,
            transforms.fermionic_sine_inverse,
        ),
    }
    for name, (source, target, matrix) in checks.items():
        residual = np.max(np.abs(source @ matrix.T - target))
        # Independent samples can be slightly worse than the SVD training set.
        assert residual <= max(8.0 * transforms.residuals[name], 2.0e-3)


def test_transform_round_trips_random_analytic_combinations(
    reference_grid_sets,
):
    grid = reference_grid_sets[(4, 100.0)]
    transforms = build_transforms(grid)
    rng = np.random.default_rng(104729)
    x = np.expm1(np.linspace(np.log1p(0.01), np.log1p(100.0), 19))
    coefficients = rng.normal(size=x.size)
    coefficients /= np.sum(np.abs(coefficients))

    even_time = coefficients @ np.asarray(time_basis(x[:, None], grid.time.nodes_float64[None, :]))
    odd_time = coefficients @ np.asarray(odd_time_basis(x[:, None], grid.time.nodes_float64[None, :]))
    bosonic = coefficients @ np.asarray(
        bosonic_basis(
            x[:, None],
            grid.bosonic_frequency.nodes_float64[None, :],
        )
    )
    cosine = coefficients @ np.asarray(
        fermionic_basis(
            x[:, None],
            grid.fermionic_frequency.nodes_float64[None, :],
        )
    )
    omega = grid.fermionic_frequency.nodes_float64
    sine = coefficients @ (omega[None, :] / (np.square(x[:, None]) + np.square(omega[None, :])))

    pairs = (
        (
            even_time,
            bosonic,
            transforms.bosonic_forward,
            transforms.bosonic_inverse,
            grid.time,
            grid.bosonic_frequency,
        ),
        (
            odd_time,
            cosine,
            transforms.fermionic_cosine_forward,
            transforms.fermionic_cosine_inverse,
            grid.time,
            grid.fermionic_frequency,
        ),
        (
            even_time,
            sine,
            transforms.fermionic_sine_forward,
            transforms.fermionic_sine_inverse,
            grid.time,
            grid.fermionic_frequency,
        ),
    )
    for time_values, frequency_values, forward, inverse, time_grid, frequency_grid in pairs:
        tolerance = max(
            10.0 * (float(time_grid.worst_case_error) + float(frequency_grid.worst_case_error)),
            5.0e-13,
        )
        assert np.max(np.abs(forward @ time_values - frequency_values)) <= (tolerance)
        assert np.max(np.abs(inverse @ frequency_values - time_values)) <= (tolerance)
        assert np.max(np.abs(inverse @ (forward @ time_values) - time_values)) <= tolerance


def test_near_root_exponential_error_reduction(reference_grid_sets):
    family_attributes = (
        'time',
        'bosonic_frequency',
        'fermionic_frequency',
    )
    for attribute in family_attributes:
        errors = [
            float(
                getattr(
                    reference_grid_sets[(order, 100.0)],
                    attribute,
                ).worst_case_error
            )
            for order in (1, 2, 4)
        ]
        assert errors[0] > errors[1] > errors[2]
        # The reduction accelerates when the order doubles, as expected for
        # the near root-exponential minimax envelope.
        assert errors[2] / errors[1] < errors[1] / errors[0]


@pytest.mark.parametrize(
    'family',
    [
        IA1_TIME,
        IA1_BOSONIC_FREQUENCY,
        F_FREQUENCY,
    ],
)
def test_deterministic_arbitrary_precision_regeneration(family):
    first = generate_quadrature(
        family,
        1,
        10.0,
        dps=60,
        tol='1e-30',
    )
    second = generate_quadrature(
        family,
        1,
        10.0,
        dps=60,
        tol='1e-30',
    )
    assert first.to_dict() == second.to_dict()
    assert first.precision == 60
    assert first.certificate.passed


@pytest.mark.parametrize(
    ('family', 'attribute'),
    [
        (IA1_TIME, 'time'),
        (
            IA1_BOSONIC_FREQUENCY,
            'bosonic_frequency',
        ),
        (
            F_FREQUENCY,
            'fermionic_frequency',
        ),
    ],
)
def test_precision_limited_restart_carries_same_order_iterate(
    monkeypatch,
    reference_grid_sets,
    family,
    attribute,
):
    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )
    from fcdmft.gw.minimax import (
        finite_temperature as finite_temperature_module,
    )

    reference = getattr(
        reference_grid_sets[(1, 10.0)],
        attribute,
    )
    last_iterate = {
        'nodes': list(reference.nodes),
        'weights': list(reference.weights),
        'error': reference.worst_case_error,
        'references': list(reference.extrema),
        'signs': [
            1
            if index % 2 == 0
            else -1
            for index in range(
                len(reference.extrema)
            )
        ],
    }
    calls = []

    def fake_generate(
        family,
        order,
        x_max,
        *,
        dps,
        tol,
        seed,
    ):
        calls.append((dps, seed))
        if dps == 80:
            raise (
                finite_temperature_module
                .MinimaxConvergenceError(
                    'precision-limited',
                    last_iterate=last_iterate,
                    diagnostics={
                        'precision_restart': True,
                    },
                )
            )
        assert seed['_precision_restart']
        assert seed['nodes'] == list(
            reference.nodes,
        )
        return reference

    monkeypatch.setattr(
        remez,
        'generate_remez_quadrature',
        fake_generate,
    )
    result = generate_quadrature(
        family,
        reference.order,
        reference.x_max,
        seed=reference,
    )
    assert result is reference
    assert [dps for dps, _ in calls] == [
        80,
        120,
    ]


def test_same_order_cutoff_stall_requests_smaller_step(
    monkeypatch,
):
    from mpmath import mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    order = 2
    cutoff = '13.579'
    references = [
        mp.mpf(value)
        for value in (
            '0',
            '3',
            '6',
            '9',
            '13',
        )
    ]
    attempts = []

    def stalled_attempt(
        family,
        candidate_order,
        x_max,
        nodes,
        weights,
        reference_upper,
        tolerance,
        initial_references,
    ):
        attempts.append(
            tuple(initial_references),
        )
        iterate = remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1e-20'),
            references=list(initial_references),
            signs=[
                1 if index % 2 == 0 else -1
                for index in range(
                    len(initial_references),
                )
            ],
        )
        raise remez._AttemptFailure(
            'Remez equioscillation stagnated '
            'at relative spread 0.015',
            iterate,
        )

    monkeypatch.setattr(
        remez,
        '_remez_attempt',
        stalled_attempt,
    )
    with pytest.raises(
        MinimaxConvergenceError,
        match='smaller contraction',
    ) as caught:
        remez.generate_remez_quadrature(
            IA1_TIME,
            order,
            cutoff,
            dps=60,
            tol='1e-30',
            seed={
                'nodes': [
                    mp.mpf('0.2'),
                    mp.mpf('0.4'),
                ],
                'weights': [
                    mp.mpf('0.5'),
                    mp.mpf('0.5'),
                ],
                'references': references,
                '_start_name': 'same-order-secant',
            },
        )

    assert len(attempts) == 1
    assert attempts[0] == tuple(references)
    assert caught.value.diagnostics[
        'cutoff_step_retry'
    ]
    assert caught.value.last_iterate[
        'references'
    ]


def test_cutoff_step_retry_bypasses_public_precision_ladder(
    monkeypatch,
):
    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    calls = []

    def retry_cutoff_step(
        family,
        order,
        x_max,
        *,
        dps,
        tol,
        seed,
    ):
        calls.append(dps)
        raise MinimaxConvergenceError(
            'smaller cutoff step required',
            last_iterate={
                'nodes': ['0.25'],
            },
            diagnostics={
                'cutoff_step_retry': True,
            },
        )

    monkeypatch.setattr(
        remez,
        'generate_remez_quadrature',
        retry_cutoff_step,
    )
    with pytest.raises(
        MinimaxConvergenceError,
        match='smaller cutoff step required',
    ) as caught:
        generate_quadrature(
            IA1_TIME,
            1,
            17.123,
        )

    assert calls == [80]
    assert caught.value.diagnostics[
        'cutoff_step_retry'
    ]


def test_certified_grid_callback_is_explicit_and_restorable(
    reference_grid_sets,
):
    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    reference = reference_grid_sets[
        (1, 10.0)
    ].time
    recorded = []
    previous = (
        remez._set_certified_grid_callback(
            recorded.append,
        )
    )
    try:
        remez._record_certified_grid(
            reference,
        )
    finally:
        restored = (
            remez._set_certified_grid_callback(
                previous,
            )
        )

    assert recorded == [reference]
    assert restored == recorded.append
    with pytest.raises(
        TypeError,
        match='callable or None',
    ):
        remez._set_certified_grid_callback(
            object(),
        )


def test_certified_same_cutoff_seed_retains_audited_extrema(
    monkeypatch,
    reference_grid_sets,
):
    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    reference = reference_grid_sets[
        (1, 10.0)
    ].bosonic_frequency
    captured = {}

    def capture_attempt(
        family,
        order,
        x_max,
        nodes,
        weights,
        reference_upper,
        tolerance,
        initial_references,
    ):
        captured["references"] = tuple(
            float(value)
            for value in initial_references
        )
        raise RuntimeError("captured")

    monkeypatch.setattr(
        remez,
        "_remez_attempt",
        capture_attempt,
    )
    with pytest.raises(
        RuntimeError,
        match="captured",
    ):
        remez.generate_remez_quadrature(
            reference.family,
            reference.order,
            reference.x_max,
            dps=60,
            tol="1e-30",
            seed=reference,
        )
    assert captured["references"] == tuple(
        float(value)
        for value in reference.extrema
    )


def test_complete_ia1_alternant_requests_precision_restart(
    monkeypatch,
):
    from mpmath import mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    def stalled_newton(
        family,
        iterate,
        tolerance,
        **kwargs,
    ):
        raise remez._AttemptFailure(
            'synthetic fixed-reference stall',
            iterate,
        )

    monkeypatch.setattr(
        remez,
        '_newton_fixed_references',
        stalled_newton,
    )
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_VARIABLE_PROJECTION',
        '0',
    )
    monkeypatch.setattr(
        remez,
        '_all_extrema',
        lambda *args, **kwargs: [
            (mp.mpf('0'), mp.mpf('1')),
            (mp.mpf('1'), mp.mpf('-0.999')),
            (mp.mpf('10'), mp.mpf('0.9995')),
        ],
    )

    with pytest.raises(
        remez._AttemptFailure,
        match='Precision-limited full IA1 alternant',
    ):
        remez._remez_attempt(
            IA1_TIME,
            1,
            mp.mpf('10'),
            [mp.mpf('0.25')],
            [mp.mpf('1')],
            mp.mpf('10'),
            mp.mpf('1e-40'),
            [
                mp.mpf('0'),
                mp.mpf('1'),
                mp.mpf('10'),
            ],
        )


def test_incomplete_sub_tolerance_seed_tightens_stationary_acquisition(
    monkeypatch,
):
    from mpmath import mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    captured = {}

    monkeypatch.setattr(
        remez,
        '_all_extrema',
        lambda *args, **kwargs: [
            (mp.mpf('0'), mp.mpf('1e-6')),
        ],
    )
    monkeypatch.setattr(
        remez,
        '_residual',
        lambda *args, **kwargs: mp.mpf('1e-6'),
    )

    def capture_stationary(
        family,
        nodes,
        weights,
        references,
        tolerance,
        **kwargs,
    ):
        captured['tolerance'] = tolerance
        raise RuntimeError('captured')

    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        capture_stationary,
    )

    requested_tolerance = mp.mpf('1e-5')
    with mp.workdps(80):
        with pytest.raises(
            RuntimeError,
            match='captured',
        ):
            remez._remez_attempt(
                IA1_TIME,
                1,
                mp.mpf('10'),
                [mp.mpf('0.25')],
                [mp.mpf('1')],
                mp.mpf('10'),
                requested_tolerance,
                [
                    mp.mpf('0'),
                    mp.mpf('1'),
                    mp.mpf('10'),
                ],
            )

    assert captured['tolerance'] < requested_tolerance


def test_bosonic_full_alternant_switches_to_log_newton(
    monkeypatch,
):
    from mpmath import mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    calls = []

    def record_newton(
        family,
        iterate,
        tolerance,
        **kwargs,
    ):
        calls.append(
            (
                kwargs.get(
                    'log_positive_override',
                ),
                kwargs.get(
                    'allow_staged_exit',
                ),
            )
        )
        return iterate

    monkeypatch.delenv(
        'FCDMFT_MINIMAX_LOG_POSITIVE_PARAMETERS',
        raising=False,
    )
    monkeypatch.setattr(
        remez,
        '_newton_fixed_references',
        record_newton,
    )
    monkeypatch.setattr(
        remez,
        '_all_extrema',
        lambda *args, **kwargs: [
            (mp.mpf('0'), mp.mpf('1')),
            (mp.mpf('10'), mp.mpf('-1')),
        ],
    )
    remez._remez_attempt(
        IA1_BOSONIC_FREQUENCY,
        1,
        mp.mpf('10'),
        [mp.mpf('0')],
        [mp.mpf('1')],
        mp.mpf('10'),
        mp.mpf('1e-40'),
        [
            mp.mpf('0'),
            mp.mpf('10'),
        ],
    )
    assert calls == [
        (None, False),
        (True, None),
    ]


def test_log_positive_newton_parameterization(
    monkeypatch,
):
    monkeypatch.setenv(
        'FCDMFT_MINIMAX_LOG_POSITIVE_PARAMETERS',
        '1',
    )
    quadrature = generate_quadrature(
        IA1_TIME,
        1,
        7.0,
        dps=60,
        tol='1e-30',
    )
    assert quadrature.certificate.passed
    assert all(
        value > 0.0
        for value in quadrature.weights_float64
    )


@pytest.mark.parametrize(
    ('orders', 'target_order'),
    [
        ((14, 15, 16), 17),
        ((13, 14, 15, 16), 17),
        ((19, 20, 21, 22, 23), 24),
    ],
)
def test_high_order_time_logit_continuation_seed(
    orders,
    target_order,
):
    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    history = []
    for order in orders:
        q = (
            np.arange(order) + 0.5
        ) / order
        inverse_order = 1.0 / order
        logits = (
            -7.0
            + 9.0 * q
            + inverse_order * (0.4 - 0.2 * q)
            + inverse_order**2 * (0.1 + q)
        )
        nodes = 0.5 / (
            1.0 + np.exp(-logits)
        )
        log_weights = (
            -2.0
            - 1.5 * q
            + inverse_order * (0.3 + q)
        )
        weights = np.exp(log_weights)
        weights /= np.sum(weights)
        extrema_q = np.linspace(
            0.0,
            1.0,
            2 * order + 1,
        )
        history.append(
            SimpleNamespace(
                family=IA1_TIME,
                order=order,
                x_max='1000000',
                nodes=tuple(
                    str(value)
                    for value in nodes
                ),
                weights=tuple(
                    str(value)
                    for value in weights
                ),
                extrema=tuple(
                    str(
                        1.0e6
                        * value**1.4
                    )
                    for value in extrema_q
                ),
                certificate=SimpleNamespace(
                    passed=True,
                ),
            )
        )

    first = remez._time_multi_order_start(
        target_order,
        history,
    )
    second = remez._time_multi_order_start(
        target_order,
        history,
    )
    assert first == second
    assert first is not None
    nodes, weights, references = first
    assert len(nodes) == target_order
    assert len(weights) == target_order
    assert len(references) == (
        2 * target_order + 1
    )
    assert all(
        right > left
        for left, right in zip(
            nodes,
            nodes[1:],
        )
    )
    assert all(
        0 < value < 0.5
        for value in nodes
    )
    assert all(value > 0 for value in weights)
    assert sum(weights) == pytest.approx(
        1.0,
        abs=2.0e-15,
    )
    assert references[0] == 0
    assert references[-1] == 1.0e6
    assert all(
        right > left
        for left, right in zip(
            references,
            references[1:],
        )
    )


def test_cutoff_lifted_time_order_seed_preserves_constraints():
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    def synthetic_grid(order, x_max, shift):
        quantiles = [
            (mp.mpf(index) + mp.mpf('0.5'))
            / order
            for index in range(order)
        ]
        logits = [
            mp.mpf('-6')
            + mp.mpf('8') * value
            + shift * (mp.mpf('0.4') - value)
            for value in quantiles
        ]
        nodes = [
            mp.mpf('0.5') / (1 + mp.exp(-value))
            for value in logits
        ]
        weights = [
            mp.exp(
                mp.mpf('-2')
                - value
                + shift * value**2
            )
            for value in quantiles
        ]
        normalization = mp.fsum(weights)
        references = [
            mp.mpf(x_max)
            * (
                mp.mpf(index)
                / (2 * order)
            ) ** mp.mpf('1.3')
            for index in range(2 * order + 1)
        ]
        return SimpleNamespace(
            family=IA1_TIME,
            order=order,
            x_max=str(x_max),
            nodes=tuple(str(value) for value in nodes),
            weights=tuple(
                str(value / normalization)
                for value in weights
            ),
            extrema=tuple(
                str(value)
                for value in references
            ),
        )

    with mp.workdps(70):
        target_lower = synthetic_grid(
            4,
            100,
            mp.mpf('0.08'),
        )
        template_lower = synthetic_grid(
            4,
            10000,
            mp.mpf('0.30'),
        )
        template_upper = synthetic_grid(
            5,
            10000,
            mp.mpf('0.18'),
        )
        first = remez._time_cutoff_lifted_order_start(
            5,
            target_lower,
            template_lower,
            template_upper,
        )
        second = remez._time_cutoff_lifted_order_start(
            5,
            target_lower,
            template_lower,
            template_upper,
        )

    assert first == second
    assert first is not None
    nodes, weights, references = first
    assert len(nodes) == 5
    assert len(weights) == 5
    assert len(references) == 11
    assert all(
        0 < node < 0.5
        for node in nodes
    )
    assert all(
        right > left
        for left, right in zip(
            nodes,
            nodes[1:],
        )
    )
    assert all(weight > 0 for weight in weights)
    assert float(mp.fsum(weights)) == pytest.approx(
        1.0,
        abs=2.0e-15,
    )
    assert references[0] == 0
    assert references[-1] == 100
    assert all(
        right > left
        for left, right in zip(
            references,
            references[1:],
        )
    )


def test_same_order_time_cutoff_secant_preserves_constraints():
    import mpmath as mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    def synthetic_grid(x_max):
        order = 5
        cutoff_coordinate = mp.log(
            mp.mpf(x_max),
        )
        quantiles = [
            (mp.mpf(index) + mp.mpf('0.5'))
            / order
            for index in range(order)
        ]
        logits = [
            mp.mpf('-6')
            + mp.mpf('8') * value
            + mp.mpf('0.03')
            * cutoff_coordinate
            * (mp.mpf('0.5') - value)
            for value in quantiles
        ]
        nodes = [
            mp.mpf('0.5') / (1 + mp.exp(-value))
            for value in logits
        ]
        weights = [
            mp.exp(
                -value
                + mp.mpf('0.01')
                * cutoff_coordinate
                * value
            )
            for value in quantiles
        ]
        normalization = mp.fsum(weights)
        references = [
            mp.mpf(x_max)
            * (
                mp.mpf(index)
                / (2 * order)
            ) ** mp.mpf('1.2')
            for index in range(2 * order + 1)
        ]
        return SimpleNamespace(
            family=IA1_TIME,
            order=order,
            x_max=str(x_max),
            nodes=tuple(str(value) for value in nodes),
            weights=tuple(
                str(value / normalization)
                for value in weights
            ),
            extrema=tuple(
                str(value)
                for value in references
            ),
        )

    with mp.workdps(70):
        previous = synthetic_grid(1000)
        current = synthetic_grid(900)
        first = remez._same_order_cutoff_secant_start(
            previous,
            current,
            mp.mpf(800),
        )
        second = remez._same_order_cutoff_secant_start(
            previous,
            current,
            mp.mpf(800),
        )

    assert first == second
    assert first is not None
    nodes, weights, references = first
    assert len(nodes) == 5
    assert len(weights) == 5
    assert len(references) == 11
    assert all(0 < node < 0.5 for node in nodes)
    assert all(
        right > left
        for left, right in zip(
            nodes,
            nodes[1:],
        )
    )
    assert all(weight > 0 for weight in weights)
    assert float(mp.fsum(weights)) == pytest.approx(
        1.0,
        abs=2.0e-15,
    )
    assert references[0] == 0
    assert references[-1] == 800
    assert all(
        right > left
        for left, right in zip(
            references,
            references[1:],
        )
    )


def test_same_order_secant_references_precede_bifurcation_fallback(
    monkeypatch,
):
    from mpmath import mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    references = [
        mp.mpf(0),
        mp.mpf(5),
        mp.mpf(10),
    ]
    captured = []

    def fake_attempt(
        family,
        order,
        x_max,
        nodes,
        weights,
        reference_upper,
        tolerance,
        initial_references,
    ):
        captured.append(
            tuple(initial_references)
        )
        iterate = remez._Iterate(
            nodes=list(nodes),
            weights=list(weights),
            error=mp.mpf('1e-8'),
            references=list(initial_references),
            signs=[1, -1, 1],
        )
        extrema = [
            (
                location,
                mp.mpf('1e-8')
                * sign,
            )
            for location, sign in zip(
                initial_references,
                iterate.signs,
            )
        ]
        return iterate, extrema, 0

    sentinel = object()
    monkeypatch.setattr(
        remez,
        '_time_cutoff_bifurcation_starts',
        lambda *args, **kwargs: pytest.fail(
            'complete secant references should be tried first'
        ),
    )
    monkeypatch.setattr(
        remez,
        '_remez_attempt',
        fake_attempt,
    )
    monkeypatch.setattr(
        remez,
        '_certify',
        lambda *args, **kwargs: sentinel,
    )

    result = remez.generate_remez_quadrature(
        IA1_TIME,
        1,
        '10',
        dps=60,
        tol='1e-30',
        seed={
            'nodes': [mp.mpf('0.25')],
            'weights': [mp.mpf(1)],
            'references': references,
            '_start_name': 'same-order-secant',
        },
    )

    assert result is sentinel
    assert captured == [tuple(references)]


@pytest.mark.parametrize(
    'start_name',
    [
        'logit-multi-order',
        'cutoff-lifted-order',
    ],
)
def test_high_order_time_continuation_tries_stationary_variant(
    monkeypatch,
    start_name,
):
    from mpmath import mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    order = 24
    nodes = [
        mp.mpf(index + 1) / (2 * order + 2)
        for index in range(order)
    ]
    weights = [
        mp.mpf(1) / order
        for _ in range(order)
    ]
    references = [
        mp.mpf(100) * index / (2 * order)
        for index in range(2 * order + 1)
    ]
    calls = []

    def fake_stationary(
        candidate_nodes,
        candidate_weights,
        candidate_references,
        tolerance,
        **kwargs,
    ):
        calls.append(
            (
                'stationary',
                tolerance,
            )
        )
        return remez._Iterate(
            nodes=list(candidate_nodes),
            weights=list(candidate_weights),
            error=mp.mpf('1e-10'),
            references=list(candidate_references),
            signs=[
                1 if index % 2 == 0 else -1
                for index in range(
                    len(candidate_references)
                )
            ],
        )

    def fake_remez(
        family,
        candidate_order,
        x_max,
        candidate_nodes,
        candidate_weights,
        reference_upper,
        tolerance,
        candidate_references,
    ):
        calls.append(('remez', candidate_order))
        iterate = remez._Iterate(
            nodes=list(candidate_nodes),
            weights=list(candidate_weights),
            error=mp.mpf('1e-10'),
            references=list(candidate_references),
            signs=[
                1 if index % 2 == 0 else -1
                for index in range(
                    len(candidate_references)
                )
            ],
        )
        extrema = [
            (
                value,
                (
                    mp.mpf('1e-10')
                    if index % 2 == 0
                    else mp.mpf('-1e-10')
                ),
            )
            for index, value in enumerate(
                candidate_references
            )
        ]
        return iterate, extrema, 1

    sentinel = object()
    monkeypatch.setattr(
        remez,
        '_stationary_time_bootstrap',
        fake_stationary,
    )
    monkeypatch.setattr(
        remez,
        '_remez_attempt',
        fake_remez,
    )
    monkeypatch.setattr(
        remez,
        '_certify',
        lambda *args, **kwargs: sentinel,
    )
    result = remez.generate_remez_quadrature(
        IA1_TIME,
        order,
        '100',
        dps=80,
        tol='1e-40',
        seed={
            'nodes': nodes,
            'weights': weights,
            'references': references,
            '_start_name': start_name,
        },
    )
    assert result is sentinel
    assert calls[0][0] == 'stationary'
    assert calls[1] == ('remez', order)


def test_high_order_bosonic_continuation_tries_stationary_variant(
    monkeypatch,
):
    from mpmath import mp

    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    order = 15
    nodes = [
        mp.mpf('0'),
        *[
            mp.mpf(index + 1)
            for index in range(order - 1)
        ],
    ]
    weights = [
        mp.mpf(1) / order
        for _ in range(order)
    ]
    references = [
        mp.mpf(100) * index / (2 * order - 1)
        for index in range(2 * order)
    ]
    calls = []

    def fake_stationary(
        family,
        candidate_nodes,
        candidate_weights,
        candidate_references,
        tolerance,
        **kwargs,
    ):
        calls.append(
            (
                'stationary',
                family,
                tolerance,
            )
        )
        return remez._Iterate(
            nodes=list(candidate_nodes),
            weights=list(candidate_weights),
            error=mp.mpf('1e-10'),
            references=list(candidate_references),
            signs=[
                1 if index % 2 == 0 else -1
                for index in range(
                    len(candidate_references)
                )
            ],
        )

    def fake_remez(
        family,
        candidate_order,
        x_max,
        candidate_nodes,
        candidate_weights,
        reference_upper,
        tolerance,
        candidate_references,
    ):
        calls.append(('remez', candidate_order))
        iterate = remez._Iterate(
            nodes=list(candidate_nodes),
            weights=list(candidate_weights),
            error=mp.mpf('1e-10'),
            references=list(candidate_references),
            signs=[
                1 if index % 2 == 0 else -1
                for index in range(
                    len(candidate_references)
                )
            ],
        )
        extrema = [
            (
                value,
                (
                    mp.mpf('1e-10')
                    if index % 2 == 0
                    else mp.mpf('-1e-10')
                ),
            )
            for index, value in enumerate(
                candidate_references
            )
        ]
        return iterate, extrema, 1

    sentinel = object()
    monkeypatch.setattr(
        remez,
        '_stationary_ia1_bootstrap',
        fake_stationary,
    )
    monkeypatch.setattr(
        remez,
        '_remez_attempt',
        fake_remez,
    )
    monkeypatch.setattr(
        remez,
        '_certify',
        lambda *args, **kwargs: sentinel,
    )
    result = remez.generate_remez_quadrature(
        IA1_BOSONIC_FREQUENCY,
        order,
        '100',
        dps=80,
        tol='1e-40',
        seed={
            'nodes': nodes,
            'weights': weights,
            'references': references,
            '_start_name': 'log-multi-order',
        },
    )
    assert result is sentinel
    assert calls[0][0] == 'stationary'
    assert calls[0][1] == (
        IA1_BOSONIC_FREQUENCY
    )
    assert calls[1] == ('remez', order)


@pytest.mark.parametrize(
    ('orders', 'target_order'),
    [
        ((12, 13, 14), 15),
        ((19, 20, 21, 22), 23),
    ],
)
def test_high_order_bosonic_log_continuation_seed(
    orders,
    target_order,
):
    from fcdmft.gw.minimax import (
        _finite_temperature_remez as remez,
    )

    history = []
    for order in orders:
        count = order - 1
        q = (
            np.arange(count) + 0.5
        ) / count
        inverse_order = 1.0 / order
        positive_nodes = np.exp(
            -0.5
            + 10.0 * q
            + inverse_order
            * (0.2 + 0.4 * q)
            + inverse_order**2
            * (0.1 - 0.2 * q)
            + inverse_order**3
            * (0.05 + 0.1 * q)
        )
        positive_weights = np.exp(
            -1.0
            + 2.0 * q
            + inverse_order
            * (0.3 - q)
            + inverse_order**2
            * (0.2 + 0.1 * q)
            + inverse_order**3
            * (0.02 - 0.03 * q)
        )
        extrema_q = np.linspace(
            0.0,
            1.0,
            2 * order,
        )
        history.append(
            SimpleNamespace(
                family=(
                    IA1_BOSONIC_FREQUENCY
                ),
                order=order,
                x_max='1000000',
                nodes=(
                    '0',
                    *(
                        str(value)
                        for value in positive_nodes
                    ),
                ),
                weights=(
                    '1',
                    *(
                        str(value)
                        for value in positive_weights
                    ),
                ),
                extrema=tuple(
                    str(
                        np.expm1(
                            np.log1p(1.0e6)
                            * value**1.2
                        )
                    )
                    for value in extrema_q
                ),
                certificate=SimpleNamespace(
                    passed=True,
                ),
            )
        )

    result = (
        remez._bosonic_multi_order_start(
            target_order,
            history,
        )
    )
    assert result is not None
    nodes, weights, references = result
    assert len(nodes) == target_order
    assert len(weights) == target_order
    assert len(references) == (
        2 * target_order
    )
    assert nodes[0] == 0
    assert weights[0] == 1
    assert all(
        right > left
        for left, right in zip(
            nodes,
            nodes[1:],
        )
    )
    assert all(value > 0 for value in weights)
    assert references[0] == 0
    assert references[-1] == 1.0e6
    assert all(
        right > left
        for left, right in zip(
            references,
            references[1:],
        )
    )


@pytest.mark.parametrize(
    ('family', 'attribute'),
    [
        (IA1_TIME, 'time'),
        (
            IA1_BOSONIC_FREQUENCY,
            'bosonic_frequency',
        ),
        (F_FREQUENCY, 'fermionic_frequency'),
    ],
)
def test_certified_high_cutoff_seed_contraction(
    reference_grid_sets,
    family,
    attribute,
):
    high_cutoff = getattr(
        reference_grid_sets[(1, 100.0)],
        attribute,
    )
    expected = getattr(
        reference_grid_sets[(1, 10.0)],
        attribute,
    )
    contracted = generate_quadrature(
        family,
        1,
        10.0,
        dps=60,
        tol='1e-30',
        seed=high_cutoff,
    )
    assert contracted.certificate.passed
    assert float(contracted.x_max) == 10.0
    assert np.allclose(
        contracted.nodes_float64,
        expected.nodes_float64,
        rtol=2.0e-13,
        atol=2.0e-15,
    )
    assert np.allclose(
        contracted.weights_float64,
        expected.weights_float64,
        rtol=2.0e-13,
        atol=2.0e-15,
    )
    mapped = generate_quadrature(
        family,
        1,
        10.0,
        dps=60,
        tol='1e-30',
        seed={
            'nodes': expected.nodes,
            'weights': expected.weights,
            'references': expected.extrema,
        },
    )
    assert mapped.certificate.passed
    assert np.allclose(
        mapped.nodes_float64,
        expected.nodes_float64,
        rtol=2.0e-13,
        atol=2.0e-15,
    )
