"""Arbitrary-precision nonlinear Remez engine for finite-temperature grids.

This is an internal generation module.  It is imported lazily so that cached
grids and runtime transforms do not depend on mpmath.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import mpmath as mp
import numpy as np

from .finite_temperature import (
    F_FREQUENCY,
    IA1_BOSONIC_FREQUENCY,
    IA1_TIME,
    GridCertificate,
    MinimaxConvergenceError,
    MinimaxQuadrature,
    SOLVER_VERSION,
)

_SESSION_CACHE: Dict[Tuple[str, int, str, int, str], MinimaxQuadrature] = {}
_TIME_ORDER_TEMPLATE_CACHE: Dict[
    Tuple[int, str],
    MinimaxQuadrature,
] = {}
_FERMI_INTERPOLATION_CACHE: Dict[
    Tuple[int, str, int],
    Tuple[str, ...],
] = {}
_CERTIFIED_GRID_CALLBACK: Optional[
    Callable[[MinimaxQuadrature], None]
] = None


def _set_certified_grid_callback(
    callback: Optional[
        Callable[[MinimaxQuadrature], None]
    ],
) -> Optional[
    Callable[[MinimaxQuadrature], None]
]:
    """Install an internal certified-grid callback and return its predecessor."""

    if callback is not None and not callable(callback):
        raise TypeError(
            'certified-grid callback must be callable or None',
        )
    global _CERTIFIED_GRID_CALLBACK
    previous = _CERTIFIED_GRID_CALLBACK
    _CERTIFIED_GRID_CALLBACK = callback
    return previous


def _record_certified_grid(
    quadrature: MinimaxQuadrature,
) -> None:
    """Notify an opt-in driver after a grid passes the independent audit."""

    callback = _CERTIFIED_GRID_CALLBACK
    if callback is not None:
        callback(quadrature)


def _cache_time_order_template(
    quadrature: MinimaxQuadrature,
) -> bool:
    """Cache a certified time grid for an internal order-lift template."""

    if (
        quadrature.family != IA1_TIME
        or not quadrature.certificate.passed
    ):
        return False
    cutoff = _mp_string(
        mp.mpf(quadrature.x_max),
        60,
    )
    _TIME_ORDER_TEMPLATE_CACHE[
        quadrature.order,
        cutoff,
    ] = quadrature
    return True


def _cache_time_order_bridge_grid(
    quadrature: MinimaxQuadrature,
    *,
    dps: int,
    tol: str,
) -> bool:
    """Prime one certified time-grid waypoint for an internal bridge."""

    if (
        quadrature.family != IA1_TIME
        or not quadrature.certificate.passed
    ):
        return False
    with mp.workdps(
        max(
            dps,
            int(quadrature.precision),
        )
    ):
        tolerance = max(
            mp.mpf(tol),
            mp.power(10, -dps + 15),
        )
        cutoff = mp.mpf(
            quadrature.x_max,
        )
        key = (
            quadrature.family,
            quadrature.order,
            _mp_string(
                cutoff,
                min(dps, 60),
            ),
            dps,
            _mp_string(
                tolerance,
                min(dps, 60),
            ),
        )
    _SESSION_CACHE[key] = quadrature
    return True


@dataclass
class _Iterate:
    nodes: List[mp.mpf]
    weights: List[mp.mpf]
    error: mp.mpf
    references: List[mp.mpf]
    signs: List[int]
    newton_iterations: int = 0
    exchange_iterations: int = 0


class _AttemptFailure(RuntimeError):
    def __init__(
        self,
        message: str,
        iterate: Optional[_Iterate] = None,
        *,
        allow_joint_fallback: bool = True,
    ) -> None:
        super().__init__(message)
        self.iterate = iterate
        self.allow_joint_fallback = allow_joint_fallback


def _mp_string(value: mp.mpf, dps: int) -> str:
    return mp.nstr(value, n=dps, strip_zeros=False)


def _expected_alternants(family: str, order: int) -> int:
    if family == IA1_BOSONIC_FREQUENCY:
        return 2 * order
    return 2 * order + 1


def _variable_node_indices(family: str, order: int) -> range:
    return range(1, order) if family == IA1_BOSONIC_FREQUENCY else range(order)


def _target_and_terms(
    family: str,
    x: mp.mpf,
    nodes: Sequence[mp.mpf],
) -> Tuple[mp.mpf, List[mp.mpf], List[mp.mpf], mp.mpf, List[mp.mpf]]:
    """Return target, terms, node derivatives, x derivative and term x derivatives."""

    zero = mp.mpf('0')
    half = mp.mpf('0.5')
    if x == zero:
        tanh_half = zero
        sech_sq_half = mp.mpf('1')
        ia1_target = mp.mpf('0.25')
        ia1_target_dx = zero
    else:
        exp_neg = mp.exp(-x)
        denominator = 1 + exp_neg
        tanh_half = -mp.expm1(-x) / denominator
        sech_sq_half = 4 * exp_neg / (denominator * denominator)
        if abs(x) < mp.power(10, -max(8, mp.mp.dps // 3)):
            x_sq = x * x
            ia1_target = mp.mpf('0.25') + x_sq * (
                -mp.mpf(1) / 24 + x_sq * (mp.mpf(1) / 160 - mp.mpf(17) * x_sq / 20160)
            )
            ia1_target_dx = x * (-mp.mpf(1) / 12 + x_sq * (mp.mpf(1) / 40 - mp.mpf(17) * x_sq / 3360))
        else:
            ia1_target = tanh_half / (4 * x) + sech_sq_half / 8
            ia1_target_dx = (half * sech_sq_half * x - tanh_half) / (4 * x * x) - sech_sq_half * tanh_half / 8

    if family == IA1_TIME:
        exp_neg = mp.exp(-x)
        denominator = 1 + exp_neg
        terms: List[mp.mpf] = []
        node_derivatives: List[mp.mpf] = []
        x_derivatives: List[mp.mpf] = []
        for tau in nodes:
            first = mp.exp(-x * tau)
            second = mp.exp(-x * (1 - tau))
            basis = half * (first + second) / denominator
            basis_node = half * x * (-first + second) / denominator
            numerator_dx = half * (-tau * first - (1 - tau) * second)
            basis_x = (numerator_dx * denominator + half * (first + second) * exp_neg) / (denominator * denominator)
            terms.append(basis * basis)
            node_derivatives.append(2 * basis * basis_node)
            x_derivatives.append(2 * basis * basis_x)
        return (
            ia1_target,
            terms,
            node_derivatives,
            ia1_target_dx,
            x_derivatives,
        )

    if family == IA1_BOSONIC_FREQUENCY:
        terms = []
        node_derivatives = []
        x_derivatives = []
        for nu in nodes:
            if x == zero:
                basis = half if nu == zero else zero
                basis_node = zero
                basis_x = zero
            else:
                denominator = x * x + nu * nu
                numerator = x * tanh_half
                basis = numerator / denominator
                basis_node = -2 * nu * numerator / (denominator * denominator)
                numerator_x = tanh_half + half * x * sech_sq_half
                basis_x = (numerator_x * denominator - 2 * x * numerator) / (denominator * denominator)
            terms.append(basis * basis)
            node_derivatives.append(2 * basis * basis_node)
            x_derivatives.append(2 * basis * basis_x)
        return (
            ia1_target,
            terms,
            node_derivatives,
            ia1_target_dx,
            x_derivatives,
        )

    # F-frequency family.
    target = half * tanh_half
    target_dx = mp.mpf('0.25') * sech_sq_half
    terms = []
    node_derivatives = []
    x_derivatives = []
    for omega in nodes:
        denominator = x * x + omega * omega
        basis = x / denominator
        basis_node = -2 * omega * x / (denominator * denominator)
        basis_x = (omega * omega - x * x) / (denominator * denominator)
        terms.append(basis)
        node_derivatives.append(basis_node)
        x_derivatives.append(basis_x)
    return target, terms, node_derivatives, target_dx, x_derivatives


def _residual(
    family: str,
    x: mp.mpf,
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
) -> mp.mpf:
    target, terms, _, _, _ = _target_and_terms(family, x, nodes)
    return target - mp.fsum(weight * term for weight, term in zip(weights, terms))


def _residual_derivative(
    family: str,
    x: mp.mpf,
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
) -> mp.mpf:
    _, _, _, target_dx, term_dx = _target_and_terms(family, x, nodes)
    return target_dx - mp.fsum(weight * derivative for weight, derivative in zip(weights, term_dx))


def _cache_fermi_interpolation_from_quadrature(
    quadrature: MinimaxQuadrature,
) -> bool:
    """Recover BRASIL interpolation points from a certified F alternant.

    A type ``(n - 1, n)`` F-grid residual has one zero between every pair of
    its ``2*n + 1`` alternating extrema.  In the squared cutoff coordinate
    these zeros are precisely the interpolation geometry used by
    :func:`_interval_balanced_fermi_seed`.  Retaining that geometry lets
    order continuation balance only the newly requested order instead of
    rebuilding every intermediate rational interpolant from order twelve.

    The recovered points remain a bootstrap.  The arbitrary-precision Remez
    solve and independent certificate are still required before a grid can be
    returned.
    """

    if (
        quadrature.family != F_FREQUENCY
        or not quadrature.certificate.passed
        or len(quadrature.extrema)
        != _expected_alternants(
            F_FREQUENCY,
            quadrature.order,
        )
    ):
        return False
    cutoff = mp.mpf(quadrature.x_max)
    cache_key = (
        quadrature.order,
        mp.nstr(cutoff, n=mp.mp.dps),
        mp.mp.dps,
    )
    if cache_key in _FERMI_INTERPOLATION_CACHE:
        return True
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
    interpolation_nodes: List[mp.mpf] = []
    root_tolerance = mp.power(
        10,
        -mp.mp.dps + 10,
    )
    for left, right in zip(
        extrema,
        extrema[1:],
    ):
        left_value = _residual(
            F_FREQUENCY,
            left,
            nodes,
            weights,
        )
        right_value = _residual(
            F_FREQUENCY,
            right,
            nodes,
            weights,
        )
        if (
            left_value == 0
            or right_value == 0
            or left_value * right_value >= 0
        ):
            return False
        for _ in range(4 * mp.mp.dps):
            midpoint = (left + right) / 2
            midpoint_value = _residual(
                F_FREQUENCY,
                midpoint,
                nodes,
                weights,
            )
            if midpoint_value == 0:
                left = midpoint
                right = midpoint
                break
            if left_value * midpoint_value < 0:
                right = midpoint
                right_value = midpoint_value
            else:
                left = midpoint
                left_value = midpoint_value
            if right - left <= root_tolerance * max(
                1,
                abs(midpoint),
            ):
                break
        root = (left + right) / 2
        interpolation_nodes.append(
            (root / cutoff) ** 2,
        )
    if (
        len(interpolation_nodes)
        != 2 * quadrature.order
        or any(
            not mp.isfinite(value)
            or value <= 0
            or value >= 1
            for value in interpolation_nodes
        )
        or any(
            right <= left
            for left, right in zip(
                interpolation_nodes,
                interpolation_nodes[1:],
            )
        )
    ):
        return False
    _FERMI_INTERPOLATION_CACHE[cache_key] = tuple(
        mp.nstr(value, n=mp.mp.dps)
        for value in interpolation_nodes
    )
    return True


def _initial_nodes_weights(
    family: str,
    order: int,
    x_max: mp.mpf,
    node_factor: float,
) -> Tuple[List[mp.mpf], List[mp.mpf]]:
    if family == IA1_TIME:
        # At moderate order the quadrature residual is already below the
        # float64 floor.  Constructing this bootstrap with ``numpy.leggauss``
        # therefore deletes the small lobes that distinguish the next
        # high-precision Remez solution.  mpmath's Golub--Welsch rule keeps the
        # seed in the active precision; it remains only a bootstrap and is
        # never returned without the nonlinear solve and certificate.
        legendre_nodes, legendre_weights = mp.gauss_quadrature(
            order,
            'legendre',
        )
        nodes = [
            mp.mpf('0.25') * (legendre_nodes[index] + 1)
            for index in range(order)
        ]
        # Twice a Gauss rule on [0, 1/2], hence weights sum to one.
        weights = [
            mp.mpf('0.5') * legendre_weights[index]
            for index in range(order)
        ]
        if node_factor != 1.0:
            center = mp.mpf('0.25')
            factor = mp.mpf(str(node_factor))
            nodes = [
                max(
                    mp.mpf('1e-12'),
                    min(mp.mpf('0.5') - mp.mpf('1e-12'), center + factor * (x - center)),
                )
                for x in nodes
            ]
            nodes.sort()
        return nodes, weights

    if family == IA1_BOSONIC_FREQUENCY:
        if order == 1:
            return [mp.mpf('0')], [mp.mpf('1')]
        low = 2 * mp.pi * mp.mpf(str(node_factor))
        high = max(low * mp.mpf('1.05'), x_max * mp.mpf(str(node_factor)))
        if order == 2:
            positive = [low]
        else:
            positive = [
                mp.exp(mp.log(low) + mp.mpf(index) * (mp.log(high) - mp.log(low)) / (order - 2))
                for index in range(order - 1)
            ]
        nodes = [mp.mpf('0')] + positive
        return nodes, _positive_float64_weight_fit(family, nodes, x_max)

    # Keep the first pole near the first fermionic Matsubara frequency and
    # vary only the high-frequency reach across deterministic restarts.
    low = mp.pi
    high = max(
        low * mp.mpf('1.05'),
        x_max * mp.mpf(str(node_factor)),
    )
    if order == 1:
        nodes = [mp.sqrt(low * high)]
    else:
        nodes = [
            mp.exp(mp.log(low) + mp.mpf(index) * (mp.log(high) - mp.log(low)) / (order - 1)) for index in range(order)
        ]
    return nodes, _positive_float64_weight_fit(family, nodes, x_max)


def _pade_frequency_nodes(family: str, order: int) -> List[mp.mpf]:
    """Return positive Padé-spectrum poles as a deterministic Remez seed.

    The finite-temperature frequency families have the same pure-imaginary
    pole geometry as the [N-1/N] Padé spectrum decomposition.  Its poles are
    only a bootstrap: the arbitrary-precision Remez solve remains responsible
    for every returned node and weight.
    """

    fixed_zero = family == IA1_BOSONIC_FREQUENCY
    pole_count = order - 1 if fixed_zero else order
    if pole_count == 0:
        return [mp.mpf('0')]

    dimension = 2 * pole_count
    matrix = np.zeros((dimension, dimension))
    shift = 1 if fixed_zero else -1
    for index in range(dimension - 1):
        left = index + 1
        right = index + 2
        coupling = 1.0 / math.sqrt((2 * left + shift) * (2 * right + shift))
        matrix[index, index + 1] = coupling
        matrix[index + 1, index] = coupling
    positive_eigenvalues = np.linalg.eigvalsh(matrix)[pole_count:]
    poles = np.sort(2.0 / positive_eigenvalues)
    result = [mp.mpf(str(value)) for value in poles]
    return [mp.mpf('0'), *result] if fixed_zero else result


def _barycentric_denominator_poles(
    support: Sequence[mp.mpf],
    barycentric_weights: Sequence[mp.mpf],
    pole_count: int,
) -> Optional[List[mp.mpf]]:
    """Find the real negative poles of a barycentric interpolant.

    Use a small float64 eigenproblem when it is well conditioned.  At higher
    orders, repeat the structured problem in the active mpmath context.  The
    matrix has one known spurious zero eigenvalue; its other eigenvalues are
    the zeros of the barycentric denominator.
    """

    support_float = np.asarray(
        [float(value) for value in support],
    )
    weights_float = np.asarray(
        [float(value) for value in barycentric_weights],
    )
    weight_sum_float = np.sum(weights_float)
    if (
        np.isfinite(weight_sum_float)
        and weight_sum_float != 0
    ):
        normalized_float = (
            weights_float / weight_sum_float
        )
        pole_matrix_float = np.diag(
            support_float,
        ) - np.outer(
            normalized_float,
            support_float,
        )
        pole_guesses_float = np.linalg.eigvals(
            pole_matrix_float,
        )
        pole_guesses_float = np.delete(
            pole_guesses_float,
            int(
                np.argmin(
                    np.abs(pole_guesses_float),
                )
            ),
        )
        if (
            pole_guesses_float.size == pole_count
            and np.max(
                np.abs(pole_guesses_float.imag),
            )
            <= 1.0e-7
            and np.all(pole_guesses_float.real < 0)
        ):
            return [
                mp.mpf(str(value))
                for value in pole_guesses_float.real
            ]

    weight_sum = mp.fsum(barycentric_weights)
    if weight_sum == 0 or not mp.isfinite(weight_sum):
        return None
    dimension = len(support)
    pole_matrix = mp.matrix(dimension, dimension)
    for row in range(dimension):
        normalized_weight = (
            barycentric_weights[row] / weight_sum
        )
        for column in range(dimension):
            pole_matrix[row, column] = (
                (support[row] if row == column else 0)
                - normalized_weight * support[column]
            )
    try:
        eigenvalues = mp.eig(
            pole_matrix,
            left=False,
            right=False,
        )
    except (
        TypeError,
        ValueError,
        ZeroDivisionError,
    ):
        return None
    zero_index = min(
        range(len(eigenvalues)),
        key=lambda index: abs(eigenvalues[index]),
    )
    eigenvalues = [
        value
        for index, value in enumerate(eigenvalues)
        if index != zero_index
    ]
    if len(eigenvalues) != pole_count:
        return None
    imaginary_tolerance = mp.power(
        10,
        -min(30, max(12, mp.mp.dps // 3)),
    )
    poles: List[mp.mpf] = []
    for value in eigenvalues:
        real_value = mp.re(value)
        if (
            abs(mp.im(value))
            > imaginary_tolerance
            * max(1, abs(real_value))
            or real_value >= 0
        ):
            return None
        poles.append(real_value)
    return poles


def _interval_balanced_fermi_seed(
    order: int,
    x_max: mp.mpf,
) -> Optional[Tuple[List[mp.mpf], List[mp.mpf]]]:
    """Build a full-degree F-grid bootstrap by interval balancing.

    This is a compact, specialized implementation of the successive interval
    length adjustment idea (Hofreither, Numer. Algorithms 88, 365 (2021)).
    It approximates ``tanh(x/2)/(2*x)`` on the squared, scaled coordinate.
    Consequently, its real negative poles map directly to positive F-grid
    frequencies.  Double precision is sufficient for this *initial guess*;
    the result is never returned without the subsequent arbitrary-precision
    Remez solve and certificate.
    """

    # The interval geometry is first acquired in float64 and then rebuilt and
    # balanced in mpmath.  The latter stage is authoritative; the former is
    # only a fast basin locator within the certified v1 order envelope.
    if order > 30:
        return None
    cutoff = float(x_max)
    interpolation_count = 2 * order
    support_count = order + 1
    primary = np.rint(np.linspace(0, interpolation_count - 1, support_count)).astype(int)
    secondary = np.setdiff1d(
        np.arange(interpolation_count),
        primary,
        assume_unique=True,
    )
    interpolation_nodes = 0.5 * (
        1 - np.cos((2 * np.arange(1, interpolation_count + 1) - 1) * np.pi / (2 * interpolation_count))
    )

    def target(z_values: np.ndarray) -> np.ndarray:
        z_array = np.asarray(z_values, dtype=np.float64)
        x_values = cutoff * np.sqrt(np.maximum(z_array, 0.0))
        return np.divide(
            0.5 * np.tanh(0.5 * x_values),
            x_values,
            out=np.full_like(x_values, 0.25),
            where=x_values != 0.0,
        )

    def interpolant() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = target(interpolation_nodes)
        support = interpolation_nodes[primary]
        support_values = values[primary]
        other = interpolation_nodes[secondary]
        other_values = values[secondary]
        loewner = (other_values[:, None] - support_values[None, :]) / (other[:, None] - support[None, :])
        # The one extra nullspace constraint lowers the numerator degree from
        # ``order`` to ``order - 1``.
        numerator_constraint = support_values / np.linalg.norm(support_values)
        system = np.vstack((loewner, numerator_constraint))
        _, _, right_t = np.linalg.svd(system, full_matrices=True)
        return support, support_values, right_t[-1]

    def evaluate(
        representation: Tuple[np.ndarray, np.ndarray, np.ndarray],
        z_values: np.ndarray,
    ) -> np.ndarray:
        support, support_values, barycentric_weights = representation
        z_array = np.asarray(z_values, dtype=np.float64)
        flat = z_array.reshape(-1)
        differences = flat[:, None] - support[None, :]
        hits = differences == 0.0
        safe = np.where(hits, np.inf, differences)
        reciprocal = 1.0 / safe
        numerator = reciprocal @ (barycentric_weights * support_values)
        denominator = reciprocal @ barycentric_weights
        result = numerator / denominator
        hit_rows, hit_columns = np.where(hits)
        for row, column in zip(hit_rows, hit_columns):
            result[row] = support_values[column]
        return result.reshape(z_array.shape)

    interpolation_cache_key = (
        order,
        mp.nstr(x_max, n=mp.mp.dps),
        mp.mp.dps,
    )
    representation: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    if order >= 13:
        lower_cache_key = (
            order - 1,
            interpolation_cache_key[1],
            mp.mp.dps,
        )
        if lower_cache_key not in _FERMI_INTERPOLATION_CACHE:
            lower_seed = _interval_balanced_fermi_seed(
                order - 1,
                x_max,
            )
            if lower_seed is None:
                return None
        lower_strings = _FERMI_INTERPOLATION_CACHE.get(
            lower_cache_key,
        )
        if lower_strings is None:
            return None
        lower_nodes = np.asarray(
            [float(value) for value in lower_strings],
        )
        lower_count = lower_nodes.size
        lower_quantiles = (
            np.arange(lower_count) + 0.5
        ) / lower_count
        new_quantiles = (
            np.arange(interpolation_count) + 0.5
        ) / interpolation_count
        lower_transformed = (
            np.log(lower_nodes)
            - np.log1p(-lower_nodes)
        )
        transformed_nodes = np.interp(
            new_quantiles,
            lower_quantiles,
            lower_transformed,
        )
        left_slope = (
            lower_transformed[1] - lower_transformed[0]
        ) / (
            lower_quantiles[1] - lower_quantiles[0]
        )
        right_slope = (
            lower_transformed[-1] - lower_transformed[-2]
        ) / (
            lower_quantiles[-1] - lower_quantiles[-2]
        )
        left_mask = new_quantiles < lower_quantiles[0]
        right_mask = new_quantiles > lower_quantiles[-1]
        transformed_nodes[left_mask] = (
            lower_transformed[0]
            + left_slope
            * (
                new_quantiles[left_mask]
                - lower_quantiles[0]
            )
        )
        transformed_nodes[right_mask] = (
            lower_transformed[-1]
            + right_slope
            * (
                new_quantiles[right_mask]
                - lower_quantiles[-1]
            )
        )
        interpolation_nodes = 1 / (
            1 + np.exp(-transformed_nodes)
        )
        lifted_support = interpolation_nodes[primary]
        representation = (
            lifted_support,
            target(lifted_support),
            np.where(
                np.arange(order + 1) % 2 == 0,
                1.0,
                -1.0,
            ),
        )

    local_error = np.ones(interpolation_count + 1)
    local_location = np.zeros(interpolation_count + 1)
    # A moderately dense per-interval mesh matters here: the final error is
    # already close to the float64 floor, so undersampling a narrow lobe can
    # spoil the alternating pattern even when the poles look converged.
    sample_coordinate = 0.5 * (1 - np.cos(np.linspace(0.0, np.pi, 65)))
    try:
        # These iterations only involve tiny double-precision matrices
        # (order <= 12) and take well under a second.  Continuing well past
        # the visually converged poles stabilizes the residues sufficiently
        # for the arbitrary-precision Remez stage to acquire every lobe.
        for iteration in range(
            1300 if order <= 12 else 0
        ):
            representation = interpolant()
            boundaries = np.concatenate(([0.0], interpolation_nodes, [1.0]))
            samples = boundaries[:-1, None] + np.diff(boundaries)[:, None] * (sample_coordinate[None, :])
            errors = np.abs(target(samples) - evaluate(representation, samples))
            maxima = np.argmax(errors, axis=1)
            rows = np.arange(interpolation_count + 1)
            local_error = errors[rows, maxima]
            local_location = samples[rows, maxima]

            if iteration < 100:
                largest_interval = int(np.argmax(local_error))
                replacement = local_location[largest_interval]
                if replacement == 0.0:
                    replacement = interpolation_nodes[0] / 4
                elif replacement == 1.0:
                    replacement = (interpolation_nodes[-1] + 3) / 4
                smallest_interval = int(np.argmin(local_error))
                if smallest_interval == 0:
                    replace_index = 0
                elif smallest_interval == interpolation_count:
                    replace_index = interpolation_count - 1
                elif abs(replacement - interpolation_nodes[smallest_interval - 1]) < abs(
                    replacement - interpolation_nodes[smallest_interval]
                ):
                    replace_index = smallest_interval
                else:
                    replace_index = smallest_interval - 1
                interpolation_nodes[replace_index] = replacement
                interpolation_nodes.sort()
            else:
                lengths = np.diff(boundaries)
                mean_error = np.mean(local_error)
                maximum_deviation = max(
                    np.max(np.abs(local_error - mean_error)),
                    np.finfo(np.float64).tiny,
                )
                normalized = (local_error - mean_error) / maximum_deviation
                step = min(
                    0.1,
                    0.1 * maximum_deviation / max(mean_error, np.finfo(np.float64).tiny),
                )
                lengths *= np.power(1.0 - step, normalized)
                lengths /= np.sum(lengths)
                interpolation_nodes = np.cumsum(lengths)[:-1]
    except (FloatingPointError, np.linalg.LinAlgError, ValueError):
        return None

    if representation is None:
        return None
    support, _, barycentric_weights = representation
    # Rebuild the final interpolant in the active arbitrary-precision context.
    # From order ten onward the BRASIL bootstrap error is at the float64 floor:
    # retaining double-precision function values there can turn an alternating
    # residual into a one-sided one even though the interpolation nodes are
    # already excellent.
    cutoff_mp = mp.mpf(str(cutoff))
    interpolation_mp = [mp.mpf(str(value)) for value in interpolation_nodes]

    def high_precision_target(z_value: mp.mpf) -> mp.mpf:
        x_value = cutoff_mp * mp.sqrt(z_value)
        return (
            mp.mpf('0.25')
            if x_value == 0
            else mp.mpf('0.5') * mp.tanh(x_value / 2) / x_value
        )
    fixed_candidates = np.argsort(-np.abs(barycentric_weights))

    def build_high_precision_interpolant(
        nodes_mp: Sequence[mp.mpf],
    ) -> Optional[Tuple[List[mp.mpf], List[mp.mpf], List[mp.mpf]]]:
        interpolation_values_mp = [
            high_precision_target(value)
            for value in nodes_mp
        ]
        support_values = [nodes_mp[index] for index in primary]
        function_values = [
            interpolation_values_mp[index]
            for index in primary
        ]
        other_values = [nodes_mp[index] for index in secondary]
        other_function_values = [
            interpolation_values_mp[index]
            for index in secondary
        ]
        system_mp = mp.matrix(order, order + 1)
        for row, (other_node, other_value) in enumerate(
            zip(other_values, other_function_values),
        ):
            for column, (support_node, support_value) in enumerate(
                zip(support_values, function_values),
            ):
                system_mp[row, column] = (
                    other_value - support_value
                ) / (other_node - support_node)
        value_norm = mp.sqrt(
            mp.fsum(value * value for value in function_values),
        )
        for column, value in enumerate(function_values):
            system_mp[order - 1, column] = value / value_norm

        for fixed_index_value in fixed_candidates:
            fixed_index = int(fixed_index_value)
            reduced = mp.matrix(order, order)
            right_hand_side = mp.matrix(order, 1)
            for row in range(order):
                right_hand_side[row] = -system_mp[row, fixed_index]
                output_column = 0
                for column in range(order + 1):
                    if column == fixed_index:
                        continue
                    reduced[row, output_column] = system_mp[row, column]
                    output_column += 1
            try:
                reduced_solution = mp.lu_solve(
                    reduced,
                    right_hand_side,
                )
            except (
                TypeError,
                ValueError,
                ZeroDivisionError,
            ):
                continue
            candidate: List[mp.mpf] = []
            solution_index = 0
            for column in range(order + 1):
                if column == fixed_index:
                    candidate.append(mp.mpf('1'))
                else:
                    candidate.append(reduced_solution[solution_index])
                    solution_index += 1
            normalization = max(abs(value) for value in candidate)
            if normalization != 0 and all(
                mp.isfinite(value)
                for value in candidate
            ):
                return (
                    support_values,
                    function_values,
                    [value / normalization for value in candidate],
                )
        return None

    # The double bootstrap locates the correct basin through order ten.  At
    # still higher orders its residual falls below machine precision, so
    # continue the inexpensive interval-balancing phase in mpmath before
    # extracting poles and residues.
    if order >= 9:
        sample_coordinates_mp = [
            mp.mpf('0.5') * (
                1 - mp.cos(mp.pi * index / 16)
            )
            for index in range(17)
        ]
        balance_iteration_limit = (
            10000
            if order >= 28
            else 2000
        )
        default_step_scale = (
            '0.02'
            if order >= 28
            else '0.1'
        )
        balance_step_scale = mp.mpf(
            os.environ.get(
                'FCDMFT_MINIMAX_FERMI_BALANCE_STEP_SCALE',
                default_step_scale,
            )
        )
        balance_tolerance = mp.mpf(
            os.environ.get(
                'FCDMFT_MINIMAX_FERMI_BALANCE_TOLERANCE',
                '1e-22',
            )
        )
        if (
            balance_tolerance <= 0
            or balance_tolerance >= 1
        ):
            raise ValueError(
                'FCDMFT_MINIMAX_FERMI_BALANCE_TOLERANCE '
                'must lie strictly between zero and one',
            )
        if (
            balance_step_scale <= 0
            or balance_step_scale >= 1
        ):
            raise ValueError(
                'FCDMFT_MINIMAX_FERMI_BALANCE_STEP_SCALE '
                'must lie strictly between zero and one',
            )
        for balance_iteration in range(
            balance_iteration_limit,
        ):
            high_precision_representation = (
                build_high_precision_interpolant(interpolation_mp)
            )
            if high_precision_representation is None:
                return None
            support_mp, values_mp, barycentric_mp = (
                high_precision_representation
            )

            def high_precision_error(z_value: mp.mpf) -> mp.mpf:
                differences = [
                    z_value - node
                    for node in support_mp
                ]
                for index, difference in enumerate(differences):
                    if difference == 0:
                        return abs(
                            high_precision_target(z_value)
                            - values_mp[index]
                        )
                numerator = mp.fsum(
                    weight * value / difference
                    for weight, value, difference in zip(
                        barycentric_mp,
                        values_mp,
                        differences,
                    )
                )
                denominator = mp.fsum(
                    weight / difference
                    for weight, difference in zip(
                        barycentric_mp,
                        differences,
                    )
                )
                return (
                    cutoff_mp
                    * mp.sqrt(z_value)
                    * abs(
                        high_precision_target(z_value)
                        - numerator / denominator
                    )
                )

            boundaries_mp = [
                mp.mpf('0'),
                *interpolation_mp,
                mp.mpf('1'),
            ]
            local_errors_mp: List[mp.mpf] = []
            for left, right in zip(
                boundaries_mp,
                boundaries_mp[1:],
            ):
                sample_values = [
                    left + (right - left) * coordinate
                    for coordinate in sample_coordinates_mp
                ]
                errors_mp = [
                    high_precision_error(value)
                    for value in sample_values
                ]
                maximum_index = max(
                    range(len(errors_mp)),
                    key=errors_mp.__getitem__,
                )
                bracket_left = sample_values[
                    max(0, maximum_index - 1)
                ]
                bracket_right = sample_values[
                    min(
                        len(sample_values) - 1,
                        maximum_index + 1,
                    )
                ]
                golden_ratio = (
                    mp.sqrt(5) - 1
                ) / 2
                interior_left = (
                    bracket_right
                    - golden_ratio
                    * (bracket_right - bracket_left)
                )
                interior_right = (
                    bracket_left
                    + golden_ratio
                    * (bracket_right - bracket_left)
                )
                error_left = high_precision_error(interior_left)
                error_right = high_precision_error(interior_right)
                for _golden_iteration in range(100):
                    if error_left < error_right:
                        bracket_left = interior_left
                        interior_left = interior_right
                        error_left = error_right
                        interior_right = (
                            bracket_left
                            + golden_ratio
                            * (bracket_right - bracket_left)
                        )
                        error_right = high_precision_error(
                            interior_right,
                        )
                    else:
                        bracket_right = interior_right
                        interior_right = interior_left
                        error_right = error_left
                        interior_left = (
                            bracket_right
                            - golden_ratio
                            * (bracket_right - bracket_left)
                        )
                        error_left = high_precision_error(
                            interior_left,
                        )
                local_errors_mp.append(
                    max(
                        errors_mp[maximum_index],
                        error_left,
                        error_right,
                    ),
                )

            mean_error_mp = mp.fsum(local_errors_mp) / len(
                local_errors_mp,
            )
            maximum_deviation_mp = max(
                abs(value - mean_error_mp)
                for value in local_errors_mp
            )
            if (
                os.environ.get('FCDMFT_MINIMAX_PROGRESS')
                and balance_iteration % 200 == 0
            ):
                print(
                    '[minimax] rational interval balance '
                    f'iteration={balance_iteration} '
                    'relative_spread='
                    f'{_mp_string(maximum_deviation_mp / mean_error_mp, 8)}',
                    flush=True,
                )
            if (
                maximum_deviation_mp
                <= balance_tolerance * mean_error_mp
            ):
                break
            step_mp = min(
                balance_step_scale,
                balance_step_scale
                * maximum_deviation_mp
                / mean_error_mp,
            )
            lengths_mp = [
                right - left
                for left, right in zip(
                    boundaries_mp,
                    boundaries_mp[1:],
                )
            ]
            scaled_lengths = [
                length
                * mp.power(
                    1 - step_mp,
                    (error_value - mean_error_mp)
                    / maximum_deviation_mp,
                )
                for length, error_value in zip(
                    lengths_mp,
                    local_errors_mp,
                )
            ]
            scale_mp = mp.fsum(scaled_lengths)
            cumulative = mp.mpf('0')
            interpolation_mp = []
            for length in scaled_lengths[:-1]:
                cumulative += length / scale_mp
                interpolation_mp.append(cumulative)

    high_precision_representation = build_high_precision_interpolant(
        interpolation_mp,
    )
    if high_precision_representation is None:
        return None
    support_mp, values_mp, barycentric_mp = (
        high_precision_representation
    )
    _FERMI_INTERPOLATION_CACHE[interpolation_cache_key] = tuple(
        mp.nstr(value, n=mp.mp.dps)
        for value in interpolation_mp
    )
    pole_guesses = _barycentric_denominator_poles(
        support_mp,
        barycentric_mp,
        order,
    )
    if pole_guesses is None:
        return None

    # Refine the denominator zeros in the active mpmath context, then evaluate
    # N(p) / D'(p).  This preserves the tiny low-energy lobes needed by the
    # Remez acquisition step.
    pole_residue_pairs: List[Tuple[mp.mpf, mp.mpf]] = []
    for guess in pole_guesses:
        pole = mp.mpf(guess)
        for _ in range(30):
            denominator = mp.fsum(
                weight / (pole - node) for node, weight in zip(support_mp, barycentric_mp)
            )
            denominator_derivative = -mp.fsum(
                weight / mp.power(pole - node, 2) for node, weight in zip(support_mp, barycentric_mp)
            )
            correction = denominator / denominator_derivative
            pole -= correction
            if abs(correction) <= mp.eps * max(1, abs(pole)):
                break
        if pole >= 0:
            return None
        numerator = mp.fsum(
            value * weight / (pole - node)
            for node, value, weight in zip(support_mp, values_mp, barycentric_mp)
        )
        denominator_derivative = -mp.fsum(
            weight / mp.power(pole - node, 2) for node, weight in zip(support_mp, barycentric_mp)
        )
        pole_residue_pairs.append((pole, numerator / denominator_derivative))

    pole_residue_pairs.sort(key=lambda pair: pair[0], reverse=True)
    nodes = [cutoff_mp * mp.sqrt(-pole) for pole, _ in pole_residue_pairs]
    weights = [cutoff_mp * cutoff_mp * residue for _, residue in pole_residue_pairs]
    if (
        any(not mp.isfinite(value) for value in (*nodes, *weights))
        or any(weight <= 0 for weight in weights)
        or any(right <= left for left, right in zip(nodes, nodes[1:]))
    ):
        return None
    return nodes, weights


def _interval_balanced_bosonic_seed(
    order: int,
    x_max: mp.mpf,
) -> Optional[Tuple[List[mp.mpf], List[mp.mpf]]]:
    """Bootstrap IA1 frequencies from a derivative-balanced Stieltjes fit.

    With ``z=x**2``,

    ``coth(x/2)/(2*x) = 1/z + 2*sum_m 1/(z + (2*pi*m)**2)``.

    The negative derivative of this identity is exactly the double-pole
    Stieltjes function underlying the squared IA1 frequency basis.  We fit the
    regular part with a barycentric rational function and balance its
    *derivative* error in the IA1 norm.  The zero pole starts at its exact
    weight one; the arbitrary-precision Remez solve remains free to adjust it.
    """

    if order == 1:
        return [mp.mpf('0')], [mp.mpf('1')]
    pole_count = order - 1
    if pole_count > 30:
        return None
    cutoff = mp.mpf(x_max)
    cutoff_key = mp.nstr(x_max, n=mp.mp.dps)
    interpolation_key = (
        pole_count,
        cutoff_key,
        mp.mp.dps,
    )
    if interpolation_key not in _FERMI_INTERPOLATION_CACHE:
        if _interval_balanced_fermi_seed(
            pole_count,
            x_max,
        ) is None:
            return None
    interpolation_strings = _FERMI_INTERPOLATION_CACHE.get(
        interpolation_key,
    )
    if interpolation_strings is None:
        return None
    interpolation_nodes = [
        mp.mpf(value)
        for value in interpolation_strings
    ]
    interpolation_count = 2 * pole_count
    primary = np.rint(
        np.linspace(
            0,
            interpolation_count - 1,
            pole_count + 1,
        ),
    ).astype(int)
    secondary = np.setdiff1d(
        np.arange(interpolation_count),
        primary,
        assume_unique=True,
    )

    def target_and_derivative(
        z_value: mp.mpf,
    ) -> Tuple[mp.mpf, mp.mpf]:
        x_value = cutoff * mp.sqrt(z_value)
        if abs(x_value) < mp.mpf('0.05'):
            target = (
                cutoff**2 / 12
                - cutoff**4 * z_value / 720
                + cutoff**6 * z_value**2 / 30240
                - cutoff**8 * z_value**3 / 1209600
                + cutoff**10 * z_value**4 / 47900160
            )
            derivative = (
                -cutoff**4 / 720
                + cutoff**6 * z_value / 15120
                - cutoff**8 * z_value**2 / 403200
                + cutoff**10 * z_value**3 / 11975040
            )
            return target, derivative
        exp_neg = mp.exp(-x_value)
        one_minus = -mp.expm1(-x_value)
        coth_half = (1 + exp_neg) / one_minus
        csch_sq_half = 4 * exp_neg / (one_minus * one_minus)
        target = cutoff**2 * (
            coth_half / (2 * x_value)
            - 1 / (x_value * x_value)
        )
        derivative = cutoff**4 * (
            -csch_sq_half / (8 * x_value * x_value)
            - coth_half / (4 * x_value**3)
            + 1 / x_value**4
        )
        return target, derivative

    def build_interpolant(
        nodes: Sequence[mp.mpf],
    ) -> Optional[
        Tuple[
            List[mp.mpf],
            List[mp.mpf],
            List[mp.mpf],
        ]
    ]:
        interpolation_values = [
            target_and_derivative(value)[0]
            for value in nodes
        ]
        support = [nodes[index] for index in primary]
        values = [
            interpolation_values[index]
            for index in primary
        ]
        other_nodes = [nodes[index] for index in secondary]
        other_values = [
            interpolation_values[index]
            for index in secondary
        ]
        system = mp.matrix(
            pole_count,
            pole_count + 1,
        )
        for row, (other_node, other_value) in enumerate(
            zip(other_nodes, other_values),
        ):
            for column, (node, value) in enumerate(
                zip(support, values),
            ):
                system[row, column] = (
                    other_value - value
                ) / (other_node - node)
        value_norm = mp.sqrt(
            mp.fsum(value * value for value in values),
        )
        for column, value in enumerate(values):
            system[pole_count - 1, column] = (
                value / value_norm
            )

        fixed_order = sorted(
            range(pole_count + 1),
            key=lambda index: abs(
                index - pole_count / 2
            ),
        )
        for fixed_index in fixed_order:
            reduced = mp.matrix(
                pole_count,
                pole_count,
            )
            right_hand_side = mp.matrix(
                pole_count,
                1,
            )
            for row in range(pole_count):
                right_hand_side[row] = -system[
                    row,
                    fixed_index,
                ]
                output_column = 0
                for column in range(pole_count + 1):
                    if column == fixed_index:
                        continue
                    reduced[row, output_column] = system[
                        row,
                        column,
                    ]
                    output_column += 1
            try:
                solution = mp.lu_solve(
                    reduced,
                    right_hand_side,
                )
            except (
                TypeError,
                ValueError,
                ZeroDivisionError,
            ):
                continue
            weights: List[mp.mpf] = []
            solution_index = 0
            for column in range(pole_count + 1):
                if column == fixed_index:
                    weights.append(mp.mpf('1'))
                else:
                    weights.append(
                        solution[solution_index],
                    )
                    solution_index += 1
            normalization = max(
                abs(value)
                for value in weights
            )
            if normalization != 0 and all(
                mp.isfinite(value)
                for value in weights
            ):
                return (
                    support,
                    values,
                    [
                        value / normalization
                        for value in weights
                    ],
                )
        return None

    def rational_derivative(
        z_value: mp.mpf,
        support: Sequence[mp.mpf],
        values: Sequence[mp.mpf],
        weights: Sequence[mp.mpf],
    ) -> mp.mpf:
        for hit_index, node in enumerate(support):
            if z_value == node:
                return mp.fsum(
                    (weights[index] / weights[hit_index])
                    * (values[index] - values[hit_index])
                    / (node - support[index])
                    for index in range(len(support))
                    if index != hit_index
                )
        differences = [
            z_value - node
            for node in support
        ]
        numerator = mp.fsum(
            weight * value / difference
            for weight, value, difference in zip(
                weights,
                values,
                differences,
            )
        )
        denominator = mp.fsum(
            weight / difference
            for weight, difference in zip(
                weights,
                differences,
            )
        )
        numerator_derivative = -mp.fsum(
            weight * value / difference**2
            for weight, value, difference in zip(
                weights,
                values,
                differences,
            )
        )
        denominator_derivative = -mp.fsum(
            weight / difference**2
            for weight, difference in zip(
                weights,
                differences,
            )
        )
        return (
            numerator_derivative * denominator
            - numerator * denominator_derivative
        ) / denominator**2

    sample_coordinates = [
        mp.mpf('0.5') * (
            1 - mp.cos(mp.pi * index / 16)
        )
        for index in range(17)
    ]
    best_relative_spread = mp.inf
    best_interpolation_nodes = list(interpolation_nodes)
    relaxation = mp.mpf('1')
    iterations_since_best = 0
    balance_iteration_limit = int(
        os.environ.get(
            'FCDMFT_MINIMAX_BOSON_BALANCE_ITERATIONS',
            '3000',
        )
    )
    golden_iteration_limit = int(
        os.environ.get(
            'FCDMFT_MINIMAX_BOSON_BALANCE_GOLDEN_ITERATIONS',
            '48',
        )
    )
    if balance_iteration_limit < 1:
        raise ValueError(
            'FCDMFT_MINIMAX_BOSON_BALANCE_ITERATIONS '
            'must be positive',
        )
    if golden_iteration_limit < 1:
        raise ValueError(
            'FCDMFT_MINIMAX_BOSON_BALANCE_GOLDEN_ITERATIONS '
            'must be positive',
        )
    for balance_iteration in range(
        balance_iteration_limit,
    ):
        representation = build_interpolant(
            interpolation_nodes,
        )
        if representation is None:
            return None
        support, values, barycentric_weights = (
            representation
        )

        def weighted_derivative_error(
            z_value: mp.mpf,
        ) -> mp.mpf:
            _, target_derivative = (
                target_and_derivative(z_value)
            )
            approximation_derivative = rational_derivative(
                z_value,
                support,
                values,
                barycentric_weights,
            )
            x_value = cutoff * mp.sqrt(z_value)
            factor = (
                z_value
                * mp.tanh(x_value / 2) ** 2
                / cutoff**2
            )
            return factor * abs(
                -target_derivative
                + approximation_derivative
            )

        boundaries = [
            mp.mpf('0'),
            *interpolation_nodes,
            mp.mpf('1'),
        ]
        local_errors: List[mp.mpf] = []
        for left, right in zip(
            boundaries,
            boundaries[1:],
        ):
            samples = [
                left + (right - left) * coordinate
                for coordinate in sample_coordinates
            ]
            errors = [
                weighted_derivative_error(value)
                for value in samples
            ]
            maximum_index = max(
                range(len(errors)),
                key=errors.__getitem__,
            )
            bracket_left = samples[
                max(0, maximum_index - 1)
            ]
            bracket_right = samples[
                min(
                    len(samples) - 1,
                    maximum_index + 1,
                )
            ]
            golden_ratio = (mp.sqrt(5) - 1) / 2
            interior_left = (
                bracket_right
                - golden_ratio
                * (bracket_right - bracket_left)
            )
            interior_right = (
                bracket_left
                + golden_ratio
                * (bracket_right - bracket_left)
            )
            error_left = weighted_derivative_error(
                interior_left,
            )
            error_right = weighted_derivative_error(
                interior_right,
            )
            # The interval geometry is balanced only to 1e-14 before the
            # arbitrary-precision Remez solve.  Forty-eight golden-section
            # steps locate each smooth lobe to about 1e-10 of its bracket,
            # already several guard digits beyond that bootstrap target.
            for _golden_iteration in range(
                golden_iteration_limit,
            ):
                if error_left < error_right:
                    bracket_left = interior_left
                    interior_left = interior_right
                    error_left = error_right
                    interior_right = (
                        bracket_left
                        + golden_ratio
                        * (bracket_right - bracket_left)
                    )
                    error_right = weighted_derivative_error(
                        interior_right,
                    )
                else:
                    bracket_right = interior_right
                    interior_right = interior_left
                    error_right = error_left
                    interior_left = (
                        bracket_right
                        - golden_ratio
                        * (bracket_right - bracket_left)
                    )
                    error_left = weighted_derivative_error(
                        interior_left,
                    )
            local_errors.append(
                max(
                    errors[maximum_index],
                    error_left,
                    error_right,
                ),
            )

        mean_error = mp.fsum(local_errors) / len(
            local_errors,
        )
        maximum_deviation = max(
            abs(value - mean_error)
            for value in local_errors
        )
        if (
            os.environ.get('FCDMFT_MINIMAX_PROGRESS')
            and balance_iteration % 200 == 0
        ):
            print(
                '[minimax] bosonic interval balance '
                f'iteration={balance_iteration} '
                'relative_spread='
                f'{_mp_string(maximum_deviation / mean_error, 8)}',
                flush=True,
            )
        relative_spread = maximum_deviation / mean_error
        if (
            relative_spread <= mp.mpf('1e-14')
        ):
            break
        if relative_spread < best_relative_spread:
            best_relative_spread = relative_spread
            best_interpolation_nodes = list(
                interpolation_nodes,
            )
            iterations_since_best = 0
            relaxation = min(
                mp.mpf('2'),
                relaxation * mp.mpf('1.02'),
            )
        else:
            iterations_since_best += 1
        if iterations_since_best >= 100:
            # Once rollback has reduced the relaxation to the point where the
            # same geometry is reproduced, further BRASIL iterations cannot
            # improve the seed.  Hand the best admissible geometry to Remez
            # instead of spending the remainder of the 3000-iteration budget
            # in an exact orbit.
            break
        if (
            relative_spread
            > best_relative_spread
            * (1 + mp.mpf('1e-8'))
        ):
            # A fixed BRASIL relaxation can orbit the solution once the
            # interval errors are close.  Restore the best geometry and reduce
            # the relaxation, making the interval-length iteration monotone
            # without changing the rational interpolant being optimized.
            interpolation_nodes = list(
                best_interpolation_nodes,
            )
            relaxation = max(
                mp.mpf('1e-5'),
                relaxation / 2,
            )
            continue
        step = min(
            mp.mpf('0.1'),
            relaxation * relative_spread,
        )
        lengths = [
            right - left
            for left, right in zip(
                boundaries,
                boundaries[1:],
            )
        ]
        scaled_lengths = [
            length
            * mp.power(
                1 - step,
                (error - mean_error)
                / maximum_deviation,
            )
            for length, error in zip(
                lengths,
                local_errors,
            )
        ]
        total_length = mp.fsum(scaled_lengths)
        cumulative = mp.mpf('0')
        interpolation_nodes = []
        for length in scaled_lengths[:-1]:
            cumulative += length / total_length
            interpolation_nodes.append(cumulative)

    if best_relative_spread < relative_spread:
        interpolation_nodes = best_interpolation_nodes
    representation = build_interpolant(
        interpolation_nodes,
    )
    if representation is None:
        return None
    support, values, barycentric_weights = representation
    pole_guesses = _barycentric_denominator_poles(
        support,
        barycentric_weights,
        pole_count,
    )
    if pole_guesses is None:
        return None

    pole_residue_pairs = []
    for guess in pole_guesses:
        pole = mp.mpf(guess)
        for _ in range(30):
            denominator = mp.fsum(
                weight / (pole - node)
                for node, weight in zip(
                    support,
                    barycentric_weights,
                )
            )
            denominator_derivative = -mp.fsum(
                weight / (pole - node) ** 2
                for node, weight in zip(
                    support,
                    barycentric_weights,
                )
            )
            correction = (
                denominator
                / denominator_derivative
            )
            pole -= correction
            if abs(correction) <= mp.eps * max(
                1,
                abs(pole),
            ):
                break
        numerator = mp.fsum(
            value * weight / (pole - node)
            for node, value, weight in zip(
                support,
                values,
                barycentric_weights,
            )
        )
        denominator_derivative = -mp.fsum(
            weight / (pole - node) ** 2
            for node, weight in zip(
                support,
                barycentric_weights,
            )
        )
        residue = numerator / denominator_derivative
        if pole >= 0 or residue <= 0:
            return None
        pole_residue_pairs.append(
            (pole, residue),
        )
    pole_residue_pairs.sort(
        key=lambda pair: pair[0],
        reverse=True,
    )
    positive_nodes = [
        cutoff * mp.sqrt(-pole)
        for pole, _ in pole_residue_pairs
    ]
    positive_weights = [
        residue
        for _, residue in pole_residue_pairs
    ]
    if any(
        right <= left
        for left, right in zip(
            positive_nodes,
            positive_nodes[1:],
        )
    ):
        return None
    return (
        [mp.mpf('0'), *positive_nodes],
        [mp.mpf('1'), *positive_weights],
    )


def _positive_float64_weight_fit(
    family: str,
    nodes: Sequence[mp.mpf],
    x_max: mp.mpf,
) -> List[mp.mpf]:
    """Get a deterministic positive bootstrap; final optimization remains mp."""

    cutoff = float(x_max)
    x = np.expm1(np.linspace(0.0, np.log1p(cutoff), max(1200, 120 * len(nodes))))
    exp_neg = np.exp(-x)
    denominator = 1.0 + exp_neg
    tanh_half = -np.expm1(-x) / denominator
    node_array = np.asarray([float(value) for value in nodes])
    if family == F_FREQUENCY:
        target = 0.5 * tanh_half
        design = x[:, None] / (np.square(x[:, None]) + np.square(node_array[None, :]))
        fallback = np.full(len(nodes), 2.0)
    else:
        sech_sq_half = 4.0 * exp_neg / np.square(denominator)
        ratio = np.divide(
            tanh_half,
            x,
            out=np.full_like(x, 0.5),
            where=x != 0.0,
        )
        target = ratio / 4.0 + sech_sq_half / 8.0
        xx = x[:, None]
        frequency_denominator = np.square(xx) + np.square(node_array[None, :])
        basis = np.divide(
            xx * tanh_half[:, None],
            frequency_denominator,
            out=np.zeros_like(frequency_denominator),
            where=frequency_denominator != 0.0,
        )
        if node_array[0] == 0.0:
            basis[x == 0.0, 0] = 0.5
        design = np.square(basis)
        fallback = np.r_[1.0, np.full(len(nodes) - 1, 2.0)]
    try:
        fitted = np.linalg.lstsq(design, target, rcond=1.0e-13)[0]
        if np.all(np.isfinite(fitted)) and np.all(fitted > 0.0):
            fallback = fitted
    except np.linalg.LinAlgError:
        pass
    return [mp.mpf(str(value)) for value in fallback]


def _seed_values(
    family: str,
    order: int,
    seed: Any,
) -> Optional[Tuple[List[mp.mpf], List[mp.mpf]]]:
    if seed is None:
        return None
    if isinstance(seed, MinimaxQuadrature):
        if seed.family != family or seed.order != order:
            return None
        return (
            [mp.mpf(value) for value in seed.nodes],
            [mp.mpf(value) for value in seed.weights],
        )
    if isinstance(seed, Mapping):
        try:
            nodes = [mp.mpf(value) for value in seed['nodes']]
            weights = [mp.mpf(value) for value in seed['weights']]
        except (KeyError, TypeError, ValueError):
            return None
        if len(nodes) == order and len(weights) == order:
            if family == IA1_BOSONIC_FREQUENCY:
                nodes[0] = mp.mpf('0')
            return nodes, weights
    return None


def _reference_points(
    family: str,
    order: int,
    upper: mp.mpf,
) -> List[mp.mpf]:
    count = _expected_alternants(family, order)
    z_max = mp.log1p(upper)
    references: List[mp.mpf] = []
    if family == F_FREQUENCY:
        for index in range(count):
            theta = (mp.mpf(index) + mp.mpf('0.5')) * mp.pi / count
            z_value = mp.mpf('0.5') * z_max * (1 - mp.cos(theta))
            references.append(mp.expm1(z_value))
        references[-1] = upper
    else:
        if count == 1:  # unreachable for the certified families
            return [mp.mpf('0')]
        for index in range(count):
            theta = mp.mpf(index) * mp.pi / (count - 1)
            z_value = mp.mpf('0.5') * z_max * (1 - mp.cos(theta))
            references.append(mp.expm1(z_value))
    return references


def _valid_parameters(
    family: str,
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
    error: mp.mpf,
) -> bool:
    if error <= 0 or any(weight <= 0 or not mp.isfinite(weight) for weight in weights):
        return False
    if any(not mp.isfinite(node) for node in nodes):
        return False
    if any(right <= left for left, right in zip(nodes[:-1], nodes[1:])):
        return False
    if family == IA1_TIME:
        return nodes[0] > 0 and nodes[-1] < mp.mpf('0.5')
    if family == IA1_BOSONIC_FREQUENCY:
        return nodes[0] == 0 and (len(nodes) == 1 or nodes[1] > 0)
    return nodes[0] > 0


def _linear_alternating_start(
    family: str,
    references: Sequence[mp.mpf],
    signs: List[int],
    nodes: Sequence[mp.mpf],
    fallback_weights: Sequence[mp.mpf],
    *,
    preserve_complete_alternant: bool = True,
) -> Tuple[List[mp.mpf], mp.mpf, List[int]]:
    rows = len(references)
    order = len(nodes)
    matrix = mp.matrix(rows, order + 1)
    target_vector = mp.matrix(rows, 1)
    for row, x_value in enumerate(references):
        target, terms, _, _, _ = _target_and_terms(family, x_value, nodes)
        target_vector[row] = target
        for column, term in enumerate(terms):
            matrix[row, column] = term
        matrix[row, order] = signs[row]
    fallback_residuals = [_residual(family, x_value, nodes, fallback_weights) for x_value in references]
    fallback_scale = max(abs(value) for value in fallback_residuals)
    if mp.fsum(residual * sign for residual, sign in zip(fallback_residuals, signs)) < 0:
        signs = [-value for value in signs]
        for row, sign in enumerate(signs):
            matrix[row, order] = sign
    if (
        preserve_complete_alternant
        and all(
            residual * sign > 0
            for residual, sign in zip(
                fallback_residuals,
                signs,
            )
        )
    ):
        # A bootstrap that already owns a complete alternant is more valuable
        # than a fixed-node linear refit.  The latter can lower the error at
        # the supplied points while deleting a tiny boundary lobe between
        # them, precisely where high-order finite-temperature grids are most
        # delicate.  Let the full nonlinear solve equalize this alternant.
        error = mp.fsum(abs(value) for value in fallback_residuals) / len(
            fallback_residuals,
        )
        return list(fallback_weights), error, signs
    try:
        column_scales = [
            max(
                mp.power(
                    10,
                    -mp.mp.dps + 10,
                ),
                max(
                    abs(matrix[row, column])
                    for row in range(rows)
                ),
            )
            for column in range(order + 1)
        ]
        scaled_matrix = mp.matrix(
            rows,
            order + 1,
        )
        for row in range(rows):
            for column in range(order + 1):
                scaled_matrix[row, column] = (
                    matrix[row, column]
                    / column_scales[column]
                )
        scaled_solution, _ = mp.qr_solve(
            scaled_matrix,
            target_vector,
        )
        solution = [
            scaled_solution[index]
            / column_scales[index]
            for index in range(order + 1)
        ]
        weights = [
            solution[index]
            for index in range(order)
        ]
        error = solution[order]
        if error < 0:
            signs = [-value for value in signs]
            error = -error
        # On a non-adapted reference set, an overdetermined linear fit can
        # collapse E toward zero and attract Newton to a Gaussian-quadrature
        # stationary point instead of an alternant.  Retain it only when the
        # amplitude is material relative to the supplied positive bootstrap.
        if _valid_parameters(family, nodes, weights, error) and error >= fallback_scale * mp.mpf('1e-4'):
            return weights, error, signs
    except (
        TypeError,
        ValueError,
        ZeroDivisionError,
    ):
        pass

    weights = list(fallback_weights)
    residuals = fallback_residuals
    error = max(
        mp.mpf('1e-20'),
        mp.fsum(abs(value) for value in residuals) / len(residuals),
    )
    return weights, error, signs


def _ia1_term_second_derivatives(
    family: str,
    x: mp.mpf,
    nodes: Sequence[mp.mpf],
) -> Tuple[mp.mpf, List[mp.mpf], List[mp.mpf]]:
    """Return IA1 target xx, term x-node, and term xx derivatives."""

    exp_neg = mp.exp(-x)
    denominator = 1 + exp_neg
    tanh_half = -mp.expm1(-x) / denominator
    sech_sq_half = (
        4 * exp_neg
        / (denominator * denominator)
    )
    series_threshold = mp.power(
        10,
        -max(6, mp.mp.dps // 6),
    )
    if abs(x) < series_threshold:
        x_sq = x * x
        target_second = (
            -mp.mpf(1) / 12
            + mp.mpf(3) * x_sq / 40
            - mp.mpf(17) * x_sq * x_sq / 672
        )
    else:
        target_second = (
            -sech_sq_half * tanh_half / (8 * x)
            - sech_sq_half / (4 * x * x)
            + tanh_half / (2 * x**3)
            + sech_sq_half * tanh_half**2 / 8
            - sech_sq_half**2 / 16
        )

    mixed_derivatives: List[mp.mpf] = []
    second_derivatives: List[mp.mpf] = []
    if family == IA1_BOSONIC_FREQUENCY:
        for nu in nodes:
            if x == 0:
                if nu == 0:
                    basis = mp.mpf('0.5')
                    basis_x = mp.mpf('0')
                    basis_xx = -mp.mpf(1) / 12
                else:
                    basis = mp.mpf('0')
                    basis_x = mp.mpf('0')
                    basis_xx = 1 / (nu * nu)
                basis_node = mp.mpf('0')
                basis_x_node = mp.mpf('0')
            else:
                denominator = x * x + nu * nu
                numerator = x * tanh_half
                numerator_x = (
                    tanh_half
                    + mp.mpf('0.5')
                    * x
                    * sech_sq_half
                )
                numerator_xx = (
                    sech_sq_half
                    - mp.mpf('0.5')
                    * x
                    * tanh_half
                    * sech_sq_half
                )
                basis = numerator / denominator
                basis_x = (
                    numerator_x / denominator
                    - 2
                    * x
                    * numerator
                    / denominator**2
                )
                if (
                    nu == 0
                    and abs(x) < series_threshold
                ):
                    x_sq = x * x
                    basis_xx = (
                        -mp.mpf(1) / 12
                        + x_sq / 20
                        - mp.mpf(17)
                        * x_sq
                        * x_sq
                        / 1344
                    )
                else:
                    basis_xx = (
                        numerator_xx / denominator
                        - 4
                        * x
                        * numerator_x
                        / denominator**2
                        - 2
                        * numerator
                        / denominator**2
                        + 8
                        * x
                        * x
                        * numerator
                        / denominator**3
                    )
                basis_node = (
                    -2
                    * nu
                    * numerator
                    / denominator**2
                )
                basis_x_node = (
                    -2
                    * nu
                    * numerator_x
                    / denominator**2
                    + 8
                    * nu
                    * x
                    * numerator
                    / denominator**3
                )
            mixed_derivatives.append(
                2
                * (
                    basis_node * basis_x
                    + basis * basis_x_node
                )
            )
            second_derivatives.append(
                2
                * (
                    basis_x * basis_x
                    + basis * basis_xx
                )
            )
        return (
            target_second,
            mixed_derivatives,
            second_derivatives,
        )

    if family != IA1_TIME:
        raise ValueError(
            'Stationary refinement is defined only for IA1 families',
        )

    for tau in nodes:
        first = mp.exp(-x * tau)
        second = mp.exp(-x * (1 - tau))
        numerator = mp.mpf('0.5') * (
            first + second
        )
        numerator_x = -mp.mpf('0.5') * (
            tau * first
            + (1 - tau) * second
        )
        numerator_xx = mp.mpf('0.5') * (
            tau * tau * first
            + (1 - tau) ** 2 * second
        )
        basis = numerator / denominator
        basis_x = (
            numerator_x / denominator
            + numerator * exp_neg
            / denominator**2
        )
        basis_xx = (
            numerator_xx / denominator
            - numerator * exp_neg
            / denominator**2
            + 2 * numerator_x * exp_neg
            / denominator**2
            + 2 * numerator * exp_neg**2
            / denominator**3
        )

        node_numerator = (
            mp.mpf('0.5')
            * x
            * (-first + second)
        )
        node_numerator_x = mp.mpf('0.5') * (
            -first
            + second
            + x
            * (
                tau * first
                - (1 - tau) * second
            )
        )
        basis_node = (
            node_numerator / denominator
        )
        basis_x_node = (
            node_numerator_x / denominator
            + node_numerator * exp_neg
            / denominator**2
        )
        mixed_derivatives.append(
            2
            * (
                basis_node * basis_x
                + basis * basis_x_node
            )
        )
        second_derivatives.append(
            2
            * (
                basis_x * basis_x
                + basis * basis_xx
            )
        )
    return (
        target_second,
        mixed_derivatives,
        second_derivatives,
    )


def _residual_second_derivative(
    family: str,
    x: mp.mpf,
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
) -> mp.mpf:
    """Return the second ``x`` derivative of a quadrature residual."""

    if family in (
        IA1_TIME,
        IA1_BOSONIC_FREQUENCY,
    ):
        (
            target_second,
            _,
            term_second,
        ) = _ia1_term_second_derivatives(
            family,
            x,
            nodes,
        )
        return target_second - mp.fsum(
            weight * derivative
            for weight, derivative in zip(
                weights,
                term_second,
            )
        )

    if family != F_FREQUENCY:
        raise ValueError(
            f'Unknown minimax family {family!r}',
        )
    exp_neg = mp.exp(-x)
    denominator = 1 + exp_neg
    tanh_half = (
        -mp.expm1(-x) / denominator
    )
    sech_sq_half = (
        4 * exp_neg / denominator**2
    )
    target_second = (
        -mp.mpf('0.25')
        * sech_sq_half
        * tanh_half
    )
    term_second = [
        2
        * x
        * (x * x - 3 * node * node)
        / (x * x + node * node) ** 3
        for node in nodes
    ]
    return target_second - mp.fsum(
        weight * derivative
        for weight, derivative in zip(
            weights,
            term_second,
        )
    )


def _stationary_ia1_bootstrap(
    family: str,
    nodes: Sequence[mp.mpf],
    initial_weights: Sequence[mp.mpf],
    references: Sequence[mp.mpf],
    tolerance: mp.mpf,
    *,
    max_iterations: int = 30,
    log_positive_parameters: Optional[
        bool
    ] = None,
    endpoint_error_scale: mp.mpf = mp.mpf('1'),
    error_scales: Optional[
        Sequence[mp.mpf]
    ] = None,
    allow_signed_error_scales: bool = False,
    stationary_stall_limit: Optional[int] = None,
) -> _Iterate:
    """Jointly refine IA1 nodes and predicted residual extrema.

    Remez normally alternates a fixed-reference solve with an extrema search.
    At an order bifurcation, many predicted reference points may not yet be
    stationary, so the exchange can discard useful multi-order geometry.  The
    derivative equations are diagonal in their reference locations; eliminate
    those steps to retain the ordinary ``2*n+1`` Newton system size.
    """

    if family not in (
        IA1_TIME,
        IA1_BOSONIC_FREQUENCY,
    ):
        raise ValueError(
            'Stationary refinement is defined only for IA1 families',
        )
    endpoint_error_scale = mp.mpf(
        endpoint_error_scale,
    )
    if (
        not mp.isfinite(endpoint_error_scale)
        or endpoint_error_scale <= 0
        or endpoint_error_scale > 1
    ):
        raise ValueError(
            'endpoint_error_scale must satisfy 0 < value <= 1',
        )
    if (
        error_scales is not None
        and endpoint_error_scale != 1
    ):
        raise ValueError(
            'Specify endpoint_error_scale or error_scales, not both',
        )
    order = len(nodes)
    node_indices = list(
        _variable_node_indices(family, order),
    )
    expected = _expected_alternants(
        family,
        order,
    )
    if (
        len(references) != expected
        or references[0] != 0
        or any(
            right <= left
            for left, right in zip(
                references,
                references[1:],
            )
        )
    ):
        raise _AttemptFailure(
            'Stationary IA1 bootstrap requires ordered endpoint references',
        )
    signs = [
        1 if index % 2 == 0 else -1
        for index in range(expected)
    ]
    if error_scales is not None:
        error_scale_values = [
            mp.mpf(value)
            for value in error_scales
        ]
        if (
            len(error_scale_values) != expected
            or any(
                not mp.isfinite(value)
                or (
                    value < -1
                    if allow_signed_error_scales
                    else value <= 0
                )
                or value > 1
                for value in error_scale_values
            )
        ):
            raise ValueError(
                'error_scales must contain one value in '
                + (
                    '[-1, 1] '
                    if allow_signed_error_scales
                    else '(0, 1] '
                )
                + 'per alternant',
            )
        signs = [
            sign * scale
            for sign, scale in zip(
                signs,
                error_scale_values,
            )
        ]
    elif endpoint_error_scale != 1:
        signs[-1] *= endpoint_error_scale
    weights, error, signs = (
        _linear_alternating_start(
            family,
            references,
            signs,
            nodes,
            initial_weights,
        )
    )
    supplied_weights = list(initial_weights)
    supplied_signs = list(signs)
    supplied_residuals = [
        _residual(
            family,
            location,
            nodes,
            supplied_weights,
        )
        for location in references
    ]
    supplied_error = (
        mp.fsum(
            sign * value
            for sign, value in zip(
                supplied_signs,
                supplied_residuals,
            )
        )
        / mp.fsum(
            sign * sign
            for sign in supplied_signs
        )
    )
    if supplied_error < 0:
        supplied_error = -supplied_error
        supplied_signs = [
            -sign
            for sign in supplied_signs
        ]

    def input_merit(
        candidate_weights: Sequence[mp.mpf],
        candidate_error: mp.mpf,
        candidate_signs: Sequence[int],
    ) -> mp.mpf:
        return max(
            max(
                abs(
                    _residual(
                        family,
                        location,
                        nodes,
                        candidate_weights,
                    )
                    - sign * candidate_error
                )
                for location, sign in zip(
                    references,
                    candidate_signs,
                )
            ),
            max(
                (
                    abs(
                        _residual_derivative(
                            family,
                            location,
                            nodes,
                            candidate_weights,
                        )
                    )
                    for location in references[1:-1]
                ),
                default=mp.mpf('0'),
            ),
        )

    linear_merit = input_merit(
        weights,
        error,
        signs,
    )
    supplied_merit = input_merit(
        supplied_weights,
        supplied_error,
        supplied_signs,
    )
    if (
        supplied_error > 0
        and _valid_parameters(
            family,
            nodes,
            supplied_weights,
            supplied_error,
        )
        and supplied_merit < linear_merit
    ):
        weights = supplied_weights
        error = supplied_error
        signs = supplied_signs
        if os.environ.get(
            'FCDMFT_MINIMAX_PROGRESS',
        ):
            print(
                '[minimax] stationary bootstrap retained '
                'supplied weights merit='
                f'{_mp_string(supplied_merit, 8)} '
                'linear_merit='
                f'{_mp_string(linear_merit, 8)}',
                flush=True,
            )
    current_nodes = list(nodes)
    current_weights = list(weights)
    current_references = list(references)
    current_error = error
    parameter_count = expected
    total_iterations = 0
    # At high order on a short interval, time nodes and weights span many
    # relative scales while retaining ample distance from their domain
    # boundaries.  Log-positive nodes/weights and ordered reference gaps are
    # substantially better conditioned there.  For long intervals the outer
    # time nodes crowd 1/2, so physical steps with an explicit line search
    # remain the stable choice.
    short_interval_high_order_time = (
        family == IA1_TIME
        and order >= 24
        and references[-1] <= 10 * order
    )
    ordered_reference_setting = os.environ.get(
        'FCDMFT_MINIMAX_ORDERED_REFERENCE_GAPS',
    )
    ordered_reference_gaps = (
        (
            family == IA1_BOSONIC_FREQUENCY
            or short_interval_high_order_time
        )
        if ordered_reference_setting is None
        else (
            ordered_reference_setting.strip().lower()
            not in ('', '0', 'false', 'no')
        )
    )
    ordered_gap_setting = os.environ.get(
        'FCDMFT_MINIMAX_ORDERED_GAP_PARAMETERS',
    )
    ordered_gap_parameters = (
        ordered_gap_setting is None
        or ordered_gap_setting.strip().lower()
        not in ('', '0', 'false', 'no')
    )
    raw_node_setting = os.environ.get(
        'FCDMFT_MINIMAX_STATIONARY_RAW_NODES',
    )
    raw_node_parameters = (
        (
            family == IA1_TIME
            and order >= 24
            and not short_interval_high_order_time
        )
        if raw_node_setting is None
        else (
            raw_node_setting.strip().lower()
            not in ('', '0', 'false', 'no')
        )
    )
    if raw_node_parameters:
        ordered_gap_parameters = False
    if log_positive_parameters is None:
        stationary_log_setting = os.environ.get(
            'FCDMFT_MINIMAX_STATIONARY_LOG_PARAMETERS',
        )
        log_positive_parameters = (
            family == IA1_TIME
            and (
                order < 24
                or short_interval_high_order_time
            )
            if stationary_log_setting is None
            else (
                stationary_log_setting.strip().lower()
                not in ('', '0', 'false', 'no')
            )
        )

    def equation_values(
        candidate_nodes: Sequence[mp.mpf],
        candidate_weights: Sequence[mp.mpf],
        candidate_error: mp.mpf,
        candidate_references: Sequence[mp.mpf],
    ) -> List[mp.mpf]:
        values = [
            _residual(
                family,
                location,
                candidate_nodes,
                candidate_weights,
            )
            - sign * candidate_error
            for location, sign in zip(
                candidate_references,
                signs,
            )
        ]
        values.extend(
            _residual_derivative(
                family,
                location,
                candidate_nodes,
                candidate_weights,
            )
            for location in candidate_references[1:-1]
        )
        return values

    stationary_stalls = 0
    active_stationary_stall_limit = (
        _stationary_stall_limit(order)
        if stationary_stall_limit is None
        else int(stationary_stall_limit)
    )
    if active_stationary_stall_limit < 1:
        raise ValueError(
            'stationary_stall_limit must be positive',
        )
    constrained_stagnation = False
    for stationary_iteration in range(
        max_iterations,
    ):
        reference_gaps = [
            right - left
            for left, right in zip(
                current_references,
                current_references[1:],
            )
        ]
        internal_reference_count = (
            parameter_count - 2
        )
        reference_transform = mp.eye(
            internal_reference_count,
        )
        if (
            ordered_reference_gaps
            and internal_reference_count
        ):
            reference_upper = (
                current_references[-1]
            )
            reference_transform = mp.matrix(
                internal_reference_count,
                internal_reference_count,
            )
            for location_offset in range(
                internal_reference_count,
            ):
                location = current_references[
                    location_offset + 1
                ]
                for gap_offset in range(
                    internal_reference_count,
                ):
                    reference_transform[
                        location_offset,
                        gap_offset,
                    ] = reference_gaps[
                        gap_offset
                    ] * (
                        (
                            1
                            if gap_offset
                            <= location_offset
                            else 0
                        )
                        - location
                        / reference_upper
                    )
        if ordered_gap_parameters:
            if family == IA1_TIME:
                node_gaps = [
                    current_nodes[0],
                    *[
                        right - left
                        for left, right in zip(
                            current_nodes,
                            current_nodes[1:],
                        )
                    ],
                ]
            else:
                previous_node = mp.mpf('0')
                node_gaps = []
                for node_index in node_indices:
                    node_gaps.append(
                        current_nodes[node_index]
                        - previous_node,
                    )
                    previous_node = current_nodes[
                        node_index
                    ]
        else:
            node_gaps = []

        def assign_node_columns(
            matrix: mp.matrix,
            row: int,
            physical_derivatives: Sequence[mp.mpf],
        ) -> None:
            if ordered_gap_parameters:
                if family == IA1_TIME:
                    for offset, gap in enumerate(
                        node_gaps,
                    ):
                        matrix[
                            row,
                            order + offset,
                        ] = gap * mp.fsum(
                            derivative
                            * (
                                (
                                    1
                                    if offset
                                    <= node_offset
                                    else 0
                                )
                                - 2
                                * current_nodes[
                                    node_index
                                ]
                            )
                            for node_offset, (
                                node_index,
                                derivative,
                            ) in enumerate(
                                zip(
                                    node_indices,
                                    physical_derivatives,
                                )
                            )
                        )
                else:
                    for offset, gap in enumerate(
                        node_gaps,
                    ):
                        matrix[
                            row,
                            order + offset,
                        ] = gap * mp.fsum(
                            physical_derivatives[
                                offset:
                            ],
                        )
                return
            for offset, (
                node_index,
                derivative,
            ) in enumerate(
                zip(
                    node_indices,
                    physical_derivatives,
                )
            ):
                node = current_nodes[node_index]
                node_scale = (
                    mp.mpf('1')
                    if raw_node_parameters
                    else (
                        node * (1 - 2 * node)
                        if family == IA1_TIME
                        else node
                    )
                )
                matrix[
                    row,
                    order + offset,
                ] = derivative * node_scale

        value_jacobian = mp.matrix(
            parameter_count,
            parameter_count,
        )
        value_equations = mp.matrix(
            parameter_count,
            1,
        )
        derivative_jacobian = mp.matrix(
            parameter_count - 2,
            parameter_count,
        )
        derivative_equations = mp.matrix(
            parameter_count - 2,
            1,
        )
        reference_curvatures: List[mp.mpf] = []

        for row, (location, sign) in enumerate(
            zip(current_references, signs),
        ):
            (
                target,
                terms,
                node_derivatives,
                target_dx,
                term_dx,
            ) = _target_and_terms(
                family,
                location,
                current_nodes,
            )
            residual = target - mp.fsum(
                weight * term
                for weight, term in zip(
                    current_weights,
                    terms,
                )
            )
            value_equations[row] = (
                residual - sign * current_error
            )
            for column, term in enumerate(terms):
                value_jacobian[row, column] = (
                    -term
                    * (
                        current_weights[column]
                        if log_positive_parameters
                        else 1
                    )
                )
            assign_node_columns(
                value_jacobian,
                row,
                [
                    -current_weights[node_index]
                    * node_derivatives[node_index]
                    for node_index in node_indices
                ],
            )
            value_jacobian[
                row,
                parameter_count - 1,
            ] = -sign

            if 0 < row < parameter_count - 1:
                derivative_row = row - 1
                derivative_value = (
                    target_dx
                    - mp.fsum(
                        weight * derivative
                        for weight, derivative in zip(
                            current_weights,
                            term_dx,
                        )
                    )
                )
                derivative_equations[
                    derivative_row
                ] = derivative_value
                for column, derivative in enumerate(
                    term_dx,
                ):
                    derivative_jacobian[
                        derivative_row,
                        column,
                    ] = (
                        -derivative
                        * (
                            current_weights[column]
                            if log_positive_parameters
                            else 1
                        )
                    )
                (
                    target_second,
                    mixed_derivatives,
                    second_derivatives,
                ) = _ia1_term_second_derivatives(
                    family,
                    location,
                    current_nodes,
                )
                assign_node_columns(
                    derivative_jacobian,
                    derivative_row,
                    [
                        -current_weights[node_index]
                        * mixed_derivatives[node_index]
                        for node_index in node_indices
                    ],
                )
                derivative_jacobian[
                    derivative_row,
                    parameter_count - 1,
                ] = 0
                reference_curvatures.append(
                    target_second
                    - mp.fsum(
                        weight * second_derivative
                        for weight, second_derivative in zip(
                            current_weights,
                            second_derivatives,
                        )
                    )
                )

        all_equations = [
            value_equations[index]
            for index in range(parameter_count)
        ] + [
            derivative_equations[index]
            for index in range(parameter_count - 2)
        ]
        merit = max(abs(value) for value in all_equations)
        objective = mp.fsum(
            abs(value) ** 2
            for value in all_equations
        )
        if os.environ.get(
            'FCDMFT_MINIMAX_PROGRESS'
        ):
            print(
                f'[minimax] stationary-{family}-newton '
                f'iteration={stationary_iteration} '
                f'merit={_mp_string(merit, 8)}',
                flush=True,
            )
        if merit <= tolerance:
            output_error = current_error
            output_signs = list(signs)
            if output_error < 0:
                output_error = -output_error
                output_signs = [
                    -sign
                    for sign in output_signs
                ]
            return _Iterate(
                nodes=current_nodes,
                weights=current_weights,
                error=output_error,
                references=current_references,
                signs=output_signs,
                newton_iterations=total_iterations,
            )
        curvature_floor = mp.power(
            10,
            -mp.mp.dps + 15,
        )
        if any(
            abs(value) <= curvature_floor
            for value in reference_curvatures
        ):
            break

        reduced_jacobian = mp.matrix(
            value_jacobian,
        )
        reduced_rhs = mp.matrix(
            parameter_count,
            1,
        )
        for row in range(parameter_count):
            reduced_rhs[row] = -value_equations[row]
        for internal_index in range(
            parameter_count - 2,
        ):
            value_row = internal_index + 1
            factor = (
                derivative_equations[internal_index]
                / reference_curvatures[internal_index]
            )
            for column in range(parameter_count):
                reduced_jacobian[
                    value_row,
                    column,
                ] -= (
                    factor
                    * derivative_jacobian[
                        internal_index,
                        column,
                    ]
                )
            reduced_rhs[value_row] += (
                factor
                * derivative_equations[internal_index]
            )

        scales: List[mp.mpf] = []
        scaled_jacobian = mp.matrix(
            parameter_count,
            parameter_count,
        )
        tiny = mp.power(10, -mp.mp.dps + 10)
        for column in range(parameter_count):
            scale = max(
                tiny,
                max(
                    abs(
                        reduced_jacobian[row, column]
                    )
                    for row in range(parameter_count)
                ),
            )
            scales.append(scale)
            for row in range(parameter_count):
                scaled_jacobian[row, column] = (
                    reduced_jacobian[row, column]
                    / scale
                )
        try:
            scaled_step = mp.lu_solve(
                scaled_jacobian,
                reduced_rhs,
            )
        except (
            TypeError,
            ValueError,
            ZeroDivisionError,
        ):
            break
        base_step = [
            scaled_step[index] / scales[index]
            for index in range(parameter_count)
        ]
        physical_reference_step = []
        for internal_index in range(
            parameter_count - 2,
        ):
            coupling = mp.fsum(
                derivative_jacobian[
                    internal_index,
                    column,
                ]
                * base_step[column]
                for column in range(parameter_count)
            )
            physical_reference_step.append(
                (
                    -derivative_equations[
                        internal_index
                    ]
                    - coupling
                )
                / reference_curvatures[
                    internal_index
                ],
            )
        if (
            ordered_reference_gaps
            and internal_reference_count
        ):
            try:
                transformed_reference_step = (
                    mp.lu_solve(
                        reference_transform,
                        mp.matrix(
                            physical_reference_step,
                        ),
                    )
                )
            except (
                TypeError,
                ValueError,
                ZeroDivisionError,
            ):
                break
            reference_step = [
                transformed_reference_step[index]
                for index in range(
                    internal_reference_count,
                )
            ]
        else:
            reference_step = (
                physical_reference_step
            )

        def stationary_candidate(
            candidate_base_step: Sequence[mp.mpf],
            candidate_reference_step: Sequence[mp.mpf],
            alpha: mp.mpf,
        ) -> Tuple[
            List[mp.mpf],
            List[mp.mpf],
            mp.mpf,
            List[mp.mpf],
        ]:
            candidate_weights = [
                (
                    weight
                    * mp.exp(
                        alpha
                        * candidate_base_step[index]
                    )
                    if log_positive_parameters
                    else weight
                    + alpha
                    * candidate_base_step[index]
                )
                for index, weight in enumerate(
                    current_weights,
                )
            ]
            candidate_nodes = list(current_nodes)
            if ordered_gap_parameters:
                if family == IA1_TIME:
                    candidate_gaps = [
                        gap
                        * mp.exp(
                            alpha
                            * candidate_base_step[
                                order + offset
                            ],
                        )
                        for offset, gap in enumerate(
                            node_gaps,
                        )
                    ]
                    candidate_gaps.append(
                        mp.mpf('0.5')
                        - current_nodes[-1],
                    )
                    normalization = (
                        mp.mpf('0.5')
                        / mp.fsum(candidate_gaps)
                    )
                    cumulative = mp.mpf('0')
                    for offset, gap in enumerate(
                        candidate_gaps[:-1],
                    ):
                        cumulative += (
                            normalization * gap
                        )
                        candidate_nodes[offset] = (
                            cumulative
                        )
                else:
                    cumulative = mp.mpf('0')
                    for offset, (
                        node_index,
                        gap,
                    ) in enumerate(
                        zip(
                            node_indices,
                            node_gaps,
                        )
                    ):
                        cumulative += (
                            gap
                            * mp.exp(
                                alpha
                                * candidate_base_step[
                                    order + offset
                                ],
                            )
                        )
                        candidate_nodes[
                            node_index
                        ] = cumulative
            else:
                for offset, node_index in enumerate(
                    node_indices,
                ):
                    node = current_nodes[node_index]
                    transformed_step = (
                        alpha
                        * candidate_base_step[
                            order + offset
                        ]
                    )
                    if raw_node_parameters:
                        candidate_nodes[
                            node_index
                        ] = (
                            node + transformed_step
                        )
                    elif family == IA1_TIME:
                        logit = mp.log(
                            (2 * node) / (1 - 2 * node),
                        )
                        candidate_nodes[node_index] = (
                            mp.mpf('0.5')
                            / (
                                1
                                + mp.exp(
                                    -(
                                        logit
                                        + transformed_step
                                    ),
                                )
                            )
                        )
                    else:
                        candidate_nodes[
                            node_index
                        ] = (
                            node
                            * mp.exp(
                                transformed_step,
                            )
                        )
            # The global alternation orientation is arbitrary, so the
            # internal amplitude may cross zero.  It is normalized to a
            # positive public error by flipping every sign on return.
            candidate_error = (
                current_error
                + alpha
                * candidate_base_step[-1]
            )
            if ordered_reference_gaps:
                candidate_reference_gaps = [
                    gap
                    * mp.exp(
                        alpha
                        * candidate_reference_step[
                            offset
                        ],
                    )
                    for offset, gap in enumerate(
                        reference_gaps[:-1],
                    )
                ]
                candidate_reference_gaps.append(
                    reference_gaps[-1],
                )
                reference_normalization = (
                    current_references[-1]
                    / mp.fsum(
                        candidate_reference_gaps,
                    )
                )
                cumulative_reference = mp.mpf(
                    '0',
                )
                candidate_references = [
                    current_references[0],
                ]
                for gap in (
                    candidate_reference_gaps[:-1]
                ):
                    cumulative_reference += (
                        reference_normalization
                        * gap
                    )
                    candidate_references.append(
                        cumulative_reference,
                    )
                candidate_references.append(
                    current_references[-1],
                )
            else:
                candidate_references = [
                    current_references[0],
                    *[
                        location + alpha * step
                        for location, step in zip(
                            current_references[1:-1],
                            candidate_reference_step,
                        )
                    ],
                    current_references[-1],
                ]
            return (
                candidate_weights,
                candidate_nodes,
                candidate_error,
                candidate_references,
            )

        best_candidate: Optional[
            Tuple[
                List[mp.mpf],
                List[mp.mpf],
                mp.mpf,
                List[mp.mpf],
                mp.mpf,
                mp.mpf,
            ]
        ] = None
        best_candidate_objective = objective
        best_candidate_source = 'none'
        best_candidate_alpha = mp.mpf('0')
        alpha = mp.mpf('1')
        accepted = False
        for _line_search in range(100):
            (
                candidate_weights,
                candidate_nodes,
                candidate_error,
                candidate_references,
            ) = stationary_candidate(
                base_step,
                reference_step,
                alpha,
            )
            if (
                _valid_parameters(
                    family,
                    candidate_nodes,
                    candidate_weights,
                    abs(candidate_error),
                )
                and all(
                    right > left
                    for left, right in zip(
                        candidate_references,
                        candidate_references[1:],
                    )
                )
            ):
                candidate_values = equation_values(
                    candidate_nodes,
                    candidate_weights,
                    candidate_error,
                    candidate_references,
                )
                candidate_objective = mp.fsum(
                    abs(value) ** 2
                    for value in candidate_values
                )
                candidate_merit = max(
                    abs(value)
                    for value in candidate_values
                )
                if (
                    candidate_objective < objective
                    and candidate_merit < merit
                ):
                    best_candidate = (
                        candidate_weights,
                        candidate_nodes,
                        candidate_error,
                        candidate_references,
                        candidate_objective,
                        candidate_merit,
                    )
                    best_candidate_objective = (
                        candidate_objective
                    )
                    best_candidate_source = (
                        'schur'
                    )
                    best_candidate_alpha = alpha
                    accepted = alpha >= mp.mpf('1e-3')
                    break
            alpha *= mp.mpf('0.5')

        # The Schur-complement step above is inexpensive, but divisions by
        # small residual curvatures can make it overly conservative even when
        # it decreases the objective.  Also try the row/column-equilibrated
        # full stationary system and retain whichever candidate is better.
        if (
            best_candidate is None
            or best_candidate[-1]
            > merit * mp.mpf('0.8')
        ):
            full_count = 2 * parameter_count - 2
            full_jacobian = mp.matrix(
                full_count,
                full_count,
            )
            full_equations = mp.matrix(
                full_count,
                1,
            )
            for row in range(parameter_count):
                full_equations[row] = (
                    value_equations[row]
                )
                for column in range(parameter_count):
                    full_jacobian[row, column] = (
                        value_jacobian[row, column]
                    )
            for internal_index in range(
                parameter_count - 2,
            ):
                value_row = internal_index + 1
                derivative_row = (
                    parameter_count + internal_index
                )
                full_equations[derivative_row] = (
                    derivative_equations[
                        internal_index
                    ]
                )
                for column in range(parameter_count):
                    full_jacobian[
                        derivative_row,
                        column,
                    ] = derivative_jacobian[
                        internal_index,
                        column,
                    ]
                for reference_offset in range(
                    internal_reference_count,
                ):
                    reference_column = (
                        parameter_count
                        + reference_offset
                    )
                    transform_value = (
                        reference_transform[
                            internal_index,
                            reference_offset,
                        ]
                    )
                    full_jacobian[
                        value_row,
                        reference_column,
                    ] = (
                        derivative_equations[
                            internal_index
                        ]
                        * transform_value
                    )
                    full_jacobian[
                        derivative_row,
                        reference_column,
                    ] = (
                        reference_curvatures[
                            internal_index
                        ]
                        * transform_value
                    )

            full_scales: List[mp.mpf] = []
            scaled_full_jacobian = mp.matrix(
                full_count,
                full_count,
            )
            for column in range(full_count):
                scale = max(
                    tiny,
                    max(
                        abs(
                            full_jacobian[row, column]
                        )
                        for row in range(full_count)
                    ),
                )
                full_scales.append(scale)
                for row in range(full_count):
                    scaled_full_jacobian[
                        row,
                        column,
                    ] = (
                        full_jacobian[row, column]
                        / scale
                    )
            balanced_full_jacobian = mp.matrix(
                full_count,
                full_count,
            )
            balanced_full_equations = mp.matrix(
                full_count,
                1,
            )
            for row in range(full_count):
                row_scale = max(
                    tiny,
                    max(
                        abs(
                            scaled_full_jacobian[
                                row,
                                column,
                            ]
                        )
                        for column in range(
                            full_count
                        )
                    ),
                )
                balanced_full_equations[row] = (
                    full_equations[row] / row_scale
                )
                for column in range(full_count):
                    balanced_full_jacobian[
                        row,
                        column,
                    ] = (
                        scaled_full_jacobian[
                            row,
                            column,
                        ]
                        / row_scale
                    )
            transpose = balanced_full_jacobian.T

            def consider_full_step(
                scaled_full_step: mp.matrix,
                source: str,
            ) -> None:
                nonlocal accepted
                nonlocal best_candidate
                nonlocal best_candidate_alpha
                nonlocal best_candidate_objective
                nonlocal best_candidate_source
                full_step = [
                    scaled_full_step[index]
                    / full_scales[index]
                    for index in range(full_count)
                ]
                full_base_step = full_step[
                    :parameter_count
                ]
                full_reference_step = full_step[
                    parameter_count:
                ]
                alpha = mp.mpf('1')
                for _line_search in range(60):
                    (
                        candidate_weights,
                        candidate_nodes,
                        candidate_error,
                        candidate_references,
                    ) = stationary_candidate(
                        full_base_step,
                        full_reference_step,
                        alpha,
                    )
                    if (
                        _valid_parameters(
                            family,
                            candidate_nodes,
                            candidate_weights,
                            abs(candidate_error),
                        )
                        and all(
                            right > left
                            for left, right in zip(
                                candidate_references,
                                candidate_references[1:],
                            )
                        )
                    ):
                        candidate_values = (
                            equation_values(
                                candidate_nodes,
                                candidate_weights,
                                candidate_error,
                                candidate_references,
                            )
                        )
                        candidate_objective = (
                            mp.fsum(
                                abs(value) ** 2
                                for value in candidate_values
                            )
                        )
                        candidate_merit = max(
                            abs(value)
                            for value in candidate_values
                        )
                        if (
                            candidate_objective
                            < best_candidate_objective
                            and candidate_merit < merit
                        ):
                            best_candidate = (
                                candidate_weights,
                                candidate_nodes,
                                candidate_error,
                                candidate_references,
                                candidate_objective,
                                candidate_merit,
                            )
                            best_candidate_objective = (
                                candidate_objective
                            )
                            best_candidate_source = (
                                source
                            )
                            best_candidate_alpha = (
                                alpha
                            )
                            accepted = True
                            break
                    alpha *= mp.mpf('0.5')

            try:
                scaled_full_step = mp.lu_solve(
                    balanced_full_jacobian,
                    -balanced_full_equations,
                )
            except (
                TypeError,
                ValueError,
                ZeroDivisionError,
            ):
                scaled_full_step = None
            if scaled_full_step is not None:
                consider_full_step(
                    scaled_full_step,
                    'full-newton',
                )
            normal = (
                transpose * balanced_full_jacobian
            )
            gradient = (
                transpose
                * balanced_full_equations
            )
            lm_exponents = [
                -mp.mp.dps + 20,
                -max(30, mp.mp.dps // 2),
                -30,
                -24,
                -18,
                -14,
                -10,
                -7,
                -4,
                -1,
                2,
            ]
            for exponent in dict.fromkeys(
                lm_exponents,
            ):
                damped = mp.matrix(normal)
                regularization = mp.power(
                    10,
                    exponent,
                )
                for diagonal in range(full_count):
                    damped[
                        diagonal,
                        diagonal,
                    ] += regularization
                try:
                    scaled_lm_step = mp.lu_solve(
                        damped,
                        -gradient,
                    )
                except (
                    TypeError,
                    ValueError,
                    ZeroDivisionError,
                ):
                    continue
                lm_step = [
                    scaled_lm_step[index]
                    / full_scales[index]
                    for index in range(full_count)
                ]
                lm_base_step = lm_step[
                    :parameter_count
                ]
                lm_reference_step = lm_step[
                    parameter_count:
                ]
                alpha = mp.mpf('1')
                for _line_search in range(40):
                    (
                        candidate_weights,
                        candidate_nodes,
                        candidate_error,
                        candidate_references,
                    ) = stationary_candidate(
                        lm_base_step,
                        lm_reference_step,
                        alpha,
                    )
                    if (
                        _valid_parameters(
                            family,
                            candidate_nodes,
                            candidate_weights,
                            abs(candidate_error),
                        )
                        and all(
                            right > left
                            for left, right in zip(
                                candidate_references,
                                candidate_references[1:],
                            )
                        )
                    ):
                        candidate_values = (
                            equation_values(
                                candidate_nodes,
                                candidate_weights,
                                candidate_error,
                                candidate_references,
                            )
                        )
                        candidate_objective = mp.fsum(
                            abs(value) ** 2
                            for value in candidate_values
                        )
                        candidate_merit = max(
                            abs(value)
                            for value in candidate_values
                        )
                        if (
                            candidate_objective
                            < best_candidate_objective
                            and candidate_merit < merit
                        ):
                            best_candidate = (
                                candidate_weights,
                                candidate_nodes,
                                candidate_error,
                                candidate_references,
                                candidate_objective,
                                candidate_merit,
                            )
                            best_candidate_objective = (
                                candidate_objective
                            )
                            best_candidate_source = (
                                f'lm-{exponent}'
                            )
                            best_candidate_alpha = (
                                alpha
                            )
                            accepted = True
                            break
                    alpha *= mp.mpf('0.5')
        if best_candidate is not None:
            relative_improvement = (
                merit - best_candidate[-1]
            ) / max(merit, mp.mpf('1e-1000'))
            microscopic_constrained_step = (
                best_candidate_alpha
                < mp.mpf('1e-12')
                and relative_improvement
                < mp.mpf('1e-8')
            )
            # Several consecutive sub-two-percent updates signal that the
            # current fixed branch is no longer an efficient stationary
            # solve.  This includes constraint-limited microscopic Schur or
            # full-Newton steps as well as damped LM steps.  A step below
            # 1e-12 with less than 1e-8 relative merit improvement cannot
            # materially change the branch even if repeated, so hand that
            # case off immediately.  Preserve the iterate for the Remez
            # exchange instead of spending dozens of high-precision
            # factorizations on marginal descent.
            if relative_improvement < mp.mpf('2e-2'):
                stationary_stalls += 1
            else:
                stationary_stalls = 0
            (
                current_weights,
                current_nodes,
                current_error,
                current_references,
                _,
                _,
            ) = best_candidate
            total_iterations += 1
            accepted = True
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS',
            ):
                print(
                    '[minimax] stationary-step '
                    f'source={best_candidate_source} '
                    f'alpha={_mp_string(best_candidate_alpha, 6)}',
                    flush=True,
                )
            if (
                microscopic_constrained_step
                or stationary_stalls
                >= active_stationary_stall_limit
            ):
                constrained_stagnation = True
                if os.environ.get(
                    'FCDMFT_MINIMAX_PROGRESS',
                ):
                    print(
                        '[minimax] stationary IA1 '
                        'bootstrap detected '
                        + (
                            'a microscopic constrained step'
                            if microscopic_constrained_step
                            else 'constrained step stagnation'
                        )
                        + '; handing the iterate to Remez',
                        flush=True,
                    )
                break
        if not accepted:
            break

    output_error = current_error
    output_signs = list(signs)
    if output_error < 0:
        output_error = -output_error
        output_signs = [
            -sign
            for sign in output_signs
        ]
    raise _AttemptFailure(
        (
            'Stationary IA1 bootstrap stagnated'
            if constrained_stagnation
            else 'Stationary IA1 bootstrap did not converge'
        ),
        _Iterate(
            nodes=current_nodes,
            weights=current_weights,
            error=output_error,
            references=current_references,
            signs=output_signs,
            newton_iterations=total_iterations,
        ),
    )


def _stationary_bosonic_endpoint_homotopy(
    nodes: Sequence[mp.mpf],
    initial_weights: Sequence[mp.mpf],
    references: Sequence[mp.mpf],
    tolerance: mp.mpf,
    *,
    max_iterations: int = 30,
) -> _Iterate:
    """Grow newly opened bosonic residual lobes to equioscillation.

    Immediately after a cutoff crosses the final residual zero, the new
    outer lobes are much smaller than the inherited interior lobes.  Asking
    for full equioscillation in one Newton step is nearly singular.  Start
    from every observed lobe magnitude, then grow the complete amplitude
    profile toward one while retaining all value and stationarity equations.
    """

    if (
        len(references)
        != _expected_alternants(
            IA1_BOSONIC_FREQUENCY,
            len(nodes),
        )
        or references[0] != 0
        or any(
            right <= left
            for left, right in zip(
                references,
                references[1:],
            )
        )
    ):
        raise _AttemptFailure(
            'Bosonic endpoint homotopy requires a complete alternant',
        )
    residuals = [
        _residual(
            IA1_BOSONIC_FREQUENCY,
            location,
            nodes,
            initial_weights,
        )
        for location in references
    ]
    if (
        any(value == 0 for value in residuals)
        or any(
            left * right >= 0
            for left, right in zip(
                residuals,
                residuals[1:],
            )
        )
    ):
        raise _AttemptFailure(
            'Bosonic endpoint homotopy requires alternating residuals',
        )
    residual_scale = max(
        abs(value)
        for value in residuals
    )
    if residual_scale <= 0:
        raise _AttemptFailure(
            'Bosonic endpoint homotopy has zero residual scale',
        )
    profile_floor = mp.power(
        10,
        -min(30, max(12, mp.mp.dps // 3)),
    )
    initial_profile = [
        max(
            profile_floor,
            abs(value) / residual_scale,
        )
        for value in residuals
    ]
    if min(initial_profile) >= mp.mpf('0.8'):
        return _stationary_ia1_bootstrap(
            IA1_BOSONIC_FREQUENCY,
            nodes,
            initial_weights,
            references,
            tolerance,
            max_iterations=max_iterations,
        )

    precision_floor = mp.power(
        10,
        -mp.mp.dps + 15,
    )
    stage_tolerance = max(
        precision_floor,
        min(
            tolerance,
            residual_scale * mp.mpf('1e-3'),
        ),
    )
    current_nodes = list(nodes)
    current_weights = list(initial_weights)
    current_references = list(references)
    total_iterations = 0
    growth = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_BOSONIC_ENDPOINT_HOMOTOPY_GROWTH',
            '1.5',
        )
    )
    if not mp.isfinite(growth) or growth <= 1:
        raise ValueError(
            'FCDMFT_MINIMAX_BOSONIC_ENDPOINT_HOMOTOPY_GROWTH '
            'must exceed one',
        )
    maximum_increment = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_BOSONIC_ENDPOINT_HOMOTOPY_INCREMENT',
            '0.05',
        )
    )
    if (
        not mp.isfinite(maximum_increment)
        or maximum_increment <= 0
        or maximum_increment > 1
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_BOSONIC_ENDPOINT_HOMOTOPY_INCREMENT '
            'must satisfy 0 < value <= 1',
        )

    maximum_backtracks = int(
        os.environ.get(
            'FCDMFT_MINIMAX_BOSONIC_ENDPOINT_HOMOTOPY_BACKTRACKS',
            '16',
        )
    )
    if maximum_backtracks < 0:
        raise ValueError(
            'FCDMFT_MINIMAX_BOSONIC_ENDPOINT_HOMOTOPY_BACKTRACKS '
            'must be non-negative',
        )

    iterate: Optional[_Iterate] = None
    current_profile: Optional[List[mp.mpf]] = None
    proposed_profile = list(initial_profile)
    profile_step_fraction = mp.mpf('1')
    accepted_stages = 0
    backtracks = 0

    def advance_profile(
        profile: Sequence[mp.mpf],
        step_fraction: mp.mpf,
    ) -> List[mp.mpf]:
        """Advance a fraction of the nominal log-amplitude step."""

        nominal = [
            min(
                mp.mpf('1'),
                value * growth,
                value + maximum_increment,
            )
            for value in profile
        ]
        return [
            (
                old
                if new == old
                else new
                if step_fraction == 1
                else old * mp.power(
                    new / old,
                    step_fraction,
                )
            )
            for old, new in zip(
                profile,
                nominal,
            )
        ]

    while True:
        if os.environ.get(
            'FCDMFT_MINIMAX_PROGRESS',
        ):
            print(
                '[minimax] bosonic endpoint homotopy '
                f'stage={accepted_stages + 1} '
                f'backtrack={backtracks} '
                'minimum_scale='
                f'{_mp_string(min(proposed_profile), 8)}',
                flush=True,
            )
        try:
            proposed_iterate = _stationary_ia1_bootstrap(
                IA1_BOSONIC_FREQUENCY,
                current_nodes,
                current_weights,
                current_references,
                (
                    tolerance
                    if min(proposed_profile) == 1
                    else stage_tolerance
                ),
                max_iterations=max_iterations,
                error_scales=proposed_profile,
            )
        except _AttemptFailure as error:
            if (
                current_profile is None
                or backtracks >= maximum_backtracks
            ):
                raise
            # Preserve the last certified stationary solution.  A failed
            # Newton iterate may already have crossed a node/reference
            # constraint, whereas the geometric profile midpoint remains
            # positive and lies strictly on the accepted homotopy segment.
            profile_step_fraction /= 2
            smaller_profile = advance_profile(
                current_profile,
                profile_step_fraction,
            )
            if smaller_profile == current_profile:
                raise _AttemptFailure(
                    (
                        'Bosonic endpoint homotopy could not reduce '
                        'the failed profile step'
                    ),
                    error.iterate,
                ) from error
            proposed_profile = smaller_profile
            backtracks += 1
            continue
        iterate = proposed_iterate
        current_nodes = list(proposed_iterate.nodes)
        current_weights = list(proposed_iterate.weights)
        current_references = list(
            proposed_iterate.references,
        )
        total_iterations += (
            proposed_iterate.newton_iterations
        )
        current_profile = list(proposed_profile)
        accepted_stages += 1
        if min(current_profile) == 1:
            break
        # Retain the scale learned by backtracking.  Increasing it gently
        # after an accepted solve allows acceleration away from the branch
        # point without repeatedly retrying the original oversized step.
        if backtracks:
            profile_step_fraction = min(
                mp.mpf('1'),
                profile_step_fraction
                * mp.mpf('1.25'),
            )
        else:
            profile_step_fraction = min(
                mp.mpf('1'),
                profile_step_fraction
                * mp.mpf('1.5'),
            )
        backtracks = 0
        proposed_profile = advance_profile(
            current_profile,
            profile_step_fraction,
        )
        if proposed_profile == current_profile:
            raise _AttemptFailure(
                'Bosonic endpoint homotopy profile did not advance',
                iterate,
            )
    assert iterate is not None
    iterate.newton_iterations = total_iterations
    return iterate


def _ia1_signed_profile_conflicts(
    residuals: Sequence[mp.mpf],
) -> Optional[
    Tuple[
        List[mp.mpf],
        Tuple[int, ...],
    ]
]:
    """Align residual signs and return the smaller conflicting index set."""

    if len(residuals) < 2 or any(
        value == 0
        for value in residuals
    ):
        return None
    canonical_signs = [
        1 if index % 2 == 0 else -1
        for index in range(len(residuals))
    ]
    candidates = []
    for orientation in (1, -1):
        aligned = [
            orientation * sign * residual
            for sign, residual in zip(
                canonical_signs,
                residuals,
            )
        ]
        conflicts = tuple(
            index
            for index, value in enumerate(aligned)
            if value < 0
        )
        candidates.append(
            (
                len(conflicts),
                aligned[0] < 0,
                aligned,
                conflicts,
            )
        )
    _, _, aligned, conflicts = min(
        candidates,
        key=lambda item: item[:2],
    )
    return aligned, conflicts


def _bosonic_has_single_sign_conflict(
    residuals: Sequence[mp.mpf],
    conflict_index: int,
) -> bool:
    """Return whether only one selected reference violates alternation."""

    profile = _ia1_signed_profile_conflicts(
        residuals,
    )
    return (
        profile is not None
        and profile[1] == (conflict_index,)
    )


def _unmatched_reference_indices(
    references: Sequence[mp.mpf],
    extrema: Sequence[Tuple[mp.mpf, mp.mpf]],
) -> Tuple[int, ...]:
    """Match ordered extrema to references and return up to two omissions."""

    deficit = len(references) - len(extrema)
    if (
        deficit not in (1, 2)
        or len(references) < 3
        or len(extrema) < 2
    ):
        return ()
    reference_coordinates = [
        mp.log1p(value)
        for value in references
    ]
    extrema_coordinates = [
        mp.log1p(location)
        for location, _ in extrema
    ]
    candidates: List[Tuple[int, ...]] = [
        (),
    ]
    for _ in range(deficit):
        candidates = [
            (*prefix, index)
            for prefix in candidates
            for index in range(
                (
                    prefix[-1] + 1
                    if prefix
                    else 1
                ),
                len(references) - 1,
            )
        ]
    if not candidates:
        return ()

    def matching_cost(
        omitted: Tuple[int, ...],
    ) -> mp.mpf:
        retained = [
            value
            for index, value in enumerate(
                reference_coordinates,
            )
            if index not in omitted
        ]
        if len(retained) != len(
            extrema_coordinates,
        ):
            return mp.inf
        return mp.fsum(
            (left - right) ** 2
            for left, right in zip(
                retained,
                extrema_coordinates,
            )
        )

    return min(
        candidates,
        key=matching_cost,
    )


def _stationary_ia1_profile_overshoot(
    family: str,
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
    references: Sequence[mp.mpf],
    tolerance: mp.mpf,
    *,
    profile_indices: Sequence[int],
    max_iterations: int,
    log_positive_parameters: bool = False,
) -> Optional[_Iterate]:
    """Open a collapsed lobe by continuing its amplitude past one.

    At a nearly singular order or cutoff transition, approaching the target
    unit-amplitude profile from below can remain on the embedded lower-order
    branch.  A small temporary overshoot forces the selected residual lobes
    through that fold.  As soon as an independent extrema search observes the
    complete topology, ordinary Remez iterations take over at the unmodified
    target objective.

    This recovery is opt-in while it is exercised by the cluster sweep.  It
    never changes the returned quadrature or its certificate.
    """

    if not os.environ.get(
        'FCDMFT_MINIMAX_PROFILE_OVERSHOOT',
    ):
        return None
    expected = len(references)
    selected = tuple(
        sorted(set(int(index) for index in profile_indices)),
    )
    if (
        not selected
        or selected[0] < 0
        or selected[-1] >= expected
    ):
        raise ValueError(
            'Profile overshoot indices are outside the reference set',
        )
    factors = [
        mp.mpf(value.strip())
        for value in os.environ.get(
            'FCDMFT_MINIMAX_PROFILE_OVERSHOOT_FACTORS',
            '1.01,1.05,1.2,1.5,2',
        ).split(',')
        if value.strip()
    ]
    if (
        not factors
        or any(
            not mp.isfinite(value)
            or value <= 1
            for value in factors
        )
        or any(
            right <= left
            for left, right in zip(
                factors,
                factors[1:],
            )
        )
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_PROFILE_OVERSHOOT_FACTORS must be '
            'a strictly increasing comma-separated list above one',
        )
    recovery_iterations = int(
        os.environ.get(
            'FCDMFT_MINIMAX_PROFILE_OVERSHOOT_ITERATIONS',
            str(max_iterations),
        )
    )
    if recovery_iterations < 1:
        raise ValueError(
            'FCDMFT_MINIMAX_PROFILE_OVERSHOOT_ITERATIONS '
            'must be positive',
        )

    index_sets = [selected]
    if len(selected) > 1:
        index_sets.extend(
            (index,)
            for index in selected
        )
    for active_indices in index_sets:
        current_nodes = list(nodes)
        current_weights = list(weights)
        current_references = list(references)
        total_iterations = 0
        for factor in factors:
            profile = [
                (
                    factor
                    if index in active_indices
                    else mp.mpf('1')
                )
                for index in range(expected)
            ]
            # Only relative amplitudes enter the stationary equations; the
            # common scale is absorbed by the fitted equioscillation error.
            # Normalize the temporary overshoot so the existing internal
            # ``(0, 1]`` profile contract remains intact.
            profile = [
                value / factor
                for value in profile
            ]
            candidate: Optional[_Iterate] = None
            try:
                candidate = _stationary_ia1_bootstrap(
                    family,
                    current_nodes,
                    current_weights,
                    current_references,
                    tolerance,
                    max_iterations=recovery_iterations,
                    log_positive_parameters=(
                        log_positive_parameters
                    ),
                    error_scales=profile,
                )
            except _AttemptFailure as error:
                candidate = error.iterate
            if candidate is None:
                continue
            total_iterations += (
                candidate.newton_iterations
            )
            current_nodes = list(candidate.nodes)
            current_weights = list(candidate.weights)
            current_references = list(
                candidate.references,
            )
            extrema = _near_complete_extrema(
                family,
                candidate.nodes,
                candidate.weights,
                references[-1],
                expected,
            )
            alternating = _alternating_candidates(
                extrema,
                expected,
            )
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS',
            ):
                print(
                    '[minimax] IA1 profile overshoot '
                    f'factor={_mp_string(factor, 8)} '
                    'indices='
                    + ','.join(
                        str(index)
                        for index in active_indices
                    )
                    + f' alternating={len(alternating)}/{expected}',
                    flush=True,
                )
            if len(alternating) != expected:
                continue
            magnitudes = [
                abs(value)
                for _, value in alternating
            ]
            candidate.references = [
                location
                for location, _ in alternating
            ]
            candidate.signs = [
                1 if value > 0 else -1
                for _, value in alternating
            ]
            candidate.error = (
                mp.fsum(magnitudes)
                / expected
            )
            candidate.newton_iterations = (
                total_iterations
            )
            return candidate
    return None


def _stationary_ia1_signed_profile_homotopy(
    family: str,
    nodes: Sequence[mp.mpf],
    initial_weights: Sequence[mp.mpf],
    references: Sequence[mp.mpf],
    tolerance: mp.mpf,
    *,
    conflict_indices: Sequence[int],
    label: str,
    max_iterations: int = 120,
) -> _Iterate:
    """Flip collapsed IA1 reference lobes through zero amplitude.

    Order continuation can collapse the origin lobe, while cutoff contraction
    can remove a pair of final stationary extrema.  A positive amplitude
    profile cannot represent either seed topology.  Fit the conflicting
    references with negative scales, move them continuously through zero, and
    finish at the ordinary all-positive equioscillation profile.
    """

    if family not in (
        IA1_TIME,
        IA1_BOSONIC_FREQUENCY,
    ):
        raise ValueError(
            'Signed-profile homotopy requires an IA1 family',
        )
    family_label = (
        'bosonic'
        if family == IA1_BOSONIC_FREQUENCY
        else 'time'
    )
    expected = _expected_alternants(
        family,
        len(nodes),
    )
    conflict_set = frozenset(
        int(index)
        for index in conflict_indices
    )
    if (
        len(references) != expected
        or references[0] != 0
        or not conflict_set
        or any(
            index < 0 or index >= expected
            for index in conflict_set
        )
        or any(
            right <= left
            for left, right in zip(
                references,
                references[1:],
            )
        )
    ):
        raise _AttemptFailure(
            f'{family_label.capitalize()} {label} homotopy requires a complete alternant',
        )
    residuals = [
        _residual(
            family,
            location,
            nodes,
            initial_weights,
        )
        for location in references
    ]
    if any(value == 0 for value in residuals):
        raise _AttemptFailure(
            f'{family_label.capitalize()} {label} homotopy requires nonzero residuals',
        )
    signed_profile = _ia1_signed_profile_conflicts(
        residuals,
    )
    if (
        signed_profile is None
        or frozenset(signed_profile[1])
        != conflict_set
    ):
        raise _AttemptFailure(
            f'{family_label.capitalize()} {label} homotopy received a different residual-sign topology',
        )
    aligned = signed_profile[0]
    canonical_signs = [
        1 if index % 2 == 0 else -1
        for index in range(expected)
    ]
    residual_scale = max(abs(value) for value in aligned)
    if residual_scale <= 0:
        raise _AttemptFailure(
            f'{family_label.capitalize()} {label} homotopy has zero residual scale',
        )
    profile_floor = mp.power(
        10,
        -min(30, max(12, mp.mp.dps // 3)),
    )
    proposed_profile = [
        (
            max(profile_floor, value / residual_scale)
            if value > 0
            else -max(
                profile_floor,
                abs(value) / residual_scale,
            )
        )
        for value in aligned
    ]
    transition_scale = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_BOSONIC_BOUNDARY_SIGN_SCALE',
            '1e-3',
        )
    )
    if (
        not mp.isfinite(transition_scale)
        or transition_scale <= 0
        or transition_scale >= 1
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_BOSONIC_BOUNDARY_SIGN_SCALE '
            'must lie strictly between zero and one',
        )
    maximum_backtracks = int(
        os.environ.get(
            'FCDMFT_MINIMAX_BOSONIC_BOUNDARY_SIGN_BACKTRACKS',
            '16',
        )
    )
    if maximum_backtracks < 0:
        raise ValueError(
            'FCDMFT_MINIMAX_BOSONIC_BOUNDARY_SIGN_BACKTRACKS '
            'must be non-negative',
        )
    maximum_final_restarts = int(
        os.environ.get(
            'FCDMFT_MINIMAX_SIGNED_PROFILE_FINAL_RESTARTS',
            '8',
        )
    )
    if maximum_final_restarts < 1:
        raise ValueError(
            'FCDMFT_MINIMAX_SIGNED_PROFILE_FINAL_RESTARTS '
            'must be positive',
        )
    signed_profile_stall_limit = int(
        os.environ.get(
            'FCDMFT_MINIMAX_SIGNED_PROFILE_STALL_ITERATIONS',
            '6',
        )
    )
    if signed_profile_stall_limit < 1:
        raise ValueError(
            'FCDMFT_MINIMAX_SIGNED_PROFILE_STALL_ITERATIONS '
            'must be positive',
        )
    signed_profile_stage_iterations = int(
        os.environ.get(
            'FCDMFT_MINIMAX_SIGNED_PROFILE_STAGE_ITERATIONS',
            str(max_iterations),
        )
    )
    if signed_profile_stage_iterations < 1:
        raise ValueError(
            'FCDMFT_MINIMAX_SIGNED_PROFILE_STAGE_ITERATIONS '
            'must be positive',
        )
    regular_profile_growth = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_SIGNED_PROFILE_REGULAR_GROWTH',
            '1.5',
        )
    )
    regular_profile_increment = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_SIGNED_PROFILE_REGULAR_INCREMENT',
            '0.05',
        )
    )
    if (
        not mp.isfinite(regular_profile_growth)
        or regular_profile_growth <= 1
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_SIGNED_PROFILE_REGULAR_GROWTH '
            'must exceed one',
        )
    if (
        not mp.isfinite(regular_profile_increment)
        or regular_profile_increment <= 0
        or regular_profile_increment > 1
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_SIGNED_PROFILE_REGULAR_INCREMENT '
            'must satisfy 0 < value <= 1',
        )
    minimum_provisional_improvement = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_BOSONIC_BOUNDARY_SIGN_MIN_IMPROVEMENT',
            '1e-6',
        )
    )
    if (
        not mp.isfinite(
            minimum_provisional_improvement,
        )
        or minimum_provisional_improvement <= 0
        or minimum_provisional_improvement >= 1
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_BOSONIC_BOUNDARY_SIGN_MIN_IMPROVEMENT '
            'must lie strictly between zero and one',
        )

    precision_floor = mp.power(
        10,
        -mp.mp.dps + 15,
    )
    stage_tolerance = max(
        precision_floor,
        residual_scale * mp.mpf('1e-2'),
    )
    current_nodes = list(nodes)
    current_weights = list(initial_weights)
    current_references = list(references)
    current_profile: Optional[List[mp.mpf]] = None
    profile_step_fraction = mp.mpf('1')
    backtracks = 0
    accepted_stages = 0
    total_iterations = 0
    final_profile_restarts = 0
    iterate: Optional[_Iterate] = None

    def profile_merit(
        candidate_nodes: Sequence[mp.mpf],
        candidate_weights: Sequence[mp.mpf],
        candidate_references: Sequence[mp.mpf],
        profile: Sequence[mp.mpf],
    ) -> mp.mpf:
        candidate_residuals = [
            _residual(
                family,
                location,
                candidate_nodes,
                candidate_weights,
            )
            for location in candidate_references
        ]
        signed_profile = [
            sign * scale
            for sign, scale in zip(
                canonical_signs,
                profile,
            )
        ]
        denominator = mp.fsum(
            value * value
            for value in signed_profile
        )
        amplitude = mp.fsum(
            sign * residual
            for sign, residual in zip(
                signed_profile,
                candidate_residuals,
            )
        ) / denominator
        value_merit = max(
            abs(residual - sign * amplitude)
            for residual, sign in zip(
                candidate_residuals,
                signed_profile,
            )
        )
        derivative_merit = max(
            (
                abs(
                    _residual_derivative(
                        family,
                        location,
                        candidate_nodes,
                        candidate_weights,
                    )
                )
                for location in (
                    candidate_references[1:-1]
                )
            ),
            default=mp.mpf('0'),
        )
        return max(value_merit, derivative_merit)

    def advance_profile(
        profile: Sequence[mp.mpf],
        step_fraction: mp.mpf,
    ) -> List[mp.mpf]:
        def advanced_scale(
            value: mp.mpf,
            *,
            conflicting: bool,
        ) -> mp.mpf:
            if not conflicting:
                return min(
                    mp.mpf('1'),
                    value * regular_profile_growth,
                    value + regular_profile_increment,
                )
            if value < -transition_scale:
                return min(
                    -transition_scale,
                    value / 2,
                )
            if value < 0:
                return mp.mpf('0')
            if value == 0:
                return transition_scale
            return min(
                mp.mpf('1'),
                value * 2,
                value + mp.mpf('0.2'),
            )

        nominal = [
            advanced_scale(
                value,
                conflicting=index in conflict_set,
            )
            for index, value in enumerate(profile)
        ]
        return [
            old + step_fraction * (new - old)
            for old, new in zip(
                profile,
                nominal,
            )
        ]

    while True:
        if os.environ.get(
            'FCDMFT_MINIMAX_PROGRESS',
        ):
            print(
                f'[minimax] {family_label} {label} homotopy '
                f'stage={accepted_stages + 1} '
                f'backtrack={backtracks} '
                'conflict_scale_range='
                f'{_mp_string(min(proposed_profile[index] for index in conflict_set), 8)}:'
                f'{_mp_string(max(proposed_profile[index] for index in conflict_set), 8)} '
                'minimum_regular_scale='
                f'{_mp_string(min((value for index, value in enumerate(proposed_profile) if index not in conflict_set), default=mp.mpf("1")), 8)}',
                flush=True,
            )
        current_profile_merit = (
            profile_merit(
                current_nodes,
                current_weights,
                current_references,
                current_profile,
            )
            if current_profile is not None
            else mp.inf
        )
        input_merit = profile_merit(
            current_nodes,
            current_weights,
            current_references,
            proposed_profile,
        )
        stage_converged = True
        try:
            proposed_iterate = _stationary_ia1_bootstrap(
                family,
                current_nodes,
                current_weights,
                current_references,
                (
                    tolerance
                    if all(
                        value == 1
                        for value in proposed_profile
                    )
                    else stage_tolerance
                ),
                max_iterations=(
                    max_iterations
                    if all(
                        value == 1
                        for value in proposed_profile
                    )
                    else signed_profile_stage_iterations
                ),
                log_positive_parameters=True,
                error_scales=proposed_profile,
                allow_signed_error_scales=True,
                stationary_stall_limit=(
                    signed_profile_stall_limit
                ),
            )
        except _AttemptFailure as error:
            proposed_iterate = error.iterate
            proposed_is_full_profile = all(
                value == 1
                for value in proposed_profile
            )
            transitioning_to_full_profile = (
                proposed_is_full_profile
                and current_profile is not None
                and not all(
                    value == 1
                    for value in current_profile
                )
            )
            candidate_merit = (
                profile_merit(
                    proposed_iterate.nodes,
                    proposed_iterate.weights,
                    proposed_iterate.references,
                    proposed_profile,
                )
                if proposed_iterate is not None
                else mp.inf
            )
            if (
                proposed_iterate is not None
                and proposed_is_full_profile
            ):
                recovered_extrema = (
                    _near_complete_extrema(
                        family,
                        proposed_iterate.nodes,
                        proposed_iterate.weights,
                        proposed_iterate.references[-1],
                        expected,
                    )
                )
                recovered_alternants = (
                    _alternating_candidates(
                        recovered_extrema,
                        expected,
                    )
                )
                if len(recovered_alternants) == expected:
                    magnitudes = [
                        abs(value)
                        for _, value in recovered_alternants
                    ]
                    proposed_iterate.references = [
                        location
                        for location, _ in recovered_alternants
                    ]
                    proposed_iterate.signs = [
                        1 if value > 0 else -1
                        for _, value in recovered_alternants
                    ]
                    proposed_iterate.error = (
                        mp.fsum(magnitudes)
                        / expected
                    )
                    proposed_iterate.newton_iterations += (
                        total_iterations
                    )
                    if os.environ.get(
                        'FCDMFT_MINIMAX_PROGRESS',
                    ):
                        print(
                            f'[minimax] {family_label} {label} '
                            'homotopy recovered a complete '
                            'full-profile alternant; handing '
                            'it to Remez',
                            flush=True,
                        )
                    return proposed_iterate
                overshoot_iterate = (
                    _stationary_ia1_profile_overshoot(
                        family,
                        proposed_iterate.nodes,
                        proposed_iterate.weights,
                        proposed_iterate.references,
                        stage_tolerance,
                        profile_indices=tuple(
                            sorted(
                                {
                                    neighbor
                                    for index in conflict_set
                                    for neighbor in (
                                        index - 1,
                                        index,
                                        index + 1,
                                    )
                                    if 0
                                    <= neighbor
                                    < expected
                                }
                            )
                        ),
                        max_iterations=max_iterations,
                        log_positive_parameters=True,
                    )
                )
                if overshoot_iterate is not None:
                    overshoot_iterate.newton_iterations += (
                        total_iterations
                    )
                    if os.environ.get(
                        'FCDMFT_MINIMAX_PROGRESS',
                    ):
                        print(
                            f'[minimax] {family_label} {label} '
                            'homotopy opened the complete '
                            'topology by profile overshoot; '
                            'handing it to Remez',
                            flush=True,
                        )
                    return overshoot_iterate
            retain_improved_iterate = (
                proposed_iterate is not None
                and not transitioning_to_full_profile
                and candidate_merit
                < input_merit
                * (
                    1
                    - minimum_provisional_improvement
                )
            )
            retain_profile_only_step = (
                proposed_iterate is not None
                and not transitioning_to_full_profile
                and current_profile is not None
                and not proposed_is_full_profile
                and input_merit
                < current_profile_merit
                * (
                    1
                    - minimum_provisional_improvement
                )
                and candidate_merit
                <= input_merit
                * (
                    1
                    + minimum_provisional_improvement
                )
            )
            if (
                retain_improved_iterate
                or retain_profile_only_step
            ):
                stage_converged = False
                if os.environ.get(
                    'FCDMFT_MINIMAX_PROGRESS',
                ):
                    print(
                        f'[minimax] {family_label} {label} '
                        'homotopy retained an improved '
                        'provisional stage merit='
                        f'{_mp_string(candidate_merit, 8)} '
                        'input='
                        f'{_mp_string(input_merit, 8)} '
                        'reason='
                        + (
                            'iterate-improved'
                            if retain_improved_iterate
                            else 'profile-step-improved'
                        ),
                        flush=True,
                    )
            elif (
                current_profile is None
                or backtracks >= maximum_backtracks
                or all(
                    value == 1
                    for value in current_profile
                )
            ):
                raise
            else:
                if (
                    transitioning_to_full_profile
                    and os.environ.get(
                        'FCDMFT_MINIMAX_PROGRESS',
                    )
                ):
                    print(
                        f'[minimax] {family_label} {label} '
                        'homotopy full profile is incomplete; '
                        'backtracking the profile step',
                        flush=True,
                    )
                profile_step_fraction /= 2
                smaller_profile = advance_profile(
                    current_profile,
                    profile_step_fraction,
                )
                if smaller_profile == current_profile:
                    raise _AttemptFailure(
                        f'{family_label.capitalize()} {label} homotopy could not reduce a failed profile step',
                        iterate,
                    )
                proposed_profile = smaller_profile
                backtracks += 1
                continue
        assert proposed_iterate is not None
        iterate = proposed_iterate
        current_nodes = list(proposed_iterate.nodes)
        current_weights = list(
            proposed_iterate.weights,
        )
        current_references = list(
            proposed_iterate.references,
        )
        total_iterations += (
            proposed_iterate.newton_iterations
        )
        current_profile = list(proposed_profile)
        accepted_stages += 1
        if all(value == 1 for value in current_profile):
            if stage_converged:
                break
            final_profile_restarts += 1
            if (
                final_profile_restarts
                >= maximum_final_restarts
            ):
                raise _AttemptFailure(
                    f'{family_label.capitalize()} {label} homotopy final profile stagnated',
                    iterate,
                )
            proposed_profile = list(current_profile)
            continue
        final_profile_restarts = 0
        if accepted_stages >= 64:
            raise _AttemptFailure(
                f'{family_label.capitalize()} {label} homotopy exceeded 64 accepted stages',
                iterate,
            )
        if backtracks:
            profile_step_fraction = min(
                mp.mpf('1'),
                profile_step_fraction
                * mp.mpf('1.25'),
            )
        else:
            profile_step_fraction = min(
                mp.mpf('1'),
                profile_step_fraction
                * mp.mpf('1.5'),
            )
        backtracks = 0
        proposed_profile = advance_profile(
            current_profile,
            profile_step_fraction,
        )
        if proposed_profile == current_profile:
            raise _AttemptFailure(
                f'{family_label.capitalize()} {label} homotopy profile did not advance',
                iterate,
            )
    assert iterate is not None
    iterate.newton_iterations = total_iterations
    return iterate


def _stationary_bosonic_boundary_sign_homotopy(
    nodes: Sequence[mp.mpf],
    initial_weights: Sequence[mp.mpf],
    references: Sequence[mp.mpf],
    tolerance: mp.mpf,
    *,
    max_iterations: int = 120,
) -> _Iterate:
    """Open an origin lobe collapsed during bosonic order continuation."""

    return _stationary_ia1_signed_profile_homotopy(
        IA1_BOSONIC_FREQUENCY,
        nodes,
        initial_weights,
        references,
        tolerance,
        conflict_indices=(0,),
        label='boundary-sign',
        max_iterations=max_iterations,
    )


def _stationary_bosonic_endpoint_sign_homotopy(
    nodes: Sequence[mp.mpf],
    initial_weights: Sequence[mp.mpf],
    references: Sequence[mp.mpf],
    tolerance: mp.mpf,
    *,
    max_iterations: int = 120,
) -> _Iterate:
    """Open an endpoint lobe collapsed during bosonic cutoff contraction."""

    return _stationary_ia1_signed_profile_homotopy(
        IA1_BOSONIC_FREQUENCY,
        nodes,
        initial_weights,
        references,
        tolerance,
        conflict_indices=(len(references) - 1,),
        label='endpoint-sign',
        max_iterations=max_iterations,
    )


def _stationary_bosonic_cutoff_profile_homotopy(
    nodes: Sequence[mp.mpf],
    initial_weights: Sequence[mp.mpf],
    references: Sequence[mp.mpf],
    tolerance: mp.mpf,
    *,
    conflict_indices: Sequence[int],
    max_iterations: int = 120,
) -> _Iterate:
    """Restore stationary extrema lost at a bosonic cutoff contraction."""

    return _stationary_ia1_signed_profile_homotopy(
        IA1_BOSONIC_FREQUENCY,
        nodes,
        initial_weights,
        references,
        tolerance,
        conflict_indices=conflict_indices,
        label='cutoff-profile',
        max_iterations=max_iterations,
    )


def _stationary_time_cutoff_profile_homotopy(
    nodes: Sequence[mp.mpf],
    initial_weights: Sequence[mp.mpf],
    references: Sequence[mp.mpf],
    tolerance: mp.mpf,
    *,
    conflict_indices: Sequence[int],
    max_iterations: int = 120,
) -> _Iterate:
    """Restore stationary extrema lost at an IA1 time cutoff contraction."""

    return _stationary_ia1_signed_profile_homotopy(
        IA1_TIME,
        nodes,
        initial_weights,
        references,
        tolerance,
        conflict_indices=conflict_indices,
        label='cutoff-profile',
        max_iterations=max_iterations,
    )


def _stationary_time_order_homotopy(
    nodes: Sequence[mp.mpf],
    initial_weights: Sequence[mp.mpf],
    references: Sequence[mp.mpf],
    tolerance: mp.mpf,
    *,
    lobe_indices: Optional[Sequence[int]] = None,
    max_iterations: int = 120,
) -> _Iterate:
    """Open the two residual lobes collapsed at a time-grid order increase.

    An order-``n`` exponential sum contains the order-``n - 1`` solution as a
    singular zero-weight branch.  Direct equioscillation therefore asks Newton
    to create two finite lobes in one step.  Keep the inherited lobes at unit
    amplitude, solve first with the two new lobes almost collapsed, and then
    grow only those amplitudes to one.
    """

    order = len(nodes)
    expected = _expected_alternants(
        IA1_TIME,
        order,
    )
    if (
        len(references) != expected
        or references[0] != 0
        or any(
            right <= left
            for left, right in zip(
                references,
                references[1:],
            )
        )
    ):
        raise _AttemptFailure(
            'Time order homotopy requires a complete ordered reference set',
        )
    if lobe_indices is None:
        derivatives = [
            abs(
                _residual_derivative(
                    IA1_TIME,
                    location,
                    nodes,
                    initial_weights,
                )
            )
            for location in references
        ]
        adjacent_pairs = [
            (index, index + 1)
            for index in range(1, expected - 2)
        ]
        if not adjacent_pairs:
            raise _AttemptFailure(
                'Time order homotopy has no internal reference pair',
            )
        selected = max(
            adjacent_pairs,
            key=lambda pair: (
                min(
                    derivatives[pair[0]],
                    derivatives[pair[1]],
                ),
                derivatives[pair[0]]
                + derivatives[pair[1]],
            ),
        )
    else:
        selected = tuple(
            int(index)
            for index in lobe_indices
        )
    if (
        len(selected) != 2
        or selected[1] != selected[0] + 1
        or selected[0] <= 0
        or selected[1] >= expected - 1
    ):
        raise ValueError(
            'lobe_indices must contain two adjacent internal references',
        )

    initial_scale = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_SCALE',
            '1e-3',
        )
    )
    growth = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_GROWTH',
            '3',
        )
    )
    maximum_increment = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_INCREMENT',
            '0.2',
        )
    )
    maximum_backtracks = int(
        os.environ.get(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_BACKTRACKS',
            '16',
        )
    )
    minimum_provisional_improvement = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_MIN_IMPROVEMENT',
            '1e-6',
        )
    )
    if (
        not mp.isfinite(initial_scale)
        or initial_scale <= 0
        or initial_scale >= 1
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_SCALE '
            'must lie strictly between zero and one',
        )
    if not mp.isfinite(growth) or growth <= 1:
        raise ValueError(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_GROWTH '
            'must exceed one',
        )
    if (
        not mp.isfinite(maximum_increment)
        or maximum_increment <= 0
        or maximum_increment > 1
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_INCREMENT '
            'must satisfy 0 < value <= 1',
        )
    if maximum_backtracks < 0:
        raise ValueError(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_BACKTRACKS '
            'must be non-negative',
        )
    if (
        not mp.isfinite(
            minimum_provisional_improvement,
        )
        or minimum_provisional_improvement <= 0
        or minimum_provisional_improvement >= 1
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_MIN_IMPROVEMENT '
            'must lie strictly between zero and one',
        )

    residual_scale = max(
        abs(
            _residual(
                IA1_TIME,
                location,
                nodes,
                initial_weights,
            )
        )
        for location in references
    )
    if residual_scale <= 0:
        raise _AttemptFailure(
            'Time order homotopy has zero residual scale',
        )
    stage_tolerance_fraction = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_TOLERANCE_FRACTION',
            '1e-2',
        )
    )
    if (
        not mp.isfinite(stage_tolerance_fraction)
        or stage_tolerance_fraction <= 0
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_TOLERANCE_FRACTION '
            'must be positive',
        )
    precision_floor = mp.power(
        10,
        -mp.mp.dps + 15,
    )
    stage_tolerance = max(
        precision_floor,
        min(
            mp.mpf(tolerance),
            residual_scale
            * stage_tolerance_fraction,
        ),
    )
    stage_iterations = int(
        os.environ.get(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_STAGE_ITERATIONS',
            str(max_iterations),
        )
    )
    if stage_iterations < 1:
        raise ValueError(
            'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_STAGE_ITERATIONS '
            'must be positive',
        )
    current_nodes = list(nodes)
    current_weights = list(initial_weights)
    current_references = list(references)
    current_profile: Optional[List[mp.mpf]] = None
    proposed_profile = [
        (
            initial_scale
            if index in selected
            else mp.mpf('1')
        )
        for index in range(expected)
    ]
    profile_step_fraction = mp.mpf('1')
    backtracks = 0
    accepted_stages = 0
    total_iterations = 0
    iterate: Optional[_Iterate] = None
    final_profile_restarts = 0

    def profile_merit(
        candidate_nodes: Sequence[mp.mpf],
        candidate_weights: Sequence[mp.mpf],
        candidate_references: Sequence[mp.mpf],
        profile: Sequence[mp.mpf],
    ) -> mp.mpf:
        residuals = [
            _residual(
                IA1_TIME,
                location,
                candidate_nodes,
                candidate_weights,
            )
            for location in candidate_references
        ]
        signed_profile = [
            (
                value
                if index % 2 == 0
                else -value
            )
            for index, value in enumerate(
                profile,
            )
        ]
        amplitude = mp.fsum(
            sign * residual
            for sign, residual in zip(
                signed_profile,
                residuals,
            )
        ) / mp.fsum(
            sign * sign
            for sign in signed_profile
        )
        value_merit = max(
            abs(
                residual - sign * amplitude
            )
            for residual, sign in zip(
                residuals,
                signed_profile,
            )
        )
        derivative_merit = max(
            (
                abs(
                    _residual_derivative(
                        IA1_TIME,
                        location,
                        candidate_nodes,
                        candidate_weights,
                    )
                )
                for location in (
                    candidate_references[1:-1]
                )
            ),
            default=mp.mpf('0'),
        )
        return max(
            value_merit,
            derivative_merit,
        )

    def advance_profile(
        profile: Sequence[mp.mpf],
        step_fraction: mp.mpf,
    ) -> List[mp.mpf]:
        nominal = [
            (
                min(
                    mp.mpf('1'),
                    value * growth,
                    value + maximum_increment,
                )
                if index in selected
                else mp.mpf('1')
            )
            for index, value in enumerate(
                profile,
            )
        ]
        return [
            (
                old
                if new == old
                else new
                if step_fraction == 1
                else old
                * mp.power(
                    new / old,
                    step_fraction,
                )
            )
            for old, new in zip(
                profile,
                nominal,
            )
        ]

    while True:
        if os.environ.get(
            'FCDMFT_MINIMAX_PROGRESS',
        ):
            print(
                '[minimax] time order homotopy '
                f'stage={accepted_stages + 1} '
                f'backtrack={backtracks} '
                'lobe_scale='
                f'{_mp_string(proposed_profile[selected[0]], 8)} '
                'indices='
                f'{selected[0]},{selected[1]}',
                flush=True,
            )
        input_merit = profile_merit(
            current_nodes,
            current_weights,
            current_references,
            proposed_profile,
        )
        stage_converged = True
        try:
            proposed_iterate = (
                _stationary_ia1_bootstrap(
                    IA1_TIME,
                    current_nodes,
                    current_weights,
                    current_references,
                    stage_tolerance,
                    max_iterations=(
                        max_iterations
                        if proposed_profile[selected[0]] == 1
                        else stage_iterations
                    ),
                    error_scales=proposed_profile,
                )
            )
        except _AttemptFailure as error:
            proposed_iterate = error.iterate
            proposed_is_full_profile = (
                proposed_profile[selected[0]] == 1
            )
            transitioning_to_full_profile = (
                proposed_is_full_profile
                and current_profile is not None
                and current_profile[selected[0]] != 1
            )
            candidate_merit = (
                profile_merit(
                    proposed_iterate.nodes,
                    proposed_iterate.weights,
                    proposed_iterate.references,
                    proposed_profile,
                )
                if proposed_iterate is not None
                else mp.inf
            )
            if (
                proposed_iterate is not None
                and proposed_is_full_profile
            ):
                recovered_extrema = _near_complete_extrema(
                    IA1_TIME,
                    proposed_iterate.nodes,
                    proposed_iterate.weights,
                    proposed_iterate.references[-1],
                    expected,
                )
                recovered_alternants = (
                    _alternating_candidates(
                        recovered_extrema,
                        expected,
                    )
                )
                if len(recovered_alternants) == expected:
                    magnitudes = [
                        abs(value)
                        for _, value in recovered_alternants
                    ]
                    proposed_iterate.references = [
                        location
                        for location, _ in recovered_alternants
                    ]
                    proposed_iterate.signs = [
                        1 if value > 0 else -1
                        for _, value in recovered_alternants
                    ]
                    proposed_iterate.error = (
                        mp.fsum(magnitudes)
                        / expected
                    )
                    proposed_iterate.newton_iterations += (
                        total_iterations
                    )
                    if os.environ.get(
                        'FCDMFT_MINIMAX_PROGRESS',
                    ):
                        print(
                            '[minimax] time order homotopy '
                            'recovered a complete full-profile '
                            'alternant; handing it to Remez',
                            flush=True,
                        )
                    return proposed_iterate
                overshoot_iterate = (
                    _stationary_ia1_profile_overshoot(
                        IA1_TIME,
                        proposed_iterate.nodes,
                        proposed_iterate.weights,
                        proposed_iterate.references,
                        stage_tolerance,
                        profile_indices=selected,
                        max_iterations=max_iterations,
                    )
                )
                if overshoot_iterate is not None:
                    overshoot_iterate.newton_iterations += (
                        total_iterations
                    )
                    if os.environ.get(
                        'FCDMFT_MINIMAX_PROGRESS',
                    ):
                        print(
                            '[minimax] time order homotopy '
                            'opened the complete topology by '
                            'profile overshoot; handing it to '
                            'Remez',
                            flush=True,
                        )
                    return overshoot_iterate
            retain_improved_iterate = (
                proposed_iterate is not None
                and not transitioning_to_full_profile
                and candidate_merit
                < input_merit
                * (
                    1
                    - minimum_provisional_improvement
                )
            )
            retain_sub_tolerance_iterate = (
                proposed_iterate is not None
                and not transitioning_to_full_profile
                and candidate_merit
                <= mp.mpf(tolerance)
                and proposed_profile[selected[0]]
                != 1
            )
            if (
                retain_improved_iterate
                or retain_sub_tolerance_iterate
            ):
                stage_converged = False
                if os.environ.get(
                    'FCDMFT_MINIMAX_PROGRESS',
                ):
                    print(
                        '[minimax] time order homotopy '
                        'retained a provisional '
                        'stage merit='
                        f'{_mp_string(candidate_merit, 8)} '
                        'input='
                        f'{_mp_string(input_merit, 8)} '
                        'reason='
                        + (
                            'improved'
                            if retain_improved_iterate
                            else 'below-public-tolerance'
                        ),
                        flush=True,
                    )
            elif (
                current_profile is None
                or backtracks >= maximum_backtracks
                or (
                    current_profile[selected[0]]
                    == 1
                )
            ):
                raise
            else:
                if (
                    transitioning_to_full_profile
                    and os.environ.get(
                        'FCDMFT_MINIMAX_PROGRESS',
                    )
                ):
                    print(
                        '[minimax] time order homotopy '
                        'full profile is incomplete; '
                        'backtracking the profile step',
                        flush=True,
                    )
                profile_step_fraction /= 2
                smaller_profile = advance_profile(
                    current_profile,
                    profile_step_fraction,
                )
                if smaller_profile == current_profile:
                    raise _AttemptFailure(
                        'Time order homotopy could not reduce a failed profile step',
                        iterate,
                    )
                proposed_profile = smaller_profile
                backtracks += 1
                continue
        assert proposed_iterate is not None
        iterate = proposed_iterate
        current_nodes = list(
            proposed_iterate.nodes,
        )
        current_weights = list(
            proposed_iterate.weights,
        )
        current_references = list(
            proposed_iterate.references,
        )
        total_iterations += (
            proposed_iterate.newton_iterations
        )
        current_profile = list(
            proposed_profile,
        )
        accepted_stages += 1
        if current_profile[selected[0]] == 1:
            if stage_converged:
                break
            final_profile_restarts += 1
            if final_profile_restarts >= 4:
                raise _AttemptFailure(
                    'Time order homotopy final profile stagnated',
                    iterate,
                )
            # Retry the fully equioscillating profile from the retained
            # improved iterate.  Unlike an intermediate stage, it may not be
            # handed to Remez until the stationary equations actually pass.
            proposed_profile = list(
                current_profile,
            )
            continue
        final_profile_restarts = 0
        if accepted_stages >= 64:
            raise _AttemptFailure(
                'Time order homotopy exceeded 64 accepted stages',
                iterate,
            )
        if backtracks:
            profile_step_fraction = min(
                mp.mpf('1'),
                profile_step_fraction
                * mp.mpf('1.25'),
            )
        else:
            profile_step_fraction = min(
                mp.mpf('1'),
                profile_step_fraction
                * mp.mpf('1.5'),
            )
        backtracks = 0
        proposed_profile = advance_profile(
            current_profile,
            profile_step_fraction,
        )
        if proposed_profile == current_profile:
            raise _AttemptFailure(
                'Time order homotopy profile did not advance',
                iterate,
            )
    assert iterate is not None
    iterate.newton_iterations = total_iterations
    return iterate


def _stationary_time_bootstrap(
    nodes: Sequence[mp.mpf],
    initial_weights: Sequence[mp.mpf],
    references: Sequence[mp.mpf],
    tolerance: mp.mpf,
    *,
    max_iterations: int = 30,
) -> _Iterate:
    """Backward-compatible IA1-time wrapper for continuation bootstraps."""

    return _stationary_ia1_bootstrap(
        IA1_TIME,
        nodes,
        initial_weights,
        references,
        tolerance,
        max_iterations=max_iterations,
    )


def _variable_projection_requested() -> bool:
    """Return whether the high-order variable-projection path is enabled."""

    setting = os.environ.get(
        'FCDMFT_MINIMAX_VARIABLE_PROJECTION',
    )
    return (
        setting is None
        or setting.strip().lower()
        not in (
            '',
            '0',
            'false',
            'no',
        )
    )


def _stationary_stall_limit(order: int) -> int:
    """Return the bounded stationary-bootstrap stagnation threshold."""

    default = (
        2
        if (
            order >= 15
            and _variable_projection_requested()
        )
        else 5
    )
    limit = int(
        os.environ.get(
            'FCDMFT_MINIMAX_STATIONARY_STALL_ITERATIONS',
            str(default),
        )
    )
    if limit < 1:
        raise ValueError(
            'FCDMFT_MINIMAX_STATIONARY_STALL_ITERATIONS '
            'must be positive',
        )
    return limit


def _variable_projection_candidate_is_decisive(
    source: str,
    alpha: mp.mpf,
    candidate_objective: mp.mpf,
    objective: mp.mpf,
) -> bool:
    """Return whether candidate screening can stop before testing LM steps."""

    return (
        candidate_objective
        <= objective * mp.mpf('0.8')
        or (
            source == 'newton'
            and alpha >= mp.mpf('1e-3')
        )
    )


def _variable_projection_candidate_is_microscopic(
    alpha: mp.mpf,
    candidate_objective: mp.mpf,
    objective: mp.mpf,
) -> bool:
    """Identify a constraint-limited step too weak to repeat usefully."""

    return (
        alpha < mp.mpf('1e-3')
        and candidate_objective
        > objective * (
            1 - mp.mpf('1e-4')
        )
    )


def _variable_projection_candidate_is_weak(
    candidate_objective: mp.mpf,
    objective: mp.mpf,
) -> bool:
    """Identify a candidate with immaterial projected-objective descent."""

    threshold = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_VARIABLE_PROJECTION_MIN_IMPROVEMENT',
            '0.01',
        )
    )
    if (
        not mp.isfinite(threshold)
        or threshold <= 0
        or threshold >= 1
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_VARIABLE_PROJECTION_MIN_IMPROVEMENT '
            'must lie strictly between zero and one',
        )
    return (
        candidate_objective
        > objective * (1 - threshold)
    )


def _variable_projection_stall_limit() -> int:
    """Return the number of weak projected steps allowed before exchange."""

    limit = int(
        os.environ.get(
            'FCDMFT_MINIMAX_VARIABLE_PROJECTION_STALL_ITERATIONS',
            '2',
        )
    )
    if limit < 1:
        raise ValueError(
            'FCDMFT_MINIMAX_VARIABLE_PROJECTION_STALL_ITERATIONS '
            'must be positive',
        )
    return limit


def _precision_restart_relative_spread(
    family: str,
    order: int,
) -> mp.mpf:
    """Return the near-equioscillation window retained across precision."""

    return (
        mp.mpf('2e-2')
        if (
            (
                family == IA1_TIME
                and order >= 24
            )
            or (
                family
                == IA1_BOSONIC_FREQUENCY
                and order >= 27
            )
        )
        else mp.mpf('1e-2')
    )


def _same_order_cutoff_step_requires_retry(
    family: str,
    order: int,
    start_name: str,
    failure: _AttemptFailure,
) -> bool:
    """Return whether a cutoff secant should be retried at a smaller step."""

    return (
        family
        in (
            IA1_TIME,
            IA1_BOSONIC_FREQUENCY,
        )
        and start_name.startswith(
            'same-order-secant',
        )
        and failure.iterate is not None
        and len(failure.iterate.references)
        == _expected_alternants(
            family,
            order,
        )
        and (
            'equioscillation stagnated'
            in str(failure)
            or (
                'Precision-limited full IA1 alternant'
                in str(failure)
            )
        )
    )


def _variable_projection_fixed_references(
    family: str,
    iterate: _Iterate,
    tolerance: mp.mpf,
    *,
    max_iterations: int = 60,
    minimum_error: mp.mpf = mp.mpf('0'),
) -> _Iterate:
    """Solve one separable Remez system by variable projection.

    For fixed reference points, quadrature weights and the alternating error
    enter linearly while only the grid nodes are nonlinear.  Eliminating the
    linear block with a full arbitrary-precision QR factorization avoids the
    nearly confluent weight/node columns that can stall the ordinary joint
    Newton solve at high order.  The reduced residual is the component of the
    target in the left nullspace of the linear design matrix.
    """

    order = len(iterate.nodes)
    node_indices = list(
        _variable_node_indices(
            family,
            order,
        )
    )
    nonlinear_count = len(node_indices)
    linear_count = order + 1
    expected = linear_count + nonlinear_count
    if (
        nonlinear_count == 0
        or len(iterate.references) != expected
        or len(iterate.signs) != expected
    ):
        raise _AttemptFailure(
            'Variable projection requires one complete fixed-reference '
            'Remez system',
            iterate,
        )

    references = list(iterate.references)
    signs = [
        mp.mpf(value)
        for value in iterate.signs
    ]
    tiny = mp.power(
        10,
        -mp.mp.dps + 10,
    )

    @dataclass
    class _Projection:
        weights: List[mp.mpf]
        error: mp.mpf
        residuals: List[mp.mpf]
        target: mp.matrix
        null_basis: mp.matrix

    def project(
        candidate_nodes: Sequence[mp.mpf],
        candidate_signs: Sequence[mp.mpf],
    ) -> _Projection:
        design = mp.matrix(
            expected,
            linear_count,
        )
        target_vector = mp.matrix(
            expected,
            1,
        )
        for row, (
            location,
            sign,
        ) in enumerate(
            zip(
                references,
                candidate_signs,
            )
        ):
            (
                target,
                terms,
                _,
                _,
                _,
            ) = _target_and_terms(
                family,
                location,
                candidate_nodes,
            )
            target_vector[row] = target
            for column, term in enumerate(
                terms,
            ):
                design[row, column] = term
            design[
                row,
                linear_count - 1,
            ] = sign
        column_scales = [
            max(
                tiny,
                max(
                    abs(
                        design[row, column]
                    )
                    for row in range(expected)
                ),
            )
            for column in range(linear_count)
        ]
        scaled_design = mp.matrix(
            expected,
            linear_count,
        )
        for row in range(expected):
            for column in range(
                linear_count,
            ):
                scaled_design[row, column] = (
                    design[row, column]
                    / column_scales[column]
                )
        try:
            orthogonal, triangular = mp.qr(
                scaled_design,
            )
            leading = mp.matrix(
                linear_count,
                linear_count,
            )
            projected_target = mp.matrix(
                linear_count,
                1,
            )
            for row in range(linear_count):
                projected_target[row] = (
                    mp.fsum(
                        orthogonal[
                            source_row,
                            row,
                        ]
                        * target_vector[
                            source_row
                        ]
                        for source_row in range(
                            expected
                        )
                    )
                )
                for column in range(
                    linear_count,
                ):
                    leading[row, column] = (
                        triangular[row, column]
                    )
            scaled_solution = mp.lu_solve(
                leading,
                projected_target,
            )
        except (
            TypeError,
            ValueError,
            ZeroDivisionError,
        ) as error:
            raise _AttemptFailure(
                'Variable-projection QR solve failed',
            ) from error
        solution = [
            scaled_solution[index]
            / column_scales[index]
            for index in range(linear_count)
        ]
        residuals = [
            target_vector[row]
            - mp.fsum(
                design[row, column]
                * solution[column]
                for column in range(
                    linear_count,
                )
            )
            for row in range(expected)
        ]
        null_basis = mp.matrix(
            expected,
            nonlinear_count,
        )
        for row in range(expected):
            for column in range(
                nonlinear_count,
            ):
                null_basis[row, column] = (
                    orthogonal[
                        row,
                        linear_count + column,
                    ]
                )
        return _Projection(
            weights=solution[:order],
            error=solution[-1],
            residuals=residuals,
            target=target_vector,
            null_basis=null_basis,
        )

    nodes = list(iterate.nodes)
    try:
        projection = project(
            nodes,
            signs,
        )
    except _AttemptFailure as error:
        raise _AttemptFailure(
            str(error),
            iterate,
        ) from error
    if projection.error < 0:
        signs = [
            -value
            for value in signs
        ]
        projection = project(
            nodes,
            signs,
        )

    total_iterations = (
        iterate.newton_iterations
    )
    best_objective = mp.inf
    stalls = 0
    weak_candidate_steps = 0
    projection_handoff_reason: Optional[
        str
    ] = None
    weak_candidate_limit = (
        _variable_projection_stall_limit()
    )

    def transformed_nodes(
        parameter_step: Sequence[mp.mpf],
        alpha: mp.mpf,
    ) -> List[mp.mpf]:
        candidate = list(nodes)
        for offset, node_index in enumerate(
            node_indices,
        ):
            step = alpha * parameter_step[offset]
            node = nodes[node_index]
            if family == IA1_TIME:
                logit = mp.log(
                    (2 * node)
                    / (1 - 2 * node),
                )
                candidate[node_index] = (
                    mp.mpf('0.5')
                    / (
                        1
                        + mp.exp(
                            -(logit + step),
                        )
                    )
                )
            else:
                candidate[node_index] = (
                    node * mp.exp(step)
                )
        return candidate

    for projection_iteration in range(
        max_iterations,
    ):
        residuals = projection.residuals
        merit = max(
            abs(value)
            for value in residuals
        )
        objective = mp.fsum(
            abs(value) ** 2
            for value in residuals
        )
        if os.environ.get(
            'FCDMFT_MINIMAX_PROGRESS',
        ):
            print(
                '[minimax] variable-projection '
                f'iteration={projection_iteration} '
                f'merit={_mp_string(merit, 8)}',
                flush=True,
            )
        if (
            merit <= tolerance
            and _valid_parameters(
                family,
                nodes,
                projection.weights,
                projection.error,
            )
            and projection.error
            >= minimum_error
        ):
            return _Iterate(
                nodes=nodes,
                weights=projection.weights,
                error=projection.error,
                references=references,
                signs=[
                    1 if value > 0 else -1
                    for value in signs
                ],
                newton_iterations=(
                    total_iterations
                ),
                exchange_iterations=(
                    iterate.exchange_iterations
                ),
            )
        if objective < best_objective * (
            1 - mp.mpf('1e-4')
        ):
            best_objective = objective
            stalls = 0
        else:
            stalls += 1
        if stalls >= 12:
            break
        if (
            not _valid_parameters(
                family,
                nodes,
                projection.weights,
                abs(projection.error),
            )
            or projection.error
            < minimum_error
        ):
            break

        raw_jacobian = mp.matrix(
            expected,
            nonlinear_count,
        )
        for row, location in enumerate(
            references,
        ):
            (
                _,
                _,
                node_derivatives,
                _,
                _,
            ) = _target_and_terms(
                family,
                location,
                nodes,
            )
            for offset, node_index in enumerate(
                node_indices,
            ):
                node_scale = (
                    nodes[node_index]
                    * (
                        1
                        - 2
                        * nodes[node_index]
                    )
                    if family == IA1_TIME
                    else nodes[node_index]
                )
                raw_jacobian[
                    row,
                    offset,
                ] = (
                    -projection.weights[
                        node_index
                    ]
                    * node_derivatives[
                        node_index
                    ]
                    * node_scale
                )
        reduced_residual = mp.matrix(
            nonlinear_count,
            1,
        )
        reduced_jacobian = mp.matrix(
            nonlinear_count,
            nonlinear_count,
        )
        for row in range(
            nonlinear_count,
        ):
            reduced_residual[row] = mp.fsum(
                projection.null_basis[
                    source_row,
                    row,
                ]
                * residuals[source_row]
                for source_row in range(
                    expected
                )
            )
            for column in range(
                nonlinear_count,
            ):
                reduced_jacobian[
                    row,
                    column,
                ] = mp.fsum(
                    projection.null_basis[
                        source_row,
                        row,
                    ]
                    * raw_jacobian[
                        source_row,
                        column,
                    ]
                    for source_row in range(
                        expected
                    )
                )
        column_scales = [
            max(
                tiny,
                max(
                    abs(
                        reduced_jacobian[
                            row,
                            column,
                        ]
                    )
                    for row in range(
                        nonlinear_count,
                    )
                ),
            )
            for column in range(
                nonlinear_count,
            )
        ]
        scaled_jacobian = mp.matrix(
            nonlinear_count,
            nonlinear_count,
        )
        for row in range(nonlinear_count):
            for column in range(
                nonlinear_count,
            ):
                scaled_jacobian[
                    row,
                    column,
                ] = (
                    reduced_jacobian[
                        row,
                        column,
                    ]
                    / column_scales[column]
                )
        candidate_steps: List[
            Tuple[str, List[mp.mpf]]
        ] = []
        try:
            scaled_step = mp.lu_solve(
                scaled_jacobian,
                -reduced_residual,
            )
            candidate_steps.append(
                (
                    'newton',
                    [
                        scaled_step[index]
                        / column_scales[index]
                        for index in range(
                            nonlinear_count
                        )
                    ],
                )
            )
        except (
            TypeError,
            ValueError,
            ZeroDivisionError,
        ):
            pass
        transpose = scaled_jacobian.T
        normal = (
            transpose * scaled_jacobian
        )
        gradient = (
            transpose * reduced_residual
        )
        for exponent in (
            -10,
            -7,
            -14,
            -4,
            -18,
            -1,
            2,
        ):
            regularized = mp.matrix(normal)
            regularization = mp.power(
                10,
                exponent,
            )
            for diagonal in range(
                nonlinear_count,
            ):
                regularized[
                    diagonal,
                    diagonal,
                ] += regularization
            try:
                scaled_step = mp.lu_solve(
                    regularized,
                    -gradient,
                )
            except (
                TypeError,
                ValueError,
                ZeroDivisionError,
            ):
                continue
            candidate_steps.append(
                (
                    f'lm-{exponent}',
                    [
                        scaled_step[index]
                        / column_scales[index]
                        for index in range(
                            nonlinear_count
                        )
                    ],
                )
            )

        best_candidate: Optional[
            Tuple[
                List[mp.mpf],
                _Projection,
                mp.mpf,
                mp.mpf,
                str,
                mp.mpf,
            ]
        ] = None
        for source, step in candidate_steps:
            alpha = mp.mpf('1')
            for _line_search in range(24):
                candidate_nodes = transformed_nodes(
                    step,
                    alpha,
                )
                if (
                    any(
                        right <= left
                        for left, right in zip(
                            candidate_nodes,
                            candidate_nodes[1:],
                        )
                    )
                    or (
                        family == IA1_TIME
                        and (
                            candidate_nodes[0] <= 0
                            or candidate_nodes[-1]
                            >= mp.mpf('0.5')
                        )
                    )
                ):
                    alpha /= 2
                    continue
                try:
                    candidate_projection = project(
                        candidate_nodes,
                        signs,
                    )
                except _AttemptFailure:
                    alpha /= 2
                    continue
                candidate_merit = max(
                    abs(value)
                    for value in (
                        candidate_projection.residuals
                    )
                )
                candidate_objective = mp.fsum(
                    abs(value) ** 2
                    for value in (
                        candidate_projection.residuals
                    )
                )
                if (
                    _valid_parameters(
                        family,
                        candidate_nodes,
                        candidate_projection.weights,
                        candidate_projection.error,
                    )
                    and candidate_projection.error
                    >= minimum_error
                    and candidate_merit < merit
                    and candidate_objective < objective
                    and (
                        best_candidate is None
                        or candidate_objective
                        < best_candidate[3]
                    )
                ):
                    best_candidate = (
                        candidate_nodes,
                        candidate_projection,
                        candidate_merit,
                        candidate_objective,
                        source,
                        alpha,
                    )
                    break
                alpha /= 2
            if (
                best_candidate is not None
                and _variable_projection_candidate_is_decisive(
                    source,
                    best_candidate[5],
                    best_candidate[3],
                    objective,
                )
            ):
                break
        if best_candidate is None:
            break
        if _variable_projection_candidate_is_microscopic(
            best_candidate[5],
            best_candidate[3],
            objective,
        ):
            projection_handoff_reason = (
                'a microscopic constrained step'
            )
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS',
            ):
                print(
                    '[minimax] variable-projection '
                    'microscopic constrained step; '
                    'handing the iterate to Remez',
                    flush=True,
                )
            break
        if _variable_projection_candidate_is_weak(
            best_candidate[3],
            objective,
        ):
            weak_candidate_steps += 1
        else:
            weak_candidate_steps = 0
        if (
            weak_candidate_steps
            >= weak_candidate_limit
        ):
            projection_handoff_reason = (
                'repeated low-improvement steps'
            )
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS',
            ):
                print(
                    '[minimax] variable-projection '
                    'low-improvement step limit; '
                    'handing the iterate to Remez',
                    flush=True,
                )
            break
        (
            nodes,
            projection,
            _,
            _,
            source,
            alpha,
        ) = best_candidate
        total_iterations += 1
        if os.environ.get(
            'FCDMFT_MINIMAX_PROGRESS',
        ):
            print(
                '[minimax] variable-projection-step '
                f'source={source} '
                f'alpha={_mp_string(alpha, 6)}',
                flush=True,
            )

    raise _AttemptFailure(
        (
            'Variable projection encountered '
            f'{projection_handoff_reason}'
            if projection_handoff_reason
            else 'Variable projection did not converge'
        ),
        _Iterate(
            nodes=nodes,
            weights=projection.weights,
            error=abs(projection.error),
            references=references,
            signs=[
                1 if value > 0 else -1
                for value in signs
            ],
            newton_iterations=total_iterations,
            exchange_iterations=(
                iterate.exchange_iterations
            ),
        ),
        allow_joint_fallback=(
            projection_handoff_reason is None
        ),
    )


def _newton_fixed_references(
    family: str,
    iterate: _Iterate,
    tolerance: mp.mpf,
    max_iterations: int = 300,
    minimum_error: mp.mpf = mp.mpf('0'),
    log_positive_override: Optional[bool] = None,
    allow_staged_exit: bool = False,
) -> _Iterate:
    order = len(iterate.nodes)
    node_indices = list(_variable_node_indices(family, order))
    parameter_count = order + len(node_indices) + 1
    if len(iterate.references) != parameter_count:
        raise _AttemptFailure('Reference count does not match the nonlinear system', iterate)

    nodes = list(iterate.nodes)
    weights = list(iterate.weights)
    error = max(iterate.error, minimum_error)
    signed_error_allowed = minimum_error == 0
    total_iterations = iterate.newton_iterations
    best_merit = mp.inf
    stagnant_iterations = 0
    lm_exponent_center = -12
    log_positive_setting = os.environ.get(
        'FCDMFT_MINIMAX_LOG_POSITIVE_PARAMETERS',
    )
    log_positive_parameters = (
        bool(log_positive_override)
        if log_positive_override is not None
        else (
            log_positive_setting.strip().lower()
            not in ('', '0', 'false', 'no')
            if log_positive_setting is not None
            else (
                family
                == IA1_BOSONIC_FREQUENCY
                and order >= 27
            )
        )
    )
    ordered_gap_setting = os.environ.get(
        'FCDMFT_MINIMAX_ORDERED_GAP_PARAMETERS',
    )
    ordered_gap_parameters = (
        log_positive_parameters
        and (
            ordered_gap_setting is None
            or ordered_gap_setting.strip().lower()
            not in ('', '0', 'false', 'no')
        )
    )
    log_parameter_step_limit = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_LOG_PARAMETER_STEP_LIMIT',
            (
                '0.5'
                if family == IA1_TIME
                else '2'
            ),
        )
    )
    if log_parameter_step_limit <= 0:
        raise ValueError(
            'FCDMFT_MINIMAX_LOG_PARAMETER_STEP_LIMIT '
            'must be positive',
        )
    minimum_alpha = mp.power(
        10,
        -min(12, max(8, mp.mp.dps // 6)),
    )

    def transformed_candidate(
        parameter_step: Sequence[mp.mpf],
        alpha: mp.mpf,
    ) -> Tuple[List[mp.mpf], List[mp.mpf], mp.mpf]:
        candidate_weights = (
            [
                weight
                * mp.exp(
                    alpha
                    * parameter_step[index]
                )
                for index, weight in enumerate(
                    weights,
                )
            ]
            if log_positive_parameters
            else [
                weight
                + alpha
                * parameter_step[index]
                for index, weight in enumerate(
                    weights,
                )
            ]
        )
        candidate_nodes = list(nodes)
        if ordered_gap_parameters:
            if family == IA1_TIME:
                gaps = [
                    nodes[0],
                    *[
                        right - left
                        for left, right in zip(
                            nodes,
                            nodes[1:],
                        )
                    ],
                    mp.mpf('0.5') - nodes[-1],
                ]
                candidate_gaps = [
                    gap
                    * mp.exp(
                        alpha
                        * parameter_step[
                            order + index
                        ],
                    )
                    for index, gap in enumerate(
                        gaps[:-1],
                    )
                ]
                candidate_gaps.append(gaps[-1])
                normalization = (
                    mp.mpf('0.5')
                    / mp.fsum(candidate_gaps)
                )
                cumulative = mp.mpf('0')
                for index, gap in enumerate(
                    candidate_gaps[:-1],
                ):
                    cumulative += (
                        normalization * gap
                    )
                    candidate_nodes[index] = (
                        cumulative
                    )
            else:
                previous = mp.mpf('0')
                gaps = []
                for node_index in node_indices:
                    gaps.append(
                        nodes[node_index]
                        - previous,
                    )
                    previous = nodes[node_index]
                cumulative = mp.mpf('0')
                for offset, (
                    node_index,
                    gap,
                ) in enumerate(
                    zip(node_indices, gaps),
                ):
                    cumulative += (
                        gap
                        * mp.exp(
                            alpha
                            * parameter_step[
                                order + offset
                            ],
                        )
                    )
                    candidate_nodes[
                        node_index
                    ] = cumulative
        else:
            for offset, node_index in enumerate(
                node_indices,
            ):
                transformed_step = (
                    alpha
                    * parameter_step[
                        order + offset
                    ]
                )
                if family == IA1_TIME:
                    node = nodes[node_index]
                    logit = mp.log(
                        (2 * node)
                        / (1 - 2 * node),
                    )
                    candidate_nodes[node_index] = (
                        mp.mpf('0.5')
                        / (
                            1
                            + mp.exp(
                                -(
                                    logit
                                    + transformed_step
                                ),
                            )
                        )
                    )
                else:
                    candidate_nodes[
                        node_index
                    ] = (
                        nodes[node_index]
                        * mp.exp(
                            transformed_step,
                        )
                    )
        candidate_error = (
            error + alpha * parameter_step[-1]
        )
        if (
            candidate_error <= 0
            and not signed_error_allowed
        ):
            candidate_error = (
                error * mp.mpf('1e-4')
            )
        return candidate_weights, candidate_nodes, candidate_error

    for newton_iteration in range(max_iterations):
        jacobian = mp.matrix(parameter_count, parameter_count)
        equations = mp.matrix(parameter_count, 1)
        for row, (x_value, sign) in enumerate(zip(iterate.references, iterate.signs)):
            target, terms, node_derivatives, _, _ = _target_and_terms(family, x_value, nodes)
            residual = target - mp.fsum(weight * term for weight, term in zip(weights, terms))
            equations[row] = residual - sign * error
            for column, term in enumerate(terms):
                jacobian[row, column] = (
                    -term * weights[column]
                    if log_positive_parameters
                    else -term
                )
            if ordered_gap_parameters:
                physical_derivatives = [
                    -weights[node_index]
                    * node_derivatives[
                        node_index
                    ]
                    for node_index in node_indices
                ]
                if family == IA1_TIME:
                    gaps = [
                        nodes[0],
                        *[
                            right - left
                            for left, right in zip(
                                nodes,
                                nodes[1:],
                            )
                        ],
                    ]
                    for offset, gap in enumerate(
                        gaps,
                    ):
                        jacobian[
                            row,
                            order + offset,
                        ] = gap * mp.fsum(
                            derivative
                            * (
                                (
                                    1
                                    if offset
                                    <= node_offset
                                    else 0
                                )
                                - 2
                                * nodes[
                                    node_index
                                ]
                            )
                            for node_offset, (
                                node_index,
                                derivative,
                            ) in enumerate(
                                zip(
                                    node_indices,
                                    physical_derivatives,
                                )
                            )
                        )
                else:
                    previous = mp.mpf('0')
                    gaps = []
                    for node_index in node_indices:
                        gaps.append(
                            nodes[node_index]
                            - previous,
                        )
                        previous = nodes[node_index]
                    for offset, gap in enumerate(
                        gaps,
                    ):
                        jacobian[
                            row,
                            order + offset,
                        ] = (
                            gap
                            * mp.fsum(
                                physical_derivatives[
                                    offset:
                                ],
                            )
                        )
            else:
                for offset, node_index in enumerate(
                    node_indices,
                ):
                    node_scale = (
                        nodes[node_index]
                        * (
                            1
                            - 2
                            * nodes[node_index]
                        )
                        if family == IA1_TIME
                        else nodes[node_index]
                    )
                    jacobian[
                        row,
                        order + offset,
                    ] = (
                        -weights[node_index]
                        * node_derivatives[
                            node_index
                        ]
                        * node_scale
                    )
            jacobian[row, parameter_count - 1] = -sign

        merit = max(abs(equations[index]) for index in range(parameter_count))
        objective = mp.fsum(abs(equations[index]) ** 2 for index in range(parameter_count))
        if merit < best_merit * (
            1 - mp.mpf('1e-3')
        ):
            best_merit = merit
            stagnant_iterations = 0
        else:
            stagnant_iterations += 1
        if (
            os.environ.get('FCDMFT_MINIMAX_PROGRESS')
            and newton_iteration > 0
            and newton_iteration % 25 == 0
        ):
            print(
                f'[minimax] fixed-reference-newton '
                f'iteration={newton_iteration} '
                f'merit={_mp_string(merit, 8)} '
                f'tolerance={_mp_string(tolerance, 6)}',
                flush=True,
            )
        if merit <= tolerance:
            return _Iterate(
                nodes=nodes,
                weights=weights,
                error=error,
                references=list(iterate.references),
                signs=list(iterate.signs),
                newton_iterations=total_iterations,
                exchange_iterations=iterate.exchange_iterations,
            )
        if (
            allow_staged_exit
            and newton_iteration > 0
            and tolerance < mp.mpf('1e-20')
            and merit <= 100 * tolerance
        ):
            # Staged Remez systems are deliberately solved only to within two
            # guard digits before refreshing their extrema.  The same bound
            # was already applied on line-search and iteration-limit exits;
            # applying it here avoids hundreds of microscopic LM steps when a
            # valid descent direction continues to exist.
            return _Iterate(
                nodes=nodes,
                weights=weights,
                error=error,
                references=list(iterate.references),
                signs=list(iterate.signs),
                newton_iterations=total_iterations,
                exchange_iterations=iterate.exchange_iterations,
            )
        if stagnant_iterations >= 25:
            stalled_iterate = _Iterate(
                nodes=nodes,
                weights=weights,
                error=error,
                references=list(iterate.references),
                signs=list(iterate.signs),
                newton_iterations=total_iterations,
                exchange_iterations=iterate.exchange_iterations,
            )
            if (
                allow_staged_exit
                and merit <= 100 * tolerance
            ):
                return stalled_iterate
            raise _AttemptFailure(
                'Fixed-reference Newton made no material progress '
                f'at residual {merit}',
                stalled_iterate,
            )

        scales = []
        scaled_jacobian = mp.matrix(parameter_count, parameter_count)
        tiny = mp.power(10, -mp.mp.dps + 10)
        for column in range(parameter_count):
            scale = max(
                tiny,
                max(abs(jacobian[row, column]) for row in range(parameter_count)),
            )
            scales.append(scale)
            for row in range(parameter_count):
                scaled_jacobian[row, column] = jacobian[row, column] / scale
        try:
            scaled_step = mp.lu_solve(scaled_jacobian, -equations)
        except (
            TypeError,
            ValueError,
            ZeroDivisionError,
        ):
            scaled_step = None
        step = (
            [scaled_step[index] / scales[index] for index in range(parameter_count)]
            if scaled_step is not None
            else None
        )

        def initial_step_length(
            parameter_step: Sequence[mp.mpf],
        ) -> mp.mpf:
            if not log_positive_parameters:
                return mp.mpf('1')
            maximum_step = max(
                abs(value)
                for value in parameter_step
            )
            if maximum_step == 0:
                return mp.mpf('1')
            return min(
                mp.mpf('1'),
                log_parameter_step_limit
                / maximum_step,
            )

        alpha = (
            initial_step_length(step)
            if step is not None
            else mp.mpf('1')
        )
        initial_alpha = alpha
        accepted = False
        best_fallback_objective = objective
        best_fallback_candidate: Optional[
            Tuple[
                List[mp.mpf],
                List[mp.mpf],
                mp.mpf,
            ]
        ] = None
        if step is not None:
            for _line_search in range(100):
                candidate_weights, candidate_nodes, candidate_error = transformed_candidate(
                    step,
                    alpha,
                )
                if _valid_parameters(
                    family,
                    candidate_nodes,
                    candidate_weights,
                    (
                        abs(candidate_error)
                        if signed_error_allowed
                        else candidate_error
                    ),
                ) and (
                    abs(candidate_error)
                    if signed_error_allowed
                    else candidate_error
                ) >= minimum_error:
                    candidate_merit = mp.mpf('0')
                    for x_value, sign in zip(iterate.references, iterate.signs):
                        value = (
                            _residual(
                                family,
                                x_value,
                                candidate_nodes,
                                candidate_weights,
                            )
                            - sign * candidate_error
                        )
                        candidate_merit = max(candidate_merit, abs(value))
                    armijo = merit * (1 - mp.mpf('1e-4') * alpha)
                    if (
                        candidate_merit < armijo
                        and alpha >= minimum_alpha
                    ) or candidate_merit <= tolerance:
                        candidate_values = [
                            _residual(
                                family,
                                x_value,
                                candidate_nodes,
                                candidate_weights,
                            )
                            - sign * candidate_error
                            for x_value, sign in zip(
                                iterate.references,
                                iterate.signs,
                            )
                        ]
                        best_fallback_objective = mp.fsum(
                            abs(value) ** 2
                            for value in candidate_values
                        )
                        best_fallback_candidate = (
                            candidate_weights,
                            candidate_nodes,
                            candidate_error,
                        )
                        # A microscopic Newton step is formally downhill but
                        # can make essentially no progress in the nearly
                        # confluent high-order systems.  Let the scaled
                        # trust-region candidates compete with it.  Ordinary
                        # full or moderately damped Newton convergence keeps
                        # the inexpensive fast path.
                        accepted = (
                            alpha
                            >= min(
                                mp.mpf('1e-3'),
                                initial_alpha,
                            )
                            or candidate_merit <= tolerance
                        )
                        break
                alpha *= mp.mpf('0.5')

        if not accepted:
            # Levenberg-Marquardt is a descent fallback for singular Newton
            # systems and for steps blocked by the ordering/positivity walls.
            transpose = scaled_jacobian.T
            normal = transpose * scaled_jacobian
            gradient = transpose * equations
            best_lm_objective = best_fallback_objective
            best_lm_candidate: Optional[
                Tuple[
                    List[mp.mpf],
                    List[mp.mpf],
                    mp.mpf,
                ]
            ] = best_fallback_candidate
            best_lm_exponent: Optional[int] = None
            for radius in range(9):
                exponents = (
                    [lm_exponent_center]
                    if radius == 0
                    else [
                        lm_exponent_center - 3 * radius,
                        lm_exponent_center + 3 * radius,
                    ]
                )
                improved_this_radius = False
                for exponent in exponents:
                    if not -36 <= exponent <= 18:
                        continue
                    regularization = mp.power(10, exponent)
                    damped = mp.matrix(normal)
                    for diagonal in range(parameter_count):
                        damped[diagonal, diagonal] += regularization
                    try:
                        scaled_lm_step = mp.lu_solve(damped, -gradient)
                    except (
                        TypeError,
                        ValueError,
                        ZeroDivisionError,
                    ):
                        continue
                    lm_step = [
                        scaled_lm_step[index] / scales[index]
                        for index in range(parameter_count)
                    ]
                    alpha = initial_step_length(
                        lm_step,
                    )
                    for _line_search in range(100):
                        (
                            candidate_weights,
                            candidate_nodes,
                            candidate_error,
                        ) = transformed_candidate(
                            lm_step,
                            alpha,
                        )
                        if alpha < minimum_alpha:
                            break
                        if _valid_parameters(
                            family,
                            candidate_nodes,
                            candidate_weights,
                            (
                                abs(candidate_error)
                                if signed_error_allowed
                                else candidate_error
                            ),
                        ) and (
                            abs(candidate_error)
                            if signed_error_allowed
                            else candidate_error
                        ) >= minimum_error:
                            candidate_values = [
                                _residual(
                                    family,
                                    x_value,
                                    candidate_nodes,
                                    candidate_weights,
                                )
                                - sign * candidate_error
                                for x_value, sign in zip(
                                    iterate.references,
                                    iterate.signs,
                                )
                            ]
                            candidate_objective = mp.fsum(
                                abs(value) ** 2
                                for value in candidate_values
                            )
                            candidate_merit = max(
                                abs(value)
                                for value in candidate_values
                            )
                            if (
                                candidate_objective < objective
                                and candidate_merit < merit
                            ):
                                if (
                                    candidate_objective
                                    < best_lm_objective
                                ):
                                    best_lm_objective = (
                                        candidate_objective
                                    )
                                    best_lm_candidate = (
                                        candidate_weights,
                                        candidate_nodes,
                                        candidate_error,
                                    )
                                    best_lm_exponent = exponent
                                    improved_this_radius = True
                                # The first descending point on this LM ray is
                                # its useful trust-region step.  Testing every
                                # smaller alpha only approaches the current
                                # iterate and dominates runtime in nearly
                                # singular bifurcations.
                                break
                        alpha *= mp.mpf('0.5')
                # The trust-region objective is smooth and unimodal in log
                # regularization near its minimum.  Once both outward probes
                # fail to improve the best point, retain that point and avoid
                # solving a long tail of immaterial damped systems.
                if (
                    radius > 0
                    and not improved_this_radius
                    and best_lm_exponent is not None
                ):
                    break
            if best_lm_exponent is not None:
                lm_exponent_center = best_lm_exponent
            if best_lm_candidate is not None:
                (
                    candidate_weights,
                    candidate_nodes,
                    candidate_error,
                ) = best_lm_candidate
                accepted = True

        if not accepted:
            # Early exchange systems can be extremely ill-conditioned because
            # their reference points have not yet moved onto residual extrema.
            # A stage-specific caller tolerance permits the exchange step to
            # repair that geometry; the final adapted system is still solved
            # at the user-requested arbitrary-precision tolerance.
            if (
                allow_staged_exit
                and merit <= 100 * tolerance
            ):
                return _Iterate(
                    nodes=nodes,
                    weights=weights,
                    error=error,
                    references=list(iterate.references),
                    signs=list(iterate.signs),
                    newton_iterations=total_iterations,
                    exchange_iterations=iterate.exchange_iterations,
                )
            raise _AttemptFailure(
                f'Constraint-preserving Newton line search stagnated at residual {merit}',
                _Iterate(
                    nodes,
                    weights,
                    error,
                    list(iterate.references),
                    list(iterate.signs),
                    total_iterations,
                    iterate.exchange_iterations,
                ),
            )
        nodes = candidate_nodes
        weights = candidate_weights
        error = candidate_error
        total_iterations += 1

    # As with a line-search stall above, an early exchange stage does not need
    # extra Newton work once it is within one order of magnitude of that
    # stage's requested accuracy.  Let the extrema exchange improve the
    # reference geometry.  This cannot relax the final solve: for that call
    # ``tolerance`` is the full arbitrary-precision solver tolerance.
    if (
        allow_staged_exit
        and merit <= 100 * tolerance
    ):
        return _Iterate(
            nodes=nodes,
            weights=weights,
            error=error,
            references=list(iterate.references),
            signs=list(iterate.signs),
            newton_iterations=total_iterations,
            exchange_iterations=iterate.exchange_iterations,
        )
    raise _AttemptFailure(
        f'Remez Newton iteration limit reached at residual {merit}',
        _Iterate(
            nodes,
            weights,
            error,
            list(iterate.references),
            list(iterate.signs),
            total_iterations,
            iterate.exchange_iterations,
        ),
    )


def _mesh_points(x_max: mp.mpf, expected: int, multiplier: int = 1) -> np.ndarray:
    cutoff = float(x_max)
    count = max(1000, multiplier * max(1000, 100 * expected))
    logarithmic = np.expm1(np.linspace(0.0, np.log1p(cutoff), count))
    near_upper = min(cutoff, max(1.0, min(32.0, 0.1 * cutoff)))
    linear = np.linspace(0.0, near_upper, max(400, count // 3))
    return np.unique(np.concatenate([logarithmic, linear, [0.0, cutoff]]))


def _bisect_derivative_root(
    family: str,
    left: mp.mpf,
    right: mp.mpf,
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
    *,
    digits: Optional[int] = None,
) -> mp.mpf:
    """Refine a bracketed residual stationary point.

    A pure bisection needs roughly 3.3 iterations per requested decimal
    digit.  Extrema audits can contain dozens of roots at 240 or more
    digits, so that robust strategy otherwise dominates grid-generation
    time.  Safeguarded Newton steps use the analytic residual curvature and
    retain the bracket; bisection remains the fallback near multiple roots
    or when a Newton proposal leaves the bracket.  ``digits`` is used only
    for nonlinear seed screening; production extrema audits leave it unset
    and therefore refine at the full working precision.
    """

    left_value = _residual_derivative(family, left, nodes, weights)
    right_value = _residual_derivative(family, right, nodes, weights)
    if left_value == 0:
        return left
    if right_value == 0:
        return right
    if mp.sign(left_value) == mp.sign(right_value):
        raise ValueError('Derivative root is not bracketed')
    available_digits = max(8, mp.mp.dps - 12)
    requested_digits = (
        available_digits
        if digits is None
        else min(
            available_digits,
            max(8, int(digits)),
        )
    )
    relative_tolerance = mp.power(
        10,
        -requested_digits,
    )
    current = (left + right) / 2
    for _ in range(4 * requested_digits + 40):
        current_value = _residual_derivative(
            family,
            current,
            nodes,
            weights,
        )
        if current_value == 0:
            return current
        if mp.sign(left_value) == mp.sign(
            current_value,
        ):
            left = current
            left_value = current_value
        else:
            right = current
            right_value = current_value
        scale = max(1, abs(current))
        if (
            right - left
            <= relative_tolerance * scale
        ):
            break
        curvature = _residual_second_derivative(
            family,
            current,
            nodes,
            weights,
        )
        candidate = None
        if curvature != 0:
            proposal = (
                current
                - current_value / curvature
            )
            if left < proposal < right:
                candidate = proposal
                if (
                    abs(candidate - current)
                    <= relative_tolerance
                    * max(1, abs(candidate))
                ):
                    return candidate
        if candidate is None:
            candidate = (left + right) / 2
        if candidate == current:
            return current
        current = candidate
    return (left + right) / 2


def _all_extrema(
    family: str,
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
    x_max: mp.mpf,
    expected: int,
    *,
    multiplier: int = 1,
    root_digits: Optional[int] = None,
) -> List[Tuple[mp.mpf, mp.mpf]]:
    mesh = _mesh_points(x_max, expected, multiplier)
    derivatives = [_residual_derivative(family, mp.mpf(str(value)), nodes, weights) for value in mesh]
    locations: List[mp.mpf] = [mp.mpf('0'), x_max]
    for index in range(len(mesh) - 1):
        left_value = derivatives[index]
        right_value = derivatives[index + 1]
        if left_value == 0:
            location = mp.mpf(str(mesh[index]))
            if location != 0 and location != x_max:
                locations.append(location)
        elif right_value == 0:
            location = mp.mpf(str(mesh[index + 1]))
            if location != 0 and location != x_max:
                locations.append(location)
        elif mp.sign(left_value) != mp.sign(right_value):
            left = mp.mpf(str(mesh[index]))
            right = mp.mpf(str(mesh[index + 1]))
            locations.append(
                _bisect_derivative_root(
                    family,
                    left,
                    right,
                    nodes,
                    weights,
                    digits=root_digits,
                )
            )

    locations.sort()
    unique: List[mp.mpf] = []
    merge_digits = mp.mp.dps // 2
    if root_digits is not None:
        merge_digits = min(
            merge_digits,
            max(8, int(root_digits) - 4),
        )
    merge_tolerance = mp.power(10, -merge_digits)
    for location in locations:
        location = min(x_max, max(mp.mpf('0'), location))
        if not unique or abs(location - unique[-1]) > merge_tolerance * max(1, abs(location)):
            unique.append(location)
    return [(location, _residual(family, location, nodes, weights)) for location in unique]


def _near_complete_extrema(
    family: str,
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
    x_max: mp.mpf,
    expected: int,
) -> List[Tuple[mp.mpf, mp.mpf]]:
    """Retry a nearly complete extrema audit on a denser global mesh.

    At a cutoff or order bifurcation, the final pair of derivative roots can
    be much narrower than neighboring lobes.  The ordinary mesh remains the
    fast path; a four-times denser search is used only when that first pass is
    already within two alternating extrema of the requested topology.
    """

    extrema = _all_extrema(
        family,
        nodes,
        weights,
        x_max,
        expected,
    )
    alternating = _alternating_candidates(
        extrema,
        expected,
    )
    if not (
        expected - 2
        <= len(alternating)
        < expected
    ):
        return extrema
    refined = _all_extrema(
        family,
        nodes,
        weights,
        x_max,
        expected,
        multiplier=4,
    )
    refined_alternating = _alternating_candidates(
        refined,
        expected,
    )
    if (
        len(refined_alternating),
        len(refined),
    ) > (
        len(alternating),
        len(extrema),
    ):
        return refined
    return extrema


def _extrema_from_reference_brackets(
    family: str,
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
    x_max: mp.mpf,
    references: Sequence[mp.mpf],
    expected: int,
    *,
    root_digits: Optional[int] = None,
) -> Optional[List[Tuple[mp.mpf, mp.mpf]]]:
    """Refine seed extrema from neighboring certified references.

    This fast path is only used to screen continuation seeds.  Consecutive
    reference midpoints bracket each expected interior stationary point when
    a cutoff step remains on the neighboring minimax branch.  If any bracket
    is lost, the caller falls back to the global linear/logarithmic mesh.
    Production certification always performs its independent global audit.
    """

    if (
        len(references) != expected
        or expected < 2
    ):
        return None
    locations = [
        min(
            x_max,
            max(mp.mpf('0'), mp.mpf(value)),
        )
        for value in references
    ]
    locations[0] = mp.mpf('0')
    locations[-1] = x_max
    if any(
        right <= left
        for left, right in zip(
            locations,
            locations[1:],
        )
    ):
        return None

    stationary: List[mp.mpf] = [
        mp.mpf('0'),
    ]
    for index in range(1, expected - 1):
        center = locations[index]
        left = (
            locations[index - 1]
            + center
        ) / 2
        right = (
            center
            + locations[index + 1]
        ) / 2
        left_value = _residual_derivative(
            family,
            left,
            nodes,
            weights,
        )
        center_value = _residual_derivative(
            family,
            center,
            nodes,
            weights,
        )
        right_value = _residual_derivative(
            family,
            right,
            nodes,
            weights,
        )
        bracket: Optional[
            Tuple[mp.mpf, mp.mpf]
        ] = None
        if left_value == 0:
            root = left
        elif center_value == 0:
            root = center
        elif right_value == 0:
            root = right
        elif mp.sign(left_value) != mp.sign(
            center_value,
        ):
            bracket = (left, center)
            root = center
        elif mp.sign(center_value) != mp.sign(
            right_value,
        ):
            bracket = (center, right)
            root = center
        elif mp.sign(left_value) != mp.sign(
            right_value,
        ):
            bracket = (left, right)
            root = center
        else:
            return None
        if bracket is not None:
            root = _bisect_derivative_root(
                family,
                bracket[0],
                bracket[1],
                nodes,
                weights,
                digits=root_digits,
            )
        if not stationary[-1] < root < x_max:
            return None
        stationary.append(root)
    stationary.append(x_max)
    if len(stationary) != expected:
        return None
    return [
        (
            location,
            _residual(
                family,
                location,
                nodes,
                weights,
            ),
        )
        for location in stationary
    ]


def _alternating_candidates(
    extrema: Sequence[Tuple[mp.mpf, mp.mpf]],
    expected: int,
) -> List[Tuple[mp.mpf, mp.mpf]]:
    if not extrema:
        return []
    largest = max(abs(value) for _, value in extrema)
    if largest == 0:
        return []
    floor = largest * mp.power(10, -min(40, max(12, mp.mp.dps // 2)))
    compressed: List[Tuple[mp.mpf, mp.mpf]] = []
    for item in extrema:
        value = item[1]
        if abs(value) <= floor:
            continue
        sign = 1 if value > 0 else -1
        if compressed and (1 if compressed[-1][1] > 0 else -1) == sign:
            if abs(value) > abs(compressed[-1][1]):
                compressed[-1] = item
        else:
            compressed.append(item)
    if len(compressed) <= expected:
        return compressed

    best: Optional[List[Tuple[mp.mpf, mp.mpf]]] = None
    best_score: Optional[Tuple[mp.mpf, mp.mpf]] = None
    for start in range(len(compressed) - expected + 1):
        window = compressed[start : start + expected]
        magnitudes = [abs(value) for _, value in window]
        score = (min(magnitudes), mp.fsum(magnitudes))
        if best_score is None or score > best_score:
            best_score = score
            best = window
    return list(best or [])


def _extrema_window(
    extrema: Sequence[Tuple[mp.mpf, mp.mpf]],
    expected: int,
) -> List[Tuple[mp.mpf, mp.mpf]]:
    """Select strong ordered extrema without requiring current alternation."""

    if not extrema:
        return []
    largest = max(abs(value) for _, value in extrema)
    floor = largest * mp.power(10, -min(40, max(12, mp.mp.dps // 2)))
    candidates = [item for item in extrema if abs(item[1]) > floor]
    if len(candidates) <= expected:
        return candidates
    best = None
    best_score = None
    for start in range(len(candidates) - expected + 1):
        window = candidates[start : start + expected]
        magnitudes = [abs(value) for _, value in window]
        score = (min(magnitudes), mp.fsum(magnitudes))
        if best_score is None or score > best_score:
            best = window
            best_score = score
    return list(best or [])


def _fill_reference_locations(
    extrema: Sequence[Tuple[mp.mpf, mp.mpf]],
    expected: int,
) -> List[mp.mpf]:
    """Redistribute an incomplete extremal geometry to a full reference set.

    Interpolating the ordered extrema in ``log(1+x)`` preserves their density
    while opening every missing lobe.  Repeatedly splitting only the widest
    gap leaves the rest of a high-order seed frozen in its lower-order
    geometry and can trap Newton on a deficient alternant.
    """

    locations = [location for location, _ in extrema]
    if len(locations) >= expected or len(locations) < 2:
        return locations[:expected]
    transformed = [mp.log1p(value) for value in locations]
    old_count = len(transformed)
    redistributed: List[mp.mpf] = []
    for index in range(expected):
        position = (
            mp.mpf(index)
            * (old_count - 1)
            / (expected - 1)
        )
        left_index = min(
            int(mp.floor(position)),
            old_count - 2,
        )
        fraction = position - left_index
        transformed_value = (
            (1 - fraction) * transformed[left_index]
            + fraction * transformed[left_index + 1]
        )
        redistributed.append(
            mp.expm1(transformed_value),
        )
    redistributed[0] = locations[0]
    redistributed[-1] = locations[-1]
    return redistributed


def _split_local_reference_gap(
    extrema: Sequence[Tuple[mp.mpf, mp.mpf]],
    expected: int,
) -> List[mp.mpf]:
    """Open one missing node pair inside the widest residual lobe."""

    locations = [location for location, _ in extrema]
    while len(locations) < expected and len(locations) >= 2:
        transformed = [
            mp.log1p(value)
            for value in locations
        ]
        gap_index = max(
            range(len(locations) - 1),
            key=lambda index: (
                transformed[index + 1]
                - transformed[index]
            ),
        )
        left = transformed[gap_index]
        right = transformed[gap_index + 1]
        deficit = expected - len(locations)
        inserted = (
            [
                mp.expm1((2 * left + right) / 3),
                mp.expm1((left + 2 * right) / 3),
            ]
            if deficit >= 2
            else [mp.expm1((left + right) / 2)]
        )
        locations[
            gap_index + 1 : gap_index + 1
        ] = inserted
    return locations


def _balance_bosonic_boundary_weight(
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
    x_max: mp.mpf,
    expected: int,
) -> List[mp.mpf]:
    """Restore the boundary lobe omitted by the Stieltjes bootstrap.

    The derivative-balanced construction determines the positive-frequency
    poles very accurately, but starts the zero-pole weight at its infinite
    Matsubara value, one.  That makes the IA1 residual vanish identically at
    ``x=0`` and leaves only ``2*n - 1`` nonzero extrema.  Since every positive
    frequency basis function vanishes at the origin,

    ``residual(0) = (1 - weight[0]) / 4``.

    Match this boundary residual to the largest existing lobe, with the sign
    opposite the first interior extremum.  The nonlinear Remez solve remains
    free to adjust the weight and equalize all lobes.
    """

    adjusted = list(weights)
    extrema = _all_extrema(
        IA1_BOSONIC_FREQUENCY,
        nodes,
        adjusted,
        x_max,
        expected,
        multiplier=2,
        root_digits=min(
            60,
            max(50, mp.mp.dps // 2),
        ),
    )
    interior = [
        (location, value)
        for location, value in extrema
        if location != 0 and value != 0
    ]
    if not interior:
        return adjusted
    first_location, first_value = interior[0]
    first_sign = 1 if first_value > 0 else -1
    _, terms, _, _, _ = _target_and_terms(
        IA1_BOSONIC_FREQUENCY,
        first_location,
        nodes,
    )
    # If delta is the zero-node weight correction, the boundary residual is
    # -delta/4 and the first interior residual changes by -delta*terms[0].
    # Equalizing those two fixed-location values gives the expression below;
    # unlike using the global seed error, it cannot over-correct and reverse
    # the first lobe.
    boundary_error = abs(first_value) / (
        1 + 4 * terms[0]
    )
    adjusted[0] = (
        1 + 4 * first_sign * boundary_error
    )
    if adjusted[0] <= 0:
        return list(weights)
    return adjusted


def _bosonic_zero_weight_alternating_start(
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
    references: Sequence[mp.mpf],
) -> Optional[
    Tuple[
        List[mp.mpf],
        mp.mpf,
    ]
]:
    """Choose the zero-node weight that alternates supplied references.

    With every positive-frequency pole and weight fixed, the residual is
    affine in the zero-frequency weight.  Each requested residual sign
    therefore imposes one strict upper or lower bound on that weight.  Test
    the two possible global orientations, intersect those one-dimensional
    bounds, and choose the midpoint with the largest normalized sign margin.
    """

    if (
        not nodes
        or nodes[0] != 0
        or len(nodes) != len(weights)
        or len(references) < 2
    ):
        return None
    current_weight = mp.mpf(weights[0])
    candidates = []
    for orientation in (1, -1):
        lower = mp.mpf('0')
        upper = mp.inf
        valid = True
        for index, location in enumerate(
            references,
        ):
            residual = _residual(
                IA1_BOSONIC_FREQUENCY,
                location,
                nodes,
                weights,
            )
            (
                _,
                terms,
                _,
                _,
                _,
            ) = _target_and_terms(
                IA1_BOSONIC_FREQUENCY,
                location,
                nodes,
            )
            coefficient = terms[0]
            if (
                not mp.isfinite(coefficient)
                or coefficient <= 0
            ):
                valid = False
                break
            zero = (
                residual
                + current_weight * coefficient
            ) / coefficient
            desired_sign = (
                orientation
                if index % 2 == 0
                else -orientation
            )
            if desired_sign > 0:
                upper = min(upper, zero)
            else:
                lower = max(lower, zero)
        if (
            not valid
            or not mp.isfinite(upper)
            or upper <= lower
            or upper <= 0
        ):
            continue
        lower = max(lower, mp.mpf('0'))
        candidate_weight = (
            lower + (upper - lower) / 2
        )
        if candidate_weight <= 0:
            continue
        candidate_weights = list(weights)
        candidate_weights[0] = candidate_weight
        residuals = [
            _residual(
                IA1_BOSONIC_FREQUENCY,
                location,
                nodes,
                candidate_weights,
            )
            for location in references
        ]
        desired_signs = [
            (
                orientation
                if index % 2 == 0
                else -orientation
            )
            for index in range(len(references))
        ]
        if any(
            residual == 0
            or mp.sign(residual) != sign
            for residual, sign in zip(
                residuals,
                desired_signs,
            )
        ):
            continue
        largest = max(
            abs(value)
            for value in residuals
        )
        if largest <= 0:
            continue
        normalized_margin = min(
            abs(value)
            for value in residuals
        ) / largest
        candidates.append(
            (
                normalized_margin,
                candidate_weights,
            )
        )
    if not candidates:
        return None
    normalized_margin, candidate_weights = max(
        candidates,
        key=lambda item: item[0],
    )
    return candidate_weights, normalized_margin


def _bosonic_balanced_bifurcation_starts(
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
    x_max: mp.mpf,
    lower_error: mp.mpf,
    expected: int,
) -> Tuple[
    List[
        Tuple[
            List[mp.mpf],
            List[mp.mpf],
            str,
            Optional[List[mp.mpf]],
        ]
    ],
    int,
]:
    """Open a collapsed Stieltjes lobe with a local parameter perturbation.

    The missing lobe is usually associated with the outer pole, so those two
    perturbations remain first.  At a short cutoff, however, the collapsed
    double-pole pair can occur around any interior pole.  Searching every
    positive node and weight is deterministic and is only reached when the
    cheaper outer-pole probes fail.
    """

    seed_root_digits = min(
        60,
        max(50, mp.mp.dps // 2),
    )

    def tangent_probes() -> List[
        Tuple[
            mp.mpf,
            str,
            int,
            mp.mpf,
        ]
    ]:
        """Rank perturbations that turn a tangent derivative zero into roots.

        A collapsed residual lobe appears on a mesh as a same-sign local
        minimum of ``abs(residual_derivative)``.  At such a point the
        first-order parameter sensitivity predicts the relative node or
        weight perturbation that changes the derivative's sign.  Trying those
        predictions first avoids a costly Cartesian scan over every pole and
        many unrelated decimal exponents.
        """

        mesh = [
            mp.mpf(str(value))
            for value in _mesh_points(
                x_max,
                expected,
                multiplier=2,
            )
        ]
        derivatives = [
            _residual_derivative(
                IA1_BOSONIC_FREQUENCY,
                value,
                nodes,
                weights,
            )
            for value in mesh
        ]
        valleys = []
        for index in range(1, len(mesh) - 1):
            left = derivatives[index - 1]
            center = derivatives[index]
            right = derivatives[index + 1]
            if (
                center == 0
                or left == 0
                or right == 0
                or mp.sign(left) != mp.sign(right)
                or abs(center) > abs(left)
                or abs(center) > abs(right)
            ):
                continue
            valleys.append(
                (
                    abs(center)
                    / max(abs(left), abs(right)),
                    index,
                )
            )
        valleys.sort()

        locations: List[mp.mpf] = []
        golden_ratio = (mp.sqrt(5) - 1) / 2
        for _, index in valleys[:12]:
            left = mesh[index - 1]
            right = mesh[index + 1]
            interior_left = (
                right
                - golden_ratio * (right - left)
            )
            interior_right = (
                left
                + golden_ratio * (right - left)
            )
            value_left = abs(
                _residual_derivative(
                    IA1_BOSONIC_FREQUENCY,
                    interior_left,
                    nodes,
                    weights,
                )
            )
            value_right = abs(
                _residual_derivative(
                    IA1_BOSONIC_FREQUENCY,
                    interior_right,
                    nodes,
                    weights,
                )
            )
            for _ in range(60):
                if value_left < value_right:
                    right = interior_right
                    interior_right = interior_left
                    value_right = value_left
                    interior_left = (
                        right
                        - golden_ratio * (right - left)
                    )
                    value_left = abs(
                        _residual_derivative(
                            IA1_BOSONIC_FREQUENCY,
                            interior_left,
                            nodes,
                            weights,
                        )
                    )
                else:
                    left = interior_left
                    interior_left = interior_right
                    value_left = value_right
                    interior_right = (
                        left
                        + golden_ratio * (right - left)
                    )
                    value_right = abs(
                        _residual_derivative(
                            IA1_BOSONIC_FREQUENCY,
                            interior_right,
                            nodes,
                            weights,
                        )
                    )
            locations.append(
                (
                    interior_left
                    if value_left < value_right
                    else interior_right
                )
            )

        probes: List[
            Tuple[
                mp.mpf,
                str,
                int,
                mp.mpf,
            ]
        ] = []
        minimum_perturbation = mp.power(
            10,
            -mp.mp.dps + 20,
        )
        for location in locations:
            derivative = _residual_derivative(
                IA1_BOSONIC_FREQUENCY,
                location,
                nodes,
                weights,
            )
            if derivative == 0:
                continue
            (
                _,
                _,
                _,
                _,
                term_derivatives,
            ) = _target_and_terms(
                IA1_BOSONIC_FREQUENCY,
                location,
                nodes,
            )
            for index, (
                weight,
                term_derivative,
            ) in enumerate(
                zip(weights, term_derivatives),
            ):
                sensitivity = (
                    -weight * term_derivative
                )
                if sensitivity == 0:
                    continue
                perturbation = (
                    -derivative / sensitivity
                )
                if (
                    minimum_perturbation
                    <= abs(perturbation)
                    <= mp.mpf('0.25')
                ):
                    probes.append(
                        (
                            abs(perturbation),
                            'weight',
                            index,
                            perturbation,
                        )
                    )

            exp_neg = mp.exp(-location)
            denominator = 1 + exp_neg
            tanh_half = (
                -mp.expm1(-location)
                / denominator
            )
            sech_sq_half = (
                4 * exp_neg
                / denominator**2
            )
            numerator = location * tanh_half
            numerator_derivative = (
                tanh_half
                + location * sech_sq_half / 2
            )
            for index in range(1, len(nodes)):
                node = nodes[index]
                basis_denominator = (
                    location**2 + node**2
                )
                cross_derivative = (
                    -8
                    * node
                    * numerator
                    * numerator_derivative
                    / basis_denominator**3
                    + 24
                    * location
                    * node
                    * numerator**2
                    / basis_denominator**4
                )
                sensitivity = (
                    -weights[index]
                    * node
                    * cross_derivative
                )
                if sensitivity == 0:
                    continue
                perturbation = (
                    -derivative / sensitivity
                )
                if (
                    minimum_perturbation
                    <= abs(perturbation)
                    <= mp.mpf('0.25')
                ):
                    probes.append(
                        (
                            abs(perturbation),
                            'node',
                            index,
                            perturbation,
                        )
                    )

        probes.sort(
            key=lambda item: (
                item[0],
                item[1] != 'node',
                -item[2],
            )
        )
        unique_probes = []
        seen_parameters = set()
        for probe in probes:
            parameter = (probe[1], probe[2])
            if parameter in seen_parameters:
                continue
            seen_parameters.add(parameter)
            unique_probes.append(probe)
            if len(unique_probes) >= 24:
                break
        return unique_probes

    lower_error_exponent = max(
        6,
        int(mp.floor(-mp.log10(lower_error))),
    )
    exponent_candidates = [
        *range(
            max(6, lower_error_exponent - 6),
            min(
                mp.mp.dps - 10,
                lower_error_exponent + 10,
            ),
        ),
        *range(6, 17),
    ]
    exponents = tuple(
        exponent
        for index, exponent in enumerate(
            exponent_candidates,
        )
        if exponent_candidates.index(exponent) == index
    )
    outer_index = len(nodes) - 1
    parameters = [
        ('node', outer_index),
        ('weight', outer_index),
        *[
            ('node', index)
            for index in range(
                outer_index - 1,
                0,
                -1,
            )
        ],
        *[
            ('weight', index)
            for index in range(
                outer_index - 1,
                -1,
                -1,
            )
        ],
    ]

    def linearized_topology_probes() -> List[
        Tuple[
            int,
            str,
            int,
            mp.mpf,
        ]
    ]:
        """Rank perturbations by derivative topology and residual signs."""

        mesh = [
            mp.mpf(str(value))
            for value in _mesh_points(
                x_max,
                expected,
                multiplier=1,
            )
        ]
        base_residuals = []
        base_derivatives = []
        term_rows = []
        node_derivative_rows = []
        term_derivative_rows = []
        for location in mesh:
            (
                target,
                terms,
                node_derivatives,
                target_derivative,
                term_derivatives,
            ) = _target_and_terms(
                IA1_BOSONIC_FREQUENCY,
                location,
                nodes,
            )
            term_rows.append(terms)
            node_derivative_rows.append(
                node_derivatives
            )
            term_derivative_rows.append(
                term_derivatives
            )
            base_residuals.append(
                target
                - mp.fsum(
                    weight * term
                    for weight, term in zip(
                        weights,
                        terms,
                    )
                )
            )
            base_derivatives.append(
                target_derivative
                - mp.fsum(
                    weight * derivative
                    for weight, derivative in zip(
                        weights,
                        term_derivatives,
                    )
                )
            )

        def topology_score(
            derivative_sensitivity: Sequence[
                mp.mpf
            ],
            residual_sensitivity: Sequence[
                mp.mpf
            ],
            perturbation: mp.mpf,
        ) -> Tuple[int, int]:
            candidate_derivatives = [
                base + perturbation * change
                for base, change in zip(
                    base_derivatives,
                    derivative_sensitivity,
                )
            ]
            candidate_residuals = [
                base + perturbation * change
                for base, change in zip(
                    base_residuals,
                    residual_sensitivity,
                )
            ]
            extrema_values = [
                candidate_residuals[0]
            ]
            previous_root_index = -2
            for index in range(
                len(candidate_derivatives) - 1
            ):
                left = candidate_derivatives[index]
                right = candidate_derivatives[
                    index + 1
                ]
                if left == 0:
                    root_index = index
                    fraction = mp.mpf('0')
                elif right == 0:
                    root_index = index + 1
                    fraction = mp.mpf('1')
                elif mp.sign(left) != mp.sign(right):
                    root_index = index
                    fraction = abs(left) / (
                        abs(left) + abs(right)
                    )
                else:
                    continue
                if (
                    root_index == 0
                    or root_index
                    == len(candidate_derivatives) - 1
                    or root_index == previous_root_index
                ):
                    continue
                previous_root_index = root_index
                extrema_values.append(
                    (
                        1 - fraction
                    )
                    * candidate_residuals[index]
                    + fraction
                    * candidate_residuals[
                        index + 1
                    ]
                )
            extrema_values.append(
                candidate_residuals[-1]
            )
            largest = max(
                abs(value)
                for value in extrema_values
            )
            if largest == 0:
                return 0, len(extrema_values)
            floor = largest * mp.power(
                10,
                -min(
                    40,
                    max(12, mp.mp.dps // 2),
                ),
            )
            alternating_count = 0
            previous_sign = 0
            for value in extrema_values:
                if abs(value) <= floor:
                    continue
                sign = 1 if value > 0 else -1
                if sign != previous_sign:
                    alternating_count += 1
                    previous_sign = sign
            return alternating_count, len(
                extrema_values
            )

        ranked = []
        for parameter_kind, parameter_index in parameters:
            if parameter_kind == 'weight':
                derivative_sensitivity = [
                    -weights[parameter_index]
                    * row[parameter_index]
                    for row in term_derivative_rows
                ]
                residual_sensitivity = [
                    -weights[parameter_index]
                    * row[parameter_index]
                    for row in term_rows
                ]
            else:
                node = nodes[parameter_index]
                weight = weights[parameter_index]
                derivative_sensitivity = []
                for location in mesh:
                    if location == 0:
                        derivative_sensitivity.append(
                            mp.mpf('0')
                        )
                        continue
                    exp_neg = mp.exp(-location)
                    denominator = 1 + exp_neg
                    tanh_half = (
                        -mp.expm1(-location)
                        / denominator
                    )
                    sech_sq_half = (
                        4 * exp_neg
                        / denominator**2
                    )
                    numerator = (
                        location * tanh_half
                    )
                    numerator_derivative = (
                        tanh_half
                        + location
                        * sech_sq_half
                        / 2
                    )
                    basis_denominator = (
                        location**2 + node**2
                    )
                    cross_derivative = (
                        -8
                        * node
                        * numerator
                        * numerator_derivative
                        / basis_denominator**3
                        + 24
                        * location
                        * node
                        * numerator**2
                        / basis_denominator**4
                    )
                    derivative_sensitivity.append(
                        -weight
                        * node
                        * cross_derivative
                    )
                residual_sensitivity = [
                    -weight
                    * node
                    * row[parameter_index]
                    for row in node_derivative_rows
                ]
            for exponent in exponents:
                epsilon = mp.power(10, -exponent)
                for direction in (-1, 1):
                    perturbation = direction * epsilon
                    (
                        alternating_count,
                        extrema_count,
                    ) = topology_score(
                        derivative_sensitivity,
                        residual_sensitivity,
                        perturbation,
                    )
                    ranked.append(
                        (
                            alternating_count,
                            extrema_count,
                            parameter_kind,
                            parameter_index,
                            perturbation,
                        )
                    )
        ranked.sort(
            key=lambda item: (
                -item[0],
                -item[1],
                abs(
                    mp.log10(abs(item[4]))
                    + lower_error_exponent
                ),
                item[2] != 'node',
                -item[3],
            )
        )
        result = []
        seen = set()
        for item in ranked:
            key = (
                item[2],
                item[3],
                item[4],
            )
            if key in seen:
                continue
            seen.add(key)
            result.append(
                (
                    item[0],
                    item[2],
                    item[3],
                    item[4],
                )
            )
            if len(result) >= 32:
                break
        return result

    starts: List[
        Tuple[
            List[mp.mpf],
            List[mp.mpf],
            str,
            Optional[List[mp.mpf]],
        ]
    ] = []
    near_starts: List[
        Tuple[
            Tuple[int, int, mp.mpf],
            Tuple[
                List[mp.mpf],
                List[mp.mpf],
                str,
                Optional[List[mp.mpf]],
            ],
        ]
    ] = []
    reference_starts: List[
        Tuple[
            mp.mpf,
            Tuple[
                List[mp.mpf],
                List[mp.mpf],
                str,
                Optional[List[mp.mpf]],
            ],
        ]
    ] = []
    boundary_sign_fallback: Optional[
        Tuple[
            List[mp.mpf],
            List[mp.mpf],
            str,
            Optional[List[mp.mpf]],
        ]
    ] = None
    exhaustive_setting = os.environ.get(
        'FCDMFT_MINIMAX_EXHAUSTIVE_BOSONIC_BIFURCATION',
    )
    exhaustive_search = (
        exhaustive_setting is not None
        and exhaustive_setting.strip().lower()
        not in (
            '',
            '0',
            'false',
            'no',
        )
    )
    best_count = 0

    def retain_near_start(
        candidate_nodes: Sequence[mp.mpf],
        candidate_weights: Sequence[mp.mpf],
        extrema: Sequence[Tuple[mp.mpf, mp.mpf]],
        alternants: Sequence[Tuple[mp.mpf, mp.mpf]],
        name: str,
    ) -> None:
        """Keep a one-lobe-short perturbation for joint stationary recovery."""

        if len(alternants) < expected - 1:
            return
        window = _extrema_window(extrema, expected)
        references = (
            [location for location, _ in window]
            if len(window) == expected
            else _split_local_reference_gap(
                window,
                expected,
            )
        )
        if (
            len(references) != expected
            or any(
                right <= left
                for left, right in zip(
                    references,
                    references[1:],
                )
            )
        ):
            return
        inserted_indices = [
            index
            for index, location in enumerate(
                references,
            )
            if not any(
                location == extremum_location
                for extremum_location, _ in extrema
            )
        ]
        if (
            os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS',
            )
            and inserted_indices
        ):
            insertion_items = []
            for index in inserted_indices:
                location = references[index]
                value = _residual(
                    IA1_BOSONIC_FREQUENCY,
                    location,
                    candidate_nodes,
                    candidate_weights,
                )
                derivative = _residual_derivative(
                    IA1_BOSONIC_FREQUENCY,
                    location,
                    candidate_nodes,
                    candidate_weights,
                )
                insertion_items.append(
                    f'{index}@'
                    f'{_mp_string(location, 8)}:'
                    f'r={_mp_string(value, 6)}:'
                    f'dr={_mp_string(derivative, 6)}'
                )
            insertion_preview = ', '.join(
                insertion_items,
            )
            print(
                '[minimax] bosonic near-complete '
                f'start={name} '
                f'inserted references [{insertion_preview}]',
                flush=True,
            )
        zero_weight_start = (
            _bosonic_zero_weight_alternating_start(
                candidate_nodes,
                candidate_weights,
                references,
            )
        )
        if zero_weight_start is not None:
            (
                alternating_weights,
                normalized_margin,
            ) = zero_weight_start
            reference_starts.append(
                (
                    normalized_margin,
                    (
                        list(candidate_nodes),
                        alternating_weights,
                        (
                            f'{name}:'
                            'zero-weight-alternating'
                        ),
                        references,
                    ),
                )
            )
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS',
            ):
                print(
                    '[minimax] bosonic zero-weight '
                    'alternating reference start '
                    f'margin={_mp_string(normalized_margin, 8)} '
                    f'w0={_mp_string(alternating_weights[0], 12)}',
                    flush=True,
                )
        minimum_lobe = min(
            (
                abs(value)
                for _, value in alternants
            ),
            default=mp.mpf('0'),
        )
        near_starts.append(
            (
                (
                    len(alternants),
                    len(extrema),
                    minimum_lobe,
                ),
                (
                    list(candidate_nodes),
                    list(candidate_weights),
                    name,
                    references,
                ),
            )
        )

    # The boundary-balanced Stieltjes seed is normally already only one
    # alternant short.  Test that seed before the much more expensive mirror
    # and tangent scans: changing only the zero-pole weight can often impose
    # the missing alternating sign pattern on a split reference immediately.
    # The nonlinear stationary solve still has to create the artificial
    # extremum and the final certificate remains unchanged.
    balanced_extrema = _all_extrema(
        IA1_BOSONIC_FREQUENCY,
        nodes,
        weights,
        x_max,
        expected,
        multiplier=2,
        root_digits=seed_root_digits,
    )
    balanced_alternants = _alternating_candidates(
        balanced_extrema,
        expected,
    )
    best_count = max(
        best_count,
        len(balanced_alternants),
    )
    if len(balanced_alternants) == expected:
        return [
            (
                list(nodes),
                list(weights),
                'derivative-balanced-split',
                [
                    location
                    for location, _ in balanced_alternants
                ],
            )
        ], best_count
    retain_near_start(
        nodes,
        weights,
        balanced_extrema,
        balanced_alternants,
        'derivative-balanced-near',
    )
    if reference_starts and not exhaustive_search:
        reference_starts.sort(
            key=lambda item: item[0],
            reverse=True,
        )
        retained_references = [
            start
            for _, start in reference_starts[:2]
        ]
        if os.environ.get(
            'FCDMFT_MINIMAX_PROGRESS',
        ):
            print(
                '[minimax] bosonic retained '
                f'{len(retained_references)} '
                'baseline zero-weight alternating '
                'reference starts',
                flush=True,
            )
        return retained_references, best_count
    boundary_sign_start = (
        near_starts[0][1]
        if near_starts
        else None
    )
    if (
        boundary_sign_start is not None
        and not os.environ.get(
            'FCDMFT_MINIMAX_DISABLE_BOSONIC_BOUNDARY_SIGN_HOMOTOPY',
        )
    ):
        boundary_references = boundary_sign_start[3]
        assert boundary_references is not None
        boundary_residuals = [
            _residual(
                IA1_BOSONIC_FREQUENCY,
                location,
                boundary_sign_start[0],
                boundary_sign_start[1],
            )
            for location in boundary_references
        ]
        canonical_signs = [
            1 if index % 2 == 0 else -1
            for index in range(expected)
        ]
        orientation = (
            1
            if (
                boundary_residuals[1]
                * canonical_signs[1]
                > 0
            )
            else -1
        )
        aligned = [
            orientation * sign * residual
            for sign, residual in zip(
                canonical_signs,
                boundary_residuals,
            )
        ]
        if (
            aligned[0] < 0
            and all(value > 0 for value in aligned[1:])
        ):
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS',
            ):
                print(
                    '[minimax] bosonic retained baseline '
                    'boundary-sign homotopy start'
                    + (
                        '; continuing exhaustive '
                        'bifurcation search'
                        if exhaustive_search
                        else ''
                    ),
                    flush=True,
                )
            if not exhaustive_search:
                return [boundary_sign_start], best_count
            boundary_sign_fallback = (
                boundary_sign_start
            )
    # A baseline reference that cannot be made alternating by the analytic
    # zero-weight solve should not suppress the perturbation search.  Retain
    # near-complete fallbacks only after an actual topology perturbation.
    near_starts.clear()

    # The Stieltjes seed has an exact zero-frequency weight of one, hence a
    # zero residual at the origin.  ``_balance_bosonic_boundary_weight`` opens
    # the ordinary boundary lobe by moving that weight to the side opposite
    # the first interior extremum.  At an order bifurcation the missing
    # stationary point can instead be born at x=0: the origin and first
    # interior residual must initially have the same sign, with a new lobe
    # opening between them.  Reflecting only w0 across its exact value one
    # preserves the magnitude of the boundary perturbation while selecting
    # that complementary topology.
    boundary_delta = weights[0] - 1
    boundary_candidates = []
    if boundary_delta != 0:
        for mirror_scale in (
            mp.mpf('1'),
            mp.mpf('0.75'),
            mp.mpf('0.5'),
            mp.mpf('0.375'),
            mp.mpf('0.25'),
            mp.mpf('0.125'),
            mp.mpf('0.0625'),
            mp.mpf('0.03125'),
            mp.mpf('0.015625'),
            mp.mpf('0.0078125'),
            mp.mpf('0.00390625'),
        ):
            mirrored_weights = list(weights)
            mirrored_weights[0] = (
                1 - mirror_scale * boundary_delta
            )
            if mirrored_weights[0] <= 0:
                continue
            mirror_tag = (
                'boundary-mirror-'
                if mirror_scale == 1
                else (
                    'boundary-mirror-'
                    f'{_mp_string(mirror_scale, 5)}-'
                )
            )
            mirrored_extrema = _all_extrema(
                IA1_BOSONIC_FREQUENCY,
                nodes,
                mirrored_weights,
                x_max,
                expected,
                multiplier=2,
                root_digits=seed_root_digits,
            )
            mirrored_alternants = (
                _alternating_candidates(
                    mirrored_extrema,
                    expected,
                )
            )
            best_count = max(
                best_count,
                len(mirrored_alternants),
            )
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS',
            ):
                same_sign_pairs = [
                    index
                    for index, (
                        left,
                        right,
                    ) in enumerate(
                        zip(
                            mirrored_extrema,
                            mirrored_extrema[1:],
                        )
                    )
                    if (
                        left[1] != 0
                        and right[1] != 0
                        and mp.sign(left[1])
                        == mp.sign(right[1])
                    )
                ]
                print(
                    '[minimax] bosonic boundary-mirror '
                    f'scale={_mp_string(mirror_scale, 6)} '
                    f'extrema={len(mirrored_extrema)} '
                    'alternating='
                    f'{len(mirrored_alternants)}/'
                    f'{expected} same-sign-pairs='
                    + ','.join(
                        str(index)
                        for index in same_sign_pairs
                    ),
                    flush=True,
                )
            if len(mirrored_alternants) == expected:
                return [
                    (
                        list(nodes),
                        mirrored_weights,
                        (
                            'derivative-'
                            f'{mirror_tag}split'
                        ),
                        [
                            location
                            for location, _ in (
                                mirrored_alternants
                            )
                        ],
                    )
                ], best_count
            retain_near_start(
                nodes,
                mirrored_weights,
                mirrored_extrema,
                mirrored_alternants,
                (
                    'derivative-'
                    f'{mirror_tag}near'
                ),
            )
            minimum_lobe = min(
                (
                    abs(value)
                    for _, value in (
                        mirrored_alternants
                    )
                ),
                default=mp.mpf('0'),
            )
            boundary_candidates.append(
                (
                    (
                        len(mirrored_alternants),
                        len(mirrored_extrema),
                        minimum_lobe,
                    ),
                    mirror_tag,
                    mirrored_weights,
                )
            )
    smallest_mirror_candidate = (
        boundary_candidates[-1]
        if boundary_candidates
        else None
    )
    boundary_candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )
    selected_boundary_candidates = (
        boundary_candidates[:1]
    )
    if (
        smallest_mirror_candidate is not None
        and smallest_mirror_candidate
        not in selected_boundary_candidates
    ):
        selected_boundary_candidates.append(
            smallest_mirror_candidate,
        )
    weight_baselines = [
        *[
            (tag, candidate_weights)
            for _, tag, candidate_weights in (
                selected_boundary_candidates
            )
        ],
        ('', list(weights)),
    ]

    linearized_probes = linearized_topology_probes()
    if (
        os.environ.get('FCDMFT_MINIMAX_PROGRESS')
        and linearized_probes
    ):
        print(
            '[minimax] bosonic linearized '
            'bifurcation best='
            f'{linearized_probes[0][0]}/{expected}',
            flush=True,
        )
    # The linearized screen locates the parameter direction and the onset of
    # a pair of derivative roots.  At that onset the new extremum can still
    # have the same residual sign as its neighbour, so testing only the
    # predicted amplitude leaves the alternating count one short.  Continue
    # a short distance along the same one-dimensional direction.  This is
    # still far cheaper than the Cartesian decimal-exponent scan below and
    # turns the derivative-topology prediction into an actual residual-lobe
    # test.
    amplitude_scale_setting = os.environ.get(
        'FCDMFT_MINIMAX_BOSONIC_BIFURCATION_SCALES',
    )
    linearized_amplitude_scales = (
        tuple(
            mp.mpf(value.strip())
            for value in amplitude_scale_setting.split(',')
            if value.strip()
        )
        if amplitude_scale_setting is not None
        else (
            mp.mpf('0.5'),
            mp.mpf('1'),
            mp.mpf('2'),
            mp.mpf('4'),
            mp.mpf('8'),
            mp.mpf('16'),
            mp.mpf('32'),
            mp.mpf('64'),
            mp.mpf('128'),
            mp.mpf('256'),
            mp.mpf('512'),
            mp.mpf('1024'),
            mp.mpf('2048'),
        )
    )
    if (
        not linearized_amplitude_scales
        or any(
            not mp.isfinite(value)
            or value <= 0
            for value in (
                linearized_amplitude_scales
            )
        )
        or any(
            right <= left
            for left, right in zip(
                linearized_amplitude_scales,
                linearized_amplitude_scales[1:],
            )
        )
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_BOSONIC_BIFURCATION_SCALES must be '
            'a strictly increasing comma-separated list of positive '
            'values',
        )
    for probe_index, (
        predicted_count,
        parameter_kind,
        parameter_index,
        predicted_perturbation,
    ) in enumerate(linearized_probes):
        if (
            predicted_count < expected - 1
            or (
                predicted_count < expected
                and probe_index >= 8
            )
        ):
            break
        probe_best_count = 0
        for amplitude_scale in (
            linearized_amplitude_scales
        ):
            perturbation = (
                amplitude_scale
                * predicted_perturbation
            )
            if abs(perturbation) > mp.mpf('0.25'):
                continue
            factor = 1 + perturbation
            if factor <= 0:
                continue
            for (
                boundary_tag,
                baseline_weights,
            ) in weight_baselines:
                perturbed_nodes = list(nodes)
                perturbed_weights = list(
                    baseline_weights,
                )
                if parameter_kind == 'node':
                    perturbed_nodes[
                        parameter_index
                    ] *= factor
                    if (
                        perturbed_nodes[
                            parameter_index
                        ]
                        <= perturbed_nodes[
                            parameter_index - 1
                        ]
                        or (
                            parameter_index
                            < len(nodes) - 1
                            and perturbed_nodes[
                                parameter_index
                            ]
                            >= perturbed_nodes[
                                parameter_index + 1
                            ]
                        )
                    ):
                        continue
                else:
                    perturbed_weights[
                        parameter_index
                    ] *= factor
                screening_extrema = _all_extrema(
                    IA1_BOSONIC_FREQUENCY,
                    perturbed_nodes,
                    perturbed_weights,
                    x_max,
                    expected,
                    multiplier=1,
                    root_digits=seed_root_digits,
                )
                screening_alternants = (
                    _alternating_candidates(
                        screening_extrema,
                        expected,
                    )
                )
                probe_best_count = max(
                    probe_best_count,
                    len(screening_alternants),
                )
                best_count = max(
                    best_count,
                    len(screening_alternants),
                )
                if (
                    len(screening_alternants)
                    != expected
                ):
                    if (
                        len(screening_alternants)
                        >= expected - 1
                    ):
                        perturbed_extrema = (
                            _all_extrema(
                                IA1_BOSONIC_FREQUENCY,
                                perturbed_nodes,
                                perturbed_weights,
                                x_max,
                                expected,
                                multiplier=2,
                                root_digits=(
                                    seed_root_digits
                                ),
                            )
                        )
                        perturbed_alternants = (
                            _alternating_candidates(
                                perturbed_extrema,
                                expected,
                            )
                        )
                        best_count = max(
                            best_count,
                            len(
                                perturbed_alternants
                            ),
                        )
                        retain_near_start(
                            perturbed_nodes,
                            perturbed_weights,
                            perturbed_extrema,
                            perturbed_alternants,
                            (
                                'derivative-'
                                f'{boundary_tag}'
                                'linearized-near-'
                                f'{parameter_kind}-'
                                f'{parameter_index}-'
                                f'{_mp_string(perturbation, 6)}'
                            ),
                        )
                    continue
                perturbed_extrema = _all_extrema(
                    IA1_BOSONIC_FREQUENCY,
                    perturbed_nodes,
                    perturbed_weights,
                    x_max,
                    expected,
                    multiplier=2,
                    root_digits=seed_root_digits,
                )
                perturbed_alternants = (
                    _alternating_candidates(
                        perturbed_extrema,
                        expected,
                    )
                )
                probe_best_count = max(
                    probe_best_count,
                    len(perturbed_alternants),
                )
                best_count = max(
                    best_count,
                    len(perturbed_alternants),
                )
                if (
                    len(perturbed_alternants)
                    != expected
                ):
                    continue
                parameter_tag = (
                    ''
                    if parameter_index
                    == len(nodes) - 1
                    else f'-{parameter_index}'
                )
                starts.append(
                    (
                        perturbed_nodes,
                        perturbed_weights,
                        (
                            'derivative-'
                            f'{boundary_tag}'
                            'linearized-'
                            f'{parameter_kind}'
                            f'{parameter_tag}-split-'
                            f'{_mp_string(perturbation, 6)}'
                        ),
                        [
                            location
                            for location, _ in (
                                perturbed_alternants
                            )
                        ],
                    ),
                )
                if len(starts) >= 2:
                    return starts, best_count
        if os.environ.get(
            'FCDMFT_MINIMAX_PROGRESS'
        ):
            print(
                '[minimax] bosonic linearized '
                f'probe={probe_index + 1}/'
                f'{len(linearized_probes)} '
                f'actual={probe_best_count}/{expected} '
                f'accepted={len(starts)}',
                flush=True,
            )
        if (
            reference_starts
            and not starts
            and not exhaustive_search
        ):
            reference_starts.sort(
                key=lambda item: item[0],
                reverse=True,
            )
            retained_references = [
                start
                for _, start in (
                    reference_starts[:2]
                )
            ]
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS',
            ):
                print(
                    '[minimax] bosonic retained '
                    f'{len(retained_references)} '
                    'zero-weight alternating '
                    'reference starts',
                    flush=True,
                )
            return (
                retained_references,
                best_count,
            )
        if (
            near_starts
            and not starts
            and not exhaustive_search
        ):
            # One complete amplitude scan along the best linearized
            # direction is enough to identify a one-lobe-short basin.  The
            # joint stationary solve can open its supplied missing reference;
            # scanning seven weaker directions first only repeats expensive
            # high-precision extrema audits.
            near_starts.sort(
                key=lambda item: item[0],
                reverse=True,
            )
            retained = [
                start
                for _, start in near_starts[:2]
            ]
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS'
            ):
                print(
                    '[minimax] bosonic retained '
                    f'{len(retained)} near-complete '
                    'linearized bifurcation starts',
                    flush=True,
                )
            return retained, best_count
    if reference_starts and not exhaustive_search:
        reference_starts.sort(
            key=lambda item: item[0],
            reverse=True,
        )
        retained_references = [
            start
            for _, start in reference_starts[:2]
        ]
        if os.environ.get(
            'FCDMFT_MINIMAX_PROGRESS',
        ):
            print(
                '[minimax] bosonic retained '
                f'{len(retained_references)} '
                'zero-weight alternating '
                'reference starts',
                flush=True,
            )
        return retained_references, best_count
    if near_starts and not exhaustive_search:
        near_starts.sort(
            key=lambda item: item[0],
            reverse=True,
        )
        retained = [
            start
            for _, start in near_starts[:2]
        ]
        if os.environ.get(
            'FCDMFT_MINIMAX_PROGRESS'
        ):
            print(
                '[minimax] bosonic retained '
                f'{len(retained)} near-complete '
                'linearized bifurcation starts',
                flush=True,
            )
        return retained, best_count
    for (
        _,
        parameter_kind,
        parameter_index,
        predicted_perturbation,
    ) in tangent_probes():
        for scale in (
            mp.mpf('1.25'),
            mp.mpf('2'),
            mp.mpf('4'),
        ):
            perturbation = (
                scale * predicted_perturbation
            )
            factor = 1 + perturbation
            perturbed_nodes = list(nodes)
            perturbed_weights = list(weights)
            if factor <= 0:
                continue
            if parameter_kind == 'node':
                perturbed_nodes[
                    parameter_index
                ] *= factor
                if (
                    perturbed_nodes[parameter_index]
                    <= perturbed_nodes[
                        parameter_index - 1
                    ]
                    or (
                        parameter_index
                        < len(nodes) - 1
                        and perturbed_nodes[
                            parameter_index
                        ]
                        >= perturbed_nodes[
                            parameter_index + 1
                        ]
                    )
                ):
                    continue
            else:
                perturbed_weights[
                    parameter_index
                ] *= factor
            screening_extrema = _all_extrema(
                IA1_BOSONIC_FREQUENCY,
                perturbed_nodes,
                perturbed_weights,
                x_max,
                expected,
                multiplier=1,
                root_digits=seed_root_digits,
            )
            screening_alternants = (
                _alternating_candidates(
                    screening_extrema,
                    expected,
                )
            )
            best_count = max(
                best_count,
                len(screening_alternants),
            )
            if len(screening_alternants) != expected:
                if (
                    len(screening_alternants)
                    >= expected - 1
                ):
                    perturbed_extrema = _all_extrema(
                        IA1_BOSONIC_FREQUENCY,
                        perturbed_nodes,
                        perturbed_weights,
                        x_max,
                        expected,
                        multiplier=2,
                        root_digits=seed_root_digits,
                    )
                    perturbed_alternants = (
                        _alternating_candidates(
                            perturbed_extrema,
                            expected,
                        )
                    )
                    best_count = max(
                        best_count,
                        len(perturbed_alternants),
                    )
                    retain_near_start(
                        perturbed_nodes,
                        perturbed_weights,
                        perturbed_extrema,
                        perturbed_alternants,
                        (
                            'derivative-tangent-near-'
                            f'{parameter_kind}-'
                            f'{parameter_index}-'
                            f'{_mp_string(perturbation, 6)}'
                        ),
                    )
                continue
            perturbed_extrema = _all_extrema(
                IA1_BOSONIC_FREQUENCY,
                perturbed_nodes,
                perturbed_weights,
                x_max,
                expected,
                multiplier=2,
                root_digits=seed_root_digits,
            )
            perturbed_alternants = (
                _alternating_candidates(
                    perturbed_extrema,
                    expected,
                )
            )
            best_count = max(
                best_count,
                len(perturbed_alternants),
            )
            if len(perturbed_alternants) != expected:
                continue
            parameter_tag = (
                ''
                if parameter_index == len(nodes) - 1
                else f'-{parameter_index}'
            )
            starts.append(
                (
                    perturbed_nodes,
                    perturbed_weights,
                    (
                        'derivative-tangent-'
                        f'{parameter_kind}'
                        f'{parameter_tag}-split-'
                        f'{_mp_string(perturbation, 6)}'
                    ),
                    [
                        location
                        for location, _ in (
                            perturbed_alternants
                        )
                    ],
                )
            )
            if len(starts) >= 2:
                return starts, best_count
    if starts:
        return starts, best_count
    if near_starts and not exhaustive_search:
        near_starts.sort(
            key=lambda item: item[0],
            reverse=True,
        )
        return [
            start
            for _, start in near_starts[:2]
        ], best_count
    for parameter_kind, parameter_index in parameters:
        for exponent in exponents:
            epsilon = mp.power(10, -exponent)
            for direction in (-1, 1):
                perturbed_nodes = list(nodes)
                perturbed_weights = list(weights)
                factor = 1 + direction * epsilon
                if parameter_kind == 'node':
                    perturbed_nodes[
                        parameter_index
                    ] *= factor
                    if (
                        perturbed_nodes[parameter_index]
                        <= perturbed_nodes[
                            parameter_index - 1
                        ]
                        or (
                            parameter_index < outer_index
                            and perturbed_nodes[
                                parameter_index
                            ]
                            >= perturbed_nodes[
                                parameter_index + 1
                            ]
                        )
                    ):
                        continue
                else:
                    perturbed_weights[
                        parameter_index
                    ] *= factor
                    if (
                        perturbed_weights[
                            parameter_index
                        ]
                        <= 0
                    ):
                        continue
                screening_extrema = _all_extrema(
                    IA1_BOSONIC_FREQUENCY,
                    perturbed_nodes,
                    perturbed_weights,
                    x_max,
                    expected,
                    multiplier=1,
                )
                screening_alternants = (
                    _alternating_candidates(
                        screening_extrema,
                        expected,
                    )
                )
                best_count = max(
                    best_count,
                    len(screening_alternants),
                )
                if (
                    len(screening_alternants)
                    == expected
                ):
                    # Confirm a cheap topology hit on the denser generation
                    # mesh before it becomes a nonlinear starting point.
                    perturbed_extrema = _all_extrema(
                        IA1_BOSONIC_FREQUENCY,
                        perturbed_nodes,
                        perturbed_weights,
                        x_max,
                        expected,
                        multiplier=2,
                    )
                    perturbed_alternants = (
                        _alternating_candidates(
                            perturbed_extrema,
                            expected,
                        )
                    )
                    best_count = max(
                        best_count,
                        len(perturbed_alternants),
                    )
                    if (
                        len(perturbed_alternants)
                        != expected
                    ):
                        continue
                    parameter_tag = (
                        ''
                        if parameter_index == outer_index
                        else f'-{parameter_index}'
                    )
                    starts.append(
                        (
                            perturbed_nodes,
                            perturbed_weights,
                            (
                                'derivative-balanced-'
                                f'{parameter_kind}'
                                f'{parameter_tag}-split-'
                                f'{direction:+d}e-{exponent}'
                            ),
                            [
                                location
                                for location, _ in (
                                    perturbed_alternants
                                )
                            ],
                        )
                    )
                    if len(starts) >= 2:
                        return starts, best_count
    if starts:
        return starts, best_count
    if reference_starts:
        reference_starts.sort(
            key=lambda item: item[0],
            reverse=True,
        )
        return [
            start
            for _, start in reference_starts[:2]
        ], best_count
    if near_starts:
        near_starts.sort(
            key=lambda item: item[0],
            reverse=True,
        )
        return [
            start
            for _, start in near_starts[:2]
        ], best_count
    if boundary_sign_fallback is not None:
        return [boundary_sign_fallback], best_count
    return [], best_count


def _remez_attempt(
    family: str,
    order: int,
    x_max: mp.mpf,
    nodes: Sequence[mp.mpf],
    initial_weights: Sequence[mp.mpf],
    reference_upper: mp.mpf,
    tolerance: mp.mpf,
    initial_references: Optional[Sequence[mp.mpf]] = None,
) -> Tuple[_Iterate, List[Tuple[mp.mpf, mp.mpf]], int]:
    expected = _expected_alternants(family, order)
    references = (
        list(initial_references)
        if initial_references is not None
        else _reference_points(family, order, reference_upper)
    )
    if len(references) != expected:
        raise _AttemptFailure(f'Initial reference count is {len(references)}; expected {expected}')
    signs = [1 if index % 2 == 0 else -1 for index in range(expected)]
    weights, error, signs = _linear_alternating_start(family, references, signs, nodes, initial_weights)
    iterate = _Iterate(
        nodes=list(nodes),
        weights=weights,
        error=error,
        references=references,
        signs=signs,
    )
    if initial_references is not None:
        # A continuation predictor or certified same-cutoff seed may already
        # solve the joint value/stationarity equations.  Replacing its
        # weights with the fixed-node linear alternation fit can be
        # catastrophic once the minimax lobes are far below the condition
        # number of that linear system.  Compare the complete nonlinear
        # residuals and retain the supplied weights when they are the better
        # stationary input.
        supplied_weights = list(initial_weights)
        supplied_residuals = [
            _residual(
                family,
                location,
                nodes,
                supplied_weights,
            )
            for location in references
        ]
        supplied_signs = [
            1 if index % 2 == 0 else -1
            for index in range(expected)
        ]
        supplied_error = mp.fsum(
            sign * value
            for sign, value in zip(
                supplied_signs,
                supplied_residuals,
            )
        ) / expected
        if supplied_error < 0:
            supplied_error = -supplied_error
            supplied_signs = [
                -sign
                for sign in supplied_signs
            ]

        def stationary_input_merit(
            candidate_weights: Sequence[mp.mpf],
            candidate_error: mp.mpf,
            candidate_signs: Sequence[int],
        ) -> mp.mpf:
            value_merit = max(
                abs(
                    _residual(
                        family,
                        location,
                        nodes,
                        candidate_weights,
                    )
                    - sign * candidate_error
                )
                for location, sign in zip(
                    references,
                    candidate_signs,
                )
            )
            derivative_merit = max(
                (
                    abs(
                        _residual_derivative(
                            family,
                            location,
                            nodes,
                            candidate_weights,
                        )
                    )
                    for location in references[1:-1]
                ),
                default=mp.mpf('0'),
            )
            return max(
                value_merit,
                derivative_merit,
            )

        supplied_merit = stationary_input_merit(
            supplied_weights,
            supplied_error,
            supplied_signs,
        )
        linear_merit = stationary_input_merit(
            iterate.weights,
            iterate.error,
            iterate.signs,
        )
        if (
            supplied_error > 0
            and _valid_parameters(
                family,
                nodes,
                supplied_weights,
                supplied_error,
            )
            and supplied_merit < linear_merit
        ):
            iterate = _Iterate(
                nodes=list(nodes),
                weights=supplied_weights,
                error=supplied_error,
                references=references,
                signs=supplied_signs,
            )
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS',
            ):
                print(
                    '[minimax] retained supplied '
                    'stationary weights merit='
                    f'{_mp_string(supplied_merit, 8)} '
                    'linear_merit='
                    f'{_mp_string(linear_merit, 8)}',
                    flush=True,
                )
    relative_tolerance = max(
        mp.sqrt(tolerance),
        mp.power(10, -min(25, max(12, mp.mp.dps // 3))),
    )
    precision_floor = mp.power(
        10,
        -mp.mp.dps + 15,
    )
    nonlinear_fraction = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_NONLINEAR_TOLERANCE_FRACTION',
            '1',
        )
    )
    if (
        not mp.isfinite(nonlinear_fraction)
        or nonlinear_fraction <= 0
        or nonlinear_fraction > 1
    ):
        raise ValueError(
            'FCDMFT_MINIMAX_NONLINEAR_TOLERANCE_FRACTION '
            'must satisfy 0 < value <= 1',
        )
    # ``tolerance`` is an absolute minimax-error tolerance.  Requiring the
    # nonlinear equations to be smaller by an additional factor proportional
    # to an already sub-tolerance quadrature error needlessly asks for tens of
    # extra digits at high order.  The default fraction of one therefore
    # preserves the public solver behavior.  A continuation driver may use a
    # smaller fraction to adapt nodes while retaining a deliberately looser
    # non-production checkpoint certificate.
    nonlinear_tolerance = max(
        precision_floor,
        tolerance * nonlinear_fraction,
    )
    acquisition_scale: Optional[mp.mpf] = None
    next_stage_digits = 4
    acquisition_alternants = 0
    acquisition_best = mp.inf
    acquisition_stalls = 0
    acquisition_count_stalls = 0
    equioscillation_best = mp.inf
    equioscillation_stalls = 0
    precision_limited_full_failures = 0
    full_alternant_available = False
    bootstrap_residuals = [
        _residual(
            family,
            location,
            iterate.nodes,
            iterate.weights,
        )
        for location in iterate.references
    ]
    bootstrap_scale = max(
        abs(value)
        for value in bootstrap_residuals
    )
    bootstrap_merit = max(
        abs(value - sign * iterate.error)
        for value, sign in zip(
            bootstrap_residuals,
            iterate.signs,
        )
    )
    if bootstrap_merit > nonlinear_tolerance:
        acquisition_scale = bootstrap_scale
        if bootstrap_merit > 0:
            next_stage_digits = max(
                next_stage_digits,
                int(
                    mp.ceil(
                        -mp.log10(bootstrap_merit),
                    )
                )
                + 1,
            )

    exchange_limit = int(
        os.environ.get(
            'FCDMFT_MINIMAX_EXCHANGE_ITERATIONS',
            str(
                max(
                    64,
                    4 * order + 8,
                )
                if family
                in (
                    IA1_TIME,
                    IA1_BOSONIC_FREQUENCY,
                )
                else max(
                    32,
                    2 * order + 8,
                )
            ),
        )
    )
    if exchange_limit < 1:
        raise ValueError(
            'FCDMFT_MINIMAX_EXCHANGE_ITERATIONS '
            'must be positive',
        )
    equioscillation_stall_limit = max(
        12,
        order,
    )
    fixed_reference_iterations = int(
        os.environ.get(
            'FCDMFT_MINIMAX_FIXED_NEWTON_ITERATIONS',
            (
                '100'
                if family
                in (
                    IA1_TIME,
                    IA1_BOSONIC_FREQUENCY,
                )
                else '25'
            ),
        )
    )
    if fixed_reference_iterations < 1:
        raise ValueError(
            'FCDMFT_MINIMAX_FIXED_NEWTON_ITERATIONS '
            'must be positive',
        )
    stationary_setting = os.environ.get(
        'FCDMFT_MINIMAX_STATIONARY_REFINEMENT',
    )
    stationary_refinement = (
        family
        in (
            IA1_TIME,
            IA1_BOSONIC_FREQUENCY,
        )
        and (
            stationary_setting is None
            or stationary_setting.strip().lower()
            not in ('', '0', 'false', 'no')
        )
    )
    stationary_threshold = mp.mpf(
        os.environ.get(
            'FCDMFT_MINIMAX_STATIONARY_THRESHOLD',
            '0.05',
        )
    )
    if stationary_threshold <= 0:
        raise ValueError(
            'FCDMFT_MINIMAX_STATIONARY_THRESHOLD '
            'must be positive',
        )
    stationary_refinement_best_input = mp.inf
    early_stationary_setting = os.environ.get(
        'FCDMFT_MINIMAX_EARLY_STATIONARY',
    )
    early_stationary = (
        stationary_refinement
        and family
        in (
            IA1_TIME,
            IA1_BOSONIC_FREQUENCY,
        )
        and initial_references is not None
        and (
            early_stationary_setting is None
            or early_stationary_setting.strip().lower()
            not in ('', '0', 'false', 'no')
        )
    )
    if early_stationary:
        # A nearby certified cutoff or multi-order predictor often supplies
        # the complete IA1 alternant immediately.  Solving the joint
        # value/stationarity equations at that point is much better
        # conditioned than repeatedly solving fixed-reference subproblems.
        # The supplied references retain the branch even when the linear
        # alternating weight solve temporarily collapses a small lobe.  Audit
        # the baseline for comparison, but let the joint solve restore that
        # lobe before deciding whether to fall back to ordinary acquisition.
        initial_extrema = _all_extrema(
            family,
            iterate.nodes,
            iterate.weights,
            x_max,
            expected,
        )
        initial_selected = _alternating_candidates(
            initial_extrema,
            expected,
        )
        initial_spread = mp.inf
        if len(initial_selected) == expected:
            initial_magnitudes = [
                abs(value)
                for _, value in initial_selected
            ]
            initial_spread = (
                max(initial_magnitudes)
                - min(initial_magnitudes)
            ) / max(initial_magnitudes)
        early_nonlinear_tolerance = (
            nonlinear_tolerance
        )
        if (
            len(initial_selected) < expected
            and bootstrap_scale
            < nonlinear_tolerance
        ):
            # A high-order order-bifurcation seed can already approximate the
            # target more accurately than the public solver tolerance while
            # still lying on the embedded lower-order branch.  Stopping the
            # joint solve at that point leaves the two new residual lobes
            # collapsed forever.  Tighten only this basin-acquisition solve
            # relative to its actual residual scale; the final certificate
            # and all complete-alternant solves continue to use the requested
            # tolerance unchanged.
            early_nonlinear_tolerance = max(
                precision_floor,
                bootstrap_scale * mp.mpf('1e-4'),
            )
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS',
            ):
                print(
                    '[minimax] sub-tolerance incomplete '
                    'alternant; tightening stationary '
                    'acquisition to '
                    f'{_mp_string(early_nonlinear_tolerance, 8)}',
                    flush=True,
                )
        early_stationary_stagnated = False
        try:
            bootstrap_signed_profile = (
                _ia1_signed_profile_conflicts(
                    bootstrap_residuals,
                )
                if family
                in (
                    IA1_TIME,
                    IA1_BOSONIC_FREQUENCY,
                )
                else None
            )
            cutoff_profile_conflicts = (
                bootstrap_signed_profile[1]
                if (
                    bootstrap_signed_profile is not None
                    and bootstrap_signed_profile[1]
                    and len(
                        bootstrap_signed_profile[1],
                    )
                    <= 8
                    and min(
                        bootstrap_signed_profile[1],
                    )
                    >= expected - 9
                )
                else ()
            )
            use_endpoint_sign_homotopy = (
                family
                == IA1_BOSONIC_FREQUENCY
                and cutoff_profile_conflicts
                == (expected - 1,)
                and not os.environ.get(
                    'FCDMFT_MINIMAX_DISABLE_BOSONIC_ENDPOINT_SIGN_HOMOTOPY',
                )
            )
            use_cutoff_profile_homotopy = (
                family
                in (
                    IA1_TIME,
                    IA1_BOSONIC_FREQUENCY,
                )
                and bool(cutoff_profile_conflicts)
                and not use_endpoint_sign_homotopy
                and not os.environ.get(
                    'FCDMFT_MINIMAX_DISABLE_IA1_CUTOFF_PROFILE_HOMOTOPY',
                )
                and not (
                    family
                    == IA1_BOSONIC_FREQUENCY
                    and os.environ.get(
                        'FCDMFT_MINIMAX_DISABLE_BOSONIC_CUTOFF_PROFILE_HOMOTOPY',
                    )
                )
            )
            use_endpoint_homotopy = (
                family
                == IA1_BOSONIC_FREQUENCY
                and len(initial_selected)
                == expected
                and initial_spread
                > mp.mpf('0.5')
                and os.environ.get(
                    'FCDMFT_MINIMAX_BOSONIC_ENDPOINT_HOMOTOPY',
                )
            )
            if use_endpoint_sign_homotopy:
                early_iterate = (
                    _stationary_bosonic_endpoint_sign_homotopy(
                        iterate.nodes,
                        iterate.weights,
                        iterate.references,
                        early_nonlinear_tolerance,
                        max_iterations=int(
                            os.environ.get(
                                'FCDMFT_MINIMAX_STATIONARY_ITERATIONS',
                                '120',
                            )
                        ),
                    )
                )
            elif use_cutoff_profile_homotopy:
                cutoff_profile_solver = (
                    _stationary_bosonic_cutoff_profile_homotopy
                    if family
                    == IA1_BOSONIC_FREQUENCY
                    else _stationary_time_cutoff_profile_homotopy
                )
                early_iterate = (
                    cutoff_profile_solver(
                        iterate.nodes,
                        iterate.weights,
                        iterate.references,
                        early_nonlinear_tolerance,
                        conflict_indices=(
                            cutoff_profile_conflicts
                        ),
                        max_iterations=int(
                            os.environ.get(
                                'FCDMFT_MINIMAX_STATIONARY_ITERATIONS',
                                '120',
                            )
                        ),
                    )
                )
            elif use_endpoint_homotopy:
                early_iterate = (
                    _stationary_bosonic_endpoint_homotopy(
                        iterate.nodes,
                        iterate.weights,
                        [
                            location
                            for location, _ in (
                                initial_selected
                            )
                        ],
                        early_nonlinear_tolerance,
                        max_iterations=int(
                            os.environ.get(
                                'FCDMFT_MINIMAX_STATIONARY_ITERATIONS',
                                '120',
                            )
                        ),
                    )
                )
            else:
                early_iterate = _stationary_ia1_bootstrap(
                    family,
                    iterate.nodes,
                    iterate.weights,
                    iterate.references,
                    early_nonlinear_tolerance,
                    max_iterations=int(
                        os.environ.get(
                            'FCDMFT_MINIMAX_STATIONARY_ITERATIONS',
                            '120',
                        )
                    ),
                )
        except _AttemptFailure as error:
            early_iterate = error.iterate
            early_stationary_stagnated = (
                'stagnated'
                in str(error).lower()
            )
        if early_iterate is not None:
            early_extrema = (
                _near_complete_extrema(
                    family,
                    early_iterate.nodes,
                    early_iterate.weights,
                    x_max,
                    expected,
                )
            )
            early_selected = (
                _alternating_candidates(
                    early_extrema,
                    expected,
                )
            )
            if (
                family
                in (
                    IA1_TIME,
                    IA1_BOSONIC_FREQUENCY,
                )
                and len(early_selected)
                in (
                    expected - 2,
                    expected - 1,
                )
            ):
                unmatched = (
                    _unmatched_reference_indices(
                        early_iterate.references,
                        early_selected,
                    )
                )
                overshoot_iterate = (
                    _stationary_ia1_profile_overshoot(
                        family,
                        early_iterate.nodes,
                        early_iterate.weights,
                        early_iterate.references,
                        early_nonlinear_tolerance,
                        profile_indices=unmatched,
                        max_iterations=int(
                            os.environ.get(
                                'FCDMFT_MINIMAX_STATIONARY_ITERATIONS',
                                '120',
                            )
                        ),
                        log_positive_parameters=(
                            family
                            == IA1_BOSONIC_FREQUENCY
                        ),
                    )
                    if unmatched
                    else None
                )
                if overshoot_iterate is not None:
                    early_iterate = (
                        overshoot_iterate
                    )
                    early_extrema = (
                        _near_complete_extrema(
                            family,
                            early_iterate.nodes,
                            early_iterate.weights,
                            x_max,
                            expected,
                        )
                    )
                    early_selected = (
                        _alternating_candidates(
                            early_extrema,
                            expected,
                        )
                    )
            if len(early_selected) == expected:
                early_magnitudes = [
                    abs(value)
                    for _, value in early_selected
                ]
                early_spread = (
                    max(early_magnitudes)
                    - min(early_magnitudes)
                ) / max(early_magnitudes)
                if os.environ.get(
                    'FCDMFT_MINIMAX_PROGRESS',
                ):
                    print(
                        f'[minimax] early-stationary-{family} '
                        f'spread={_mp_string(early_spread, 8)}',
                        flush=True,
                    )
                if early_spread < initial_spread:
                    early_iterate.references = [
                        location
                        for location, _ in early_selected
                    ]
                    early_iterate.signs = [
                        1 if value > 0 else -1
                        for _, value in early_selected
                    ]
                    early_iterate.error = (
                        mp.fsum(
                            early_magnitudes,
                        )
                        / expected
                    )
                    iterate = early_iterate
                    full_alternant_available = True
                    # The acquisition scale is only needed while residual
                    # lobes are missing.  Retaining it after the early joint
                    # solve has recovered every alternant can force a loose
                    # continuation checkpoint through an unnecessarily tight
                    # fixed-reference solve.
                    acquisition_scale = None
                    if early_stationary_stagnated:
                        # Do not immediately repeat the same constrained
                        # stationary solve on the first Remez exchange.  Let
                        # fixed-reference balancing move the alternant first;
                        # a tenfold spread improvement can still trigger the
                        # later stationary refinement.
                        stationary_refinement_best_input = (
                            early_spread
                        )
                    if early_spread <= relative_tolerance:
                        return (
                            iterate,
                            early_extrema,
                            0,
                        )
            elif (
                early_stationary_stagnated
                and len(early_iterate.references)
                == expected
                and _valid_parameters(
                    family,
                    early_iterate.nodes,
                    early_iterate.weights,
                    early_iterate.error,
                )
            ):
                # A signed-profile continuation may have moved several
                # collapsed references through zero without yet creating
                # every stationary extremum.  Its last admissible iterate is
                # still the closest point on that branch; discarding it here
                # would restart the exchange from the pre-bifurcation seed.
                # The ordinary Remez loop remains responsible for acquiring
                # the missing extrema and no incomplete iterate can pass the
                # final certificate.
                iterate = early_iterate
                acquisition_scale = max(
                    abs(
                        _residual(
                            family,
                            location,
                            iterate.nodes,
                            iterate.weights,
                        )
                    )
                    for location in (
                        iterate.references
                    )
                )
                if os.environ.get(
                    'FCDMFT_MINIMAX_PROGRESS',
                ):
                    print(
                        '[minimax] retained incomplete '
                        'signed-profile iterate for Remez '
                        f'alternating={len(early_selected)}/'
                        f'{expected}',
                        flush=True,
                    )
    for exchange_iteration in range(exchange_limit):
        iterate.exchange_iterations = exchange_iteration
        fixed_reference_failure: Optional[str] = None
        # The initial references are geometric scaffolding, not residual
        # extrema.  Solving those early systems too accurately can trap Newton
        # before the exchange step has created all residual lobes.  Tighten
        # progressively and reserve the requested tolerance for the final,
        # adapted alternant.
        stage_digits = min(
            mp.mp.dps - 15,
            max(
                next_stage_digits,
                4 + 2 * exchange_iteration,
            ),
        )
        stage_tolerance = max(
            nonlinear_tolerance,
            mp.power(10, -stage_digits),
        )
        if acquisition_scale is not None:
            # A loose final tolerance is useful for continuation checkpoints,
            # but it must not suppress the Newton work that creates missing
            # residual lobes.  While the alternant is incomplete, require at
            # least one decimal order of reduction from the current residual
            # scale.  Once every lobe exists, the caller's requested
            # tolerance is again authoritative.
            stage_tolerance = max(
                precision_floor,
                min(
                    stage_tolerance,
                    acquisition_scale / 10,
                ),
            )
        if full_alternant_available:
            # The public tolerance bounds the minimax *error*, not the
            # imbalance of a fixed-reference nonlinear system.  In
            # particular, deliberately loose continuation checkpoints can
            # have an error-scale tolerance while still requiring node
            # motion to retain the active branch.  Ask for two guard digits
            # beyond whichever absolute/relative equioscillation exit is
            # easier; final certification keeps the public tolerance.
            balance_target = max(
                tolerance,
                abs(iterate.error)
                * relative_tolerance,
            )
            stage_tolerance = min(
                stage_tolerance,
                max(
                    precision_floor,
                    balance_target
                    * mp.mpf('1e-2'),
                ),
            )
        minimum_stage_error = (
            acquisition_scale / 100
            if acquisition_scale is not None
            else mp.mpf('0')
        )
        variable_projection_enabled = (
            full_alternant_available
            and family
            in (
                IA1_TIME,
                IA1_BOSONIC_FREQUENCY,
            )
            and _variable_projection_requested()
        )
        projection_attempted = False
        allow_joint_fallback = True
        fixed_reference_solved = False
        if (
            variable_projection_enabled
            and order >= 15
        ):
            projection_attempted = True
            try:
                iterate = (
                    _variable_projection_fixed_references(
                        family,
                        iterate,
                        stage_tolerance,
                        max_iterations=int(
                            os.environ.get(
                                'FCDMFT_MINIMAX_VARIABLE_PROJECTION_ITERATIONS',
                                '60',
                            )
                        ),
                        minimum_error=(
                            minimum_stage_error
                        ),
                    )
                )
                fixed_reference_solved = True
            except _AttemptFailure as error:
                if error.iterate is not None:
                    iterate = error.iterate
                allow_joint_fallback = (
                    error.allow_joint_fallback
                )
                fixed_reference_failure = (
                    'variable projection: '
                    f'{error}'
                )
        if (
            not fixed_reference_solved
            and allow_joint_fallback
        ):
            try:
                iterate = _newton_fixed_references(
                    family,
                    iterate,
                    stage_tolerance,
                    max_iterations=(
                        fixed_reference_iterations
                    ),
                    minimum_error=(
                        minimum_stage_error
                    ),
                    log_positive_override=(
                        True
                        if (
                            full_alternant_available
                            and os.environ.get(
                                'FCDMFT_MINIMAX_LOG_POSITIVE_PARAMETERS',
                            )
                            is None
                            and (
                                family
                                == IA1_BOSONIC_FREQUENCY
                            )
                        )
                        else None
                    ),
                    allow_staged_exit=(
                        acquisition_scale is not None
                        or (
                            not full_alternant_available
                            and stage_tolerance
                            > nonlinear_tolerance
                        )
                    ),
                )
                fixed_reference_solved = True
            except _AttemptFailure as error:
                # A fixed-reference system is only one Remez subproblem.
                # Preserve any admissible progress and let freshly located
                # extrema define the next system, whether the current
                # alternant is incomplete or merely very uneven.  The
                # exchange limit and final adapted solve remain hard checks.
                if error.iterate is None:
                    raise
                iterate = error.iterate
                joint_failure = str(error)
                fixed_reference_failure = (
                    (
                        f'{fixed_reference_failure}; '
                    )
                    if fixed_reference_failure
                    is not None
                    else ''
                ) + joint_failure
                if (
                    variable_projection_enabled
                    and not projection_attempted
                ):
                    try:
                        iterate = (
                            _variable_projection_fixed_references(
                                family,
                                iterate,
                                stage_tolerance,
                                max_iterations=int(
                                    os.environ.get(
                                        'FCDMFT_MINIMAX_VARIABLE_PROJECTION_ITERATIONS',
                                        '60',
                                    )
                                ),
                                minimum_error=(
                                    minimum_stage_error
                                ),
                            )
                        )
                        fixed_reference_failure = None
                    except _AttemptFailure as projection_error:
                        if (
                            projection_error.iterate
                            is not None
                        ):
                            iterate = (
                                projection_error.iterate
                            )
                        fixed_reference_failure = (
                            f'{fixed_reference_failure}; '
                            'variable projection: '
                            f'{projection_error}'
                        )
        extrema = _near_complete_extrema(
            family,
            iterate.nodes,
            iterate.weights,
            x_max,
            expected,
        )
        selected = _alternating_candidates(extrema, expected)
        if os.environ.get('FCDMFT_MINIMAX_PROGRESS'):
            maximum = max(abs(value) for _, value in extrema)
            spread_text = ''
            if len(selected) == expected:
                progress_magnitudes = [
                    abs(value)
                    for _, value in selected
                ]
                progress_spread = (
                    max(progress_magnitudes)
                    - min(progress_magnitudes)
                ) / max(progress_magnitudes)
                spread_text = (
                    ' spread='
                    f'{_mp_string(progress_spread, 6)}'
                )
            print(
                f'[minimax] exchange={exchange_iteration} '
                f'stage_tol={_mp_string(stage_tolerance, 6)} '
                f'newton_total={iterate.newton_iterations} '
                f'extrema={len(extrema)} alternating={len(selected)}/{expected} '
                f'max_error={_mp_string(maximum, 8)}'
                f'{spread_text}',
                flush=True,
            )
        if len(selected) < expected:
            acquisition_scale = max(
                abs(value)
                for _, value in extrema
            )
            if len(selected) > acquisition_alternants:
                acquisition_alternants = len(selected)
                acquisition_best = acquisition_scale
                acquisition_stalls = 0
                acquisition_count_stalls = 0
            elif len(selected) == acquisition_alternants:
                acquisition_count_stalls += 1
                if (
                    acquisition_scale
                    < acquisition_best
                    * mp.mpf('0.995')
                ):
                    acquisition_best = acquisition_scale
                    acquisition_stalls = 0
                else:
                    acquisition_stalls += 1
            else:
                acquisition_stalls += 1
                acquisition_count_stalls += 1
            if (
                acquisition_stalls >= 4
                or acquisition_count_stalls >= 8
            ):
                raise _AttemptFailure(
                    'Remez alternant acquisition stagnated at '
                    f'{len(selected)} of {expected} extrema',
                    iterate,
                )
            if acquisition_scale > 0:
                next_stage_digits = max(
                    next_stage_digits,
                    int(
                        mp.ceil(
                            -mp.log10(acquisition_scale),
                        )
                    ),
                )
            unconstrained = _extrema_window(extrema, expected)
            if expected - len(unconstrained) <= 2:
                filled_references = (
                    _split_local_reference_gap(
                        unconstrained,
                        expected,
                    )
                )
            else:
                filled_references = (
                    _fill_reference_locations(
                        unconstrained,
                        expected,
                    )
                )
            if len(filled_references) < expected:
                raise _AttemptFailure(
                    f'Only {len(selected)} alternating extrema and '
                    f'{len(unconstrained)} total extrema found; expected {expected}',
                    iterate,
                )
            starting_sign = 1 if unconstrained[0][1] > 0 else -1
            iterate = _Iterate(
                nodes=list(iterate.nodes),
                weights=list(iterate.weights),
                error=mp.fsum(abs(value) for _, value in unconstrained) / len(unconstrained),
                references=filled_references,
                signs=[starting_sign * (1 if index % 2 == 0 else -1) for index in range(expected)],
                newton_iterations=iterate.newton_iterations,
                exchange_iterations=exchange_iteration + 1,
            )
            continue
        acquisition_scale = None
        full_alternant_available = True
        magnitudes = [abs(value) for _, value in selected]
        spread = (max(magnitudes) - min(magnitudes)) / max(magnitudes)
        if (
            stationary_refinement
            and spread <= stationary_threshold
            and spread
            <= stationary_refinement_best_input
            * mp.mpf('0.1')
        ):
            stationary_refinement_best_input = spread
            stationary_nodes = list(iterate.nodes)
            stationary_weights = list(
                iterate.weights,
            )
            stationary_references = [
                location
                for location, _ in selected
            ]
            stationary_iterate: Optional[
                _Iterate
            ] = None
            for stationary_restart in range(3):
                try:
                    stationary_iterate = (
                        _stationary_ia1_bootstrap(
                            family,
                            stationary_nodes,
                            stationary_weights,
                            stationary_references,
                            nonlinear_tolerance,
                            max_iterations=int(
                                    os.environ.get(
                                        'FCDMFT_MINIMAX_STATIONARY_ITERATIONS',
                                        '120',
                                )
                            ),
                        )
                    )
                    break
                except _AttemptFailure as error:
                    stationary_iterate = error.iterate
                    if stationary_iterate is None:
                        break
                    if 'stagnated' in str(error).lower():
                        break
                    stationary_nodes = list(
                        stationary_iterate.nodes,
                    )
                    stationary_weights = list(
                        stationary_iterate.weights,
                    )
                    stationary_references = list(
                        stationary_iterate.references,
                    )
                    if os.environ.get(
                        'FCDMFT_MINIMAX_PROGRESS',
                    ):
                        print(
                            '[minimax] stationary-refinement '
                            f'restart={stationary_restart + 1}',
                            flush=True,
                        )
            if stationary_iterate is not None:
                stationary_extrema = _all_extrema(
                    family,
                    stationary_iterate.nodes,
                    stationary_iterate.weights,
                    x_max,
                    expected,
                )
                stationary_selected = (
                    _alternating_candidates(
                        stationary_extrema,
                        expected,
                    )
                )
                if len(stationary_selected) == expected:
                    stationary_magnitudes = [
                        abs(value)
                        for _, value in stationary_selected
                    ]
                    stationary_spread = (
                        max(stationary_magnitudes)
                        - min(stationary_magnitudes)
                    ) / max(stationary_magnitudes)
                    if os.environ.get(
                        'FCDMFT_MINIMAX_PROGRESS',
                    ):
                        print(
                            '[minimax] stationary-refinement '
                            f'spread={_mp_string(stationary_spread, 8)}',
                            flush=True,
                        )
                    if stationary_spread < spread:
                        stationary_iterate.newton_iterations += (
                            iterate.newton_iterations
                        )
                        stationary_iterate.exchange_iterations = (
                            exchange_iteration + 1
                        )
                        iterate = stationary_iterate
                        extrema = stationary_extrema
                        selected = stationary_selected
                        magnitudes = stationary_magnitudes
                        spread = stationary_spread
                        fixed_reference_failure = None
                        if spread <= relative_tolerance:
                            return (
                                iterate,
                                stationary_extrema,
                                exchange_iteration + 1,
                            )
        magnitude_spread = (
            max(magnitudes) - min(magnitudes)
        )
        precision_restart_spread = (
            _precision_restart_relative_spread(
                family,
                order,
            )
        )
        if (
            family in (
                IA1_TIME,
                IA1_BOSONIC_FREQUENCY,
            )
            and fixed_reference_failure is not None
            and spread
            <= precision_restart_spread
        ):
            # A complete, already near-equioscillating IA1 alternant is the
            # expensive part of the continuation.  If the fixed-reference
            # system can no longer reduce its nonlinear residual, its
            # confluent exponential/rational columns need more guard digits;
            # cycling extrema at the same precision eventually erodes this
            # useful geometry.  Allow two exchanges to repair newly acquired
            # extrema, then surface the iterate to the public precision
            # ladder, which retries it at 120, 160, then 240 digits.
            precision_limited_full_failures += 1
            if precision_limited_full_failures >= 3:
                raise _AttemptFailure(
                    'Precision-limited full IA1 alternant after '
                    f'fixed-reference failure: {fixed_reference_failure}',
                    iterate,
                )
        else:
            precision_limited_full_failures = 0
        if spread < equioscillation_best * mp.mpf('0.99'):
            equioscillation_best = spread
            equioscillation_stalls = 0
        else:
            equioscillation_stalls += 1
        if (
            equioscillation_stalls
            >= equioscillation_stall_limit
            and magnitude_spread > tolerance
        ):
            raise _AttemptFailure(
                'Remez equioscillation stagnated at relative spread '
                f'{spread}',
                iterate,
            )
        absolute_equioscillation = (
            magnitude_spread <= tolerance
        )
        if magnitude_spread > 0:
            next_stage_digits = max(
                next_stage_digits,
                int(
                    mp.ceil(
                        -mp.log10(magnitude_spread),
                    )
                )
                + 2,
            )
        new_references = [location for location, _ in selected]
        new_signs = [1 if value > 0 else -1 for _, value in selected]
        displacement = max(abs(new - old) / max(1, abs(new)) for new, old in zip(new_references, iterate.references))
        iterate = _Iterate(
            nodes=list(iterate.nodes),
            weights=list(iterate.weights),
            error=mp.fsum(magnitudes) / len(magnitudes),
            references=new_references,
            signs=new_signs,
            newton_iterations=iterate.newton_iterations,
            exchange_iterations=exchange_iteration + 1,
        )
        if (
            absolute_equioscillation
            or (
                spread <= relative_tolerance
                and displacement
                <= mp.sqrt(relative_tolerance)
            )
        ):
            iterate = _newton_fixed_references(
                family,
                iterate,
                (
                    max(nonlinear_tolerance, tolerance)
                    if absolute_equioscillation
                    else nonlinear_tolerance
                ),
                log_positive_override=(
                    True
                    if (
                        os.environ.get(
                            'FCDMFT_MINIMAX_LOG_POSITIVE_PARAMETERS',
                        )
                        is None
                        and (
                            family
                            == IA1_BOSONIC_FREQUENCY
                        )
                    )
                    else None
                ),
            )
            final_extrema = _all_extrema(
                family,
                iterate.nodes,
                iterate.weights,
                x_max,
                expected,
                multiplier=2,
            )
            return iterate, final_extrema, exchange_iteration + 1

    raise _AttemptFailure('Remez exchange iteration limit reached', iterate)


def _float64_residuals(
    family: str,
    x: np.ndarray,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    exp_neg = np.exp(-x)
    denominator = 1.0 + exp_neg
    tanh_half = -np.expm1(-x) / denominator
    if family == F_FREQUENCY:
        target = 0.5 * tanh_half
        values = x[:, None] / (np.square(x[:, None]) + np.square(nodes[None, :]))
        return target - values @ weights

    sech_sq_half = 4.0 * exp_neg / np.square(denominator)
    ratio = np.divide(
        tanh_half,
        x,
        out=np.full_like(x, 0.5),
        where=x != 0.0,
    )
    target = ratio / 4.0 + sech_sq_half / 8.0
    small = x < 1.0e-4
    x_sq = np.square(x[small])
    target[small] = 0.25 + x_sq * (-1.0 / 24.0 + x_sq * (1.0 / 160.0 - 17.0 * x_sq / 20160.0))
    if family == IA1_TIME:
        first = np.exp(-x[:, None] * nodes[None, :])
        second = np.exp(-x[:, None] * (1.0 - nodes[None, :]))
        values = 0.5 * (first + second) / denominator[:, None]
    else:
        xx = x[:, None]
        denominator_frequency = np.square(xx) + np.square(nodes[None, :])
        values = np.divide(
            xx * tanh_half[:, None],
            denominator_frequency,
            out=np.zeros_like(denominator_frequency),
            where=denominator_frequency != 0.0,
        )
        if nodes[0] == 0.0:
            values[x == 0.0, 0] = 0.5
    return target - np.square(values) @ weights


def _last_iterate_dict(iterate: Optional[_Iterate], dps: int) -> Dict[str, Any]:
    if iterate is None:
        return {}
    return {
        'nodes': [_mp_string(value, dps) for value in iterate.nodes],
        'weights': [_mp_string(value, dps) for value in iterate.weights],
        'error': _mp_string(iterate.error, dps),
        'references': [_mp_string(value, dps) for value in iterate.references],
        'signs': list(iterate.signs),
        'newton_iterations': iterate.newton_iterations,
        'exchange_iterations': iterate.exchange_iterations,
    }


def _certify(
    family: str,
    order: int,
    x_max: mp.mpf,
    iterate: _Iterate,
    audited_extrema: Sequence[Tuple[mp.mpf, mp.mpf]],
    dps: int,
    tolerance: mp.mpf,
    restart_count: int,
    *,
    experimental: bool = False,
) -> MinimaxQuadrature:
    expected = _expected_alternants(family, order)
    alternating = _alternating_candidates(audited_extrema, expected)
    observed_sequence = _alternating_candidates(audited_extrema, 10**9)
    if len(alternating) < expected:
        raise _AttemptFailure(
            f'Independent audit found {len(alternating)} of {expected} alternants',
            iterate,
        )

    maximum_location, signed_maximum = max(audited_extrema, key=lambda item: abs(item[1]))
    independent_error = abs(signed_maximum)
    reported_error = abs(iterate.error)
    absolute_disagreement = abs(
        independent_error - reported_error,
    )
    disagreement = absolute_disagreement / max(
        independent_error,
        reported_error,
        mp.power(10, -dps),
    )
    positivity = all(weight > 0 for weight in iterate.weights)
    ordering = all(right > left for left, right in zip(iterate.nodes[:-1], iterate.nodes[1:]))
    if family == IA1_TIME:
        ordering = ordering and iterate.nodes[0] > 0 and iterate.nodes[-1] < mp.mpf('0.5')
    elif family == IA1_BOSONIC_FREQUENCY:
        ordering = ordering and iterate.nodes[0] == 0 and (order == 1 or iterate.nodes[1] > 0)
    else:
        ordering = ordering and iterate.nodes[0] > 0
    alternation = len(alternating) == expected and all(
        left[1] * right[1] < 0 for left, right in zip(alternating[:-1], alternating[1:])
    )

    nodes_float = np.asarray([float(value) for value in iterate.nodes])
    weights_float = np.asarray([float(value) for value in iterate.weights])
    dense = _mesh_points(x_max, expected, multiplier=8)
    audit_locations = np.asarray([float(item[0]) for item in audited_extrema])
    dense = np.unique(np.concatenate([dense, audit_locations]))
    float_residual = _float64_residuals(family, dense, nodes_float, weights_float)
    float_error = float(np.max(np.abs(float_residual)))
    high_error_float = float(independent_error)
    float_limit = max(5.0 * high_error_float, 5.0e-13)
    float_ok = math.isfinite(float_error) and float_error <= float_limit
    degradation = (
        float_error / high_error_float if high_error_float > 0.0 else (1.0 if float_error == 0.0 else math.inf)
    )

    relative_limit = max(
        100 * mp.sqrt(tolerance),
        mp.power(10, -min(20, max(10, dps // 4))),
    )
    error_agreement = (
        disagreement <= relative_limit
        or absolute_disagreement <= tolerance
    )
    passed = (
        positivity
        and ordering
        and alternation
        and error_agreement
        and float_ok
    )
    certificate = GridCertificate(
        expected_alternants=expected,
        observed_alternants=len(observed_sequence),
        alternation=alternation,
        positivity=positivity,
        ordering=ordering,
        independent_max_error=_mp_string(independent_error, dps),
        max_error_location=_mp_string(maximum_location, dps),
        reported_error=_mp_string(reported_error, dps),
        relative_error_disagreement=_mp_string(disagreement, dps),
        float64_max_error=float_error,
        float64_degradation=degradation,
        float64_limit=float_limit,
        float64_ok=float_ok,
        passed=passed,
        diagnostics={
            'restart_count': restart_count,
            'newton_iterations': iterate.newton_iterations,
            'exchange_iterations': iterate.exchange_iterations,
            'solver_tolerance': _mp_string(tolerance, dps),
            'absolute_error_disagreement': _mp_string(
                absolute_disagreement,
                dps,
            ),
            'error_agreement': error_agreement,
            'audit_mesh_points': int(dense.size),
            **({'validation_scope': 'individual-experimental-f-grid'} if experimental else {}),
        },
    )
    if not passed:
        raise _AttemptFailure(
            'Independent minimax certificate did not pass '
            f'(alternation={alternation}, disagreement={disagreement}, '
            f'float64_ok={float_ok})',
            iterate,
        )

    return MinimaxQuadrature(
        family=family,
        order=order,
        x_max=_mp_string(x_max, dps),
        nodes=tuple(_mp_string(value, dps) for value in iterate.nodes),
        weights=tuple(_mp_string(value, dps) for value in iterate.weights),
        extrema=tuple(_mp_string(item[0], dps) for item in alternating),
        worst_case_error=_mp_string(independent_error, dps),
        iterations=iterate.newton_iterations + iterate.exchange_iterations,
        precision=dps,
        certificate=certificate,
        solver_version=SOLVER_VERSION,
        experimental=experimental,
    )


def _reference_upper_candidates(
    family: str,
    order: int,
    x_max: mp.mpf,
) -> List[mp.mpf]:
    if family == F_FREQUENCY:
        return [x_max]
    candidates = [
        min(x_max, mp.mpf(max(10, 2 * order * order))),
        min(x_max, mp.mpf(max(20, 4 * order * order))),
        x_max,
    ]
    result: List[mp.mpf] = []
    for value in candidates:
        if value > 0 and all(value != existing for existing in result):
            result.append(value)
    return result


def _lift_lower_order_seed(
    family: str,
    order: int,
    lower: MinimaxQuadrature,
) -> Tuple[List[mp.mpf], List[mp.mpf]]:
    old_nodes = np.asarray([float(value) for value in lower.nodes])
    old_weights = np.asarray([float(value) for value in lower.weights])
    if family == IA1_TIME:
        old_q = (np.arange(order - 1) + 0.5) / (order - 1)
        new_q = (np.arange(order) + 0.5) / order
        log_nodes = np.log(old_nodes)
        left_spacing = log_nodes[1] - log_nodes[0] if log_nodes.size > 1 else np.log(4.0)
        right_spacing = log_nodes[-1] - log_nodes[-2] if log_nodes.size > 1 else np.log(4.0)
        left_log = (
            log_nodes[0] - ((old_q[0] - new_q[0]) / (old_q[1] - old_q[0] if old_q.size > 1 else 1.0)) * left_spacing
        )
        right_log = (
            log_nodes[-1]
            + ((new_q[-1] - old_q[-1]) / (old_q[-1] - old_q[-2] if old_q.size > 1 else 1.0)) * right_spacing
        )
        nodes = np.exp(
            np.interp(
                new_q,
                old_q,
                log_nodes,
                left=left_log,
                right=right_log,
            )
        )
        weights = np.interp(new_q, old_q, old_weights)
        weights *= old_weights.sum() / weights.sum()
    elif family == IA1_BOSONIC_FREQUENCY:
        if order == 2:
            nodes = np.array([0.0, 2.0 * np.pi])
            weights = np.array([old_weights[0], 2.0])
        else:
            positive = old_nodes[1:]
            logs = np.log(positive)
            old_q = (np.arange(logs.size) + 0.5) / logs.size
            new_q = (np.arange(order - 1) + 0.5) / (order - 1)
            left = logs[0] - (logs[1] - logs[0] if logs.size > 1 else 0.5) / 2
            right = logs[-1] + (logs[-1] - logs[-2] if logs.size > 1 else 0.5) / 2
            new_logs = np.interp(new_q, old_q, logs, left=left, right=right)
            nodes = np.r_[0.0, np.exp(new_logs)]
            weights = np.r_[old_weights[0], np.interp(new_q, old_q, old_weights[1:])]
    else:
        logs = np.log(old_nodes)
        old_q = (np.arange(logs.size) + 0.5) / logs.size
        new_q = (np.arange(order) + 0.5) / order
        spacing = logs[-1] - logs[-2] if logs.size > 1 else 1.0
        new_logs = np.interp(
            new_q,
            old_q,
            logs,
            left=logs[0] - spacing / 2,
            right=logs[-1] + spacing / 2,
        )
        nodes = np.exp(new_logs)
        weights = np.interp(new_q, old_q, old_weights)
    return (
        [mp.mpf(str(value)) for value in nodes],
        [mp.mpf(str(max(value, np.finfo(float).tiny))) for value in weights],
    )


def _least_squares_time_seed(
    order: int,
    lower: MinimaxQuadrature,
) -> Optional[Tuple[List[mp.mpf], List[mp.mpf]]]:
    """Break a high-order time-grid bifurcation with a NumPy LM bootstrap.

    At very small minimax errors, inserting a zero-weight node leaves Newton
    on the singular lower-order branch.  A short, double-precision
    least-squares solve gives every node a distinct direction before the
    arbitrary-precision Remez iteration.  This approximation is never
    returned or certified directly.
    """

    lifted_nodes, lifted_weights = (
        _lift_lower_order_seed(
            IA1_TIME,
            order,
            lower,
        )
    )
    nodes = np.asarray(
        [float(value) for value in lifted_nodes],
    )
    weights = np.asarray(
        [float(value) for value in lifted_weights],
    )
    if (
        nodes.size != order
        or weights.size != order
        or np.any(np.diff(nodes) <= 0.0)
        or np.any(weights <= 0.0)
    ):
        return None

    cutoff = float(lower.x_max)
    sample_count = max(4000, 300 * order)
    x_values = np.unique(
        np.r_[
            np.expm1(
                np.linspace(
                    0.0,
                    np.log1p(cutoff),
                    sample_count,
                ),
            ),
            np.linspace(
                0.0,
                min(cutoff, 96.0),
                sample_count // 2,
            ),
            np.asarray(
                lower.extrema_float64,
            ),
            [cutoff],
        ],
    )
    exp_neg = np.exp(-x_values)
    denominator = 1.0 + exp_neg
    tanh_half = -np.expm1(-x_values) / denominator
    sech_sq_half = (
        4.0 * exp_neg / np.square(denominator)
    )
    ratio = np.divide(
        tanh_half,
        x_values,
        out=np.full_like(x_values, 0.5),
        where=x_values != 0.0,
    )
    target = (
        ratio / 4.0 + sech_sq_half / 8.0
    )
    parameters = np.r_[
        nodes,
        np.log(weights),
    ]
    sample_weights = np.ones_like(x_values)
    best_parameters = parameters.copy()
    best_maximum = math.inf

    def values_and_jacobian(
        candidate: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        tau = candidate[:order]
        quadrature_weights = np.exp(
            candidate[order:],
        )
        first = np.exp(
            -x_values[:, None]
            * tau[None, :],
        )
        second = np.exp(
            -x_values[:, None]
            * (1.0 - tau[None, :]),
        )
        basis = (
            0.5
            * (first + second)
            / denominator[:, None]
        )
        basis_derivative = (
            0.5
            * x_values[:, None]
            * (second - first)
            / denominator[:, None]
        )
        residual = (
            target
            - np.square(basis)
            @ quadrature_weights
        )
        jacobian = np.c_[
            -2.0
            * basis
            * basis_derivative
            * quadrature_weights[None, :],
            -np.square(basis)
            * quadrature_weights[None, :],
        ]
        return residual, jacobian

    try:
        for outer_iteration in range(2):
            damping = 1.0e-3
            for _ in range(180):
                residual, jacobian = (
                    values_and_jacobian(
                        parameters,
                    )
                )
                square_root_weights = np.sqrt(
                    sample_weights,
                )
                weighted_residual = (
                    square_root_weights
                    * residual
                )
                weighted_jacobian = (
                    square_root_weights[:, None]
                    * jacobian
                )
                column_scale = np.maximum(
                    np.linalg.norm(
                        weighted_jacobian,
                        axis=0,
                    ),
                    1.0e-24,
                )
                scaled_jacobian = (
                    weighted_jacobian
                    / column_scale[None, :]
                )
                gradient = (
                    scaled_jacobian.T
                    @ weighted_residual
                )
                hessian = (
                    scaled_jacobian.T
                    @ scaled_jacobian
                )
                merit = float(
                    weighted_residual
                    @ weighted_residual
                )
                accepted = False
                for _ in range(14):
                    step_scaled = np.linalg.solve(
                        hessian
                        + damping
                        * np.eye(
                            hessian.shape[0],
                        ),
                        -gradient,
                    )
                    step = (
                        step_scaled
                        / column_scale
                    )
                    line_scale = 1.0
                    for _ in range(20):
                        candidate = (
                            parameters
                            + line_scale * step
                        )
                        candidate_nodes = (
                            candidate[:order]
                        )
                        candidate_logs = (
                            candidate[order:]
                        )
                        if (
                            candidate_nodes[0]
                            > 1.0e-12
                            and candidate_nodes[-1]
                            < 0.5 - 1.0e-12
                            and np.all(
                                np.diff(
                                    candidate_nodes,
                                )
                                > 0.0
                            )
                            and np.all(
                                candidate_logs
                                > -50.0
                            )
                            and np.all(
                                candidate_logs < 5.0
                            )
                        ):
                            candidate_residual, _ = (
                                values_and_jacobian(
                                    candidate,
                                )
                            )
                            candidate_weighted = (
                                square_root_weights
                                * candidate_residual
                            )
                            candidate_merit = float(
                                candidate_weighted
                                @ candidate_weighted
                            )
                            if candidate_merit < merit:
                                parameters = (
                                    candidate
                                )
                                damping = max(
                                    damping / 3.0,
                                    1.0e-14,
                                )
                                accepted = True
                                break
                        line_scale *= 0.5
                    if accepted:
                        break
                    damping = min(
                        damping * 10.0,
                        1.0e20,
                    )
                if not accepted:
                    break
                if (
                    np.linalg.norm(
                        line_scale * step,
                        ord=np.inf,
                    )
                    < 1.0e-13
                ):
                    break

            raw_residual, _ = (
                values_and_jacobian(
                    parameters,
                )
            )
            maximum = float(
                np.max(
                    np.abs(raw_residual),
                )
            )
            if maximum < best_maximum:
                best_maximum = maximum
                best_parameters = (
                    parameters.copy()
                )
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS'
            ):
                print(
                    '[minimax] time LM bootstrap '
                    f'pass={outer_iteration} '
                    'max_error='
                    f'{maximum:.8e}',
                    flush=True,
                )
            if outer_iteration == 0:
                normalized = np.maximum(
                    np.abs(raw_residual)
                    / max(
                        maximum,
                        np.finfo(float).tiny,
                    ),
                    1.0e-3,
                )
                sample_weights = np.square(
                    normalized,
                )
    except (
        FloatingPointError,
        np.linalg.LinAlgError,
        ValueError,
    ):
        return None

    fitted_nodes = best_parameters[:order]
    fitted_weights = np.exp(
        best_parameters[order:],
    )
    if (
        np.any(np.diff(fitted_nodes) <= 0.0)
        or np.any(fitted_nodes <= 0.0)
        or np.any(fitted_nodes >= 0.5)
        or np.any(fitted_weights <= 0.0)
        or not np.all(
            np.isfinite(
                np.r_[
                    fitted_nodes,
                    fitted_weights,
                ],
            )
        )
    ):
        return None
    return (
        [
            mp.mpf(str(value))
            for value in fitted_nodes
        ],
        [
            mp.mpf(str(value))
            for value in fitted_weights
        ],
    )


def _split_lower_order_seeds(
    family: str,
    order: int,
    lower: MinimaxQuadrature,
) -> List[Tuple[List[mp.mpf], List[mp.mpf], str]]:
    """Insert one node while preserving the converged lower-order geometry."""

    old_nodes = [mp.mpf(value) for value in lower.nodes]
    old_weights = [mp.mpf(value) for value in lower.weights]
    fixed_zero = family == IA1_BOSONIC_FREQUENCY
    positive_nodes = old_nodes[1:] if fixed_zero else old_nodes
    lower_extrema = [mp.mpf(value) for value in lower.extrema]
    transformed_extrema = [mp.log1p(value) for value in lower_extrema]
    residual_gaps = sorted(
        (
            transformed_extrema[index + 1] - transformed_extrema[index],
            index,
        )
        for index in range(len(transformed_extrema) - 1)
    )
    residual_gaps.reverse()
    candidates = []
    for _, gap_index in residual_gaps[:4]:
        energy = mp.expm1((transformed_extrema[gap_index] + transformed_extrema[gap_index + 1]) / 2)
        if family == IA1_TIME:
            candidates.append(1 / (2 * (1 + energy)))
        elif energy > 0:
            candidates.append(energy)

    if not positive_nodes:
        candidates.append(2 * mp.pi)
    elif len(positive_nodes) == 1:
        only = positive_nodes[0]
        if family == IA1_TIME:
            candidates.extend([only / 3, mp.sqrt(only * mp.mpf('0.5'))])
        else:
            candidates.extend([only / 3, only * 3])
    else:
        log_nodes = [mp.log(value) for value in positive_nodes]
        gaps = [(log_nodes[index + 1] - log_nodes[index], index) for index in range(len(log_nodes) - 1)]
        gaps.sort(reverse=True)
        candidates.extend(mp.sqrt(positive_nodes[index] * positive_nodes[index + 1]) for _, index in gaps[:3])
        candidates.append(
            mp.exp(log_nodes[0] - (log_nodes[1] - log_nodes[0]) / 2),
        )
        if family == IA1_TIME:
            candidates.append(mp.sqrt(positive_nodes[-1] * mp.mpf('0.5')))
        else:
            candidates.append(mp.exp(log_nodes[-1] + (log_nodes[-1] - log_nodes[-2]) / 2))

    results = []
    if family == IA1_TIME:
        used_indices = set()
        for candidate_index, candidate in enumerate(candidates):
            if not 0 < candidate < mp.mpf('0.5'):
                continue
            split_index = min(
                range(len(old_nodes)),
                key=lambda index: abs(
                    mp.log(candidate)
                    - mp.log(old_nodes[index])
                ),
            )
            if split_index in used_indices:
                continue
            used_indices.add(split_index)
            node = old_nodes[split_index]
            logit = mp.log(
                (2 * node) / (1 - 2 * node),
            )
            dynamic_separation = mp.sqrt(
                mp.mpf(lower.worst_case_error)
                / old_weights[split_index],
            )
            separations = (
                dynamic_separation,
                10 * dynamic_separation,
                mp.mpf('0.1') * dynamic_separation,
                mp.mpf('1e-3'),
                mp.mpf('0.1'),
                mp.mpf('0.3'),
                mp.mpf('0.6'),
                mp.mpf('1e-5'),
                mp.mpf('1e-7'),
            )
            for separation_index, separation in enumerate(
                separations,
            ):
                left_node = mp.mpf('0.5') / (
                    1 + mp.exp(-(logit - separation))
                )
                right_node = mp.mpf('0.5') / (
                    1 + mp.exp(-(logit + separation))
                )
                nodes = (
                    old_nodes[:split_index]
                    + [left_node, right_node]
                    + old_nodes[split_index + 1 :]
                )
                asymmetric_left_weight = (
                    old_weights[split_index]
                    * mp.mpf('0.35')
                )
                asymmetric_right_weight = (
                    old_weights[split_index]
                    - asymmetric_left_weight
                )
                asymmetric_weights = (
                    old_weights[:split_index]
                    + [
                        asymmetric_left_weight,
                        asymmetric_right_weight,
                    ]
                    + old_weights[split_index + 1 :]
                )
                if (
                    len(nodes) == order
                    and _valid_parameters(
                        family,
                        nodes,
                        asymmetric_weights,
                        mp.mpf('1'),
                    )
                ):
                    results.append(
                        (
                            list(nodes),
                            asymmetric_weights,
                            (
                                'node-pair-asymmetric:'
                                f'{candidate_index}:'
                                f'{separation_index}:'
                                f'{_mp_string(separation, 3)}'
                            ),
                        )
                    )
                half_weight = old_weights[
                    split_index
                ] / 2
                weights = (
                    old_weights[:split_index]
                    + [half_weight, half_weight]
                    + old_weights[split_index + 1 :]
                )
                if (
                    len(nodes) == order
                    and _valid_parameters(
                        family,
                        nodes,
                        weights,
                        mp.mpf('1'),
                    )
                ):
                    results.append(
                        (
                            nodes,
                            weights,
                            (
                                'node-pair-split:'
                                f'{candidate_index}:'
                                f'{separation_index}:'
                                f'{_mp_string(separation, 3)}'
                            ),
                        )
                    )
    for candidate_index, candidate in enumerate(candidates):
        if family == IA1_TIME and not 0 < candidate < mp.mpf('0.5'):
            continue
        if candidate <= 0 or any(candidate == node for node in old_nodes):
            continue
        nearest = min(
            range(len(old_nodes)),
            key=lambda index: (
                abs(
                    mp.log(candidate)
                    - mp.log(old_nodes[index])
                )
                if old_nodes[index] > 0
                else mp.inf
            ),
        )
        insert_at = next(
            (
                index
                for index, node in enumerate(old_nodes)
                if candidate < node
            ),
            len(old_nodes),
        )
        if family == IA1_TIME:
            # Adding a node to an already highly accurate exponential sum is a
            # bifurcation: its initial contribution must be comparable to the
            # lower-order residual.  A fixed split eventually becomes much too
            # large as the minimax error falls by several orders per node.
            # Scale the first (largest-lobe) candidate to the certified error,
            # while retaining two coarse escape starts for less regular seeds.
            lower_error = mp.mpf(lower.worst_case_error)
            relative_error_scale = (
                4 * lower_error / old_weights[nearest]
            )
            if candidate_index == 0:
                raw_fractions = [
                    *[
                    relative_error_scale * factor
                    for factor in (
                        mp.mpf('1'),
                        mp.mpf('0.1'),
                        mp.mpf('10'),
                        mp.mpf('100'),
                    )
                    ],
                    mp.mpf('1e-6'),
                    mp.mpf('1e-4'),
                    mp.mpf('1e-3'),
                    mp.mpf('1e-2'),
                    mp.mpf('0.1'),
                    mp.mpf('0.5'),
                ]
            else:
                raw_fractions = [
                    relative_error_scale * 10,
                    mp.mpf('1e-6'),
                    mp.mpf('1e-3'),
                    mp.mpf('1e-2'),
                ]
            split_fractions = tuple(
                fraction
                for index, fraction in enumerate(raw_fractions)
                if (
                    mp.mpf('1e-70') < fraction < mp.mpf('0.9')
                    and all(
                        not mp.almosteq(fraction, previous)
                        for previous in raw_fractions[:index]
                    )
                )
            )
        else:
            # The rational families also bifurcate from the lower-order
            # solution.  Estimate the weight that produces a residual of the
            # same size as the certified lower-order error at x ~= new pole.
            # A 50/50 split is retained only as a distant escape start.
            probe = min(
                mp.mpf(lower.x_max),
                max(candidate, mp.mpf('1e-20')),
            )
            if family == IA1_BOSONIC_FREQUENCY:
                basis = (
                    probe
                    * mp.tanh(probe / 2)
                    / (probe**2 + candidate**2)
                ) ** 2
            else:
                basis = probe / (
                    probe**2 + candidate**2
                )
            relative_error_scale = (
                mp.mpf(lower.worst_case_error)
                / (old_weights[nearest] * abs(basis))
                if basis != 0
                else mp.mpf('0.5')
            )
            raw_fractions = [
                mp.mpf('1e-3'),
                mp.mpf('1e-2'),
                mp.mpf('0.1'),
                mp.mpf('0.5'),
                *[
                relative_error_scale * factor
                for factor in (
                    mp.mpf('0.1'),
                    mp.mpf('1'),
                    mp.mpf('10'),
                    mp.mpf('100'),
                )
                ],
            ]
            split_fractions = tuple(
                fraction
                for index, fraction in enumerate(raw_fractions)
                if (
                    mp.mpf('1e-70') < fraction < mp.mpf('0.9')
                    and all(
                        not mp.almosteq(fraction, previous)
                        for previous in raw_fractions[:index]
                    )
                )
            )
        for split_fraction in split_fractions:
            nodes = list(old_nodes)
            weights = list(old_weights)
            new_weight = (
                weights[nearest] * split_fraction
            )
            weights[nearest] -= new_weight
            nodes.insert(insert_at, candidate)
            weights.insert(insert_at, new_weight)
            if (
                len(nodes) == order
                and _valid_parameters(
                    family,
                    nodes,
                    weights,
                    mp.mpf('1'),
                )
            ):
                results.append(
                    (
                        nodes,
                        weights,
                        (
                            f'node-split:{candidate_index}:'
                            f'{_mp_string(split_fraction, 3)}'
                        ),
                    )
                )
    if family == IA1_TIME:
        # At high order, the new exponential contribution is on the scale of
        # the lower-order minimax error.  Try those genuine bifurcation starts
        # before coarse 35/65 or 50/50 node-pair splits, which otherwise erase
        # dozens of already converged lobes.
        error_scaled = []
        coarse_node_splits = []
        pair_splits = []
        for result in results:
            name = result[2]
            if name.startswith('node-split:'):
                fraction = mp.mpf(
                    name.rsplit(':', 1)[1],
                )
                if fraction < mp.mpf('1e-10'):
                    error_scaled.append(result)
                else:
                    coarse_node_splits.append(
                        result,
                    )
            else:
                pair_splits.append(result)
        results = [
            *error_scaled,
            *coarse_node_splits,
            *pair_splits,
        ]
    return results


def _expanded_lower_references(lower: MinimaxQuadrature) -> List[mp.mpf]:
    """Split the widest transformed residual lobe into three lobes."""

    references = [mp.mpf(value) for value in lower.extrema]
    transformed = [mp.log1p(value) for value in references]
    split_index = max(
        range(len(references) - 1),
        key=lambda index: transformed[index + 1] - transformed[index],
    )
    left = transformed[split_index]
    right = transformed[split_index + 1]
    first = mp.expm1((2 * left + right) / 3)
    second = mp.expm1((left + 2 * right) / 3)
    return references[: split_index + 1] + [first, second] + references[split_index + 1 :]


def _interpolated_lower_references(lower: MinimaxQuadrature) -> List[mp.mpf]:
    """Redistribute a lower-order alternant to the next reference count."""

    old = [mp.log1p(mp.mpf(value)) for value in lower.extrema]
    old_count = len(old)
    new_count = old_count + 2
    result = []
    for index in range(new_count):
        position = mp.mpf(index) * (old_count - 1) / (new_count - 1)
        left = min(int(mp.floor(position)), old_count - 2)
        fraction = position - left
        z_value = (1 - fraction) * old[left] + fraction * old[left + 1]
        result.append(mp.expm1(z_value))
    result[0] = mp.mpf(lower.extrema[0])
    result[-1] = mp.mpf(lower.extrema[-1])
    return result


def _resample_order_values(
    values: Sequence[mp.mpf],
    new_count: int,
    *,
    endpoints: bool,
) -> List[mp.mpf]:
    """Linearly resample an order-indexed sequence without float64."""

    old_count = len(values)
    if old_count < 2 or new_count < 2:
        raise ValueError(
            'Order resampling requires at least two values',
        )
    if endpoints:
        old_coordinates = [
            mp.mpf(index) / (old_count - 1)
            for index in range(old_count)
        ]
        new_coordinates = [
            mp.mpf(index) / (new_count - 1)
            for index in range(new_count)
        ]
    else:
        old_coordinates = [
            (mp.mpf(index) + mp.mpf('0.5'))
            / old_count
            for index in range(old_count)
        ]
        new_coordinates = [
            (mp.mpf(index) + mp.mpf('0.5'))
            / new_count
            for index in range(new_count)
        ]
    result: List[mp.mpf] = []
    for coordinate in new_coordinates:
        if coordinate <= old_coordinates[0]:
            left = 0
        elif coordinate >= old_coordinates[-1]:
            left = old_count - 2
        else:
            left = next(
                index
                for index in range(old_count - 1)
                if (
                    old_coordinates[index]
                    <= coordinate
                    <= old_coordinates[index + 1]
                )
            )
        fraction = (
            coordinate - old_coordinates[left]
        ) / (
            old_coordinates[left + 1]
            - old_coordinates[left]
        )
        result.append(
            (1 - fraction) * values[left]
            + fraction * values[left + 1]
        )
    return result


def _extrapolate_order_values(
    orders: Sequence[int],
    samples: Sequence[Sequence[mp.mpf]],
    target_order: int,
) -> List[mp.mpf]:
    """Lagrange-extrapolate resampled values in inverse order."""

    if (
        len(orders) != len(samples)
        or len(orders) < 2
        or len(set(orders)) != len(orders)
        or any(
            len(sample) != len(samples[0])
            for sample in samples
        )
    ):
        raise ValueError(
            'Order extrapolation history is inconsistent',
        )
    coordinates = [
        mp.mpf(1) / order
        for order in orders
    ]
    target = mp.mpf(1) / target_order
    coefficients: List[mp.mpf] = []
    for index, coordinate in enumerate(
        coordinates
    ):
        numerator = mp.mpf(1)
        denominator = mp.mpf(1)
        for other_index, other in enumerate(
            coordinates
        ):
            if other_index == index:
                continue
            numerator *= target - other
            denominator *= coordinate - other
        coefficients.append(
            numerator / denominator
        )
    return [
        mp.fsum(
            coefficient * sample[index]
            for coefficient, sample in zip(
                coefficients,
                samples,
            )
        )
        for index in range(len(samples[0]))
    ]


def _time_multi_order_start(
    order: int,
    history: Sequence[MinimaxQuadrature],
) -> Optional[
    Tuple[
        List[mp.mpf],
        List[mp.mpf],
        List[mp.mpf],
    ]
]:
    """Extrapolate the next IA1 time grid from certified lower orders.

    High-order time quadratures bifurcate away from the singular solution in
    which the newly inserted node has zero weight.  Nodes and weights vary
    smoothly with inverse order after transformation to logit and logarithmic
    coordinates.  Three-, four-, and five-order predictors are accepted for
    deterministic recovery experiments.  Production continuation uses the
    three most recent orders.  Quantile resampling and inverse-order
    extrapolation stay in the active arbitrary precision, and the joint
    stationary solve corrects the remaining smooth prediction error.  The
    result remains only a seed for the subsequent arbitrary-precision Remez
    solve and independent certificate.
    """

    history_count = len(history)
    if history_count not in (3, 4, 5):
        return None
    ordered = sorted(history, key=lambda item: item.order)
    if (
        [item.order for item in ordered]
        != list(
            range(
                order - history_count,
                order,
            )
        )
        or any(
            item.family != IA1_TIME
            or not item.certificate.passed
            or mp.mpf(item.x_max) != mp.mpf(ordered[-1].x_max)
            for item in ordered
        )
    ):
        return None

    orders = [
        quadrature.order
        for quadrature in ordered
    ]
    logit_samples: List[List[mp.mpf]] = []
    log_weight_samples: List[List[mp.mpf]] = []
    for quadrature in ordered:
        old_nodes = [
            mp.mpf(value)
            for value in quadrature.nodes
        ]
        old_weights = [
            mp.mpf(value)
            for value in quadrature.weights
        ]
        logits = [
            mp.log(
                2 * node / (1 - 2 * node),
            )
            for node in old_nodes
        ]
        logit_samples.append(
            _resample_order_values(
                logits,
                order,
                endpoints=False,
            )
        )
        log_weight_samples.append(
            _resample_order_values(
                [
                    mp.log(weight)
                    for weight in old_weights
                ],
                order,
                endpoints=False,
            )
        )
    predicted_logits = _extrapolate_order_values(
        orders,
        logit_samples,
        order,
    )
    predicted_log_weights = _extrapolate_order_values(
        orders,
        log_weight_samples,
        order,
    )
    nodes = [
        mp.mpf('0.5') / (
            1 + mp.exp(-value)
        )
        for value in predicted_logits
    ]
    weights = [
        mp.exp(value)
        for value in predicted_log_weights
    ]
    normalization = mp.fsum(weights)
    weights = [
        weight / normalization
        for weight in weights
    ]

    reference_count = _expected_alternants(
        IA1_TIME,
        order,
    )
    reference_samples: List[
        List[mp.mpf]
    ] = []
    for quadrature in ordered:
        reference_samples.append(
            _resample_order_values(
                [
                    mp.log1p(mp.mpf(value))
                    for value in quadrature.extrema
                ],
                reference_count,
                endpoints=True,
            )
        )
    references = [
        mp.expm1(value)
        for value in _extrapolate_order_values(
            orders,
            reference_samples,
            order,
        )
    ]
    references[0] = mp.mpf(0)
    references[-1] = mp.mpf(
        ordered[-1].x_max,
    )

    if (
        any(
            not mp.isfinite(value)
            for value in (
                *nodes,
                *weights,
                *references,
            )
        )
        or any(
            right <= left
            for left, right in zip(
                nodes,
                nodes[1:],
            )
        )
        or not all(
            0 < node < mp.mpf('0.5')
            for node in nodes
        )
        or any(
            weight <= 0
            for weight in weights
        )
        or any(
            right <= left
            for left, right in zip(
                references,
                references[1:],
            )
        )
    ):
        return None
    return (
        nodes,
        weights,
        references,
    )


def _time_cutoff_lifted_order_start(
    order: int,
    target_lower: MinimaxQuadrature,
    template_lower: MinimaxQuadrature,
    template_upper: MinimaxQuadrature,
    *,
    scale: mp.mpf = mp.mpf('0.75'),
) -> Optional[
    Tuple[
        List[mp.mpf],
        List[mp.mpf],
        List[mp.mpf],
    ]
]:
    """Transfer a resolved time-grid order step from a larger cutoff.

    At short cutoffs, a high-order quadrature can lie extremely close to the
    singular lower-order branch: inserting a node with a weight comparable to
    the lower-order residual then leaves two lobes numerically collapsed.
    The same order elevation is well resolved at a larger cutoff.  Resample
    both lower-order grids to the requested order and transfer a damped
    fraction of the template's nonlinear displacement in logit, log-weight,
    and ``log1p`` reference coordinates.

    This routine constructs only a starting point.  The joint stationary
    solve, Remez exchange, and independent certificate remain authoritative.
    """

    if (
        order < 2
        or target_lower.family != IA1_TIME
        or template_lower.family != IA1_TIME
        or template_upper.family != IA1_TIME
        or target_lower.order != order - 1
        or template_lower.order != order - 1
        or template_upper.order != order
        or mp.mpf(template_lower.x_max)
        != mp.mpf(template_upper.x_max)
        or mp.mpf(target_lower.x_max)
        >= mp.mpf(template_lower.x_max)
        or not mp.isfinite(scale)
        or scale <= 0
    ):
        return None

    def node_coordinates(
        quadrature: MinimaxQuadrature,
    ) -> List[mp.mpf]:
        return [
            mp.log(
                2 * mp.mpf(value)
                / (1 - 2 * mp.mpf(value))
            )
            for value in quadrature.nodes
        ]

    def weight_coordinates(
        quadrature: MinimaxQuadrature,
    ) -> List[mp.mpf]:
        return [
            mp.log(mp.mpf(value))
            for value in quadrature.weights
        ]

    target_node_baseline = _resample_order_values(
        node_coordinates(target_lower),
        order,
        endpoints=False,
    )
    template_node_baseline = _resample_order_values(
        node_coordinates(template_lower),
        order,
        endpoints=False,
    )
    template_upper_nodes = node_coordinates(
        template_upper,
    )
    predicted_node_coordinates = [
        target
        + scale * (upper - lower)
        for target, lower, upper in zip(
            target_node_baseline,
            template_node_baseline,
            template_upper_nodes,
        )
    ]
    nodes = [
        mp.mpf('0.5') / (1 + mp.exp(-value))
        for value in predicted_node_coordinates
    ]

    target_weight_baseline = _resample_order_values(
        weight_coordinates(target_lower),
        order,
        endpoints=False,
    )
    template_weight_baseline = _resample_order_values(
        weight_coordinates(template_lower),
        order,
        endpoints=False,
    )
    template_upper_weights = weight_coordinates(
        template_upper,
    )
    weights = [
        mp.exp(
            target
            + scale * (upper - lower)
        )
        for target, lower, upper in zip(
            target_weight_baseline,
            template_weight_baseline,
            template_upper_weights,
        )
    ]
    normalization = mp.fsum(weights)
    weights = [
        weight / normalization
        for weight in weights
    ]

    reference_count = _expected_alternants(
        IA1_TIME,
        order,
    )

    def reference_coordinates(
        quadrature: MinimaxQuadrature,
    ) -> List[mp.mpf]:
        return [
            mp.log1p(mp.mpf(value))
            for value in quadrature.extrema
        ]

    target_reference_baseline = _resample_order_values(
        reference_coordinates(target_lower),
        reference_count,
        endpoints=True,
    )
    template_reference_baseline = _resample_order_values(
        reference_coordinates(template_lower),
        reference_count,
        endpoints=True,
    )
    template_upper_references = reference_coordinates(
        template_upper,
    )
    references = [
        mp.expm1(
            target
            + scale * (upper - lower)
        )
        for target, lower, upper in zip(
            target_reference_baseline,
            template_reference_baseline,
            template_upper_references,
        )
    ]
    references[0] = mp.mpf(0)
    references[-1] = mp.mpf(
        target_lower.x_max,
    )

    if (
        any(
            not mp.isfinite(value)
            for value in (
                *nodes,
                *weights,
                *references,
            )
        )
        or any(
            right <= left
            for left, right in zip(
                nodes,
                nodes[1:],
            )
        )
        or not all(
            0 < node < mp.mpf('0.5')
            for node in nodes
        )
        or any(weight <= 0 for weight in weights)
        or any(
            right <= left
            for left, right in zip(
                references,
                references[1:],
            )
        )
    ):
        return None
    return (
        nodes,
        weights,
        references,
    )


def _same_order_cutoff_secant_start(
    previous: MinimaxQuadrature,
    current: MinimaxQuadrature,
    x_max: mp.mpf,
) -> Optional[
    Tuple[
        List[mp.mpf],
        List[mp.mpf],
        List[mp.mpf],
    ]
]:
    """Extrapolate one IA1 branch in the logarithm of its cutoff.

    Nodes and weights are continued in coordinates that preserve their
    constraints.  This is only a starting point for a fully audited Remez
    solve; it is never returned directly as a quadrature.
    """

    if (
        previous.family != current.family
        or previous.order != current.order
        or current.family
        not in (
            IA1_TIME,
            IA1_BOSONIC_FREQUENCY,
        )
        or not (
            mp.mpf(previous.x_max)
            > mp.mpf(current.x_max)
            > x_max
            > 0
        )
        or len(previous.extrema)
        != len(current.extrema)
    ):
        return None

    previous_coordinate = mp.log(
        mp.mpf(previous.x_max),
    )
    current_coordinate = mp.log(
        mp.mpf(current.x_max),
    )
    fraction = (
        mp.log(x_max) - current_coordinate
    ) / (
        current_coordinate
        - previous_coordinate
    )

    def extrapolate(
        old_value: mp.mpf,
        new_value: mp.mpf,
    ) -> mp.mpf:
        return (
            new_value
            + fraction
            * (new_value - old_value)
        )

    nodes: List[mp.mpf] = []
    for index, (old_text, new_text) in enumerate(
        zip(previous.nodes, current.nodes)
    ):
        old = mp.mpf(old_text)
        new = mp.mpf(new_text)
        if (
            current.family
            == IA1_BOSONIC_FREQUENCY
            and index == 0
        ):
            nodes.append(mp.mpf(0))
        elif current.family == IA1_TIME:
            prediction = extrapolate(
                mp.log(2 * old / (1 - 2 * old)),
                mp.log(2 * new / (1 - 2 * new)),
            )
            nodes.append(
                mp.mpf('0.5')
                / (1 + mp.exp(-prediction))
            )
        else:
            nodes.append(
                mp.exp(
                    extrapolate(
                        mp.log(old),
                        mp.log(new),
                    )
                )
            )

    weights = [
        mp.exp(
            extrapolate(
                mp.log(mp.mpf(old)),
                mp.log(mp.mpf(new)),
            )
        )
        for old, new in zip(
            previous.weights,
            current.weights,
        )
    ]
    if current.family == IA1_TIME:
        normalization = mp.fsum(weights)
        weights = [
            value / normalization
            for value in weights
        ]

    references = [
        mp.expm1(
            extrapolate(
                mp.log1p(mp.mpf(old)),
                mp.log1p(mp.mpf(new)),
            )
        )
        for old, new in zip(
            previous.extrema,
            current.extrema,
        )
    ]
    if references:
        if (
            mp.mpf(previous.extrema[0]) == 0
            and mp.mpf(current.extrema[0]) == 0
        ):
            references[0] = mp.mpf(0)
        references[-1] = x_max

    if (
        any(
            not mp.isfinite(value)
            for value in (
                *nodes,
                *weights,
                *references,
            )
        )
        or any(weight <= 0 for weight in weights)
        or any(
            right <= left
            for left, right in zip(
                nodes,
                nodes[1:],
            )
        )
        or any(
            right <= left
            for left, right in zip(
                references,
                references[1:],
            )
        )
        or (
            current.family == IA1_TIME
            and not all(
                0 < node < mp.mpf('0.5')
                for node in nodes
            )
        )
        or (
            current.family
            == IA1_BOSONIC_FREQUENCY
            and (
                not nodes
                or nodes[0] != 0
                or not all(
                    node > 0
                    for node in nodes[1:]
                )
            )
        )
    ):
        return None
    return (
        nodes,
        weights,
        references,
    )


def _bosonic_multi_order_start(
    order: int,
    history: Sequence[MinimaxQuadrature],
) -> Optional[
    Tuple[
        List[mp.mpf],
        List[mp.mpf],
        List[mp.mpf],
    ]
]:
    """Extrapolate positive IA1 frequency poles from lower orders.

    Three-order quadratic continuation acquires the initial high-order branch.
    From order 23 onward, four-order cubic continuation resolves the more
    weakly separated positive poles.
    """

    history_count = len(history)
    if history_count not in (3, 4):
        return None
    ordered = sorted(
        history,
        key=lambda item: item.order,
    )
    if (
        [item.order for item in ordered]
        != list(
            range(
                order - history_count,
                order,
            )
        )
        or any(
            item.family
            != IA1_BOSONIC_FREQUENCY
            or not item.certificate.passed
            or mp.mpf(item.x_max)
            != mp.mpf(ordered[-1].x_max)
            for item in ordered
        )
    ):
        return None

    positive_count = order - 1
    orders = [
        quadrature.order
        for quadrature in ordered
    ]
    node_samples: List[List[mp.mpf]] = []
    weight_samples: List[List[mp.mpf]] = []
    zero_weight_samples: List[
        List[mp.mpf]
    ] = []

    for quadrature in ordered:
        node_samples.append(
            _resample_order_values(
                [
                    mp.log(mp.mpf(value))
                    for value in quadrature.nodes[1:]
                ],
                positive_count,
                endpoints=False,
            )
        )
        weight_samples.append(
            _resample_order_values(
                [
                    mp.log(mp.mpf(value))
                    for value in quadrature.weights[1:]
                ],
                positive_count,
                endpoints=False,
            )
        )
        zero_weight_samples.append(
            [
                mp.log(
                    mp.mpf(
                        quadrature.weights[0],
                    )
                )
            ]
        )

    positive_nodes = [
        mp.exp(value)
        for value in _extrapolate_order_values(
            orders,
            node_samples,
            order,
        )
    ]
    positive_weights = [
        mp.exp(value)
        for value in _extrapolate_order_values(
            orders,
            weight_samples,
            order,
        )
    ]
    zero_weight = mp.exp(
        _extrapolate_order_values(
            orders,
            zero_weight_samples,
            order,
        )[0]
    )
    nodes = [
        mp.mpf(0),
        *positive_nodes,
    ]
    weights = [
        zero_weight,
        *positive_weights,
    ]

    reference_count = _expected_alternants(
        IA1_BOSONIC_FREQUENCY,
        order,
    )
    reference_samples: List[
        List[mp.mpf]
    ] = []
    for quadrature in ordered:
        reference_samples.append(
            _resample_order_values(
                [
                    mp.log1p(mp.mpf(value))
                    for value in quadrature.extrema
                ],
                reference_count,
                endpoints=True,
            )
        )
    references = [
        mp.expm1(value)
        for value in _extrapolate_order_values(
            orders,
            reference_samples,
            order,
        )
    ]
    references[0] = mp.mpf(0)
    references[-1] = mp.mpf(
        ordered[-1].x_max,
    )
    if (
        any(
            not mp.isfinite(value)
            for value in (
                *nodes,
                *weights,
                *references,
            )
        )
        or nodes[0] != 0
        or any(
            right <= left
            for left, right in zip(
                nodes,
                nodes[1:],
            )
        )
        or any(
            weight <= 0
            for weight in weights
        )
        or any(
            right <= left
            for left, right in zip(
                references,
                references[1:],
            )
        )
    ):
        return None
    return (
        nodes,
        weights,
        references,
    )


def _order_history_from_session(
    family: str,
    order: int,
    lower: MinimaxQuadrature,
) -> Optional[List[MinimaxQuadrature]]:
    """Return exact-cutoff predecessors retained by continuation."""

    history_count = (
        3
        if family == IA1_TIME
        else (
            4
            if (
                family
                == IA1_BOSONIC_FREQUENCY
                and order >= 23
            )
            else 3
        )
    )
    selected: Dict[
        int,
        MinimaxQuadrature,
    ] = {lower.order: lower}
    target_cutoff = mp.mpf(lower.x_max)
    for candidate in _SESSION_CACHE.values():
        if (
            candidate.family == family
            and order - history_count
            <= candidate.order
            < order
            and mp.mpf(candidate.x_max) == target_cutoff
            and candidate.certificate.passed
            and (
                candidate.order not in selected
                or candidate.precision
                > selected[candidate.order].precision
            )
        ):
            selected[candidate.order] = candidate
    if any(
        candidate_order not in selected
        for candidate_order in range(
            order - history_count,
            order,
        )
    ):
        return None
    return [
        selected[candidate_order]
        for candidate_order in range(
            order - history_count,
            order,
        )
    ]


def _scaled_cutoff_references(
    previous: MinimaxQuadrature,
    x_max: mp.mpf,
) -> List[mp.mpf]:
    old_cutoff = mp.mpf(previous.x_max)
    scale = mp.log1p(x_max) / mp.log1p(old_cutoff)
    references = [mp.expm1(mp.log1p(mp.mpf(value)) * scale) for value in previous.extrema]
    if references and mp.almosteq(mp.mpf(previous.extrema[-1]), old_cutoff):
        references[-1] = x_max
    return references


def _tail_contracted_cutoff_references(
    previous: MinimaxQuadrature,
    x_max: mp.mpf,
) -> List[mp.mpf]:
    """Preserve in-range extrema and compress only a removed cutoff tail."""

    old_cutoff = mp.mpf(previous.x_max)
    references = [
        mp.mpf(value)
        for value in previous.extrema
    ]
    if (
        not references
        or not 0 < x_max < old_cutoff
        or references[-1] != old_cutoff
    ):
        return _scaled_cutoff_references(
            previous,
            x_max,
        )
    first_removed = next(
        (
            index
            for index, value in enumerate(
                references,
            )
            if value >= x_max
        ),
        len(references),
    )
    if (
        first_removed <= 0
        or first_removed >= len(references)
    ):
        return _scaled_cutoff_references(
            previous,
            x_max,
        )
    anchor = references[first_removed - 1]
    if anchor >= x_max:
        return _scaled_cutoff_references(
            previous,
            x_max,
        )
    old_span = (
        mp.log1p(old_cutoff)
        - mp.log1p(anchor)
    )
    new_span = (
        mp.log1p(x_max)
        - mp.log1p(anchor)
    )
    if old_span <= 0 or new_span <= 0:
        return _scaled_cutoff_references(
            previous,
            x_max,
        )
    contracted = references[:first_removed]
    contracted.extend(
        mp.expm1(
            mp.log1p(anchor)
            + (
                mp.log1p(value)
                - mp.log1p(anchor)
            )
            / old_span
            * new_span
        )
        for value in references[first_removed:]
    )
    contracted[-1] = x_max
    if any(
        right <= left
        for left, right in zip(
            contracted,
            contracted[1:],
        )
    ):
        return _scaled_cutoff_references(
            previous,
            x_max,
        )
    return contracted


def _scaled_cutoff_seed(
    family: str,
    previous: MinimaxQuadrature,
    x_max: mp.mpf,
) -> Tuple[List[mp.mpf], List[mp.mpf]]:
    """Scale node reach while retaining the low-energy part of a grid."""

    nodes = [mp.mpf(value) for value in previous.nodes]
    weights = [mp.mpf(value) for value in previous.weights]
    factor = x_max / mp.mpf(previous.x_max)
    if factor == 1:
        return nodes, weights

    if family == IA1_TIME:
        if len(nodes) == 1:
            nodes[0] /= mp.sqrt(factor)
        else:
            last = len(nodes) - 1
            nodes = [node / mp.power(factor, mp.mpf(last - index) / last) for index, node in enumerate(nodes)]
    elif family == IA1_BOSONIC_FREQUENCY and len(nodes) > 1:
        last = len(nodes) - 1
        nodes = [
            mp.mpf('0'),
            *[node * mp.power(factor, mp.mpf(index) / last) for index, node in enumerate(nodes[1:], start=1)],
        ]
    elif family == F_FREQUENCY:
        if len(nodes) == 1:
            nodes[0] *= mp.sqrt(factor)
        else:
            last = len(nodes) - 1
            nodes = [node * mp.power(factor, mp.mpf(index) / last) for index, node in enumerate(nodes)]
    return nodes, weights


def _bosonic_cutoff_bifurcation_starts(
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
    x_max: mp.mpf,
    name: str,
) -> List[
    Tuple[
        List[mp.mpf],
        List[mp.mpf],
        str,
        Optional[List[mp.mpf]],
    ]
]:
    """Open a collapsed outer lobe during bosonic cutoff contraction.

    Contracting the interval can move the endpoint through the final
    residual zero.  The preceding minimax solution then retains every
    stationary extremum, but two of them have the same sign and the ordinary
    exchange is trapped on the singular, ``2*n - 2`` alternant branch.  A
    perturbation comparable to the minimax residual in the outer-pole
    direction opens that lobe without discarding the accurate inner grid.

    This routine supplies only a deterministic nonlinear-solver seed.  Its
    perturbation is never returned without the full Remez solve and
    independent certificate.
    """

    order = len(nodes)
    expected = _expected_alternants(
        IA1_BOSONIC_FREQUENCY,
        order,
    )
    seed_root_digits = min(
        60,
        max(50, mp.mp.dps // 2),
    )
    baseline_extrema = _all_extrema(
        IA1_BOSONIC_FREQUENCY,
        nodes,
        weights,
        x_max,
        expected,
        multiplier=2,
        root_digits=seed_root_digits,
    )
    baseline_alternants = _alternating_candidates(
        baseline_extrema,
        expected,
    )
    if (
        len(baseline_alternants) == expected
        or len(baseline_alternants) < expected - 2
        or len(baseline_extrema) < expected
        or order < 2
    ):
        return []

    _, endpoint_terms, endpoint_node_derivatives, _, _ = (
        _target_and_terms(
            IA1_BOSONIC_FREQUENCY,
            x_max,
            nodes,
        )
    )
    residual_scale = max(
        abs(value)
        for _, value in baseline_extrema
    )
    endpoint_residual = baseline_extrema[-1][1]
    endpoint_conflict = (
        len(baseline_extrema) >= 2
        and baseline_extrema[-2][1]
        * endpoint_residual
        > 0
    )
    derivatives = (
        (
            'node',
            -weights[-1]
            * nodes[-1]
            * endpoint_node_derivatives[-1],
        ),
        (
            'weight',
            -weights[-1] * endpoint_terms[-1],
        ),
    )
    best_count = len(baseline_alternants)
    best_near_start: Optional[
        Tuple[
            List[mp.mpf],
            List[mp.mpf],
            str,
            Optional[List[mp.mpf]],
        ]
    ] = None
    if best_count >= expected - 1:
        baseline_window = _extrema_window(
            baseline_extrema,
            expected,
        )
        baseline_references = (
            [
                location
                for location, _ in baseline_window
            ]
            if len(baseline_window) == expected
            else _fill_reference_locations(
                baseline_extrema,
                expected,
            )
        )
        best_near_start = (
            list(nodes),
            list(weights),
            f'{name}-outer-baseline-near-split',
            (
                baseline_references
                if len(baseline_references) == expected
                else None
            ),
        )
    for parameter_kind, derivative in derivatives:
        if derivative == 0 or not mp.isfinite(derivative):
            continue
        parameter_scale = residual_scale / abs(derivative)
        perturbations: List[mp.mpf] = []
        if endpoint_conflict:
            # Immediately after the cutoff crosses the final residual zero,
            # the endpoint lobe can be many orders of magnitude smaller than
            # the already equilibrated interior lobes.  Scaling by the global
            # residual then overshoots the narrow topology-opening interval.
            # The residual is exactly linear in a relative weight change and
            # first-order accurate in a relative node change.  Step just
            # beyond its analytically predicted endpoint zero first.
            endpoint_zero = (
                -endpoint_residual / derivative
            )
            if (
                mp.isfinite(endpoint_zero)
                and endpoint_zero != 0
            ):
                perturbations.extend(
                    endpoint_zero * factor
                    for factor in (
                        mp.mpf('1.01'),
                        mp.mpf('1.1'),
                        mp.mpf('1.5'),
                        mp.mpf('2'),
                        mp.mpf('3'),
                    )
                )
        perturbations.extend(
            direction
            * parameter_scale
            * scale_factor
            for scale_factor in (
                mp.mpf('0.1'),
                mp.mpf('0.03'),
                mp.mpf('0.3'),
                mp.mpf('1'),
                mp.mpf('3'),
            )
            for direction in (1, -1)
        )
        unique_perturbations: List[mp.mpf] = []
        for perturbation in perturbations:
            if (
                not mp.isfinite(perturbation)
                or perturbation == 0
                or abs(perturbation)
                >= mp.mpf('0.25')
                or any(
                    mp.almosteq(
                        perturbation,
                        previous,
                    )
                    for previous in (
                        unique_perturbations
                    )
                )
            ):
                continue
            unique_perturbations.append(
                perturbation,
            )
        for perturbation in unique_perturbations:
            factor = 1 + perturbation
            perturbed_nodes = list(nodes)
            perturbed_weights = list(weights)
            if parameter_kind == 'node':
                perturbed_nodes[-1] *= factor
                if perturbed_nodes[-1] <= perturbed_nodes[-2]:
                    continue
            else:
                perturbed_weights[-1] *= factor
                if perturbed_weights[-1] <= 0:
                    continue
            perturbed_extrema = _all_extrema(
                IA1_BOSONIC_FREQUENCY,
                perturbed_nodes,
                perturbed_weights,
                x_max,
                expected,
                multiplier=1,
                root_digits=seed_root_digits,
            )
            perturbed_alternants = (
                _alternating_candidates(
                    perturbed_extrema,
                    expected,
                )
            )
            candidate_count = len(
                perturbed_alternants,
            )
            if candidate_count > best_count:
                best_count = candidate_count
                reference_window = _extrema_window(
                    perturbed_extrema,
                    expected,
                )
                near_references = (
                    [
                        location
                        for location, _ in (
                            reference_window
                        )
                    ]
                    if len(reference_window)
                    == expected
                    else _fill_reference_locations(
                        perturbed_extrema,
                        expected,
                    )
                )
                best_near_start = (
                    perturbed_nodes,
                    perturbed_weights,
                    (
                        f'{name}-outer-{parameter_kind}'
                        '-near-split'
                    ),
                    (
                        near_references
                        if len(near_references)
                        == expected
                        else None
                    ),
                )
            if len(perturbed_alternants) == expected:
                perturbed_extrema = _all_extrema(
                    IA1_BOSONIC_FREQUENCY,
                    perturbed_nodes,
                    perturbed_weights,
                    x_max,
                    expected,
                    multiplier=2,
                    root_digits=seed_root_digits,
                )
                perturbed_alternants = (
                    _alternating_candidates(
                        perturbed_extrema,
                        expected,
                    )
                )
                if (
                    len(perturbed_alternants)
                    != expected
                ):
                    continue
                if os.environ.get(
                    'FCDMFT_MINIMAX_PROGRESS',
                ):
                    print(
                        '[minimax] bosonic cutoff '
                        f'bifurcation {best_count}/{expected} '
                        f'kind={parameter_kind} '
                        'perturbation='
                        f'{_mp_string(perturbation, 8)}',
                        flush=True,
                    )
                return [
                    (
                        perturbed_nodes,
                        perturbed_weights,
                        (
                            f'{name}-outer-{parameter_kind}'
                            '-split'
                        ),
                        [
                            location
                            for location, _ in (
                                perturbed_alternants
                            )
                        ],
                    )
                ]
    if os.environ.get(
        'FCDMFT_MINIMAX_PROGRESS',
    ):
        print(
            '[minimax] bosonic cutoff bifurcation '
            f'best={best_count}/{expected}',
            flush=True,
        )
    if (
        best_near_start is not None
        and best_count >= expected - 1
    ):
        return [best_near_start]
    return []


def _time_cutoff_bifurcation_starts(
    nodes: Sequence[mp.mpf],
    weights: Sequence[mp.mpf],
    x_max: mp.mpf,
    name: str,
    reference_hint: Optional[
        Sequence[mp.mpf]
    ] = None,
) -> List[
    Tuple[
        List[mp.mpf],
        List[mp.mpf],
        str,
        Optional[List[mp.mpf]],
    ]
]:
    """Open the endpoint lobe during IA1 time-cutoff contraction.

    Restricting a certified time grid just beyond its final residual zero
    leaves every stationary point in place, but gives the new endpoint the
    same sign as the preceding extremum.  The endpoint residual is much
    smaller than the equilibrated interior error at that instant.  Rank
    relative node and weight directions by the perturbation that zeros the
    endpoint, then step just across that zero.  This preserves all interior
    lobes and gives the joint Remez solve a nonsingular full alternant.
    """

    order = len(nodes)
    expected = _expected_alternants(
        IA1_TIME,
        order,
    )
    seed_root_digits = min(
        60,
        max(50, mp.mp.dps // 2),
    )

    def seed_extrema(
        candidate_nodes: Sequence[mp.mpf],
        candidate_weights: Sequence[mp.mpf],
        *,
        multiplier: int,
    ) -> List[Tuple[mp.mpf, mp.mpf]]:
        hinted = (
            _extrema_from_reference_brackets(
                IA1_TIME,
                candidate_nodes,
                candidate_weights,
                x_max,
                reference_hint,
                expected,
                root_digits=min(
                    20,
                    seed_root_digits,
                ),
            )
            if reference_hint is not None
            else None
        )
        if hinted is not None:
            return hinted
        return _all_extrema(
            IA1_TIME,
            candidate_nodes,
            candidate_weights,
            x_max,
            expected,
            multiplier=multiplier,
            root_digits=seed_root_digits,
        )

    baseline_extrema = seed_extrema(
        nodes,
        weights,
        multiplier=2,
    )
    baseline_alternants = _alternating_candidates(
        baseline_extrema,
        expected,
    )
    if (
        len(baseline_alternants) == expected
        or len(baseline_alternants)
        < expected - 1
        or len(baseline_extrema) < expected
        or len(baseline_extrema) < 2
        or baseline_extrema[-2][1]
        * baseline_extrema[-1][1]
        <= 0
    ):
        return []

    endpoint_residual = baseline_extrema[-1][1]
    (
        _,
        endpoint_terms,
        endpoint_node_derivatives,
        _,
        _,
    ) = _target_and_terms(
        IA1_TIME,
        x_max,
        nodes,
    )
    probes: List[
        Tuple[
            mp.mpf,
            str,
            int,
            mp.mpf,
        ]
    ] = []
    for index, (
        node,
        weight,
        term,
        node_derivative,
    ) in enumerate(
        zip(
            nodes,
            weights,
            endpoint_terms,
            endpoint_node_derivatives,
        )
    ):
        for parameter_kind, sensitivity in (
            (
                'weight',
                -weight * term,
            ),
            (
                'node',
                -weight
                * node
                * node_derivative,
            ),
        ):
            if (
                sensitivity == 0
                or not mp.isfinite(sensitivity)
            ):
                continue
            endpoint_zero = (
                -endpoint_residual / sensitivity
            )
            if (
                not mp.isfinite(endpoint_zero)
                or endpoint_zero == 0
                or abs(endpoint_zero)
                >= mp.mpf('0.25')
            ):
                continue
            probes.append(
                (
                    abs(endpoint_zero),
                    parameter_kind,
                    index,
                    endpoint_zero,
                )
            )
    probes.sort(
        key=lambda item: (
            item[0],
            item[1] != 'weight',
            item[2],
        )
    )
    for (
        _,
        parameter_kind,
        parameter_index,
        endpoint_zero,
    ) in probes:
        for scale in (
            mp.mpf('1.01'),
            mp.mpf('1.1'),
            mp.mpf('1.5'),
            mp.mpf('2'),
            mp.mpf('3'),
        ):
            perturbation = (
                endpoint_zero * scale
            )
            factor = 1 + perturbation
            if (
                factor <= 0
                or abs(perturbation)
                >= mp.mpf('0.25')
            ):
                continue
            perturbed_nodes = list(nodes)
            perturbed_weights = list(weights)
            if parameter_kind == 'weight':
                perturbed_weights[
                    parameter_index
                ] *= factor
            else:
                perturbed_nodes[
                    parameter_index
                ] *= factor
                if (
                    perturbed_nodes[
                        parameter_index
                    ]
                    <= (
                        mp.mpf('0')
                        if parameter_index == 0
                        else perturbed_nodes[
                            parameter_index - 1
                        ]
                    )
                    or perturbed_nodes[
                        parameter_index
                    ]
                    >= (
                        mp.mpf('0.5')
                        if parameter_index
                        == order - 1
                        else perturbed_nodes[
                            parameter_index + 1
                        ]
                    )
                ):
                    continue
            screening_extrema = seed_extrema(
                perturbed_nodes,
                perturbed_weights,
                multiplier=1,
            )
            screening_alternants = (
                _alternating_candidates(
                    screening_extrema,
                    expected,
                )
            )
            if (
                len(screening_alternants)
                != expected
            ):
                continue
            audited_extrema = seed_extrema(
                perturbed_nodes,
                perturbed_weights,
                multiplier=2,
            )
            audited_alternants = (
                _alternating_candidates(
                    audited_extrema,
                    expected,
                )
            )
            if len(audited_alternants) != expected:
                continue
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS',
            ):
                print(
                    '[minimax] time cutoff '
                    f'bifurcation {expected}/{expected} '
                    f'kind={parameter_kind} '
                    f'index={parameter_index} '
                    'perturbation='
                    f'{_mp_string(perturbation, 8)}',
                    flush=True,
                )
            return [
                (
                    perturbed_nodes,
                    perturbed_weights,
                    (
                        f'{name}-endpoint-'
                        f'{parameter_kind}-'
                        f'{parameter_index}-split'
                    ),
                    [
                        location
                        for location, _ in (
                            audited_alternants
                        )
                    ],
                )
            ]
    return []


def _direct_cutoff_seed(
    family: str,
    previous: MinimaxQuadrature,
    x_max: mp.mpf,
) -> Optional[
    Tuple[
        List[mp.mpf],
        List[mp.mpf],
        List[mp.mpf],
    ]
]:
    """Keep the converged inner grid and append the newly active tail lobe."""

    nodes = [mp.mpf(value) for value in previous.nodes]
    weights = [mp.mpf(value) for value in previous.weights]
    expected = _expected_alternants(
        family,
        previous.order,
    )
    previous_references = [
        mp.mpf(value)
        for value in previous.extrema
    ]
    if (
        x_max < mp.mpf(previous.x_max)
        and len(previous_references) == expected
        and previous_references[-1] <= x_max
    ):
        # A cutoff above the outermost certified alternant does not change the
        # minimax solution.  Retaining the exact alternant is also more robust
        # than rediscovering tiny tail lobes on a newly spaced search mesh.
        # The target-cutoff certificate still audits the complete interval
        # before this seed can be returned.
        return (
            nodes,
            weights,
            previous_references,
        )
    if (
        x_max < mp.mpf(previous.x_max)
        and len(previous_references) == expected
    ):
        # A modest contraction often removes only part of the endpoint lobe:
        # the unchanged poles and weights can still expose the complete
        # alternant on the target interval even though the old endpoint itself
        # lies outside it.  Retain those *actual* target extrema when possible.
        # Moving every reference geometrically creates large artificial
        # derivative residuals and can obscure an otherwise nearby branch.
        target_extrema = _all_extrema(
            family,
            nodes,
            weights,
            x_max,
            expected,
            multiplier=2,
        )
        target_alternants = _alternating_candidates(
            target_extrema,
            expected,
        )
        if len(target_alternants) == expected:
            return (
                nodes,
                weights,
                [
                    location
                    for location, _ in target_alternants
                ],
            )
        # When the endpoint itself is an alternant, contract the reference
        # geometry but leave the already optimized poles and weights intact.
        # Scaling the poles at the same time can erase several interior lobes;
        # fixed-reference Newton is better conditioned when only the interval
        # is deformed.
        return (
            nodes,
            weights,
            (
                _tail_contracted_cutoff_references(
                    previous,
                    x_max,
                )
                if family == IA1_TIME
                else _scaled_cutoff_references(
                    previous,
                    x_max,
                )
            ),
        )
    extrema = _all_extrema(
        family,
        nodes,
        weights,
        x_max,
        expected,
        multiplier=2,
    )
    alternating = _alternating_candidates(
        extrema,
        expected,
    )
    if len(alternating) != expected:
        return None
    return (
        nodes,
        weights,
        [location for location, _ in alternating],
    )


def _order_continuation_starts(
    family: str,
    order: int,
    lower: MinimaxQuadrature,
    history: Optional[
        Sequence[MinimaxQuadrature]
    ] = None,
) -> List[Tuple[List[mp.mpf], List[mp.mpf], str, Optional[List[mp.mpf]]]]:
    lifted_nodes, lifted_weights = _lift_lower_order_seed(family, order, lower)
    expanded_references = _expanded_lower_references(lower)
    split_starts = _split_lower_order_seeds(
        family,
        order,
        lower,
    )
    starts: List[Tuple[List[mp.mpf], List[mp.mpf], str, Optional[List[mp.mpf]]]] = []
    if family == IA1_TIME:
        if order >= 11:
            time_history = (
                list(history)
                if history is not None
                else _order_history_from_session(
                    family,
                    order,
                    lower,
                )
            )
            multi_order = _time_multi_order_start(
                order,
                time_history,
            ) if time_history is not None else None
            if multi_order is not None:
                (
                    multi_nodes,
                    multi_weights,
                    multi_references,
                ) = multi_order
                starts.append(
                    (
                        multi_nodes,
                        multi_weights,
                        'logit-multi-order',
                        multi_references,
                    )
                )
        if order >= 16:
            least_squares = (
                _least_squares_time_seed(
                    order,
                    lower,
                )
            )
            if least_squares is not None:
                (
                    least_squares_nodes,
                    least_squares_weights,
                ) = least_squares
                expected = _expected_alternants(
                    family,
                    order,
                )
                least_squares_extrema = _all_extrema(
                    family,
                    least_squares_nodes,
                    least_squares_weights,
                    mp.mpf(lower.x_max),
                    expected,
                )
                least_squares_alternants = (
                    _alternating_candidates(
                        least_squares_extrema,
                        expected,
                    )
                )
                least_squares_references = (
                    [
                        location
                        for location, _ in (
                            least_squares_alternants
                        )
                    ]
                    if len(
                        least_squares_alternants
                    )
                    == expected
                    else _interpolated_lower_references(
                        lower,
                    )
                )
                starts.append(
                    (
                        least_squares_nodes,
                        least_squares_weights,
                        'least-squares-bifurcation',
                        least_squares_references,
                    )
                )
        formatted_split_starts = [
            (
                nodes,
                weights,
                name,
                expanded_references,
            )
            for nodes, weights, name in split_starts
        ]
        if order >= 24:
            starts = [
                *formatted_split_starts,
                *starts,
            ]
        else:
            starts.extend(
                formatted_split_starts,
            )
    if family == IA1_BOSONIC_FREQUENCY:
        if order >= 15:
            bosonic_history = (
                list(history)
                if history is not None
                else _order_history_from_session(
                    family,
                    order,
                    lower,
                )
            )
            multi_order = (
                _bosonic_multi_order_start(
                    order,
                    bosonic_history,
                )
                if bosonic_history is not None
                else None
            )
            if multi_order is not None:
                (
                    multi_nodes,
                    multi_weights,
                    multi_references,
                ) = multi_order
                starts.append(
                    (
                        multi_nodes,
                        multi_weights,
                        'log-multi-order',
                        multi_references,
                    )
                )
        balanced_bosonic = (
            None
            if os.environ.get(
                'FCDMFT_MINIMAX_SKIP_BOSONIC_BALANCED',
            )
            else _interval_balanced_bosonic_seed(
                order,
                mp.mpf(lower.x_max),
            )
        )
        if balanced_bosonic is not None:
            balanced_nodes, balanced_weights = (
                balanced_bosonic
            )
            expected = _expected_alternants(
                family,
                order,
            )
            seed_root_digits = min(
                60,
                max(50, mp.mp.dps // 2),
            )
            # The exact Stieltjes bootstrap starts with zero-pole weight one,
            # which makes the residual vanish at x=0.  Restore the boundary
            # lobe before searching for the remaining order-bifurcation lobe;
            # otherwise the perturbation search is structurally capped at
            # ``expected - 2`` alternating extrema.
            balanced_weights = (
                _balance_bosonic_boundary_weight(
                    balanced_nodes,
                    balanced_weights,
                    mp.mpf(lower.x_max),
                    expected,
                )
            )
            # The derivative Stieltjes fit can be so accurate that one
            # residual lobe is exactly collapsed.  A controlled low-precision
            # round-trip opens that degenerate basin without supplying any
            # accuracy to the final result; all subsequent work and the
            # certificate remain in the active mpmath precision.
            rounded_starts: List[
                Tuple[
                    List[mp.mpf],
                    List[mp.mpf],
                    str,
                    Optional[List[mp.mpf]],
                ]
            ] = []
            (
                bifurcation_starts,
                best_bifurcation_count,
            ) = _bosonic_balanced_bifurcation_starts(
                balanced_nodes,
                balanced_weights,
                mp.mpf(lower.x_max),
                mp.mpf(lower.worst_case_error),
                expected,
            )
            if os.environ.get(
                'FCDMFT_MINIMAX_PROGRESS'
            ):
                print(
                    '[minimax] bosonic bifurcation search '
                    f'best={best_bifurcation_count}/{expected} '
                    f'accepted={len(bifurcation_starts)}',
                    flush=True,
                )
            for bootstrap_digits in (8, 10, 12, 14):
                rounded_nodes = [
                    mp.mpf(
                        _mp_string(
                            value,
                            bootstrap_digits,
                        )
                    )
                    for value in balanced_nodes
                ]
                rounded_weights = [
                    mp.mpf(
                        _mp_string(
                            value,
                            bootstrap_digits,
                        )
                    )
                    for value in balanced_weights
                ]
                rounded_extrema = _all_extrema(
                    family,
                    rounded_nodes,
                    rounded_weights,
                    mp.mpf(lower.x_max),
                    expected,
                    multiplier=2,
                    root_digits=seed_root_digits,
                )
                rounded_alternants = (
                    _alternating_candidates(
                        rounded_extrema,
                        expected,
                    )
                )
                if os.environ.get(
                    'FCDMFT_MINIMAX_PROGRESS'
                ):
                    print(
                        '[minimax] bosonic rounded bootstrap '
                        f'digits={bootstrap_digits} '
                        f'extrema={len(rounded_extrema)} '
                        f'alternating={len(rounded_alternants)}/'
                        f'{expected}',
                        flush=True,
                    )
                if len(rounded_alternants) == expected:
                    rounded_starts.append(
                        (
                            rounded_nodes,
                            rounded_weights,
                            (
                                'derivative-balanced-'
                                f'rounded-{bootstrap_digits}'
                            ),
                            [
                                location
                                for location, _ in rounded_alternants
                            ],
                        )
                    )
            balanced_extrema = _all_extrema(
                family,
                balanced_nodes,
                balanced_weights,
                mp.mpf(lower.x_max),
                expected,
                root_digits=seed_root_digits,
            )
            if os.environ.get('FCDMFT_MINIMAX_PROGRESS'):
                extrema_preview = ', '.join(
                    f'{_mp_string(location, 5)}:'
                    f'{_mp_string(value, 5)}'
                    for location, value in balanced_extrema[
                        : min(5, len(balanced_extrema))
                    ]
                )
                print(
                    '[minimax] bosonic bootstrap '
                    f'w0={_mp_string(balanced_weights[0], 12)} '
                    f'extrema={len(balanced_extrema)} '
                    f'first=[{extrema_preview}]',
                    flush=True,
                )
            extrema_references = _fill_reference_locations(
                _extrema_window(
                    balanced_extrema,
                    expected,
                ),
                expected,
            )
            gap_reference_starts: List[
                Tuple[
                    List[mp.mpf],
                    List[mp.mpf],
                    str,
                    Optional[List[mp.mpf]],
                ]
            ] = []
            if len(balanced_extrema) == expected - 1:
                locations = [
                    location
                    for location, _ in balanced_extrema
                ]
                transformed_locations = [
                    mp.log1p(location)
                    for location in locations
                ]
                ranked_gaps = sorted(
                    range(len(locations) - 1),
                    key=lambda index: (
                        transformed_locations[index + 1]
                        - transformed_locations[index]
                    ),
                    reverse=True,
                )
                # Rank zero is the same widest-gap start produced by
                # ``_fill_reference_locations``.  Try several independent
                # one-lobe bifurcations because the collapsed derivative-fit
                # lobe is not necessarily the geometrically widest interval.
                for rank, gap_index in enumerate(
                    ranked_gaps[1:7],
                    start=1,
                ):
                    midpoint = mp.expm1(
                        (
                            transformed_locations[gap_index]
                            + transformed_locations[gap_index + 1]
                        )
                        / 2,
                    )
                    references = (
                        locations[: gap_index + 1]
                        + [midpoint]
                        + locations[gap_index + 1 :]
                    )
                    gap_reference_starts.append(
                        (
                            list(balanced_nodes),
                            list(balanced_weights),
                            (
                                'derivative-balanced-gap-'
                                f'{rank}'
                            ),
                            references,
                        )
                    )
            starts.extend(
                [
                    *bifurcation_starts,
                    *rounded_starts,
                    (
                        list(balanced_nodes),
                        list(balanced_weights),
                        'derivative-balanced-extrema',
                        extrema_references,
                    ),
                    *gap_reference_starts,
                    (
                        balanced_nodes,
                        balanced_weights,
                        'derivative-balanced-interpolated',
                        _interpolated_lower_references(
                            lower,
                        ),
                    ),
                ]
            )
    if family == F_FREQUENCY:
        _cache_fermi_interpolation_from_quadrature(
            lower,
        )
        balanced = (
            _interval_balanced_fermi_seed(
                order,
                mp.mpf(lower.x_max),
            )
            if (
                not os.environ.get(
                    'FCDMFT_MINIMAX_SKIP_FERMI_BALANCED',
                )
            )
            else None
        )
        if balanced is not None:
            balanced_nodes, balanced_weights = balanced
            expected = _expected_alternants(family, order)
            balanced_extrema = _all_extrema(
                family,
                balanced_nodes,
                balanced_weights,
                mp.mpf(lower.x_max),
                expected,
            )
            balanced_alternants = _alternating_candidates(
                balanced_extrema,
                expected,
            )
            balanced_references = (
                [location for location, _ in balanced_alternants] if len(balanced_alternants) == expected else None
            )
            starts.append(
                (
                    balanced_nodes,
                    balanced_weights,
                    'interval-balanced',
                    balanced_references,
                )
            )
            if balanced_references is None:
                # At the float64 floor the rational bootstrap can have very
                # accurate poles while roundoff obscures the signs of its
                # smallest lobes.  Pair those poles with two deterministic
                # continuations of the certified lower-order alternant; the
                # high-precision linear start restores the alternating
                # amplitude before the nonlinear solve.
                starts.extend(
                    [
                        (
                            list(balanced_nodes),
                            list(balanced_weights),
                            'interval-balanced-interpolated',
                            _interpolated_lower_references(lower),
                        ),
                        (
                            list(balanced_nodes),
                            list(balanced_weights),
                            'interval-balanced-expanded',
                            expanded_references,
                        ),
                    ]
                )
    if family in (IA1_BOSONIC_FREQUENCY, F_FREQUENCY):
        old_pade = np.asarray([float(value) for value in _pade_frequency_nodes(family, lower.order) if value > 0])
        new_pade = np.asarray([float(value) for value in _pade_frequency_nodes(family, order) if value > 0])
        old_nodes = np.asarray([float(value) for value in lower.nodes if float(value) > 0.0])
        if (
            old_pade.size
            and old_nodes.size == old_pade.size
            and new_pade.size
        ):
            log_deformation = np.log(old_nodes / old_pade)
            warped_positive = new_pade * np.exp(
                np.interp(
                    np.log(new_pade),
                    np.log(old_pade),
                    log_deformation,
                )
            )
            warped_nodes = [
                mp.mpf(str(value))
                for value in warped_positive
            ]
            if family == IA1_BOSONIC_FREQUENCY:
                warped_nodes.insert(0, mp.mpf('0'))
            warped_weights = _positive_float64_weight_fit(
                family,
                warped_nodes,
                mp.mpf(lower.x_max),
            )
            starts.append(
                (
                    warped_nodes,
                    warped_weights,
                    'spectral-warp',
                    _interpolated_lower_references(lower),
                )
            )
            starts.append(
                (
                    list(warped_nodes),
                    list(warped_weights),
                    'spectral-warp-chebyshev',
                    None,
                )
            )
    starts.extend(
        [
            (
                list(lifted_nodes),
                list(lifted_weights),
                'order-interpolated',
                _interpolated_lower_references(lower),
            ),
            (
                list(lifted_nodes),
                list(lifted_weights),
                'order-expanded',
                expanded_references,
            ),
            (
                lifted_nodes,
                lifted_weights,
                'order-continuation',
                None,
            ),
        ]
    )
    starts.extend(
        (nodes, weights, name, expanded_references)
        for nodes, weights, name in split_starts
        if family != IA1_TIME
    )
    return starts


def _certify_unchanged_cutoff_extension(
    family: str,
    order: int,
    previous: MinimaxQuadrature,
    x_max: mp.mpf,
    dps: int,
    tolerance: mp.mpf,
) -> Optional[MinimaxQuadrature]:
    """Reuse a grid when the enlarged interval adds no active error lobe."""

    nodes = [mp.mpf(value) for value in previous.nodes]
    weights = [mp.mpf(value) for value in previous.weights]
    expected = _expected_alternants(family, order)
    audited_extrema = _all_extrema(
        family,
        nodes,
        weights,
        x_max,
        expected,
        multiplier=2,
    )
    alternating = _alternating_candidates(audited_extrema, expected)
    if len(alternating) != expected:
        return None
    magnitudes = [abs(value) for _, value in alternating]
    maximum = max(abs(value) for _, value in audited_extrema)
    previous_error = mp.mpf(previous.worst_case_error)
    relative_limit = max(
        100 * mp.sqrt(tolerance),
        mp.power(10, -min(20, max(10, dps // 4))),
    )
    spread = (max(magnitudes) - min(magnitudes)) / max(magnitudes)
    if maximum > previous_error * (1 + relative_limit) or spread > relative_limit:
        return None
    iterate = _Iterate(
        nodes=nodes,
        weights=weights,
        error=mp.fsum(magnitudes) / len(magnitudes),
        references=[location for location, _ in alternating],
        signs=[1 if value > 0 else -1 for _, value in alternating],
    )
    try:
        return _certify(
            family,
            order,
            x_max,
            iterate,
            audited_extrema,
            dps,
            tolerance,
            restart_count=0,
        )
    except _AttemptFailure:
        return None


def generate_remez_quadrature(
    family: str,
    order: int,
    x_max_string: str,
    *,
    dps: int,
    tol: str,
    seed: Optional[Any],
    _allow_continuation: bool = True,
    _allow_cutoff_continuation: bool = True,
) -> MinimaxQuadrature:
    """Generate a quadrature at one fixed arbitrary precision."""

    with mp.workdps(dps):
        cutoff_factor = mp.mpf('2')
        x_max = mp.mpf(x_max_string)
        tolerance = mp.mpf(tol)
        if tolerance <= 0:
            raise ValueError('tol must be positive')
        if tolerance >= mp.mpf('1e-8'):
            raise ValueError('tol must be smaller than 1e-8 for a certified grid')
        # Do not request more correct digits than the working context can carry.
        tolerance = max(tolerance, mp.power(10, -dps + 15))
        cache_key = (
            family,
            order,
            _mp_string(x_max, min(dps, 60)),
            dps,
            _mp_string(tolerance, min(dps, 60)),
        )
        if seed is None and cache_key in _SESSION_CACHE:
            return _SESSION_CACHE[cache_key]

        failures: List[Dict[str, Any]] = []
        last_iterate: Optional[_Iterate] = None
        starts: List[Tuple[List[mp.mpf], List[mp.mpf], str, Optional[List[mp.mpf]]]] = []

        def cutoff_lifted_time_start(
            lower_grid: MinimaxQuadrature,
        ) -> Optional[
            Union[
                MinimaxQuadrature,
                Tuple[
                    List[mp.mpf],
                    List[mp.mpf],
                    str,
                    Optional[List[mp.mpf]],
                ],
            ]
        ]:
            """Build the resolved high-cutoff order branch when needed."""

            if (
                family != IA1_TIME
                or order < 25
                or mp.mpf(lower_grid.worst_case_error)
                >= mp.sqrt(tolerance)
                or os.environ.get(
                    'FCDMFT_MINIMAX_DISABLE_CUTOFF_LIFTED_ORDER',
                )
            ):
                return None
            template_cutoff = mp.mpf(
                os.environ.get(
                    'FCDMFT_MINIMAX_TIME_ORDER_TEMPLATE_CUTOFF',
                    '10000',
                )
            )
            template_scale = mp.mpf(
                os.environ.get(
                    'FCDMFT_MINIMAX_TIME_ORDER_TEMPLATE_SCALE',
                    '0.75',
                )
            )
            if (
                not x_max < template_cutoff <= mp.mpf('1e6')
                or template_scale <= 0
            ):
                return None

            def lifted_mapping(
                target_lower: MinimaxQuadrature,
            ) -> Optional[Dict[str, Any]]:
                lifted = _time_cutoff_lifted_order_start(
                    order,
                    target_lower,
                    template_lower,
                    template_upper,
                    scale=template_scale,
                )
                if lifted is None:
                    return None
                nodes, weights, references = lifted
                return {
                    'nodes': [
                        _mp_string(value, dps)
                        for value in nodes
                    ],
                    'weights': [
                        _mp_string(value, dps)
                        for value in weights
                    ],
                    'references': [
                        _mp_string(value, dps)
                        for value in references
                    ],
                    '_start_name': 'cutoff-lifted-order',
                }

            def solve_lifted_order_at(
                cutoff: mp.mpf,
                lower_seed: MinimaxQuadrature,
            ) -> Tuple[
                MinimaxQuadrature,
                MinimaxQuadrature,
            ]:
                cutoff_text = _mp_string(
                    cutoff,
                    min(dps, 60),
                )
                lower_cache_key = (
                    family,
                    order - 1,
                    cutoff_text,
                    dps,
                    _mp_string(
                        tolerance,
                        min(dps, 60),
                    ),
                )
                lower_at_cutoff = (
                    _SESSION_CACHE.get(
                        lower_cache_key,
                    )
                )
                if lower_at_cutoff is None:
                    lower_at_cutoff = generate_remez_quadrature(
                        family,
                        order - 1,
                        cutoff_text,
                        dps=dps,
                        tol=tol,
                        seed=lower_seed,
                        _allow_continuation=True,
                        _allow_cutoff_continuation=False,
                    )
                start = lifted_mapping(
                    lower_at_cutoff,
                )
                if start is None:
                    raise MinimaxConvergenceError(
                        'Could not construct a cutoff-lifted '
                        'time-grid start',
                    )
                upper_cache_key = (
                    family,
                    order,
                    cutoff_text,
                    dps,
                    _mp_string(
                        tolerance,
                        min(dps, 60),
                    ),
                )
                upper_at_cutoff = (
                    _SESSION_CACHE.get(
                        upper_cache_key,
                    )
                )
                if upper_at_cutoff is None:
                    upper_at_cutoff = generate_remez_quadrature(
                        family,
                        order,
                        cutoff_text,
                        dps=dps,
                        tol=tol,
                        seed=start,
                        _allow_continuation=False,
                        _allow_cutoff_continuation=False,
                    )
                return (
                    lower_at_cutoff,
                    upper_at_cutoff,
                )

            try:
                template_key = _mp_string(
                    template_cutoff,
                    60,
                )
                template_lower = (
                    _TIME_ORDER_TEMPLATE_CACHE.get(
                        (
                            order - 1,
                            template_key,
                        )
                    )
                )
                if template_lower is None:
                    template_lower = generate_remez_quadrature(
                        family,
                        order - 1,
                        _mp_string(
                            template_cutoff,
                            min(dps, 60),
                        ),
                        dps=dps,
                        tol=tol,
                        seed=None,
                        _allow_continuation=True,
                        _allow_cutoff_continuation=False,
                    )
                template_upper = (
                    _TIME_ORDER_TEMPLATE_CACHE.get(
                        (
                            order,
                            template_key,
                        )
                    )
                )
                if template_upper is None:
                    template_upper = generate_remez_quadrature(
                        family,
                        order,
                        _mp_string(
                            template_cutoff,
                            min(dps, 60),
                        ),
                        dps=dps,
                        tol=tol,
                        seed=template_lower,
                        _allow_continuation=True,
                        _allow_cutoff_continuation=False,
                    )
                bridge_trigger = mp.mpf(
                    os.environ.get(
                        'FCDMFT_MINIMAX_TIME_ORDER_BRIDGE_TRIGGER',
                        '20',
                    )
                )
                bridge_ratio = mp.mpf(
                    os.environ.get(
                        'FCDMFT_MINIMAX_TIME_ORDER_BRIDGE_RATIO',
                        '10',
                    )
                )
                initial_factor = mp.mpf(
                    os.environ.get(
                        'FCDMFT_MINIMAX_TIME_ORDER_BRIDGE_INITIAL_FACTOR',
                        '1.1',
                    )
                )
                continuation_factor = mp.mpf(
                    os.environ.get(
                        'FCDMFT_MINIMAX_TIME_ORDER_BRIDGE_FACTOR',
                        '1.05',
                    )
                )
                use_bridge = (
                    template_cutoff / x_max
                    > bridge_trigger
                    and not os.environ.get(
                        'FCDMFT_MINIMAX_DISABLE_TIME_ORDER_BRIDGE',
                    )
                )
                if use_bridge:
                    if (
                        bridge_trigger <= 1
                        or bridge_ratio <= 1
                        or initial_factor <= 1
                        or continuation_factor <= 1
                    ):
                        raise MinimaxConvergenceError(
                            'Invalid time-grid cutoff bridge settings',
                        )
                    first_cutoff = mp.mpf(
                        os.environ.get(
                            'FCDMFT_MINIMAX_TIME_ORDER_BRIDGE_FIRST_CUTOFF',
                            _mp_string(
                                template_cutoff
                                / bridge_ratio,
                                min(dps, 60),
                            ),
                        )
                    )
                    if not x_max < first_cutoff < template_cutoff:
                        raise MinimaxConvergenceError(
                            'Time-grid cutoff bridge is outside '
                            'the target/template interval',
                        )
                    second_cutoff = mp.mpf(
                        os.environ.get(
                            'FCDMFT_MINIMAX_TIME_ORDER_BRIDGE_SECOND_CUTOFF',
                            _mp_string(
                                first_cutoff
                                / initial_factor,
                                min(dps, 60),
                            ),
                        )
                    )
                    if not x_max < second_cutoff < first_cutoff:
                        raise MinimaxConvergenceError(
                            'Time-grid cutoff bridge requires two '
                            'interior cutoffs',
                        )
                    if os.environ.get(
                        'FCDMFT_MINIMAX_PROGRESS',
                    ):
                        print(
                            '[minimax] time-grid order bridge '
                            f'x_max={_mp_string(first_cutoff, 16)},'
                            f'{_mp_string(second_cutoff, 16)} '
                            f'target={_mp_string(x_max, 16)}',
                            flush=True,
                        )
                    first_lower, first_upper = (
                        solve_lifted_order_at(
                            first_cutoff,
                            lower_grid,
                        )
                    )
                    _, second_upper = (
                        solve_lifted_order_at(
                            second_cutoff,
                            first_lower,
                        )
                    )
                    previous = first_upper
                    current = second_upper
                    while mp.mpf(current.x_max) > x_max:
                        current_cutoff = mp.mpf(
                            current.x_max,
                        )
                        next_cutoff = max(
                            x_max,
                            current_cutoff
                            / continuation_factor,
                        )
                        next_grid = None
                        for step_retry in range(8):
                            next_cutoff_text = _mp_string(
                                next_cutoff,
                                min(dps, 60),
                            )
                            solver_cutoff = mp.mpf(
                                next_cutoff_text,
                            )
                            secant = (
                                _same_order_cutoff_secant_start(
                                    previous,
                                    current,
                                    solver_cutoff,
                                )
                            )
                            if secant is None:
                                raise MinimaxConvergenceError(
                                    'Could not construct a same-order '
                                    'time-grid cutoff secant',
                                )
                            (
                                secant_nodes,
                                secant_weights,
                                secant_references,
                            ) = secant
                            secant_seed = {
                                'nodes': [
                                    _mp_string(value, dps)
                                    for value in secant_nodes
                                ],
                                'weights': [
                                    _mp_string(value, dps)
                                    for value in secant_weights
                                ],
                                'references': [
                                    _mp_string(value, dps)
                                    for value in secant_references
                                ],
                                '_start_name': 'same-order-secant',
                            }
                            try:
                                next_grid = generate_remez_quadrature(
                                    family,
                                    order,
                                    next_cutoff_text,
                                    dps=dps,
                                    tol=tol,
                                    seed=secant_seed,
                                    _allow_continuation=False,
                                    _allow_cutoff_continuation=False,
                                )
                                break
                            except MinimaxConvergenceError:
                                if step_retry == 7:
                                    raise
                                shrunken_cutoff = mp.sqrt(
                                    current_cutoff
                                    * next_cutoff
                                )
                                minimum_gap = (
                                    mp.power(
                                        10,
                                        -min(
                                            30,
                                            max(
                                                15,
                                                dps // 3,
                                            ),
                                        ),
                                    )
                                    * max(
                                        1,
                                        abs(current_cutoff),
                                    )
                                )
                                if (
                                    current_cutoff
                                    - shrunken_cutoff
                                    <= minimum_gap
                                ):
                                    raise
                                next_cutoff = (
                                    shrunken_cutoff
                                )
                                if os.environ.get(
                                    'FCDMFT_MINIMAX_PROGRESS',
                                ):
                                    print(
                                        '[minimax] time-grid order '
                                        'bridge shrinking failed '
                                        'cutoff step to '
                                        f'{_mp_string(next_cutoff, 16)}',
                                        flush=True,
                                    )
                        if next_grid is None:
                            raise MinimaxConvergenceError(
                                'Time-grid cutoff bridge produced '
                                'no continuation result',
                            )
                        previous, current = (
                            current,
                            next_grid,
                        )
                    return current

                lifted = lifted_mapping(lower_grid)
            except MinimaxConvergenceError as exc:
                failures.append(
                    {
                        'start': 'cutoff-lifted-order',
                        'cutoff': _mp_string(
                            template_cutoff,
                            min(dps, 30),
                        ),
                        'message': str(exc),
                    }
                )
                return None
            if lifted is None:
                return None
            return (
                [
                    mp.mpf(value)
                    for value in lifted['nodes']
                ],
                [
                    mp.mpf(value)
                    for value in lifted['weights']
                ],
                'cutoff-lifted-order',
                [
                    mp.mpf(value)
                    for value in lifted['references']
                ],
            )

        seed_quadrature = (
            seed
            if (
                isinstance(seed, MinimaxQuadrature)
                and seed.family == family
                and seed.order <= order
                and (
                    mp.mpf(seed.x_max) <= x_max
                    or seed.order == order
                )
                and seed.certificate.passed
            )
            else None
        )
        supplied = (
            _seed_values(family, order, seed)
            if seed_quadrature is None or mp.mpf(seed_quadrature.x_max) == x_max
            else None
        )
        if supplied is not None:
            supplied_references: Optional[
                List[mp.mpf]
            ] = None
            supplied_start_name = 'supplied'
            reference_values: Optional[
                Sequence[Any]
            ] = None
            if isinstance(seed, Mapping):
                reference_values = seed.get(
                    'references',
                )
            elif (
                seed_quadrature is not None
                and mp.mpf(
                    seed_quadrature.x_max,
                )
                == x_max
            ):
                # A certified same-cutoff checkpoint is frequently supplied
                # for tighter recertification.  Its independently audited
                # extrema are the most valuable part of that seed; retaining
                # them enables the joint stationary solve instead of
                # rebuilding the alternant from a generic reference mesh.
                reference_values = (
                    seed_quadrature.extrema
                )
            if reference_values is not None:
                try:
                    candidate_references = [
                        mp.mpf(value)
                        for value in reference_values
                    ]
                except (
                    TypeError,
                    ValueError,
                ):
                    candidate_references = []
                if (
                    len(candidate_references)
                    == _expected_alternants(
                        family,
                        order,
                    )
                    and all(
                        mp.isfinite(value)
                        and 0 <= value <= x_max
                        for value in candidate_references
                    )
                    and all(
                        right > left
                        for left, right in zip(
                            candidate_references,
                            candidate_references[1:],
                        )
                    )
                ):
                    supplied_references = (
                        candidate_references
                    )
            if (
                isinstance(seed, Mapping)
                and seed.get('_start_name')
                in (
                    'logit-multi-order',
                    'log-multi-order',
                    'cutoff-lifted-order',
                    'same-order-secant',
                )
            ):
                supplied_start_name = str(
                    seed['_start_name'],
                )
            cutoff_bifurcation_starts = []
            if (
                supplied_start_name
                == 'same-order-secant'
                and supplied_references is None
            ):
                if family == IA1_BOSONIC_FREQUENCY:
                    cutoff_bifurcation_starts = (
                        _bosonic_cutoff_bifurcation_starts(
                            supplied[0],
                            supplied[1],
                            x_max,
                            supplied_start_name,
                        )
                    )
                elif family == IA1_TIME:
                    cutoff_bifurcation_starts = (
                        _time_cutoff_bifurcation_starts(
                            supplied[0],
                            supplied[1],
                            x_max,
                            supplied_start_name,
                            supplied_references,
                        )
                    )
            starts.append(
                (
                    supplied[0],
                    supplied[1],
                    supplied_start_name,
                    supplied_references,
                )
            )
            # A secant seed carries branch-predicted references and should be
            # relaxed jointly before any one-lobe cutoff perturbation.  The
            # bifurcation candidates remain deterministic fallbacks when the
            # direct secant basin is incomplete.
            starts.extend(
                cutoff_bifurcation_starts,
            )

        target_fermi_start = False
        if (
            seed_quadrature is not None
            and family == F_FREQUENCY
            and order >= 9
            and seed_quadrature.order == order
            and mp.mpf(seed_quadrature.x_max) != x_max
        ):
            # Once an F-grid error is below the float64 floor, cutoff
            # continuation can no longer recover the tiny lobes that become
            # active on the enlarged or contracted interval.  Rebuild the
            # interval-balanced rational bootstrap directly at the requested
            # cutoff.  It is only a seed: the arbitrary-precision Remez solve
            # and independent certificate below remain authoritative.
            balanced = _interval_balanced_fermi_seed(
                order,
                x_max,
            )
            if balanced is not None:
                balanced_nodes, balanced_weights = balanced
                expected = _expected_alternants(
                    family,
                    order,
                )
                balanced_extrema = _all_extrema(
                    family,
                    balanced_nodes,
                    balanced_weights,
                    x_max,
                    expected,
                )
                balanced_alternants = (
                    _alternating_candidates(
                        balanced_extrema,
                        expected,
                    )
                )
                balanced_references = (
                    [
                        location
                        for location, _ in balanced_alternants
                    ]
                    if len(balanced_alternants) == expected
                    else None
                )
                starts.insert(
                    0,
                    (
                        balanced_nodes,
                        balanced_weights,
                        'interval-balanced-target',
                        balanced_references,
                    ),
                )
                target_fermi_start = True

        if (
            seed_quadrature is not None
            and not target_fermi_start
        ):
            try:
                anchor = seed_quadrature
                anchor_cutoff = mp.mpf(anchor.x_max)
                if (
                    anchor.order == order
                    and anchor_cutoff > x_max
                ):
                    cutoff_bifurcation_starts = []
                    if family == IA1_BOSONIC_FREQUENCY:
                        cutoff_bifurcation_starts = (
                            _bosonic_cutoff_bifurcation_starts(
                                [
                                    mp.mpf(value)
                                    for value in anchor.nodes
                                ],
                                [
                                    mp.mpf(value)
                                    for value in anchor.weights
                                ],
                                x_max,
                                (
                                    'cutoff-contraction:'
                                    f'{_mp_string(anchor_cutoff, 16)}'
                                ),
                            )
                        )
                    elif family == IA1_TIME:
                        cutoff_bifurcation_starts = (
                            _time_cutoff_bifurcation_starts(
                                [
                                    mp.mpf(value)
                                    for value in anchor.nodes
                                ],
                                [
                                    mp.mpf(value)
                                    for value in anchor.weights
                                ],
                                x_max,
                                (
                                    'cutoff-contraction:'
                                    f'{_mp_string(anchor_cutoff, 16)}'
                                ),
                                [
                                    (
                                        x_max
                                        if index
                                        == len(
                                            anchor.extrema,
                                        ) - 1
                                        else mp.mpf(
                                            value,
                                        )
                                    )
                                    for index, value in enumerate(
                                        anchor.extrema,
                                    )
                                ],
                            )
                        )
                    direct = _direct_cutoff_seed(
                        family,
                        anchor,
                        x_max,
                    )
                    (
                        contraction_nodes,
                        contraction_weights,
                    ) = _scaled_cutoff_seed(
                        family,
                        anchor,
                        x_max,
                    )
                    if direct is not None:
                        (
                            direct_nodes,
                            direct_weights,
                            direct_references,
                        ) = direct
                        starts.insert(
                            0,
                            (
                                direct_nodes,
                                direct_weights,
                                (
                                    'cutoff-direct:'
                                    f'{_mp_string(anchor_cutoff, 16)}'
                                ),
                                direct_references,
                            ),
                        )
                    starts.insert(
                        1 if direct is not None else 0,
                        (
                            contraction_nodes,
                            contraction_weights,
                            (
                                'cutoff-contraction:'
                                f'{_mp_string(anchor_cutoff, 16)}'
                            ),
                            _scaled_cutoff_references(
                                anchor,
                                x_max,
                            ),
                        ),
                    )
                    starts[:0] = (
                        cutoff_bifurcation_starts
                    )
                if anchor.order == order and anchor_cutoff < x_max:
                    unchanged = _certify_unchanged_cutoff_extension(
                        family,
                        order,
                        anchor,
                        x_max,
                        dps,
                        tolerance,
                    )
                    if unchanged is not None:
                        _SESSION_CACHE[cache_key] = unchanged
                        return unchanged
                final_anchor_order = order if anchor_cutoff < x_max else order - 1
                while anchor.order < final_anchor_order:
                    anchor = generate_remez_quadrature(
                        family,
                        anchor.order + 1,
                        anchor.x_max,
                        dps=dps,
                        tol=tol,
                        seed=anchor,
                        _allow_continuation=True,
                        _allow_cutoff_continuation=False,
                    )
                while mp.mpf(anchor.x_max) * cutoff_factor < x_max:
                    intermediate_cutoff = mp.mpf(anchor.x_max) * cutoff_factor
                    anchor = generate_remez_quadrature(
                        family,
                        order,
                        _mp_string(intermediate_cutoff, min(dps, 60)),
                        dps=dps,
                        tol=tol,
                        seed=anchor,
                        _allow_continuation=False,
                        _allow_cutoff_continuation=False,
                    )
                    anchor_cutoff = mp.mpf(anchor.x_max)
                if anchor.order == order - 1 and anchor_cutoff == x_max:
                    order_starts = _order_continuation_starts(
                        family,
                        order,
                        anchor,
                    )
                    lifted_start = (
                        cutoff_lifted_time_start(anchor)
                    )
                    if isinstance(
                        lifted_start,
                        MinimaxQuadrature,
                    ):
                        _SESSION_CACHE[
                            cache_key
                        ] = lifted_start
                        return lifted_start
                    if lifted_start is not None:
                        order_starts.insert(
                            0,
                            lifted_start,
                        )
                    starts[:0] = order_starts
                elif anchor.order == order and anchor_cutoff < x_max:
                    direct = _direct_cutoff_seed(
                        family,
                        anchor,
                        x_max,
                    )
                    cutoff_nodes, cutoff_weights = _scaled_cutoff_seed(
                        family,
                        anchor,
                        x_max,
                    )
                    if direct is not None:
                        (
                            direct_nodes,
                            direct_weights,
                            direct_references,
                        ) = direct
                        starts.insert(
                            0,
                            (
                                direct_nodes,
                                direct_weights,
                                (
                                    'cutoff-direct:'
                                    f'{_mp_string(anchor_cutoff, 16)}'
                                ),
                                direct_references,
                            ),
                        )
                    starts.insert(
                        1 if direct is not None else 0,
                        (
                            cutoff_nodes,
                            cutoff_weights,
                            f'cutoff-continuation:{_mp_string(anchor_cutoff, 16)}',
                            _scaled_cutoff_references(anchor, x_max),
                        ),
                    )
            except MinimaxConvergenceError as exc:
                failures.append(
                    {
                        'start': 'supplied-continuation',
                        'message': str(exc),
                    }
                )

        elif supplied is not None:
            # A same-order mapping is normally the last iterate from a lower
            # precision attempt.  Try it directly before rebuilding the full
            # continuation path.
            pass

        elif _allow_cutoff_continuation and x_max > 100:
            previous_cutoff = max(mp.mpf('100'), x_max / cutoff_factor)
            try:
                previous = generate_remez_quadrature(
                    family,
                    order,
                    _mp_string(previous_cutoff, min(dps, 60)),
                    dps=dps,
                    tol=tol,
                    seed=None,
                    _allow_continuation=_allow_continuation,
                    _allow_cutoff_continuation=True,
                )
                cutoff_nodes, cutoff_weights = _scaled_cutoff_seed(
                    family,
                    previous,
                    x_max,
                )
                direct = _direct_cutoff_seed(
                    family,
                    previous,
                    x_max,
                )
                if direct is not None:
                    (
                        direct_nodes,
                        direct_weights,
                        direct_references,
                    ) = direct
                    starts.insert(
                        0,
                        (
                            direct_nodes,
                            direct_weights,
                            (
                                'cutoff-direct:'
                                f'{_mp_string(previous_cutoff, 16)}'
                            ),
                            direct_references,
                        ),
                    )
                starts.insert(
                    1 if direct is not None else 0,
                    (
                        cutoff_nodes,
                        cutoff_weights,
                        f'cutoff-continuation:{_mp_string(previous_cutoff, 16)}',
                        _scaled_cutoff_references(previous, x_max),
                    ),
                )
            except MinimaxConvergenceError as exc:
                failures.append(
                    {
                        'start': 'cutoff-continuation',
                        'cutoff': _mp_string(previous_cutoff, min(dps, 30)),
                        'message': str(exc),
                    }
                )

        elif _allow_continuation and order > 1:
            try:
                lower = generate_remez_quadrature(
                    family,
                    order - 1,
                    x_max_string,
                    dps=dps,
                    tol=tol,
                    seed=None,
                    _allow_continuation=True,
                    _allow_cutoff_continuation=False,
                )
                order_starts = _order_continuation_starts(
                    family,
                    order,
                    lower,
                )
                lifted_start = (
                    cutoff_lifted_time_start(lower)
                )
                if isinstance(
                    lifted_start,
                    MinimaxQuadrature,
                ):
                    _SESSION_CACHE[
                        cache_key
                    ] = lifted_start
                    return lifted_start
                if lifted_start is not None:
                    order_starts.insert(
                        0,
                        lifted_start,
                    )
                starts[:0] = order_starts
            except MinimaxConvergenceError as exc:
                failures.append(
                    {
                        'start': 'order-continuation',
                        'message': str(exc),
                    }
                )

        node_factors = (1.2, 1.0, 0.65, 1.6, 2.5, 4.0) if family == F_FREQUENCY else (1.0, 0.65, 1.6, 2.5)
        if family in (IA1_BOSONIC_FREQUENCY, F_FREQUENCY):
            pade_nodes = _pade_frequency_nodes(family, order)
            pade_start = (
                pade_nodes,
                _positive_float64_weight_fit(family, pade_nodes, x_max),
                'pade-spectrum',
                None,
            )
            insertion = 0
            while insertion < len(starts) and (
                starts[insertion][2] == 'supplied'
                or starts[insertion][2].startswith(
                    'log-multi-order',
                )
                or starts[insertion][2].startswith(
                    'logit-multi-order',
                )
                or starts[insertion][2].startswith('cutoff-continuation:')
                or starts[insertion][2].startswith('cutoff-contraction:')
                or starts[insertion][2].startswith('cutoff-direct:')
                or starts[insertion][2].startswith('same-order-secant')
                or starts[insertion][2].startswith('spectral-warp')
                or starts[insertion][2].startswith('interval-balanced')
                or starts[insertion][2].startswith('derivative-')
            ):
                insertion += 1
            starts.insert(insertion, pade_start)
        for node_factor in node_factors:
            nodes, weights = _initial_nodes_weights(
                family,
                order,
                x_max,
                node_factor,
            )
            starts.append((nodes, weights, f'analytic:{node_factor:g}', None))

        # The extrapolated high-order IA1 time seed already predicts one
        # reference point per residual extremum.  Jointly relaxing those
        # locations with the nodes and weights opens the new order-
        # bifurcation far more reliably than discarding that geometry during
        # the first ordinary Remez exchange.  Keep the unmodified start
        # immediately afterward as a deterministic fallback.
        stationary_multi_order_names = (
            (
                'logit-multi-order',
                'cutoff-lifted-order',
            )
            if family == IA1_TIME
            else (
                ('log-multi-order',)
                if family
                == IA1_BOSONIC_FREQUENCY
                else ()
            )
        )
        stationary_multi_order = (
            (
                family == IA1_TIME
                and order >= 24
            )
            or (
                family
                == IA1_BOSONIC_FREQUENCY
                and order >= 15
            )
        ) and not os.environ.get(
            'FCDMFT_MINIMAX_DISABLE_MULTI_ORDER_STATIONARY',
        )
        if stationary_multi_order:
            expanded_starts = []
            for (
                start_nodes,
                start_weights,
                start_name,
                start_references,
            ) in starts:
                if (
                    start_name
                    in stationary_multi_order_names
                    and start_references is not None
                ):
                    stationary: Optional[
                        _Iterate
                    ] = None
                    try:
                        if family == IA1_TIME:
                            stationary = (
                                _stationary_time_bootstrap(
                                    start_nodes,
                                    start_weights,
                                    start_references,
                                    max(
                                        tolerance,
                                        mp.mpf('1e-30'),
                                    ),
                                    max_iterations=int(
                                        os.environ.get(
                                            'FCDMFT_MINIMAX_STATIONARY_ITERATIONS',
                                            '120',
                                        )
                                    ),
                                )
                            )
                        else:
                            stationary = (
                                _stationary_ia1_bootstrap(
                                    family,
                                    start_nodes,
                                    start_weights,
                                    start_references,
                                    max(
                                        tolerance,
                                        mp.mpf('1e-30'),
                                    ),
                                    max_iterations=int(
                                        os.environ.get(
                                            'FCDMFT_MINIMAX_STATIONARY_ITERATIONS',
                                            '120',
                                        )
                                    ),
                                )
                            )
                    except _AttemptFailure as exc:
                        stationary = exc.iterate
                        if (
                            os.environ.get(
                                'FCDMFT_MINIMAX_PROGRESS',
                            )
                            and stationary is not None
                        ):
                            print(
                                '[minimax] stationary IA1 '
                                'bootstrap handed its last '
                                'admissible iterate to Remez',
                                flush=True,
                            )
                    if stationary is not None:
                        expanded_starts.append(
                            (
                                stationary.nodes,
                                stationary.weights,
                                (
                                    f'{start_name}:'
                                    'stationary'
                                ),
                                stationary.references,
                            )
                        )
                expanded_starts.append(
                    (
                        start_nodes,
                        start_weights,
                        start_name,
                        start_references,
                    )
                )
            starts = expanded_starts

        bosonic_boundary_sign_homotopy = (
            family == IA1_BOSONIC_FREQUENCY
            and order >= 15
            and not os.environ.get(
                'FCDMFT_MINIMAX_DISABLE_BOSONIC_BOUNDARY_SIGN_HOMOTOPY',
            )
        )
        if bosonic_boundary_sign_homotopy:
            homotopy_limit = int(
                os.environ.get(
                    'FCDMFT_MINIMAX_BOSONIC_BOUNDARY_SIGN_STARTS',
                    '1',
                )
            )
            if homotopy_limit < 0:
                raise ValueError(
                    'FCDMFT_MINIMAX_BOSONIC_BOUNDARY_SIGN_STARTS '
                    'must be non-negative',
                )
            homotopy_starts = []
            homotopy_attempts = 0
            for (
                start_nodes,
                start_weights,
                start_name,
                start_references,
            ) in starts:
                if (
                    len(homotopy_starts) >= homotopy_limit
                    or homotopy_attempts >= 8
                ):
                    break
                if (
                    start_references is None
                    or (
                        'near' not in start_name
                        and start_name
                        != 'derivative-balanced-extrema'
                    )
                ):
                    continue
                homotopy_attempts += 1
                try:
                    stationary = (
                        _stationary_bosonic_boundary_sign_homotopy(
                            start_nodes,
                            start_weights,
                            start_references,
                            tolerance,
                            max_iterations=int(
                                os.environ.get(
                                    'FCDMFT_MINIMAX_STATIONARY_ITERATIONS',
                                    '120',
                                )
                            ),
                        )
                    )
                except _AttemptFailure as exc:
                    if os.environ.get(
                        'FCDMFT_MINIMAX_PROGRESS',
                    ):
                        print(
                            '[minimax] bosonic boundary-sign '
                            'homotopy start failed: '
                            f'{exc}',
                            flush=True,
                        )
                else:
                    homotopy_starts.append(
                        (
                            stationary.nodes,
                            stationary.weights,
                            (
                                f'{start_name}:'
                                'boundary-sign-homotopy'
                            ),
                            stationary.references,
                        )
                    )
            starts = [
                *homotopy_starts,
                *starts,
            ]

        time_order_homotopy = (
            family == IA1_TIME
            and order >= 24
            and not os.environ.get(
                'FCDMFT_MINIMAX_DISABLE_TIME_ORDER_HOMOTOPY',
            )
        )
        if time_order_homotopy:
            homotopy_limit = int(
                os.environ.get(
                    'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_STARTS',
                    '1',
                )
            )
            if homotopy_limit < 0:
                raise ValueError(
                    'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_STARTS '
                    'must be non-negative',
                )
            homotopy_pattern = os.environ.get(
                'FCDMFT_MINIMAX_TIME_ORDER_HOMOTOPY_PATTERN',
                'node-split:',
            )
            expanded_starts = []
            homotopy_starts = []
            homotopy_attempts = 0
            for (
                start_nodes,
                start_weights,
                start_name,
                start_references,
            ) in starts:
                error_scaled_split = False
                if start_name.startswith(
                    homotopy_pattern,
                ):
                    try:
                        error_scaled_split = (
                            mp.mpf(
                                start_name.rsplit(
                                    ':',
                                    1,
                                )[1]
                            )
                            < mp.mpf('1e-10')
                        )
                    except ValueError:
                        error_scaled_split = False
                if (
                    error_scaled_split
                    and start_references is not None
                    and homotopy_attempts
                    < homotopy_limit
                ):
                    homotopy_attempts += 1
                    try:
                        stationary = (
                            _stationary_time_order_homotopy(
                                start_nodes,
                                start_weights,
                                start_references,
                                tolerance,
                                max_iterations=int(
                                    os.environ.get(
                                        'FCDMFT_MINIMAX_STATIONARY_ITERATIONS',
                                        '120',
                                    )
                                ),
                            )
                        )
                    except _AttemptFailure as exc:
                        if os.environ.get(
                            'FCDMFT_MINIMAX_PROGRESS',
                        ):
                            print(
                                '[minimax] time order '
                                'homotopy start failed: '
                                f'{exc}',
                                flush=True,
                            )
                    else:
                        homotopy_starts.append(
                            (
                                stationary.nodes,
                                stationary.weights,
                                (
                                    f'{start_name}:'
                                    'order-homotopy'
                                ),
                                stationary.references,
                            )
                        )
                expanded_starts.append(
                    (
                        start_nodes,
                        start_weights,
                        start_name,
                        start_references,
                    )
                )
            starts = [
                *homotopy_starts,
                *expanded_starts,
            ]

        restart_count = 0
        for nodes, weights, start_name, initial_references in starts:
            upper_candidates = _reference_upper_candidates(family, order, x_max)
            if initial_references is not None:
                upper_candidates = upper_candidates[:1]
            for upper in upper_candidates:
                restart_count += 1
                if os.environ.get('FCDMFT_MINIMAX_PROGRESS'):
                    print(
                        f'[minimax] family={family} n={order} '
                        f'x_max={_mp_string(x_max, 16)} start={start_name} '
                        f'reference_upper={_mp_string(upper, 16)}',
                        flush=True,
                    )
                try:
                    iterate, audited_extrema, _ = _remez_attempt(
                        family,
                        order,
                        x_max,
                        nodes,
                        weights,
                        upper,
                        tolerance,
                        initial_references,
                    )
                    result = _certify(
                        family,
                        order,
                        x_max,
                        iterate,
                        audited_extrema,
                        dps,
                        tolerance,
                        restart_count,
                    )
                    _SESSION_CACHE[cache_key] = result
                    _record_certified_grid(result)
                    return result
                except _AttemptFailure as exc:
                    last_iterate = exc.iterate or last_iterate
                    if os.environ.get('FCDMFT_MINIMAX_PROGRESS'):
                        print(
                            f'[minimax] family={family} n={order} start={start_name} failed: {exc}',
                            flush=True,
                        )
                    failures.append(
                        {
                            'start': start_name,
                            'reference_upper': _mp_string(upper, min(dps, 30)),
                            'message': str(exc),
                        }
                    )
                    if (
                        _same_order_cutoff_step_requires_retry(
                            family,
                            order,
                            start_name,
                            exc,
                        )
                    ):
                        # A complete same-order alternant identifies the
                        # active cutoff branch, but this secant contraction
                        # was too large for the local nonlinear correction.
                        # Surface that distinction to the enclosing cutoff
                        # bridge so it can bisect the step instead of losing
                        # the branch to unrelated starts or precision
                        # restarts.
                        raise MinimaxConvergenceError(
                            'Same-order cutoff continuation '
                            'requires a smaller contraction',
                            last_iterate=_last_iterate_dict(
                                exc.iterate,
                                dps,
                            ),
                            diagnostics={
                                'failures': failures[-12:],
                                'restart_count': restart_count,
                                'cutoff_step_retry': True,
                            },
                        )
                    precision_restart_seed = (
                        isinstance(seed, Mapping)
                        and bool(
                            seed.get(
                                '_precision_restart',
                                False,
                            )
                        )
                    )
                    f_precision_restart = (
                        family == F_FREQUENCY
                        and exc.iterate is not None
                        and (
                            start_name.startswith(
                                'interval-balanced',
                            )
                            or (
                                start_name == 'supplied'
                                and precision_restart_seed
                            )
                        )
                        and (
                            'equioscillation stagnated'
                            in str(exc)
                        )
                        and abs(exc.iterate.error)
                        < mp.sqrt(tolerance)
                    )
                    ia1_precision_restart = (
                        family
                        in (
                            IA1_TIME,
                            IA1_BOSONIC_FREQUENCY,
                        )
                        and exc.iterate is not None
                        and (
                            'Precision-limited full IA1 alternant'
                            in str(exc)
                        )
                    )
                    if (
                        f_precision_restart
                        or ia1_precision_restart
                    ):
                        # Once a complete alternant is limited by the current
                        # working precision, unrelated starts would discard
                        # its hard-won geometry.  Ask the public driver to
                        # carry this exact iterate into the next
                        # 120/160/240-digit attempt instead.
                        raise MinimaxConvergenceError(
                            'Complete minimax alternant '
                            'requires a higher-precision restart',
                            last_iterate=_last_iterate_dict(
                                exc.iterate,
                                dps,
                            ),
                            diagnostics={
                                'failures': failures[-12:],
                                'restart_count': restart_count,
                                'precision_restart': True,
                            },
                        )

        raise MinimaxConvergenceError(
            f'Remez restarts exhausted at {dps} dps',
            last_iterate=_last_iterate_dict(last_iterate, dps),
            diagnostics={'failures': failures[-12:], 'restart_count': restart_count},
        )
