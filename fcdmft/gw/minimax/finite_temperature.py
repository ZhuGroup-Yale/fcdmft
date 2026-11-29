"""Finite-temperature minimax grids.

This module implements the finite-temperature IA1 and F quadratures described
by Kaltak and Kresse, Phys. Rev. B 101, 205145 (2020).  Grid generation is
performed by :mod:`mpmath` in :mod:`._finite_temperature_remez`; importing and
loading an already generated grid only requires NumPy.

All stored quadratures are dimensionless.  If ``x = beta * energy``, the
physical grids are obtained from

``tau = beta * tau_star``, ``sigma = beta * sigma_star``

and

``frequency = frequency_star / beta``,
``frequency_weight = frequency_weight_star / beta``.

Arbitrary-precision values are kept as decimal strings.  This is intentional:
it makes cache files bit-for-bit reproducible and avoids importing ``mpmath``
in consumers that only need the certified float64 representation.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


FORMAT_NAME = 'fcdmft.finite-temperature-minimax'
FORMAT_VERSION = 1
SOLVER_VERSION = 'remez-mp-v1'

IA1_TIME = 'ia1_time'
IA1_BOSONIC_FREQUENCY = 'ia1_bosonic_frequency'
F_FREQUENCY = 'f_frequency'
FAMILIES = (IA1_TIME, IA1_BOSONIC_FREQUENCY, F_FREQUENCY)

_FAMILY_ALIASES = {
    IA1_TIME: IA1_TIME,
    'time': IA1_TIME,
    'ia1-time': IA1_TIME,
    'ia1 time': IA1_TIME,
    IA1_BOSONIC_FREQUENCY: IA1_BOSONIC_FREQUENCY,
    'bosonic': IA1_BOSONIC_FREQUENCY,
    'bosonic-frequency': IA1_BOSONIC_FREQUENCY,
    'bosonic_frequency': IA1_BOSONIC_FREQUENCY,
    'ia1-frequency': IA1_BOSONIC_FREQUENCY,
    'ia1 frequency': IA1_BOSONIC_FREQUENCY,
    F_FREQUENCY: F_FREQUENCY,
    'fermionic': F_FREQUENCY,
    'fermionic-frequency': F_FREQUENCY,
    'fermionic_frequency': F_FREQUENCY,
    'f-frequency': F_FREQUENCY,
    'f frequency': F_FREQUENCY,
}


def _canonical_family(family: str) -> str:
    try:
        key = str(family).strip().lower()
        return _FAMILY_ALIASES[key]
    except (KeyError, TypeError):
        choices = ', '.join(FAMILIES)
        raise ValueError(f'Unknown minimax family {family!r}; expected one of {choices}') from None


def _decimal_string(value: Any, digits: Optional[int] = None) -> str:
    """Return a stable decimal representation without importing mpmath."""

    if isinstance(value, str):
        return value
    if digits is None:
        return format(value, '.17g') if isinstance(value, float) else str(value)
    # mpmath values support ``_mpf_`` and should be formatted by mpmath.nstr.
    if hasattr(value, '_mpf_'):
        try:
            import mpmath as mp

            return mp.nstr(value, n=digits, strip_zeros=False)
        except ImportError:  # pragma: no cover - generation already requires mpmath
            pass
    return format(value, f'.{digits}g')


def _as_float_array(values: Sequence[str]) -> np.ndarray:
    return np.asarray([float(value) for value in values], dtype=np.float64)


@dataclass(frozen=True)
class GridCertificate:
    """Numerical certificate attached to a minimax quadrature."""

    expected_alternants: int
    observed_alternants: int
    alternation: bool
    positivity: bool
    ordering: bool
    independent_max_error: str
    max_error_location: str
    reported_error: str
    relative_error_disagreement: str
    float64_max_error: float
    float64_degradation: float
    float64_limit: float
    float64_ok: bool
    passed: bool
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['diagnostics'] = dict(self.diagnostics)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'GridCertificate':
        required = {
            'expected_alternants',
            'observed_alternants',
            'alternation',
            'positivity',
            'ordering',
            'independent_max_error',
            'max_error_location',
            'reported_error',
            'relative_error_disagreement',
            'float64_max_error',
            'float64_degradation',
            'float64_limit',
            'float64_ok',
            'passed',
        }
        missing = required.difference(data)
        if missing:
            raise ValueError(f'Incomplete grid certificate; missing {sorted(missing)}')
        return cls(
            expected_alternants=int(data['expected_alternants']),
            observed_alternants=int(data['observed_alternants']),
            alternation=bool(data['alternation']),
            positivity=bool(data['positivity']),
            ordering=bool(data['ordering']),
            independent_max_error=str(data['independent_max_error']),
            max_error_location=str(data['max_error_location']),
            reported_error=str(data['reported_error']),
            relative_error_disagreement=str(data['relative_error_disagreement']),
            float64_max_error=float(data['float64_max_error']),
            float64_degradation=float(data['float64_degradation']),
            float64_limit=float(data['float64_limit']),
            float64_ok=bool(data['float64_ok']),
            passed=bool(data['passed']),
            diagnostics=dict(data.get('diagnostics', {})),
        )


@dataclass(frozen=True)
class MinimaxQuadrature:
    """One certified dimensionless finite-temperature minimax quadrature.

    ``nodes``, ``weights``, ``extrema``, ``x_max`` and ``worst_case_error`` are
    decimal strings carrying all digits produced by the arbitrary-precision
    solver.  The ``*_float64`` properties are the explicit hand-off to fcdmft
    runtime code.

    ``experimental=True`` is reserved for individually audited F-grid research
    caches (up to order 100 and cutoff 1.2e7).  It does not extend the default
    public generation envelope or certify a new production parameter range.
    """

    family: str
    order: int
    x_max: str
    nodes: Tuple[str, ...]
    weights: Tuple[str, ...]
    extrema: Tuple[str, ...]
    worst_case_error: str
    iterations: int
    precision: int
    certificate: GridCertificate
    solver_version: str = SOLVER_VERSION
    experimental: bool = False

    def __post_init__(self) -> None:
        canonical = _canonical_family(self.family)
        object.__setattr__(self, 'family', canonical)
        object.__setattr__(self, 'nodes', tuple(str(value) for value in self.nodes))
        object.__setattr__(self, 'weights', tuple(str(value) for value in self.weights))
        object.__setattr__(self, 'extrema', tuple(str(value) for value in self.extrema))
        if not isinstance(self.experimental, bool):
            raise TypeError('experimental must be an explicit boolean')
        if self.experimental and canonical != F_FREQUENCY:
            raise ValueError('Experimental out-of-envelope grids are restricted to the F family')
        max_order = 100 if self.experimental else 30
        max_cutoff = 1.2e7 if self.experimental else 1.0e6
        if not 1 <= int(self.order) <= max_order:
            raise ValueError(f'Quadrature order must satisfy 1 <= order <= {max_order}')
        if len(self.nodes) != self.order or len(self.weights) != self.order:
            raise ValueError('Quadrature node and weight counts must equal order')
        cutoff = float(self.x_max)
        if not math.isfinite(cutoff) or not 0.0 < cutoff <= max_cutoff:
            raise ValueError(f'Dimensionless cutoff must satisfy 0 < x_max <= {max_cutoff:g}')
        if self.precision < 30:
            raise ValueError('A generated quadrature must record at least 30 decimal digits')
        if self.experimental and not (
            self.certificate.passed and self.certificate.float64_ok
            and self.certificate.alternation and self.certificate.positivity
            and self.certificate.ordering
            and self.certificate.expected_alternants == 2 * self.order + 1
            and self.certificate.observed_alternants >= 2 * self.order + 1
            and len(self.extrema) == 2 * self.order + 1
        ):
            raise ValueError('Experimental F grids require a passing individual-grid certificate')

    @property
    def dimensionless_cutoff(self) -> float:
        return float(self.x_max)

    @property
    def nodes_float64(self) -> np.ndarray:
        return _as_float_array(self.nodes)

    @property
    def weights_float64(self) -> np.ndarray:
        return _as_float_array(self.weights)

    @property
    def extrema_float64(self) -> np.ndarray:
        return _as_float_array(self.extrema)

    def arbitrary_precision_values(self) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
        """Return nodes and weights as ``mpmath.mpf`` values.

        This method is the only operation on a loaded quadrature that requires
        the optional generation dependency.
        """

        try:
            import mpmath as mp
        except ImportError as exc:  # pragma: no cover - depends on installation
            raise ImportError(
                "arbitrary_precision_values() requires the optional 'minimax' dependency: pip install fcdmft[minimax]"
            ) from exc
        return (
            tuple(mp.mpf(value) for value in self.nodes),
            tuple(mp.mpf(value) for value in self.weights),
        )

    def to_dict(self) -> Dict[str, Any]:
        data = {
            'family': self.family,
            'order': self.order,
            'x_max': self.x_max,
            'nodes': list(self.nodes),
            'weights': list(self.weights),
            'extrema': list(self.extrema),
            'worst_case_error': self.worst_case_error,
            'iterations': self.iterations,
            'precision': self.precision,
            'solver_version': self.solver_version,
            'certificate': self.certificate.to_dict(),
        }
        # Do not alter existing v1 payloads or their canonical hashes.
        if self.experimental:
            data['experimental'] = True
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'MinimaxQuadrature':
        return cls(
            family=str(data['family']),
            order=int(data['order']),
            x_max=str(data['x_max']),
            nodes=tuple(str(value) for value in data['nodes']),
            weights=tuple(str(value) for value in data['weights']),
            extrema=tuple(str(value) for value in data['extrema']),
            worst_case_error=str(data['worst_case_error']),
            iterations=int(data['iterations']),
            precision=int(data['precision']),
            solver_version=str(data.get('solver_version', SOLVER_VERSION)),
            certificate=GridCertificate.from_dict(data['certificate']),
            experimental=data.get('experimental', False),
        )


@dataclass(frozen=True)
class FiniteTemperatureGridSet:
    """The common IA1-time, IA1-bosonic and F-frequency production set."""

    time: MinimaxQuadrature
    bosonic_frequency: MinimaxQuadrature
    fermionic_frequency: MinimaxQuadrature
    beta: float
    e_max: float
    x_max: str
    energy_unit: str = 'hartree'
    inverse_energy_unit: str = 'hartree^-1'

    def __post_init__(self) -> None:
        if self.time.family != IA1_TIME:
            raise ValueError('time must be an IA1 time quadrature')
        if self.bosonic_frequency.family != IA1_BOSONIC_FREQUENCY:
            raise ValueError('bosonic_frequency must be an IA1 frequency quadrature')
        if self.fermionic_frequency.family != F_FREQUENCY:
            raise ValueError('fermionic_frequency must be an F-frequency quadrature')
        orders = {
            self.time.order,
            self.bosonic_frequency.order,
            self.fermionic_frequency.order,
        }
        cutoffs = {
            self.time.x_max,
            self.bosonic_frequency.x_max,
            self.fermionic_frequency.x_max,
            str(self.x_max),
        }
        if len(orders) != 1:
            raise ValueError('All members of a finite-temperature grid set need one order')
        if len({float(value) for value in cutoffs}) != 1:
            raise ValueError('All members of a finite-temperature grid set need one cutoff')
        if not math.isfinite(self.beta) or self.beta <= 0.0:
            raise ValueError('beta must be a finite positive inverse energy')
        if not math.isfinite(self.e_max) or self.e_max <= 0.0:
            raise ValueError('e_max must be a finite positive energy')
        if not math.isclose(
            self.beta * self.e_max,
            float(self.x_max),
            rel_tol=5.0e-15,
            abs_tol=0.0,
        ):
            raise ValueError('x_max must equal beta * e_max')

    @property
    def order(self) -> int:
        return self.time.order

    @property
    def tau(self) -> np.ndarray:
        return self.beta * self.time.nodes_float64

    @property
    def sigma(self) -> np.ndarray:
        return self.beta * self.time.weights_float64

    @property
    def nu(self) -> np.ndarray:
        return self.bosonic_frequency.nodes_float64 / self.beta

    @property
    def lambda_(self) -> np.ndarray:
        return self.bosonic_frequency.weights_float64 / self.beta

    @property
    def omega(self) -> np.ndarray:
        return self.fermionic_frequency.nodes_float64 / self.beta

    @property
    def gamma(self) -> np.ndarray:
        return self.fermionic_frequency.weights_float64 / self.beta

    def to_dict(self) -> Dict[str, Any]:
        return {
            'time': self.time.to_dict(),
            'bosonic_frequency': self.bosonic_frequency.to_dict(),
            'fermionic_frequency': self.fermionic_frequency.to_dict(),
            'beta': _decimal_string(self.beta),
            'e_max': _decimal_string(self.e_max),
            'x_max': str(self.x_max),
            'energy_unit': self.energy_unit,
            'inverse_energy_unit': self.inverse_energy_unit,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'FiniteTemperatureGridSet':
        return cls(
            time=MinimaxQuadrature.from_dict(data['time']),
            bosonic_frequency=MinimaxQuadrature.from_dict(data['bosonic_frequency']),
            fermionic_frequency=MinimaxQuadrature.from_dict(data['fermionic_frequency']),
            beta=float(data['beta']),
            e_max=float(data['e_max']),
            x_max=str(data['x_max']),
            energy_unit=str(data.get('energy_unit', 'hartree')),
            inverse_energy_unit=str(data.get('inverse_energy_unit', 'hartree^-1')),
        )


@dataclass(frozen=True)
class FiniteTemperatureTransforms:
    """Least-squares transforms between the finite-temperature bases.

    A forward matrix maps values on the common positive-time grid to values on
    the named frequency grid.  An inverse matrix performs the reverse map.
    Matrices act on the last axis.  The matrices themselves are dimensionless:
    a physical time-to-frequency transform is ``beta * forward`` and its
    frequency-to-time inverse is ``inverse / beta``.

    The bosonic pair maps IA1 to IA1.  The fermionic cosine pair maps the
    positive-time IB1 (sinh) component to the rational F basis, while the sine
    pair maps the positive-time IA2 (cosh) component to the same F grid.
    """

    bosonic_forward: np.ndarray
    bosonic_inverse: np.ndarray
    fermionic_cosine_forward: np.ndarray
    fermionic_cosine_inverse: np.ndarray
    fermionic_sine_forward: np.ndarray
    fermionic_sine_inverse: np.ndarray
    ranks: Mapping[str, int]
    condition_numbers: Mapping[str, float]
    residuals: Mapping[str, float]
    sample_count: int
    rcond: float


class MinimaxConvergenceError(RuntimeError):
    """Raised when no requested arbitrary-precision attempt is certified."""

    def __init__(
        self,
        message: str,
        *,
        last_iterate: Optional[Mapping[str, Any]] = None,
        diagnostics: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.last_iterate = dict(last_iterate or {})
        self.diagnostics = dict(diagnostics or {})


def _return_scalar_if_scalar(value: np.ndarray, *inputs: Any) -> Union[float, np.ndarray]:
    if all(np.ndim(item) == 0 for item in inputs):
        return float(np.asarray(value))
    return value


def _nonnegative_array(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if np.any(~np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError(f'{name} must contain finite nonnegative values')
    return array


def _stable_tanh_half(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    exp_neg = np.exp(-x)
    denominator = 1.0 + exp_neg
    tanh_half = -np.expm1(-x) / denominator
    sech_sq_half = 4.0 * exp_neg / np.square(denominator)
    return tanh_half, sech_sq_half


def ia1_norm(x: Any) -> Union[float, np.ndarray]:
    """Return the normalized IA1 squared norm ``q_A(x)``."""

    array = _nonnegative_array(x, 'x')
    tanh_half, sech_sq_half = _stable_tanh_half(array)
    ratio = np.divide(
        tanh_half,
        array,
        out=np.full_like(array, 0.5),
        where=array != 0.0,
    )
    result = ratio / 4.0 + sech_sq_half / 8.0
    small = array < 1.0e-4
    if np.any(small):
        xsq = np.square(array[small])
        result = np.asarray(result)
        result[small] = 0.25 + xsq * (-1.0 / 24.0 + xsq * (1.0 / 160.0 - 17.0 * xsq / 20160.0))
    return _return_scalar_if_scalar(result, x)


def time_basis(x: Any, tau: Any) -> Union[float, np.ndarray]:
    """Return the stable IA1 time basis ``u_tau(x)``."""

    x_array = _nonnegative_array(x, 'x')
    tau_array = np.asarray(tau, dtype=np.float64)
    if np.any(~np.isfinite(tau_array)) or np.any((tau_array < 0.0) | (tau_array > 0.5)):
        raise ValueError('tau must lie in the dimensionless interval [0, 1/2]')
    x_array, tau_array = np.broadcast_arrays(x_array, tau_array)
    exp_neg = np.exp(-x_array)
    result = 0.5 * (np.exp(-x_array * tau_array) + np.exp(-x_array * (1.0 - tau_array))) / (1.0 + exp_neg)
    return _return_scalar_if_scalar(result, x, tau)


def odd_time_basis(x: Any, tau: Any) -> Union[float, np.ndarray]:
    """Return the stable IB1 positive-time basis used by cosine transforms."""

    x_array = _nonnegative_array(x, 'x')
    tau_array = np.asarray(tau, dtype=np.float64)
    if np.any(~np.isfinite(tau_array)) or np.any((tau_array < 0.0) | (tau_array > 0.5)):
        raise ValueError('tau must lie in the dimensionless interval [0, 1/2]')
    x_array, tau_array = np.broadcast_arrays(x_array, tau_array)
    exp_neg = np.exp(-x_array)
    result = (
        0.5
        * np.exp(-x_array * tau_array)
        * -np.expm1(-x_array * (1.0 - 2.0 * tau_array))
        / (1.0 + exp_neg)
    )
    return _return_scalar_if_scalar(result, x, tau)


def bosonic_basis(x: Any, nu: Any) -> Union[float, np.ndarray]:
    """Return ``x*tanh(x/2)/(x**2 + nu**2)`` with its removable limit."""

    x_array = _nonnegative_array(x, 'x')
    nu_array = _nonnegative_array(nu, 'nu')
    x_array, nu_array = np.broadcast_arrays(x_array, nu_array)
    tanh_half, _ = _stable_tanh_half(x_array)
    denominator = np.square(x_array) + np.square(nu_array)
    result = np.divide(
        x_array * tanh_half,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0.0,
    )
    result = np.where((x_array == 0.0) & (nu_array == 0.0), 0.5, result)
    return _return_scalar_if_scalar(result, x, nu)


def fermionic_target(x: Any) -> Union[float, np.ndarray]:
    """Return the F-grid target ``q_F(x) = tanh(x/2)/2``."""

    array = _nonnegative_array(x, 'x')
    tanh_half, _ = _stable_tanh_half(array)
    result = 0.5 * tanh_half
    return _return_scalar_if_scalar(result, x)


def fermionic_basis(x: Any, omega: Any) -> Union[float, np.ndarray]:
    """Return the F-grid rational basis ``x/(x**2 + omega**2)``."""

    x_array = _nonnegative_array(x, 'x')
    omega_array = _nonnegative_array(omega, 'omega')
    if np.any(omega_array <= 0.0):
        raise ValueError('omega must contain strictly positive frequencies')
    x_array, omega_array = np.broadcast_arrays(x_array, omega_array)
    denominator = np.square(x_array) + np.square(omega_array)
    result = np.divide(
        x_array,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0.0,
    )
    return _return_scalar_if_scalar(result, x, omega)


def _fermionic_sine_basis(x: np.ndarray, omega: np.ndarray) -> np.ndarray:
    denominator = np.square(x) + np.square(omega)
    return np.divide(
        omega,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0.0,
    )


def quadrature_residual(quadrature: MinimaxQuadrature, x: Any) -> Union[float, np.ndarray]:
    """Evaluate a quadrature residual after its explicit float64 conversion."""

    array = _nonnegative_array(x, 'x')
    flat = array.reshape(-1)
    nodes = quadrature.nodes_float64
    weights = quadrature.weights_float64
    if quadrature.family == IA1_TIME:
        values = time_basis(flat[:, None], nodes[None, :])
        target = ia1_norm(flat)
        residual = target - np.square(values) @ weights
    elif quadrature.family == IA1_BOSONIC_FREQUENCY:
        values = bosonic_basis(flat[:, None], nodes[None, :])
        target = ia1_norm(flat)
        residual = target - np.square(values) @ weights
    else:
        values = fermionic_basis(flat[:, None], nodes[None, :])
        target = fermionic_target(flat)
        residual = target - values @ weights
    result = np.asarray(residual).reshape(array.shape)
    return _return_scalar_if_scalar(result, x)


def _validate_generation_request(family: str, n: int, x_max: Any) -> Tuple[str, int, str]:
    canonical = _canonical_family(family)
    if isinstance(n, bool) or int(n) != n or not 1 <= int(n) <= 30:
        raise ValueError('The certified v1 envelope requires integer 1 <= n <= 30')
    try:
        cutoff = float(x_max)
    except (TypeError, ValueError):
        raise ValueError('x_max must be a finite positive number') from None
    if not math.isfinite(cutoff) or not 0.0 < cutoff <= 1.0e6:
        raise ValueError('The certified v1 envelope requires 0 < x_max <= 1e6')
    return canonical, int(n), _decimal_string(x_max)


def generate_quadrature(
    family: str,
    n: int,
    x_max: Any,
    *,
    dps: int = 80,
    tol: Optional[Any] = None,
    seed: Optional[Any] = None,
) -> MinimaxQuadrature:
    """Generate and certify one finite-temperature minimax quadrature.

    Generation is always finalized by arbitrary-precision Remez iterations.
    Failed 80-digit attempts are restarted at 120, 160 and 240 digits.  A
    double-precision approximation is never returned as a fallback.
    """

    canonical, order, cutoff = _validate_generation_request(family, n, x_max)
    if isinstance(dps, bool) or int(dps) != dps or int(dps) < 40:
        raise ValueError('dps must be an integer of at least 40')
    if tol is None:
        tol = '1e-40'
    try:
        import mpmath  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            'Finite-temperature minimax generation requires the optional '
            "'minimax' dependency: pip install fcdmft[minimax]"
        ) from exc

    from ._finite_temperature_remez import generate_remez_quadrature

    precision_attempts = []
    for precision in (int(dps), 120, 160, 240):
        if precision not in precision_attempts and precision >= int(dps):
            precision_attempts.append(precision)

    failures = []
    last_iterate: Mapping[str, Any] = {}
    for precision in precision_attempts:
        if os.environ.get('FCDMFT_MINIMAX_PROGRESS'):
            print(
                f'[minimax] family={canonical} n={order} x_max={cutoff} starting dps={precision}',
                flush=True,
            )
        try:
            return generate_remez_quadrature(
                canonical,
                order,
                cutoff,
                dps=precision,
                tol=str(tol),
                seed=seed,
            )
        except MinimaxConvergenceError as exc:
            if exc.diagnostics.get(
                'cutoff_step_retry',
                False,
            ):
                # Internal same-order cutoff bridges can reduce their step
                # immediately.  Escalating precision or substituting the
                # failed iterate as a generic seed would discard that local
                # branch-control signal.
                raise
            last_iterate = exc.last_iterate
            if os.environ.get('FCDMFT_MINIMAX_PROGRESS'):
                print(
                    f'[minimax] family={canonical} n={order} x_max={cutoff} failed dps={precision}: {exc}',
                    flush=True,
                )
            failures.append(
                {
                    'precision': precision,
                    'message': str(exc),
                    'diagnostics': exc.diagnostics,
                }
            )
            # A certified lower-order/lower-cutoff quadrature carries the
            # continuation geometry needed to reacquire all residual lobes at
            # the higher precision.  Replacing it with a failed same-order
            # iterate discards that path and leaves only generic restarts.
            # Uncertified user mappings may still benefit from the last
            # arbitrary-precision iterate.
            if (
                exc.diagnostics.get(
                    'precision_restart',
                    False,
                )
                and exc.last_iterate
            ):
                seed = dict(exc.last_iterate)
                seed['_precision_restart'] = True
            elif not isinstance(seed, MinimaxQuadrature):
                seed = exc.last_iterate or seed

    raise MinimaxConvergenceError(
        f'Could not certify {canonical} n={order}, x_max={cutoff} '
        f'through {precision_attempts[-1]} dps',
        last_iterate=last_iterate,
        diagnostics={'attempts': failures},
    )


def _cache_filename(family: str, n: int, x_max: str) -> str:
    cutoff_tag = hashlib.sha256(str(x_max).encode('ascii')).hexdigest()[:12]
    return f'finite_temperature_v{FORMAT_VERSION}_{family}_n{n}_{cutoff_tag}.json'


def generate_grid_set(
    n: int,
    beta: float,
    e_max: float,
    *,
    dps: int = 80,
    cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
) -> FiniteTemperatureGridSet:
    """Generate/load the IA1-time, IA1-frequency and F-frequency grid set."""

    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError('beta must be a finite positive inverse energy')
    if not math.isfinite(e_max) or e_max <= 0.0:
        raise ValueError('e_max must be a finite positive energy')
    x_max = beta * e_max
    _, order, cutoff = _validate_generation_request(IA1_TIME, n, x_max)
    cache_path = Path(cache_dir).expanduser() if cache_dir is not None else None
    if cache_path is not None:
        cache_path.mkdir(parents=True, exist_ok=True)

    quadratures = {}
    for family in FAMILIES:
        path = cache_path / _cache_filename(family, order, cutoff) if cache_path is not None else None
        quadrature = None
        if path is not None and path.exists():
            loaded = load_grid(path)
            if not isinstance(loaded, MinimaxQuadrature):
                raise ValueError(f'Cache entry {path} is not a single quadrature')
            if (
                loaded.family != family
                or loaded.order != order
                or not math.isclose(float(loaded.x_max), x_max, rel_tol=5.0e-15)
            ):
                raise ValueError(f'Cache entry {path} does not match the request')
            if not loaded.certificate.passed:
                raise ValueError(f'Cache entry {path} does not carry a passing certificate')
            quadrature = loaded
        if quadrature is None:
            quadrature = generate_quadrature(family, order, cutoff, dps=dps)
            if path is not None:
                save_grid(quadrature, path)
        quadratures[family] = quadrature

    return FiniteTemperatureGridSet(
        time=quadratures[IA1_TIME],
        bosonic_frequency=quadratures[IA1_BOSONIC_FREQUENCY],
        fermionic_frequency=quadratures[F_FREQUENCY],
        beta=float(beta),
        e_max=float(e_max),
        x_max=cutoff,
    )


def _canonical_json(data: Mapping[str, Any]) -> bytes:
    return json.dumps(
        data,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')


SerializableGrid = Union[MinimaxQuadrature, FiniteTemperatureGridSet]


def save_grid(grid: SerializableGrid, path: Union[str, os.PathLike[str]]) -> str:
    """Atomically save a versioned decimal-string JSON cache with SHA-256."""

    if isinstance(grid, MinimaxQuadrature):
        kind = 'quadrature'
    elif isinstance(grid, FiniteTemperatureGridSet):
        kind = 'grid_set'
    else:
        raise TypeError('save_grid accepts MinimaxQuadrature or FiniteTemperatureGridSet')
    payload = {'kind': kind, 'data': grid.to_dict()}
    body = {
        'format': FORMAT_NAME,
        'version': FORMAT_VERSION,
        'payload': payload,
    }
    digest = hashlib.sha256(_canonical_json(body)).hexdigest()
    envelope = dict(body)
    envelope['sha256'] = digest

    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f'.{destination.name}.',
        suffix='.tmp',
        dir=str(destination.parent),
        text=True,
    )
    try:
        with os.fdopen(file_descriptor, 'w', encoding='utf-8') as handle:
            json.dump(
                envelope,
                handle,
                ensure_ascii=True,
                allow_nan=False,
                indent=2,
                sort_keys=True,
            )
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return digest


def load_grid(path: Union[str, os.PathLike[str]]) -> SerializableGrid:
    """Load a cache after format, version and SHA-256 verification."""

    source = Path(path).expanduser()
    with source.open('r', encoding='utf-8') as handle:
        envelope = json.load(handle)
    if envelope.get('format') != FORMAT_NAME:
        raise ValueError(f'{source} is not an fcdmft finite-temperature minimax cache')
    if envelope.get('version') != FORMAT_VERSION:
        raise ValueError(f'Unsupported minimax cache version {envelope.get("version")!r}; expected {FORMAT_VERSION}')
    try:
        expected = str(envelope['sha256'])
        body = {
            'format': envelope['format'],
            'version': envelope['version'],
            'payload': envelope['payload'],
        }
    except KeyError as exc:
        raise ValueError(f'Incomplete minimax cache {source}: missing {exc.args[0]}') from None
    observed = hashlib.sha256(_canonical_json(body)).hexdigest()
    if not hmac.compare_digest(expected, observed):
        raise ValueError(f'SHA-256 mismatch in minimax cache {source}')
    payload = envelope['payload']
    if payload.get('kind') == 'quadrature':
        return MinimaxQuadrature.from_dict(payload['data'])
    if payload.get('kind') == 'grid_set':
        return FiniteTemperatureGridSet.from_dict(payload['data'])
    raise ValueError(f'Unknown minimax cache payload kind {payload.get("kind")!r}')


def _basis_matrix(function: Any, samples: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    return np.asarray(function(samples[:, None], nodes[None, :]), dtype=np.float64)


def _least_squares_map(
    source: np.ndarray,
    target: np.ndarray,
    rcond: float,
) -> Tuple[np.ndarray, int, float, float]:
    left, singular, right_t = np.linalg.svd(source, full_matrices=False)
    if singular.size == 0 or singular[0] == 0.0:
        raise np.linalg.LinAlgError('Transform source basis has zero numerical rank')
    retained = singular > rcond * singular[0]
    rank = int(np.count_nonzero(retained))
    if rank == 0:
        raise np.linalg.LinAlgError('Transform source basis is below the requested SVD cutoff')
    inverse = np.zeros_like(singular)
    inverse[retained] = 1.0 / singular[retained]
    coefficients = (right_t.T * inverse) @ (left.T @ target)
    matrix = coefficients.T
    residual = float(np.max(np.abs(source @ coefficients - target)))
    condition = float(singular[0] / singular[rank - 1])
    return matrix, rank, condition, residual


def build_transforms(
    grid_set: FiniteTemperatureGridSet,
    *,
    rcond: Optional[float] = None,
) -> FiniteTemperatureTransforms:
    """Build IA1 and fermionic forward/inverse transforms by SVD fitting."""

    if not isinstance(grid_set, FiniteTemperatureGridSet):
        raise TypeError('build_transforms expects a FiniteTemperatureGridSet')
    n = grid_set.order
    if rcond is None:
        rcond = np.finfo(np.float64).eps * max(128, 24 * n)
    if not math.isfinite(rcond) or not 0.0 < rcond < 1.0:
        raise ValueError('rcond must be finite and lie strictly between zero and one')

    extrema = np.concatenate(
        [
            grid_set.time.extrema_float64,
            grid_set.bosonic_frequency.extrema_float64,
            grid_set.fermionic_frequency.extrema_float64,
        ]
    )
    auxiliary = np.expm1(np.linspace(0.0, np.log1p(float(grid_set.x_max)), max(128, 24 * n)))
    samples = np.unique(np.clip(np.concatenate([extrema, auxiliary]), 0.0, float(grid_set.x_max)))

    tau = grid_set.time.nodes_float64
    nu = grid_set.bosonic_frequency.nodes_float64
    omega = grid_set.fermionic_frequency.nodes_float64
    time_even = _basis_matrix(time_basis, samples, tau)
    time_odd = _basis_matrix(odd_time_basis, samples, tau)
    bosonic = _basis_matrix(bosonic_basis, samples, nu)
    fermionic_cosine = _basis_matrix(fermionic_basis, samples, omega)
    fermionic_sine = _fermionic_sine_basis(samples[:, None], omega[None, :])

    matrices = {}
    ranks = {}
    conditions = {}
    residuals = {}
    pairs = {
        'bosonic_forward': (time_even, bosonic),
        'bosonic_inverse': (bosonic, time_even),
        'fermionic_cosine_forward': (time_odd, fermionic_cosine),
        'fermionic_cosine_inverse': (fermionic_cosine, time_odd),
        'fermionic_sine_forward': (time_even, fermionic_sine),
        'fermionic_sine_inverse': (fermionic_sine, time_even),
    }
    for name, (source, target) in pairs.items():
        matrix, rank, condition, residual = _least_squares_map(source, target, float(rcond))
        matrices[name] = matrix
        ranks[name] = rank
        conditions[name] = condition
        residuals[name] = residual

    return FiniteTemperatureTransforms(
        **matrices,
        ranks=ranks,
        condition_numbers=conditions,
        residuals=residuals,
        sample_count=int(samples.size),
        rcond=float(rcond),
    )


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='fcdmft-minimax-ft',
        description='Generate certified finite-temperature IA1 and F minimax grids.',
    )
    parser.add_argument('--order', '-n', type=int, required=True)
    parser.add_argument('--x-max', type=str, help='Dimensionless beta*E_max cutoff')
    parser.add_argument('--beta', type=float, help='Inverse energy (Hartree^-1 in fcdmft)')
    parser.add_argument('--e-max', type=float, help='Energy cutoff (Hartree in fcdmft)')
    parser.add_argument(
        '--family',
        choices=('all',) + FAMILIES,
        default='all',
        help='Generate one family or a complete production set',
    )
    parser.add_argument('--dps', type=int, default=80)
    parser.add_argument('--tol', default=None)
    parser.add_argument('--output', required=True, help='Output JSON path or cache directory')
    parser.add_argument('--force', action='store_true', help='Replace an existing output file')
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point used by cluster generation jobs."""

    parser = _cli_parser()
    args = parser.parse_args(argv)
    if args.x_max is None and (args.beta is None or args.e_max is None):
        parser.error('provide --x-max, or provide both --beta and --e-max')
    if args.x_max is not None and (args.beta is not None or args.e_max is not None):
        parser.error('--x-max cannot be combined with --beta/--e-max')
    output = Path(args.output).expanduser()

    if args.family == 'all':
        if args.beta is None:
            beta = 1.0
            e_max = float(args.x_max)
        else:
            beta = args.beta
            e_max = args.e_max
        output.mkdir(parents=True, exist_ok=True)
        grid = generate_grid_set(
            args.order,
            beta,
            e_max,
            dps=args.dps,
            cache_dir=output,
        )
        set_path = output / (
            f'finite_temperature_v{FORMAT_VERSION}_set_n{args.order}_'
            f'{hashlib.sha256(str(grid.x_max).encode("ascii")).hexdigest()[:12]}.json'
        )
        if set_path.exists() and not args.force:
            parser.error(f'{set_path} exists; use --force to replace it')
        digest = save_grid(grid, set_path)
        print(f'{set_path}  sha256={digest}')
        return 0

    cutoff = args.x_max if args.x_max is not None else args.beta * args.e_max
    if output.exists() and not args.force:
        parser.error(f'{output} exists; use --force to replace it')
    quadrature = generate_quadrature(
        args.family,
        args.order,
        cutoff,
        dps=args.dps,
        tol=args.tol,
    )
    digest = save_grid(quadrature, output)
    print(f'{output}  sha256={digest}  error={quadrature.worst_case_error}  dps={quadrature.precision}')
    return 0


if __name__ == '__main__':  # pragma: no cover
    # ``fcdmft.gw.minimax.__init__`` exports this module's public API.  Under
    # ``python -m`` that canonical module therefore already exists before
    # runpy evaluates a second ``__main__`` copy.  Dispatch through the
    # canonical copy so dataclass identity checks remain valid.
    from fcdmft.gw.minimax.finite_temperature import main as _canonical_main

    raise SystemExit(_canonical_main())
