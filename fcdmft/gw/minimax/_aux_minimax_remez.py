"""F-only auxiliary-grid continuation using the benchmarked Remez correction.

No change to the public finite-temperature generation envelope or certificate.
All extrapolation is a starting guess; only independently certified grids
leave this module.  Imported lazily on an auxiliary-grid cache miss.
"""

import math
from functools import lru_cache

import mpmath as mp

from . import _finite_temperature_remez as remez
from .finite_temperature import (
    F_FREQUENCY,
    MinimaxConvergenceError,
    generate_quadrature,
)


def _factor_solve(matrix):
    permutation, lower, upper = mp.lu(matrix)
    size = matrix.rows
    indices = [next(j for j in range(size) if permutation[i, j]) for i in range(size)]

    def solve(rhs):
        y = [mp.mpf(0)] * size
        for i in range(size):
            y[i] = rhs[indices[i]] - mp.fsum(lower[i, j] * y[j] for j in range(i))
        x = [mp.mpf(0)] * size
        for i in range(size - 1, -1, -1):
            x[i] = (y[i] - mp.fsum(upper[i, j] * x[j] for j in range(i + 1, size))) / upper[i, i]
        return mp.matrix(x)

    return solve


def _fixed_references(nodes, weights, refs, error):
    """Affine-invariant damped Newton, ported from the Cu generation driver."""
    order, size = len(nodes), len(refs)
    signs = [mp.mpf((-1) ** i) for i in range(size)]

    def values(nn, ww, ee):
        return mp.matrix([remez._residual(F_FREQUENCY, x, nn, ww) - s * ee for x, s in zip(refs, signs)])

    for iteration in range(45):
        jacobian = mp.matrix(size)
        residuals = values(nodes, weights, error)
        for row, (x, sign) in enumerate(zip(refs, signs)):
            _, terms, derivatives, _, _ = remez._target_and_terms(F_FREQUENCY, x, nodes)
            for j in range(order):
                jacobian[row, j] = -weights[j] * terms[j]
                jacobian[row, order + j] = -weights[j] * derivatives[j] * nodes[j]
            jacobian[row, size - 1] = -sign
        solve = _factor_solve(jacobian)
        delta = -solve(residuals)
        merit = mp.norm(delta)
        if (max(abs(v) for v in residuals) < min(mp.mpf('1e-40'), abs(error) * mp.mpf('1e-26'))
                and merit < mp.mpf('1e-24')):
            return nodes, weights, error, iteration + 1
        alpha = mp.mpf(1)
        for _ in range(45):
            ww = [w * (1 + alpha * delta[j]) for j, w in enumerate(weights)]
            nn = [v * (1 + alpha * delta[order + j]) for j, v in enumerate(nodes)]
            ee = error + alpha * delta[size - 1]
            if (remez._valid_parameters(F_FREQUENCY, nn, ww, max(abs(ee), mp.eps))
                    and mp.norm(solve(values(nn, ww, ee))) < (1 - alpha / 4) * merit):
                nodes, weights, error = nn, ww, ee
                break
            alpha /= 2
        else:
            raise RuntimeError('Auxiliary F-grid Newton line search stalled')
    raise RuntimeError('Auxiliary F-grid Newton iteration limit')


def _correct(seed, order, cutoff, precision):
    """Converge a seed and apply the unchanged independent production audit."""
    with mp.workdps(precision):
        x_max = mp.mpf(cutoff)
        nodes = [mp.mpf(v) for v in seed['nodes']]
        weights = [mp.mpf(v) for v in seed['weights']]
        refs = [mp.mpf(v) for v in seed['references']]
        error, total = mp.mpf(0), 0
        count = 2 * order + 1
        if (len(nodes) != order or len(weights) != order or len(refs) != count
                or not remez._valid_parameters(F_FREQUENCY, nodes, weights, mp.mpf(1))
                or any(a >= b for a, b in zip(refs, refs[1:])) or refs[0] <= 0 or refs[-1] != x_max):
            raise ValueError('Inadmissible auxiliary F-grid seed')
        for exchange in range(30):
            nodes, weights, error, steps = _fixed_references(nodes, weights, refs, error)
            total += steps
            boundaries = [mp.mpf(0)] + [(a + b) / 2 for a, b in zip(refs, refs[1:])]
            try:
                locations = [remez._bisect_derivative_root(F_FREQUENCY, a, b, nodes, weights, digits=45)
                             for a, b in zip(boundaries, boundaries[1:])]
                locations.append(x_max)
                extrema = [(x, remez._residual(F_FREQUENCY, x, nodes, weights)) for x in locations]
            except ValueError:
                extrema = remez._all_extrema(F_FREQUENCY, nodes, weights, x_max, count)
            alternating = remez._alternating_candidates(extrema, count)
            if len(alternating) != count:
                raise RuntimeError('Incomplete auxiliary F-grid alternation')
            maximum = max(abs(v) for _, v in extrema)
            spread = (maximum - min(abs(v) for _, v in alternating)) / maximum
            if spread < mp.mpf('1e-22'):
                audited = remez._all_extrema(F_FREQUENCY, nodes, weights, x_max, count, multiplier=2)
                iterate = remez._Iterate(
                    nodes=nodes, weights=weights, error=abs(error),
                    references=[x for x, _ in alternating], signs=[int(mp.sign(v)) for _, v in alternating],
                    newton_iterations=total, exchange_iterations=exchange,
                )
                return remez._certify(
                    F_FREQUENCY, order, x_max, iterate, audited, precision, mp.mpf('1e-40'), 0,
                    experimental=order > 30 or x_max > mp.mpf('1e6'),
                )
            refs = [x for x, _ in alternating]
        raise RuntimeError('Auxiliary F-grid Remez exchange limit')


def _resample(values, count, endpoints):
    old = len(values)
    old_q = [mp.mpf(i) / (old - 1) if endpoints else (mp.mpf(i) + mp.mpf('.5')) / old for i in range(old)]
    new_q = [mp.mpf(i) / (count - 1) if endpoints else (mp.mpf(i) + mp.mpf('.5')) / count for i in range(count)]
    result = []
    for q in new_q:
        left = max(0, min(old - 2, sum(q > v for v in old_q) - 1))
        fraction = (q - old_q[left]) / (old_q[left + 1] - old_q[left])
        result.append((1 - fraction) * values[left] + fraction * values[left + 1])
    return result


def _order_seed(history, order):
    coordinates = [mp.mpf(1) / q.order for q in history]
    target = mp.mpf(1) / order
    factors = [mp.fprod((target - b) / (a - b) for j, b in enumerate(coordinates) if i != j)
               for i, a in enumerate(coordinates)]
    seed = {}
    for field in ('nodes', 'weights', 'references'):
        refs = field == 'references'
        count = 2 * order + 1 if refs else order
        samples = [_resample([mp.log1p(mp.mpf(v)) if refs else mp.log(mp.mpf(v))
                              for v in (q.extrema if refs else getattr(q, field))], count, refs)
                   for q in history]
        seed[field] = [mp.nstr((mp.expm1 if refs else mp.exp)(mp.fsum(f * s[i] for f, s in zip(factors, samples))), mp.mp.dps)
                       for i in range(count)]
    seed['references'][-1] = history[-1].x_max
    return seed


def _cutoff_seed(history, cutoff):
    current = history[-1]
    seed = {'nodes': list(current.nodes), 'weights': list(current.weights), 'references': list(current.extrema)}
    if len(history) >= 2:
        previous = history[-2]
        fraction = mp.log(mp.mpf(cutoff) / mp.mpf(current.x_max)) / mp.log(mp.mpf(current.x_max) / mp.mpf(previous.x_max))
        for field in seed:
            refs = field == 'references'
            a, b = (previous.extrema, current.extrema) if refs else (getattr(previous, field), getattr(current, field))
            transform, inverse = (mp.log1p, mp.expm1) if refs else (mp.log, mp.exp)
            seed[field] = [mp.nstr(inverse(transform(mp.mpf(y)) + fraction * (transform(mp.mpf(y)) - transform(mp.mpf(x)))), mp.mp.dps)
                           for x, y in zip(a, b)]
    seed['references'][-1] = cutoff
    return seed


@lru_cache(maxsize=128)
def generate_aux_quadrature(order, cutoff, *, dps=80):
    """Generate one F quadrature, retaining explicit out-of-v1 provenance."""
    if not 1 <= order <= 100 or not 0 < float(cutoff) <= 1.2e7:
        raise ValueError('Auxiliary F-grid generation requires order <= 100 and cutoff <= 1.2e7')
    if order <= 30 and float(cutoff) <= 1e6:
        return generate_quadrature(F_FREQUENCY, order, cutoff, dps=dps)
    precisions = sorted({dps, *(p for p in (120, 160, 240) if p >= dps)})
    failures = []
    last_seed = {}
    if order <= 30:
        # Start within v1, then extend only the F grid.  The public IA1/F
        # generator, cache schema, and independent audit stay unchanged.
        history = [generate_aux_quadrature(order, '1000000', dps=dps)]
        ratio = 1.3
        while float(history[-1].x_max) < float(cutoff):
            target = min(float(cutoff), float(history[-1].x_max) * ratio)
            text = format(target, '.17g')
            candidate = None
            for precision in precisions:
                with mp.workdps(precision):
                    last_seed = _cutoff_seed(history, text)
                    try:
                        candidate = _correct(last_seed, order, text, precision)
                    except (RuntimeError, ValueError, ArithmeticError) as exc:
                        failures.append({'cutoff': text, 'precision': precision, 'message': str(exc)})
                        continue
                break
            if candidate is None:
                ratio = math.sqrt(ratio)
                if ratio < 1.001:
                    break
            else:
                history.append(candidate)
                ratio = 1 + min(0.3, (ratio - 1) * 1.5)
        else:
            return history[-1]
    else:
        # The Cu sweep's high-order predictor: arbitrary-precision 1/n
        # extrapolation, corrected and audited at each intervening order.
        history = [generate_aux_quadrature(n, cutoff, dps=dps) for n in range(max(28, order - 12), order)]
        preferred = min(10, max(3, order // 10))
        lengths = list(dict.fromkeys((preferred, preferred + 1, preferred - 1, 4, 3, 2, 5, 6, 7, 8, 9, 10, 11, 12)))
        for precision in precisions:
            for length in lengths:
                if len(history) < length:
                    continue
                with mp.workdps(precision):
                    try:
                        last_seed = _order_seed(history[-length:], order)
                        return _correct(last_seed, order, cutoff, precision)
                    except (RuntimeError, ValueError, ArithmeticError) as exc:
                        failures.append({'history': length, 'precision': precision, 'message': str(exc)})
    raise MinimaxConvergenceError(
        f'Could not certify auxiliary F grid n={order}, x_max={cutoff}',
        last_iterate=last_seed, diagnostics={'attempts': failures[-12:]},
    )
