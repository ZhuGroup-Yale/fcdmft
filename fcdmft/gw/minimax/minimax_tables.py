"""Read-only, upper-cutoff lookup of certified dimensionless minimax grids.

Runtime requires only NumPy. Generation remains an explicit offline operation.
A table for [0, X_table] covers every requested [0, X] with X <= X_table;
its nodes, weights, cutoff and certificate are never stretched or relabelled.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import hmac
import json
import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from .finite_temperature import (
    F_FREQUENCY,
    FAMILIES,
    IA1_BOSONIC_FREQUENCY,
    IA1_TIME,
    FiniteTemperatureGridSet,
    MinimaxQuadrature,
    _canonical_family,
    _canonical_json,
    load_grid,
    quadrature_residual,
)

TABLE_FORMAT = 'fcdmft-minimax-tables'
TABLE_VERSION = 1
DEFAULT_TABLE = Path(__file__).with_name('data') / 'minimax_tables_v1.json.gz'


class MinimaxTableUnavailableError(ValueError):
    """No certified table covers the requested family, order and cutoff."""


def _request(family, n, x_max):
    family = _canonical_family(family)
    max_order, max_cutoff = (100, 1.2e7) if family == F_FREQUENCY else (30, 1e6)
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not 1 <= n <= max_order:
        raise ValueError(f'order must be an integer between 1 and {max_order}')
    if isinstance(x_max, (bool, np.bool_)):
        raise ValueError('x_max must be finite and positive')
    x_max = float(x_max)
    if not math.isfinite(x_max) or not 0 < x_max <= max_cutoff:
        raise ValueError(f'x_max must satisfy 0 < x_max <= {max_cutoff:g}')
    return family, int(n), x_max


def validate_tabulated_grid(q):
    """Check certificate and numerical structure, without importing mpmath.

    This verifies a stored certificate, not a new high-precision minimax solve.
    The offline publisher additionally audits the float64 residual independently.
    """
    if not isinstance(q, MinimaxQuadrature):
        raise ValueError('A table entry must be a single minimax quadrature')
    _request(q.family, q.order, q.x_max)
    c = q.certificate
    expected = 2 * q.order + (q.family != IA1_BOSONIC_FREQUENCY)
    if not (c.passed and c.float64_ok and c.alternation and c.positivity and c.ordering
            and c.expected_alternants == expected and c.observed_alternants >= expected
            and len(q.extrema) == expected):
        raise ValueError('Table entry requires a certified float64-safe grid with complete alternation')
    nodes, weights, extrema = q.nodes_float64, q.weights_float64, q.extrema_float64
    if not (all(np.all(np.isfinite(v)) for v in (nodes, weights, extrema))
            and np.all(weights > 0) and np.all(np.diff(nodes) > 0)
            and np.all(np.diff(extrema) > 0) and extrema[0] >= 0
            and extrema[-1] <= float(q.x_max)):
        raise ValueError('Invalid table nodes, weights or extrema')
    if q.family == IA1_BOSONIC_FREQUENCY:
        valid_nodes = nodes[0] == 0 and np.all(nodes[1:] > 0)
    else:
        valid_nodes = nodes[0] > 0 and (q.family != IA1_TIME or nodes[-1] < 0.5)
    errors = [float(q.worst_case_error), float(c.independent_max_error),
              float(c.reported_error), c.float64_max_error, c.float64_limit]
    if not valid_nodes or not all(math.isfinite(e) and e >= 0 for e in errors):
        raise ValueError('Invalid table domain or error diagnostics')
    if (c.float64_max_error > c.float64_limit
            or c.float64_limit > max(5 * float(c.independent_max_error), 5e-13) * (1 + 1e-14)):
        raise ValueError('Invalid float64 certificate limit')
    return q


def audit_tabulated_grid(q, samples=4097):
    """Independent float64 audit on linear/log meshes plus all alternants."""
    validate_tabulated_grid(q)
    x_max = float(q.x_max)
    x = np.unique(np.concatenate((np.linspace(0, x_max, samples),
                                 np.expm1(np.linspace(0, np.log1p(x_max), samples)),
                                 q.extrema_float64)))
    error = float(np.max(np.abs(quadrature_residual(q, x))))
    limit = max(5 * float(q.certificate.independent_max_error), 5e-13)
    if not math.isfinite(error) or error > limit:
        raise ValueError(f'Independent table audit failed: {q.family}, n={q.order}, '
                         f'X={q.x_max}, error={error:g}, limit={limit:g}')
    return error


def write_table_catalog(grids, path, *, provenance=None):
    """Offline publication: validate/audit grids and atomically write a catalog.

Duplicate identities are rejected. The original arbitrary-precision strings,
experimental flags and certificates are preserved. Gzip output is deterministic.
"""
    entries, keys = [], set()
    for q in sorted(grids, key=lambda v: (v.family, v.order, float(v.x_max))):
        key = q.family, q.order, float(q.x_max)
        if key in keys:
            raise ValueError(f'Duplicate minimax table identity: {key}')
        keys.add(key)
        audit_tabulated_grid(q)
        entries.append(q.to_dict())
    if not entries:
        raise ValueError('Cannot publish an empty minimax table catalog')
    body = {'format': TABLE_FORMAT, 'version': TABLE_VERSION,
            'grids': entries, 'provenance': provenance or {}}
    digest = hashlib.sha256(_canonical_json(body)).hexdigest()
    data = _canonical_json(dict(body, sha256=digest)) + b'\n'
    destination = Path(path).expanduser()
    if destination.suffix == '.gz':
        data = gzip.compress(data, mtime=0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f'.{destination.name}.', dir=str(destination.parent))
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return digest


@lru_cache(maxsize=8)
def _read_catalog(path, mtime_ns, size):
    # The stat key invalidates the cache on replacement; contents are hashed on
    # each actual read. There are no writes or temporary files on this path.
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        body = json.load(stream)
    digest = body.pop('sha256', '')
    if not hmac.compare_digest(str(digest), hashlib.sha256(_canonical_json(body)).hexdigest()):
        raise ValueError(f'SHA-256 mismatch in minimax table catalog {path}')
    if body.get('format') != TABLE_FORMAT or body.get('version') != TABLE_VERSION:
        raise ValueError(f'Unsupported minimax table catalog format/version: {path}')
    entries = {}
    for data in body['grids']:
        q = validate_tabulated_grid(MinimaxQuadrature.from_dict(data))
        key = q.family, q.order, float(q.x_max)
        if key in entries:
            raise ValueError(f'Duplicate minimax table identity: {key}')
        entries[key] = q
    return entries, digest


def _catalog(table_path):
    path = Path(table_path if table_path is not None else
                os.environ.get('FCDMFT_MINIMAX_TABLE', DEFAULT_TABLE)).expanduser().resolve()
    if not path.is_file():
        raise MinimaxTableUnavailableError(f'Minimax table catalog not found: {path}. '
                                          'Install the bundled data or select an offline-built catalog.')
    stat = path.stat()
    entries, digest = _read_catalog(str(path), stat.st_mtime_ns, stat.st_size)
    return entries, str(path), digest


def _info(q, requested, path, digest):
    return {'family': q.family, 'order': q.order, 'requested_x_max': requested,
            'table_x_max': float(q.x_max), 'table_path': path, 'table_sha256': digest,
            'worst_case_error': q.worst_case_error,
            'float64_error_bound': q.certificate.float64_limit,
            'experimental': q.experimental}


def load_tabulated_quadrature(family, n, x_max, *, table_path=None, return_info=False):
    """Select the smallest certified upper cutoff, without generation/interpolation.

The returned quadrature retains its *table* cutoff and certificate. The bound
applies on the requested subinterval, but this is not generally its optimal
minimax grid. No smaller cutoff, different order, or automatic generation is
substituted on a miss. An explicit table_path replaces the bundled catalog.
"""
    family, n, requested = _request(family, n, x_max)
    entries, path, digest = _catalog(table_path)
    cutoffs = sorted(x for fam, order, x in entries if fam == family and order == n)
    covering = [x for x in cutoffs if x >= requested]
    if not covering:
        raise MinimaxTableUnavailableError(
            f'No tabulated {family} grid covers n={n}, X={requested:g}. '
            f'Available cutoffs for this order: {cutoffs}. '
            'Generate and certify an additional grid explicitly offline; no runtime generation was attempted.')
    q = MinimaxQuadrature.from_dict(entries[family, n, covering[0]].to_dict())
    return (q, _info(q, requested, path, digest)) if return_info else q


def load_tabulated_grid_set(n, beta, e_max, *, table_path=None, return_info=False):
    """Load all three families at their smallest *common* covering cutoff.

beta is the physical inverse temperature, unlike RPA's beta_aux. The result's
e_max is the table coverage X_table/beta; return_info records the requested
e_max separately. All existing physical scaling and transforms are unchanged.
"""
    if (isinstance(beta, (bool, np.bool_)) or isinstance(e_max, (bool, np.bool_))
            or not math.isfinite(beta) or not math.isfinite(e_max) or beta <= 0 or e_max <= 0):
        raise ValueError('beta and e_max must be finite and positive')
    _, n, requested = _request(IA1_TIME, n, beta * e_max)
    entries, path, digest = _catalog(table_path)
    covering = set.intersection(*[
        {x for fam, order, x in entries if fam == family and order == n and x >= requested}
        for family in FAMILIES])
    if not covering:
        raise MinimaxTableUnavailableError(f'No common three-family table cutoff covers n={n}, X={requested:g}')
    cutoff = min(covering)
    grids = {family: MinimaxQuadrature.from_dict(entries[family, n, cutoff].to_dict()) for family in FAMILIES}
    result = FiniteTemperatureGridSet(
        time=grids[IA1_TIME], bosonic_frequency=grids[IA1_BOSONIC_FREQUENCY],
        fermionic_frequency=grids[F_FREQUENCY], beta=float(beta), e_max=cutoff / beta,
        x_max=grids[IA1_TIME].x_max)
    info = {'requested_e_max': float(e_max), 'requested_x_max': requested,
            'table_x_max': cutoff, 'table_path': path, 'table_sha256': digest}
    return (result, info) if return_info else result


def main(argv=None):
    """Explicit offline catalog builder/auditor; never called by RPA."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build', help='Pack certified JSON grids; independently audit float64 residuals')
    build.add_argument('inputs', nargs='+', type=Path)
    build.add_argument('--output', required=True, type=Path)
    build.add_argument('--force', action='store_true')
    audit = sub.add_parser('audit', help='Audit every entry in a published catalog')
    audit.add_argument('catalog', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'build':
        if args.output.exists() and not args.force:
            parser.error('Output exists; use --force to replace it')
        grids, sources = [], {}
        for path in args.inputs:
            grid = load_grid(path)
            sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            grids.extend([grid] if isinstance(grid, MinimaxQuadrature) else
                         [grid.time, grid.bosonic_frequency, grid.fermionic_frequency])
        digest = write_table_catalog(grids, args.output, provenance={'source_sha256': sources})
        print(json.dumps({'count': len(grids), 'sha256': digest, 'path': str(args.output)}))
    else:
        entries, path, digest = _catalog(args.catalog)
        for q in entries.values():
            audit_tabulated_grid(q)
        print(json.dumps({'passed': True, 'count': len(entries), 'sha256': digest, 'path': path}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
