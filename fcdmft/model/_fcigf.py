"""Projected FCI Green's function for real model impurity orbitals."""

from functools import partial

import numpy as np
from pyscf import ao2mo, fci
from pyscf.fci.direct_spin1 import _unpack


def _lanczos_gf(hop, source, z, tol):
    """Diagonal resolvent of a Hermitian Hamiltonian at all shifts z."""
    source = source.ravel()
    weight = source @ source
    if weight == 0 or z.size == 0:
        return np.zeros_like(z)
    q = source / np.sqrt(weight)
    prev = np.zeros_like(q)
    beta = 0.
    gf = np.zeros_like(z)
    last = np.zeros_like(z)
    residual = np.ones_like(z)
    # In finite precision a repeated Ritz value may require extra iterations.
    for _ in range(2 * q.size):
        r = hop(q).ravel() - beta * prev
        alpha = q @ r
        r -= alpha * q
        # Append one row to the tridiagonal resolvent by a Schur complement.
        last = 1. / (z - alpha - beta**2 * last)
        gf += residual**2 * last
        beta = np.linalg.norm(r)
        # The next Lanczos vector carries the remaining shifted-system residual.
        residual *= beta * last
        if np.max(np.abs(residual)) <= tol:
            break
        prev, q = q, r / beta
    else:
        raise RuntimeError('FCI Lanczos resolvent did not converge at all frequencies')
    return weight * gf


def gf_orbitals(myfci, mf, coeff, z, tol):
    """Projected alpha-spin resolvent for rows of real RHF MO coefficients."""
    mo = mf.mo_coeff
    norb = mo.shape[1]
    nelec = mf.mol.nelec
    h1e = mo.T @ mf.get_hcore() @ mo
    eri = ao2mo.kernel(mf._eri if mf._eri is not None else mf.mol, mo)
    e0 = myfci.energy(h1e, eri, myfci.ci, norb, nelec)
    z = np.asarray(z, dtype=complex)
    frequency_shape = z.shape
    z = z.ravel()
    nproj = len(coeff)
    gf = np.zeros((nproj, nproj, z.size), dtype=complex)
    for sign, op in ((-1, fci.addons.des_a), (1, fci.addons.cre_a)):
        sector = (nelec[0] + sign, nelec[1])
        if not 0 <= sector[0] <= norb:
            continue
        sources = [sum(c * op(myfci.ci, norb, nelec, p) for p, c in enumerate(row))
                   for row in coeff]
        h2e = myfci.absorb_h1e(h1e, eri, norb, sector, 0.5)
        links = _unpack(norb, sector, None)

        hop = partial(myfci.contract_2e, h2e, norb=norb, nelec=sector, link_index=links)
        # IP poles are E0 - E(N-1), and EA poles are E(N+1) - E0.
        shifts = e0 + sign * z
        diag = [_lanczos_gf(hop, source, shifts, tol) for source in sources]
        for p, source in enumerate(sources):
            gf[p, p] += sign * diag[p]
            for q in range(p):
                # For a real symmetric H, G(p+q) = Gpp + Gqq + 2 Gpq.
                pair = _lanczos_gf(hop, source + sources[q], shifts, tol)
                gf[p, q] += sign * 0.5 * (pair - diag[p] - diag[q])
                gf[q, p] = gf[p, q]
    return gf.reshape((nproj, nproj) + frequency_shape)
