#!/usr/bin/env python
#
# Author: Chaoqun Zhang
#         Tianyu Zhu
#

"""Retarded impurity self-energy from restricted EOM-DCSD.

Project the IP and EA resolvents onto sampled response vectors and
combine them into the fragment Green's function.
"""

import numpy as np
from scipy import linalg
from mpi4py import MPI
from fcdmft.solver import ccgf, gmres
from . import dcsd, eom_rdcsd
from . import exchange


def _resolvent(eom, omega, samples, eta, particle):
    """Project each orbital's response onto its sampled solution vectors."""
    cc = eom._cc
    imds = eom.make_imds()
    diag = eom.get_diag(imds)
    if particle:
        source, sink = ccgf.greens_b_vector_ea_rhf, ccgf.greens_e_vector_ea_rhf
        sign = -1
    else:
        source, sink = ccgf.greens_b_vector_ip_rhf, ccgf.greens_e_vector_ip_rhf
        sign = 1
    end_vectors = np.asarray([sink(cc, p) for p in range(cc.nmo)])
    result = np.zeros((len(omega), cc.nmo, cc.nmo), dtype=complex)

    def action(vector):
        # The restricted PySCF contractions operate on real tensors.
        return eom.matvec(vector.real, imds) + 1j * eom.matvec(vector.imag, imds)

    def solve_column(p):
        rhs = source(cc, p)
        if not np.any(rhs):
            return

        def shifted_solutions(matvec, diagonal, source, grid, tol):
            guess = None
            for shift in sign * grid - 1j * eta:
                d = diagonal + shift
                if guess is None:
                    guess = source / d
                solver = gmres.GMRES(lambda x: matvec(x) + shift * x, source, guess, d, tol=tol)
                guess = solver.solve()
                if solver.info:
                    raise RuntimeError(f'Linear solve failed at shift {shift}')
                yield guess

        solutions = list(shifted_solutions(action, diag, rhs, samples, 1e-3))
        basis, _ = linalg.qr(np.column_stack(solutions), mode='economic')
        projected = basis.conj().T @ np.column_stack([action(v) for v in basis.T])
        b = basis.conj().T @ rhs
        e = end_vectors @ basis
        reduced = shifted_solutions(projected.dot, projected.diagonal(), b, omega, 1e-5)
        for iw, solution in enumerate(reduced):
            response = e @ solution
            if particle:
                result[iw, :, p] = response
            else:
                result[iw, p, :] = -response.conj()

    comm = MPI.COMM_WORLD
    error = None
    for p in range(comm.rank, cc.nmo, comm.size):
        try:
            solve_column(p)
        except Exception as exc:
            error = f'Impurity response failed at orbital {p}: {exc}'
            break
    errors = comm.allgather(error)
    for message in errors:
        if message is not None:
            raise RuntimeError(message)
    comm.Allreduce(MPI.IN_PLACE, result)
    return result


def impurity_sigma(mf, omega, eta, ip_samples, ea_samples, exchange_restored=True):
    """Return the retarded self-energy in the orthogonal embedding basis."""
    mycc = dcsd.DCSD(mf).set(conv_tol=1e-8, conv_tol_normt=1e-5, max_cycle=200,
                               diis_space=20).run()
    mycc.solve_lambda()
    if not (mycc.converged and mycc.converged_lambda):
        raise RuntimeError('DCSD or lambda amplitudes did not converge')
    sector = exchange if exchange_restored else eom_rdcsd
    gf = _resolvent(sector.EOMIP(mycc), omega, ip_samples, eta, False)
    gf += _resolvent(sector.EOMEA(mycc), omega, ea_samples, eta, True)
    sigma = -np.linalg.inv(gf)
    diagonal = np.arange(mycc.nmo)
    sigma[:, diagonal, diagonal] += omega[:, None] + 1j * eta - mf.mo_energy
    coeff = mf.get_ovlp() @ mf.mo_coeff
    return coeff @ sigma @ coeff.T
