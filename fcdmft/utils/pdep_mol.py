"""PDEP-like molecular GW screening."""

import time
from numbers import Integral, Real

import numpy as np
import scipy.linalg as sla
from pyscf import df, lib
from pyscf.ao2mo._ao2mo import nr_e2
from pyscf.lib import logger

from fcdmft.dmft._mpi import MPI


def _check_memory(gw, required, label):
    available = gw.max_memory - lib.current_memory()[0]
    if required > available and not gw.mol.incore_anyway:
        raise MemoryError(f'{label} needs about {required:.1f} MB, but only {max(0.0, available):.1f} MB is available')


def _block_sizes(gw, nleft, nright, work_size, reserve=0.0):
    """Choose orbital blocks that minimize DF passes within ``max_memory``."""
    if gw.mol.incore_anyway:
        return nleft, nright

    available = gw.max_memory - lib.current_memory()[0] - reserve
    npair = int(max(0.0, available) * 1e6 / (8 * work_size))
    if npair < 1:
        raise MemoryError('No memory is available for a PDEP outcore orbital block')

    best = None
    for left in range(1, min(nleft, npair) + 1):
        right = min(nright, npair // left)
        nblocks = ((nleft + left - 1) // left) * ((nright + right - 1) // right)
        score = (nblocks, -left * right, -right)
        if best is None or score < best[0]:
            best = score, left, right
    return best[1:]


def _balance_blocks(nleft, nright, left, right):
    """Lower peak workspace without adding orbital blocks or AO-file scans."""
    ni = (nleft + left - 1) // left
    na = (nright + right - 1) // right
    return (nleft + ni - 1) // ni, (nright + na - 1) // na


def _mpi_blocks(comm, nleft, nright, left, right):
    """Agree on memory-safe block caps and expose work for available ranks."""
    if comm is not None and comm.Get_size() > 1:
        size = comm.Get_size()
        left = comm.allreduce(left, op=MPI.MIN)
        right = comm.allreduce(right, op=MPI.MIN)
        ni = (nleft + left - 1) // left
        na = (nright + right - 1) // right
        if ni * na < size:
            ni = min(nleft, size)
            if ni > 1:
                left = min(left, (nleft - 1) // (ni - 1))
            ni = (nleft + left - 1) // left
            na = min(nright, (size + ni - 1) // ni)
            if na > 1:
                right = min(right, (nright - 1) // (na - 1))
    return _balance_blocks(nleft, nright, left, right)


def _reduce_to_owner(comm, array, owner=0):
    """Sum a contiguous array onto its owner using bounded, copy-free messages."""
    assert array.flags.c_contiguous
    flat = array.reshape(-1)
    for p0, p1 in lib.prange(0, flat.size, max(1, int(64e6 / array.itemsize))):
        if comm.Get_rank() == owner:
            comm.Reduce(MPI.IN_PLACE, flat[p0:p1], root=owner)
        else:
            comm.Reduce(flat[p0:p1], None, root=owner)


def _df_buffer_memory(gw):
    """Return the transformed auxiliary block size and fixed DF memory."""
    aux_block = min(gw.with_df.get_naoaux(), gw.with_df.blockdim)
    nao_pair = gw.mol.nao_nr() * (gw.mol.nao_nr() + 1) // 2
    # Leave most of the budget for resident MO factors and response work.
    aux_block = min(aux_block, max(16, int(0.05 * gw.max_memory * 1e6 / (16 * nao_pair))))
    return aux_block, 2 * aux_block * nao_pair * 8 / 1e6


def _ao2mo_block(gw, mo_left, mo_right):
    """Transform one rectangular MO-pair block over the complete auxiliary basis."""
    nleft, nright = mo_left.shape[1], mo_right.shape[1]
    mo = np.asarray(np.hstack((mo_left, mo_right)), order='F')
    naux = gw.with_df.get_naoaux()

    lpq = np.empty((naux, nleft * nright))
    aux_block, _ = _df_buffer_memory(gw)
    p0 = 0
    for eri1 in gw.with_df.loop(blksize=aux_block):
        p1 = p0 + eri1.shape[0]
        nr_e2(eri1, mo, (0, nleft, nleft, nleft + nright), aosym='s2', mosym='s1', out=lpq[p0:p1])
        p0 = p1
    return lpq


def ao2mo_ov(gw, mo_coeff, mo_occ):
    """Transform the complete DF tensor of the occupation-changing transitions to the MO basis."""
    mo_coeff = np.asarray(mo_coeff, order='F')
    left, right = _get_transition_orbitals(mo_occ)
    naux = gw.with_df.get_naoaux()
    _, df_memory = _df_buffer_memory(gw)
    _check_memory(gw, naux * left.size * right.size * 8 / 1e6 + df_memory, 'PDEP transition integrals')
    lia = _ao2mo_block(gw, mo_coeff[:, left], mo_coeff[:, right])
    return lia.reshape(naux, left.size, right.size)


def _project_lia(gw, basis, lia):
    """Consume an internal complete Lia buffer, then shrink it to reduced rank."""
    owner = lia if lia.flags.owndata else lia.base
    if not (lia.flags.c_contiguous and lia.flags.writeable and
            isinstance(owner, np.ndarray) and owner.flags.owndata and owner.nbytes == lia.nbytes):
        raise ValueError('PDEP projection requires a complete writable contiguous buffer')
    naux, nvec = basis.shape
    factors = lia.reshape(naux, -1)
    memory = min(0.05 * gw.max_memory, gw.max_memory - lib.current_memory()[0])
    blksize = max(1, min(factors.shape[1], int(memory * 1e6 / (8 * (naux + nvec)))))
    _check_memory(gw, (naux + nvec) * blksize * 8 / 1e6, 'PDEP projection workspace')
    for p0 in range(0, factors.shape[1], blksize):
        p1 = min(p0 + blksize, factors.shape[1])
        # Columns are independent: do not overwrite any as-yet unprojected input.
        factors[:nvec, p0:p1] = lib.dot(basis.T, factors[:, p0:p1])
    del factors
    owner.resize((nvec, *lia.shape[1:]), refcheck=False)
    return owner


def ao2mo_pdep(gw, mo_coeff, basis):
    """Project AO factors once, then transform all pairs for each spin."""
    mo_coeff = np.asarray(mo_coeff)
    unrestricted = mo_coeff.ndim == 3
    coeffs = mo_coeff if unrestricted else mo_coeff[None]
    basis = np.asarray(basis)
    nvec = basis.shape[1]
    nao, nmo = mo_coeff.shape[-2:]
    nao_pair = nao * (nao + 1) // 2
    aux_block, df_memory = _df_buffer_memory(gw)
    required = nvec * (nao_pair + len(coeffs) * nmo**2) * 8 / 1e6 + df_memory
    _check_memory(gw, required, 'reduced PDEP integrals')

    reduced_ao = np.zeros((nao_pair, nvec), order='F')
    p0 = 0
    for eri1 in gw.with_df.loop(blksize=aux_block):
        p1 = p0 + eri1.shape[0]
        reduced_ao = sla.blas.dgemm(
            alpha=1.0, a=eri1, b=basis[p0:p1], c=reduced_ao, trans_a=1, beta=1.0, overwrite_c=True
        )
        p0 = p1

    lpdep = [
        nr_e2(reduced_ao.T, np.asarray(coeff, order='F'), (0, nmo, 0, nmo), aosym='s2', mosym='s1').reshape(
            nvec, nmo, nmo
        )
        for coeff in coeffs
    ]
    return lpdep if unrestricted else lpdep[0]


def ao2mo_pdep_block(gw, mo_left, mo_right, basis):
    """Transform and project one rectangular MO-pair block."""
    nleft, nright = mo_left.shape[1], mo_right.shape[1]
    mo = np.asarray(np.hstack((mo_left, mo_right)), order='F')
    lpdep = np.zeros((basis.shape[1], nleft * nright))
    aux_block, _ = _df_buffer_memory(gw)
    p0 = 0
    l_block = None
    for eri1 in gw.with_df.loop(blksize=aux_block):
        p1 = p0 + eri1.shape[0]
        l_block = nr_e2(eri1, mo, (0, nleft, nleft, nleft + nright), aosym='s2', mosym='s1', out=l_block)
        lib.dot(basis[p0:p1].T, l_block, c=lpdep, beta=1.0)
        p0 = p1
    return lpdep


def _validate_basis_options(naux, nvec, eig_threshold, eig_tol):
    if nvec is not None and eig_threshold is not None:
        raise ValueError('nvec and eig_threshold are mutually exclusive')
    if nvec is not None:
        if isinstance(nvec, bool) or not isinstance(nvec, Integral) or nvec < 1 or (naux is not None and nvec > naux):
            raise ValueError('pdep_nvec must be between 1 and the auxiliary dimension')
    elif (
        isinstance(eig_threshold, bool)
        or not isinstance(eig_threshold, Real)
        or not np.isfinite(eig_threshold)
        or not 0.0 < eig_threshold <= 1.0
    ):
        raise ValueError('pdep_eig_threshold must be in the interval (0, 1]')
    if isinstance(eig_tol, bool) or not isinstance(eig_tol, Real) or not np.isfinite(eig_tol) or eig_tol <= 0.0:
        raise ValueError('pdep_eig_tol must be finite and positive')


def _get_eigenpairs(static_response, nvec, eig_threshold, eig_tol):
    if nvec is None:
        eigvals, basis = sla.eigh(static_response, overwrite_a=True, check_finite=False)
    else:
        first = static_response.shape[0] - nvec
        eigvals, basis = sla.eigh(
            static_response, subset_by_index=(first, static_response.shape[0] - 1), overwrite_a=True, check_finite=False
        )
    eigvals = eigvals[::-1]
    basis = basis[:, ::-1]
    if eig_threshold is not None:
        if eigvals[0] <= 0.0:
            raise RuntimeError('The static PDEP response has no positive eigenvalues')
        nvec = np.count_nonzero(eigvals >= eig_threshold * eigvals[0])
        eigvals = eigvals[:nvec]
    basis = np.asarray(basis[:, :nvec], order='C')
    if eigvals[-1] < -eig_tol:
        raise RuntimeError('The static PDEP response has a negative eigenvalue')
    return basis, eigvals


def _get_transition_orbitals(mo_occ, max_occ=2.0):
    """Return unique occupation-changing transition spaces."""
    left = np.flatnonzero(mo_occ > 1e-12)
    right = np.flatnonzero(mo_occ < max_occ - 1e-12)
    if left.size == 0 or right.size == 0:
        raise ValueError('PDEP GWAC requires occupation-changing transitions')
    return left, right


def _get_response_weight(omega, mo_energy, mo_occ, left, right):
    """Return weights for unique occupation-changing transitions."""
    eia = mo_energy[left, None] - mo_energy[None, right]
    fia = mo_occ[left, None] - mo_occ[None, right]
    weight = np.zeros_like(eia)
    mask = (fia > 1e-12) & (eia < -1e-12)
    np.divide(2.0 * eia * fia, omega**2 + eia**2, out=weight, where=mask)
    return weight


def get_basis(
        mo_energy, mo_occ, lia, nvec=None, eig_threshold=None, eig_tol=1e-7,
        omega=0.0):
    """Build K=-Pi(i omega), weighting the caller-owned factors in place."""
    mo_energy = np.asarray(mo_energy)
    mo_occ = np.asarray(mo_occ)
    unrestricted = mo_energy.ndim == 2
    factors = [np.asarray(a) for a in lia] if unrestricted else [np.asarray(lia)]
    if (
        mo_energy.ndim not in (1, 2)
        or mo_occ.shape != mo_energy.shape
        or len(factors) != len(np.atleast_2d(mo_energy))
        or any(a.ndim != 3 for a in factors)
    ):
        raise ValueError('Inconsistent PDEP orbital energies, occupations, or factors')
    naux = factors[0].shape[0]
    _validate_basis_options(naux, nvec, eig_threshold, eig_tol)
    static_response = np.zeros((naux, naux))
    for energy, occ, a in zip(np.atleast_2d(mo_energy), np.atleast_2d(mo_occ), factors):
        left = np.flatnonzero(occ > 1e-12)
        right = np.flatnonzero(occ < (1.0 if unrestricted else 2.0) - 1e-12)
        if a.shape != (naux, left.size, right.size):
            raise ValueError('Lia shape is inconsistent with the transition spaces')
        if not a.flags.c_contiguous or not a.flags.writeable:
            raise ValueError('Lia must be a writable C-contiguous array')
        if a.size:
            a *= np.sqrt(-_get_response_weight(omega, energy, occ, left, right))
            a = a.reshape(naux, -1)
            static_response = sla.blas.dgemm(
                alpha=1.0, a=a.T, b=a.T, c=static_response.T, beta=1.0, trans_a=1, overwrite_c=True
            ).T
    return _get_eigenpairs(static_response, nvec, eig_threshold, eig_tol)


def get_basis_outcore(
        gw, mo_energy, mo_coeff, nvec=None, eig_threshold=None, eig_tol=1e-7,
        omega=0.0, comm=None):
    """Build the PDEP basis from orbital blocks, optionally shared by MPI ranks.

    MPI callers must provide identical orbitals and read-only DF inputs.
    The static response is reduced to rank zero; every rank receives its basis.
    """
    mo_energy = np.asarray(mo_energy)
    mo_coeff = np.asarray(mo_coeff)
    unrestricted = mo_energy.ndim == 2
    if not unrestricted:
        mo_coeff = mo_coeff[None]
    mo_occ = np.asarray(gw.mo_occ)[np.asarray(gw.get_frozen_mask())].reshape(mo_energy.shape)
    naux = gw.with_df.get_naoaux()
    _validate_basis_options(naux, nvec, eig_threshold, eig_tol)
    static_memory = naux**2 * 8 / 1e6
    # hooks bound by the branch's GW classes; fall back to the module functions
    aux_block, df_memory = getattr(gw, '_pdep_df_buffer_memory', lambda: _df_buffer_memory(gw))()
    ao2mo_block = getattr(gw, '_pdep_ao2mo_block', lambda left, right: _ao2mo_block(gw, left, right))
    static_work = naux + aux_block
    _check_memory(gw, static_memory, 'PDEP static response')
    # Touch the accumulator before sizing blocks from current RSS.
    static_response = np.empty((naux, naux))
    static_response.fill(0.0)
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    block_id = 0
    for energy, coeff, occ in zip(np.atleast_2d(mo_energy), mo_coeff, np.atleast_2d(mo_occ)):
        if unrestricted and (np.all(occ == 0) or np.all(occ == 1)):
            continue
        left, right = _get_transition_orbitals(occ, max_occ=1.0 if unrestricted else 2.0)
        iblk, ablk = _block_sizes(gw, left.size, right.size, static_work, reserve=df_memory)
        iblk, ablk = _mpi_blocks(comm, left.size, right.size, iblk, ablk)
        logger.info(gw, 'PDEP outcore transition block size = %d x %d', iblk, ablk)
        for i0 in range(0, left.size, iblk):
            i1 = min(i0 + iblk, left.size)
            for a0 in range(0, right.size, ablk):
                a1 = min(a0 + ablk, right.size)
                block_id += 1
                if (block_id - 1) % size != rank:
                    continue
                factors = ao2mo_block(coeff[:, left[i0:i1]], coeff[:, right[a0:a1]])
                scale = np.sqrt(-_get_response_weight(omega, energy, occ, left[i0:i1], right[a0:a1]))
                factors *= scale.ravel()[None]
                static_response = sla.blas.dgemm(alpha=1.0, a=factors.T, b=factors.T, c=static_response.T,
                                                  beta=1.0, trans_a=1, trans_b=0, overwrite_c=True).T
                del factors

    if size == 1:
        return _get_eigenpairs(static_response, nvec, eig_threshold, eig_tol)

    # Bound MPI message counts without copying the complete response or basis.
    _reduce_to_owner(comm, static_response)
    error = None
    if rank == 0:
        try:
            basis, eigvals = _get_eigenpairs(static_response, nvec, eig_threshold, eig_tol)
        except (ValueError, RuntimeError, sla.LinAlgError, MemoryError) as err:
            error = f'{type(err).__name__}: {err}'
    del static_response
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(f'MPI PDEP diagonalization failed: {error}')
    shape = comm.bcast(basis.shape if rank == 0 else None, root=0)
    if rank == 0:
        eigvals = np.ascontiguousarray(eigvals)
    else:
        basis = np.empty(shape)
        eigvals = np.empty(shape[1])
    comm.Bcast(eigvals, root=0)
    for p0, p1 in lib.prange(0, naux, max(1, int(64e6 / (8 * shape[1])))):
        comm.Bcast(basis[p0:p1], root=0)
    return basis, eigvals


def reduced_lpq(gw, mo_energy, mo_occ, mo_coeff):
    """PDEP basis from the occupied-virtual block, then (U^T L)_{r,pq} for all MO pairs.

    Returns (lpq, eigvals) with lpq of shape [R, nmo, nmo]; drop-in for Lpq in get_sigma.
    """
    eig_threshold = None if gw.pdep_nvec is not None else gw.pdep_eig_threshold
    t0 = (time.process_time(), time.perf_counter())
    lia = ao2mo_ov(gw, mo_coeff, mo_occ)
    basis, eigvals = get_basis(mo_energy, mo_occ, lia, gw.pdep_nvec,
                               eig_threshold=eig_threshold, eig_tol=gw.pdep_eig_tol)
    # get_basis weighted lia in place (it now holds Z), so it is not reused
    del lia
    logger.info(gw, 'PDEP retained rank = %d of %d', basis.shape[1], basis.shape[0])
    logger.timer(gw, 'PDEP basis', *t0)
    return ao2mo_pdep(gw, mo_coeff, basis), eigvals


def reduced_df(gw, mo_energy, mo_coeff, comm=None):
    """Outcore PDEP basis from occupied-virtual blocks, then the projected AO factors U^T L_{P,mu nu}.

    Returns (pdep_df, eigvals). pdep_df is a DF object holding the [R, nao_pair] tensor; used as gw.with_df,
    the outcore self-energy runs unchanged with naux = R.
    """
    eig_threshold = None if gw.pdep_nvec is not None else gw.pdep_eig_threshold
    t0 = (time.process_time(), time.perf_counter())
    basis, eigvals = get_basis_outcore(gw, mo_energy, mo_coeff, gw.pdep_nvec, eig_threshold=eig_threshold,
                                       eig_tol=gw.pdep_eig_tol, comm=comm)
    logger.info(gw, 'PDEP retained rank = %d of %d', basis.shape[1], basis.shape[0])
    logger.timer(gw, 'PDEP basis', *t0)

    nvec = basis.shape[1]
    nao_pair = gw.mol.nao_nr() * (gw.mol.nao_nr() + 1) // 2
    aux_block, df_memory = _df_buffer_memory(gw)
    _check_memory(gw, nvec * nao_pair * 8 / 1e6 + df_memory, 'reduced PDEP AO integrals')
    reduced_ao = np.zeros((nao_pair, nvec), order='F')
    p0 = 0
    for eri1 in gw.with_df.loop(blksize=aux_block):
        p1 = p0 + eri1.shape[0]
        reduced_ao = sla.blas.dgemm(alpha=1.0, a=eri1, b=basis[p0:p1], c=reduced_ao,
                                    trans_a=1, beta=1.0, overwrite_c=True)
        p0 = p1
    pdep_df = df.DF(gw.mol)
    # C-contiguous [R, nao_pair], the layout of an incore pyscf DF tensor
    pdep_df._cderi = reduced_ao.T
    return pdep_df, eigvals
