"""K-point PDEP for KRGWAC.

For each transfer momentum q the static response K = -Pi(0) of that q is diagonalized and the three-index integrals
of all (k, k+q) pairs are projected to the retained eigenvectors, so the response and self-energy loops of
krgw_ac.py run unchanged with naux = R. The static response, the transition weights (including smeared metals) and
the eigenpair selection follow the codex/pdep-gwac branch (restricted case).
"""

import time

import numpy as np
import scipy.linalg
from pyscf import lib
from pyscf.ao2mo import _ao2mo
from pyscf.ao2mo.incore import _conc_mos
from pyscf.lib import logger

from fcdmft.utils import pdep_mol


def _load_cderi(cderiarr, kpti, kptj, nao):
    lpq = cderiarr.load(kpti, kptj)
    if lpq.shape[-1] == nao * (nao + 1) // 2:
        lpq = lib.unpack_tril(lpq)
    return np.asarray(lpq.reshape(-1, nao**2), dtype=np.complex128)


def _transform_mo(cderi, mo_left, mo_right):
    nleft, nright = mo_left.shape[1], mo_right.shape[1]
    mo, ijslice = _conc_mos(mo_left, mo_right)[2:]
    lpq = _ao2mo.r_e2(cderi, mo, ijslice, tao=[], ao_loc=None)
    return lpq.reshape(-1, nleft, nright)


def _accumulate_rho(pi, omega, eia, lia, alpha, fia=None):
    """Accumulate one complex orbital block into an auxiliary response."""
    if not lia.size:
        return
    naux = lia.shape[0]
    if fia is not None:
        denominator = omega**2 + eia**2
        weight = np.zeros_like(eia)
        mask = (np.abs(eia) > 1.0e-12) & (np.abs(fia) > 1.0e-12)
        np.divide(eia * fia, denominator, out=weight, where=mask)
        eia = weight
    try:
        import numexpr as ne

        if fia is None:
            eia = ne.evaluate('eia / (omega**2 + eia**2)')
        pia = ne.evaluate('lia * eia')
    except ImportError:
        if fia is None:
            eia = eia / (omega**2 + eia**2)
        pia = lia * eia
    scipy.linalg.blas.zgemm(
        alpha=alpha, a=lia.reshape(naux, -1).T, b=pia.reshape(naux, -1).T, c=pi.T,
        trans_a=2, trans_b=0, beta=1.0, overwrite_c=True,
    )


def _metal_transition_data(mo_energy, mo_occ, max_occ=2.0):
    occ_cutoff = 5.0e-7 * max_occ
    idx_i = np.where(mo_occ[0] > occ_cutoff)[0]
    idx_a = np.where(mo_occ[1] < max_occ - occ_cutoff)[0]
    eia = mo_energy[0][idx_i, None] - mo_energy[1][None, idx_a]
    fia = (mo_occ[0][idx_i, None] - mo_occ[1][None, idx_a]) / max_occ
    frac_i = mo_occ[0][idx_i] < max_occ - occ_cutoff
    frac_a = mo_occ[1][idx_a] > occ_cutoff
    fia[frac_i[:, None] & frac_a[None, :]] *= 0.5
    mask = (np.abs(eia) > 1.0e-12) & (np.abs(fia) > 1.0e-12)
    return idx_i, idx_a, eia, fia, mask


def _transition_blocks(gw, cderi, mo_energy, mo_occ, mo_coeff, ki, ka, iblk, ablk, max_occ=2.0):
    metal = hasattr(gw._scf, 'sigma')
    if metal:
        idx_i, idx_a, eia, fia, mask = _metal_transition_data(
            (mo_energy[ki], mo_energy[ka]), (mo_occ[ki], mo_occ[ka]), max_occ)
        nleft, nright = len(idx_i), len(idx_a)
    else:
        nocc = np.count_nonzero(mo_occ[ki] > max_occ * 0.5)
        nleft, nright = nocc, mo_energy.shape[-1] - nocc
    for i0 in range(0, nleft, iblk):
        i1 = min(i0 + iblk, nleft)
        for a0 in range(0, nright, ablk):
            a1 = min(a0 + ablk, nright)
            if metal:
                select = mask[i0:i1, a0:a1]
                if not np.any(select):
                    continue
                mo_left = mo_coeff[ki][:, idx_i[i0:i1]]
                mo_right = mo_coeff[ka][:, idx_a[a0:a1]]
            else:
                mo_left = mo_coeff[ki, :, i0:i1]
                mo_right = mo_coeff[ka, :, nocc + a0:nocc + a1]
                fia = None
            block = _transform_mo(cderi, mo_left, mo_right)
            if metal:
                yield (np.ascontiguousarray(block[:, select]),
                       eia[i0:i1, a0:a1][select], fia[i0:i1, a0:a1][select])
            else:
                eia = mo_energy[ki, i0:i1, None] - mo_energy[ka, None, nocc + a0:nocc + a1]
                yield block, eia, fia


def _eigenpairs(gw, static_response):
    eig_threshold = None if gw.pdep_nvec is not None else gw.pdep_eig_threshold
    pdep_mol._validate_basis_options(static_response.shape[0], gw.pdep_nvec, eig_threshold, gw.pdep_eig_tol)
    return pdep_mol._get_eigenpairs(static_response, gw.pdep_nvec, eig_threshold, gw.pdep_eig_tol)


def reduce_lij(gw, lij, mo_energy, mo_occ, kidx, kL):
    """Incore: PDEP basis of transfer momentum kL from lij [nkpts, naux, nmo, nmo] (pairs ki, kidx[ki]),
    then lij is projected in place to [nkpts, R, nmo, nmo]. Returns (lij, eigvals)."""
    t0 = (time.process_time(), time.perf_counter())
    nkpts, naux, nmo = lij.shape[:3]
    nocc = gw.nocc
    metal = hasattr(gw._scf, 'sigma')
    pdep_mol._check_memory(gw, 3 * naux**2 * 16 / 1e6, 'K-point PDEP static response')
    static_response = np.zeros((naux, naux), dtype=np.complex128)
    for ki, ka in enumerate(kidx):
        if metal:
            idx_i, idx_a, eia, fia, _ = _metal_transition_data(
                (mo_energy[ki], mo_energy[ka]), (mo_occ[ki], mo_occ[ka]))
            lia = lij[ki][:, idx_i[:, None], idx_a[None, :]]
        else:
            eia = mo_energy[ki, :nocc, None] - mo_energy[ka, None, nocc:]
            lia, fia = np.ascontiguousarray(lij[ki, :, :nocc, nocc:]), None
        _accumulate_rho(static_response, 0.0, eia, lia, -4.0 / nkpts, fia)
        del lia
    basis, eigvals = _eigenpairs(gw, static_response)
    del static_response
    logger.info(gw, 'PDEP q=%d retained rank = %d of %d', kL, basis.shape[1], naux)

    # each reduced k block overwrites input that has already been projected, then the buffer shrinks
    nvec = basis.shape[1]
    projector = np.ascontiguousarray(basis.conj().T)
    if lij.flags.owndata and lij.flags.c_contiguous:
        flat = lij.reshape(-1)
        for k in range(nkpts):
            flat[k * nvec * nmo**2:(k + 1) * nvec * nmo**2] = lib.dot(projector, lij[k].reshape(naux, -1)).ravel()
        del flat
        lij.resize((nkpts, nvec, nmo, nmo), refcheck=False)
    else:
        lij = np.asarray([lib.dot(projector, lij[k].reshape(naux, -1)) for k in range(nkpts)])
        lij = lij.reshape(nkpts, nvec, nmo, nmo)
    logger.timer(gw, 'PDEP basis and projection for q=%d' % kL, *t0)
    return lij, eigvals


def get_basis_outcore(gw, kidx, mo_energy, mo_occ, mo_coeff, cderiarr, kL):
    """Outcore: PDEP basis of transfer momentum kL from blocked occupied-virtual transforms; only the static
    response is stored. Returns (projector [R, naux] = U^H, eigvals); the AO integrals of this q are projected
    with lib.dot(projector, Lpq_ao)."""
    t0 = (time.process_time(), time.perf_counter())
    mo_coeff = np.asarray(mo_coeff)
    nao, nmo = mo_coeff.shape[-2:]
    metal = hasattr(gw._scf, 'sigma')
    nocc = gw.nocc
    nleft, nright = (nmo, nmo) if metal else (nocc, nmo - nocc)
    static_response = None
    for ki, ka in enumerate(kidx):
        cderi = _load_cderi(cderiarr, gw.kpts[ki], gw.kpts[ka], nao)
        naux = cderi.shape[0]
        if static_response is None:
            reserve = 3 * naux**2 * 16 / 1e6
            pdep_mol._check_memory(gw, reserve, 'K-point PDEP static response')
            static_response = np.zeros((naux, naux), dtype=np.complex128)
            iblk, ablk = pdep_mol._block_sizes(gw, nleft, nright, 4 * naux, reserve=reserve)
            logger.info(gw, 'K-point PDEP basis block size = %d x %d', iblk, ablk)
        elif naux != static_response.shape[0]:
            raise ValueError('Inconsistent auxiliary dimensions for one transfer momentum')
        for block, eia, fia in _transition_blocks(gw, cderi, mo_energy, mo_occ, mo_coeff, ki, ka, iblk, ablk):
            _accumulate_rho(static_response, 0.0, eia, block, -4.0 / len(kidx), fia)
            del block
        del cderi
    basis, eigvals = _eigenpairs(gw, static_response)
    logger.info(gw, 'PDEP q=%d retained rank = %d of %d', kL, basis.shape[1], basis.shape[0])
    logger.timer(gw, 'PDEP basis for q=%d' % kL, *t0)
    return np.ascontiguousarray(basis.conj().T), eigvals


def gather_eigvals(local_eigvals, nkpts, comm):
    """Collect the retained eigenvalues of every transfer momentum from all MPI ranks."""
    eigvals = [None] * nkpts
    for values in comm.allgather(local_eigvals):
        for kL, spectrum in values:
            eigvals[kL] = spectrum
    return eigvals
