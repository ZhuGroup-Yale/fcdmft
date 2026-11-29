'''Bath routines shared by the model and periodic DMFT drivers.'''

import sys

import numpy as np
from pyscf.lib import einsum, logger
from scipy import linalg
from scipy.optimize import least_squares

from fcdmft.dmft._mpi import comm

rank = comm.rank

# ****************************************************************************
# bath numerical optimization : opt_bath, opt_bath_v_only
# ****************************************************************************


def opt_bath(bath_e, bath_v, hyb, freqs, delta, nw_org, diag_only=False, orb_fit=None, max_nfev=500):
    '''
    Optimize bath energies and couplings for minimizing bath discretization error

    Args:
         bath_e : (spin, nb_per_e * nw_org) ndarray
         bath_v : (spin, nimp, nb_per_e * nw_org) ndarray
         hyb : (spin, nimp, nimp, nw) ndarray
         freqs : (nw) 1darray, fitting grids
         delta : float
         nw_org : interger, number of bath energies
         diag_only : bool, only fit diagonal hybridization
         orb_fit : list, orbitals with x5 weight in optimization

    Returns:
         bath_e_opt : (spin, nb_per_e * nw_org) ndarray
         bath_v_opt : (spin, nimp, nb_per_e * nw_org) ndarray
    '''
    # TODO: allow different number of bath orbitals at bath energies
    # TODO: choose to add optimization weights for different hyb elements (diag, 3d/4d)
    spin, nimp, nbath = bath_v.shape
    nb_per_e = nbath // nw_org
    v_opt = np.zeros((spin, nw_org+nimp*nbath))
    min_bound = []; max_bound = []
    for i in range(nw_org+nimp*nbath):
        if i < nw_org:
            min_bound.append(freqs[0])
            max_bound.append(freqs[-1])
        else:
            min_bound.append(-np.inf)
            max_bound.append(np.inf)

    for s in range(spin):
        if s == 0:
            v0 = np.concatenate([bath_e[s][:nw_org], bath_v[s].reshape(-1)])
            try:
                xopt = least_squares(bath_fit, v0, jac='2-point', method='trf', bounds=(min_bound,max_bound), xtol=1e-8,
                     gtol=1e-6, max_nfev=max_nfev, verbose=1, args=(hyb[s], bath_v[s], freqs, delta, nw_org, diag_only, orb_fit))
            except:
                xopt = least_squares(bath_fit, v0, jac='2-point', method='lm', xtol=1e-8,
                     gtol=1e-6, max_nfev=max_nfev, verbose=1, args=(hyb[s], bath_v[s], freqs, delta, nw_org, diag_only, orb_fit))
            v_opt[s] = xopt.x.copy()
        else:
            v0 = bath_v[s].reshape(-1)
            try:
                xopt = least_squares(bath_fit_v, v0, jac='2-point', method='trf', xtol=1e-8,
                             gtol=1e-6, max_nfev=max_nfev, verbose=1,
                             args=(v_opt[0][:nw_org], hyb[s], bath_v[s], freqs, delta, nw_org, diag_only, orb_fit))
            except:
                xopt = least_squares(bath_fit_v, v0, jac='2-point', method='lm', xtol=1e-8,
                             gtol=1e-6, max_nfev=max_nfev, verbose=1,
                             args=(v_opt[0][:nw_org], hyb[s], bath_v[s], freqs, delta, nw_org, diag_only, orb_fit))
            v_opt[s][nw_org:] = xopt.x.copy()
            v_opt[s][:nw_org] = v_opt[0][:nw_org]

    bath_e_opt = np.zeros_like(bath_e)
    bath_v_opt = np.zeros_like(bath_v)
    for s in range(spin):
        bath_v_opt[s] = v_opt[s][nw_org:].reshape(nimp, nbath)
        en = v_opt[s][:nw_org]
        for ip in range(nb_per_e):
            for iw in range(nw_org):
                bath_e_opt[s, ip*nw_org + iw] = en[iw]

    return bath_e_opt, bath_v_opt


def bath_fit(v, hyb, bath_v, omega, delta, nw_org, diag_only, orb_fit):
    '''
    Least square of hybridization fitting error
    '''
    nimp, nbath = bath_v.shape
    nb_per_e = nbath // nw_org
    en = v[:nw_org]
    v = v[nw_org:].reshape(nimp, nb_per_e, nw_org)
    w_en = 1./(omega[:,None] + 1j*delta - en[None,:])
    if not diag_only:
        J = einsum('ikn,jkn->ijn',v,v)
        hyb_now = einsum('ijn,wn->ijw',J,w_en)
        f = hyb_now - hyb
        if orb_fit:
            for i in orb_fit:
                f[i,i,:] = 5. * f[i,i,:]
    else:
        J = einsum('ikn,ikn->in',v,v)
        hyb_now = einsum('in,wn->iw',J,w_en)
        f = hyb_now - einsum('iiw->iw', hyb)
        if orb_fit:
            for i in orb_fit:
                f[i,:] = 5. * f[i,:]
    return np.array([f.real,f.imag]).reshape(-1)


def opt_bath_v_only(bath_e, bath_v, hyb, freqs, delta, nw_org, diag_only=False, orb_fit=None):
    '''
    Optimize bath couplings only for minimizing bath discretization error
    '''
    spin, nimp, nbath = bath_v.shape
    v_opt = np.zeros((spin, nimp*nbath))
    bath_v_opt = np.zeros_like(bath_v)
    for s in range(spin):
        v0 = bath_v[s].reshape(-1)
        try:
            xopt = least_squares(bath_fit_v, v0, jac='2-point', method='trf', xtol=1e-10,
                         gtol = 1e-10, max_nfev=500, verbose=1,
                         args=(bath_e[s][:nw_org], hyb[s], bath_v[s], freqs, delta, nw_org, diag_only, orb_fit))
        except:
            xopt = least_squares(bath_fit_v, v0, jac='2-point', method='lm', xtol=1e-10,
                         gtol = 1e-10, max_nfev=500, verbose=1,
                         args=(bath_e[s][:nw_org], hyb[s], bath_v[s], freqs, delta, nw_org, diag_only, orb_fit))
        v_opt[s] = xopt.x.copy()
        bath_v_opt[s] = v_opt[s].reshape(nimp, nbath)

    return bath_v_opt


def bath_fit_v(v, bath_e, hyb, bath_v, omega, delta, nw_org, diag_only, orb_fit):
    '''
    Least square of hybridization fitting error
    '''
    nval, nbath  = bath_v.shape
    nb_per_e = nbath // nw_org
    v = v.reshape(nval, nb_per_e, nw_org)
    w_en = 1./(omega[:,None] + 1j*delta - bath_e[None,:])
    if not diag_only:
        J = einsum('ikn,jkn->ijn',v,v)
        hyb_now = einsum('ijn,wn->ijw',J,w_en)
        f = hyb_now - hyb
        if orb_fit:
            for i in orb_fit:
                f[i,i,:] = 5. * f[i,i,:]
    else:
        J = einsum('ikn,ikn->in',v,v)
        hyb_now = einsum('in,wn->iw',J,w_en)
        f = hyb_now - einsum('iiw->iw', hyb)
        if orb_fit:
            for i in orb_fit:
                f[i,:] = 5. * f[i,:]
    return np.array([f.real,f.imag]).reshape(-1)


# ****************************************************************************
# bath discretization grids : legendre, linear, log
# ****************************************************************************


def _get_scaled_legendre_roots(wl, wh, nw):
    """Scale nw Legendre roots, which lie in the interval [-1, 1], so that they lie in [wl, wh]

    Returns:
        freqs : 1D ndarray
        wts : 1D ndarray
    """
    freqs, wts = np.polynomial.legendre.leggauss(nw)
    freqs += 1
    freqs *= (wh - wl) / 2.
    freqs += wl
    wts *= (wh - wl) / 2.
    return freqs, wts


def _get_linear_freqs(wl, wh, nw):
    """Get linear bath energies.

    Parameters
    ----------
    wl : float
        lower bound of the frequency range.
    wh : float
        upper bound of the frequency range.
    nw : int
        number of frequency points.

    Returns
    -------
    freqs : flotat ndarray
        bath energies.
    wts : float ndarray
        weights for each bath energy.
    """
    freqs = np.linspace(wl, wh, nw)
    wts = np.ones([nw]) * (wh - wl) / (nw - 1.0)
    return freqs, wts


def _get_log_freqs(wl, wh, nw, expo=1.3):
    """Scale nw logorithmic roots on [wl, wh] with a given exponent.

    Parameters
    ----------
    wl : float
        lower bound of the frequency range.
    wh : float
        upper bound of the frequency range.
    nw : int
        number of frequency points.
    expo : float, optional
        exponent for the logarithmic scaling, by default 1.3

    Returns
    -------
    freqs : flotat ndarray
        bath energies.
    """
    if nw % 2 == 1:
        n = nw // 2
        nlist = np.arange(n)
        wpos = 1.0 / (expo ** (nlist))
        freqs1 = (wh + wl) / 2.0 + wpos * (wh - wl) / 2.0
        freqs2 = (wh + wl) / 2.0 - wpos * (wh - wl) / 2.0
        freqs = np.concatenate([freqs1, freqs2, [(wh + wl) / 2.0]])
        freqs = np.sort(freqs)
    if nw % 2 == 0:
        n = nw // 2
        nlist = np.arange(n - 1)
        nlist = np.append(nlist, [n + n // 5])
        wpos = 1.0 / (expo ** (nlist))
        freqs1 = (wh + wl) / 2.0 + wpos * (wh - wl) / 2.0
        freqs2 = (wh + wl) / 2.0 - wpos * (wh - wl) / 2.0
        freqs = np.concatenate([freqs1, freqs2])
        freqs = np.sort(freqs)
    return freqs


# ****************************************************************************
# Hamiltonian routines : imp_ham, get_bath
# ****************************************************************************


def imp_ham(hcore_cell, eri_cell, bath_v, bath_e, ncore):
    '''
    Construct impurity Hamiltonian

    Args:
         hcore_cell: (spin, nimp, nimp) ndarray
         eri_cell: (spin*(spin+1)/2, nimp*4) ndarray
         bath_v: (spin, nval, nval*nw) ndarray
         bath_e: (spin, nval*nw) ndarray
         ncore: interger

    Returns:
         himp: (spin, nimp+nb, nimp+nb) ndarray
         eri_imp: (spin*(spin+1)/2, (nimp+nb)*4) ndarray
    '''
    spin, nao = hcore_cell.shape[0:2]
    nbath = bath_e.shape[-1]
    nval = bath_v.shape[1] + ncore
    himp = np.zeros([spin, nao + nbath, nao + nbath])
    himp[:, :nao, :nao] = hcore_cell
    himp[:, ncore:nval, nao:] = bath_v
    himp[:, nao:, ncore:nval] = bath_v.transpose(0, 2, 1)
    for s in range(spin):
        himp[s, nao:, nao:] = np.diag(bath_e[s])

    eri_imp = np.zeros([spin * (spin + 1) // 2, nao + nbath, nao + nbath, nao + nbath, nao + nbath])
    eri_imp[:, :nao, :nao, :nao, :nao] = eri_cell
    return himp, eri_imp


def get_bath(hyb, freqs, wts):
    '''
    Convert hybridization function
    to bath couplings and energies,
    linear or gauss discretization

    Args:
        hyb : (spin, nimp, nimp, nw) ndarray
        freqs : (nw) ndarray
        wts : (nw) ndarray, wts at freq pts

    Returns:
        bath_v : (spin, nimp, nimp*nw) ndarray
        bath_e : (spin, nimp*nw) ndarray
    '''
    nw = len(freqs)
    spin, nimp = hyb.shape[0:2]

    # Eq. (6), arxiv:1507.07468
    v2 = -1.0 / np.pi * np.imag(hyb)

    # simple discretization of bath, Eq. (9), arxiv:1507.07468
    v = np.empty_like(v2)
    for s in range(spin):
        for iw in range(nw):
            eig, vec = linalg.eigh(v2[s, :, :, iw])
            # although eigs should be positive, there
            # could be numerical-zero negative eigs: check this
            neg_eigs = [e for e in eig if e < 0]
            if rank == 0:
                if not np.allclose(neg_eigs, 0):
                    log = logger.Logger(sys.stdout, 4)
                    for neg_eig in neg_eigs:
                        log.warn('hyb eval = %.8f', neg_eig)
            # set negative eigs to 0
            for k in range(len(eig)):
                if eig[k] < 0:
                    eig[k] = 0.0
            v[s, :, :, iw] = np.dot(vec, np.diag(np.sqrt(np.abs(eig)))) * np.sqrt(wts[iw])

    # bath_v[p,k_n] is the coupling btw impurity site p and bath orbital k
    # (total number nw=nbath) belonging to bath n (total number nimp)
    bath_v = v.reshape([spin, nimp, nimp * nw])
    # bath_e is [nimp*nw] array, with entries
    # w1, w2 ... wn, w1, w2 ... wn, ...
    bath_e = np.tile(freqs, (spin, nimp))

    return bath_v, bath_e


def get_bath_direct(hyb, freqs, nw_org):
    """
    Convert hybridization function
    to bath couplings and energies,
    log or direct discretization

    Args:
        hyb : (spin, nimp, nimp, nw) ndarray
        freqs : (nw) ndarray
        nw_org: integer, number of bath energies

    Returns:
        bath_v : (spin, nimp, nimp*nw_org) ndarray
        bath_e : (spin, nimp*nw_org) ndarray
    """
    nw = len(freqs)
    wmult = (nw - 1) // nw_org
    # Eq. (6), arxiv:1507.07468
    v2 = -1.0 / np.pi * np.imag(hyb)

    # direct discretization of bath, Eq. (7), arxiv:2003.06062
    spin, nimp, _, nw = v2.shape
    J_int = np.zeros((spin, nimp, nimp, nw_org))
    for s in range(spin):
        for iw in range(nw_org):
            for j in range(wmult):
                J_int[s,:,:,iw] += (v2[s,:,:,iw*wmult+j] + v2[s,:,:,iw*wmult+j+1]) \
                                * (freqs[iw*wmult+j+1] - freqs[iw*wmult+j]) / 2

    v = np.empty_like(J_int)
    en = np.zeros((spin, nw_org))

    for s in range(spin):
        for iw in range(nw_org):
            eig, vec = linalg.eigh(J_int[s,:,:,iw])
            # although eigs should be positive, there
            # could be numerical-zero negative eigs: check this
            neg_eigs = [e for e in eig if e < 0]
            if rank == 0:
                if not np.allclose(neg_eigs, 0):
                    log = logger.Logger(sys.stdout, 4)
                    for neg_eig in neg_eigs:
                        log.warn('hyb eval = %.8f', neg_eig)
            # set negative eigs to 0
            for k in range(len(eig)):
                if eig[k] < 0:
                    eig[k] = 0.

            v[s,:,:,iw] = np.dot(vec, np.diag(np.sqrt(np.abs(eig))))
            e_sum = 0.
            for j in range(wmult):
                e_sum += (freqs[iw*wmult+j] * np.trace(v2[s,:,:,iw*wmult+j]) \
                        + freqs[iw*wmult+j+1] * np.trace(v2[s,:,:,iw*wmult+j+1])) \
                                * (freqs[iw*wmult+j+1] - freqs[iw*wmult+j]) / 2.
            weight = np.trace(J_int[s,:,:,iw])
            if weight > 0:
                en[s,iw] = e_sum / weight
            else:
                # A zero-weight bin has zero coupling, so its energy is arbitrary.
                en[s,iw] = (freqs[iw*wmult] + freqs[(iw+1)*wmult]) / 2

    # bath_v[p,k_n] is the coupling btw impurity site p and bath orbital k
    # (total number nw_org=nbath) belonging to bath n (total number nimp)
    bath_v = v.reshape([spin, nimp, nimp*nw_org])
    bath_e = np.zeros([spin, nimp*nw_org])

    # bath_e is [nimp*nw_org] array, with entries
    # w1, w2 ... wn, w1, w2 ... wn, ...
    for s in range(spin):
        for ip in range(nimp):
            for iw in range(nw_org):
                bath_e[s, ip * nw_org + iw] = en[s, iw]

    return bath_v, bath_e
