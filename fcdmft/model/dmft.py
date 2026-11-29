'''Real-frequency, finite-bath DMFT for Hubbard lattices.'''

import sys

import numpy as np
from pyscf import lib
from pyscf.lib import logger
from scipy.optimize import brentq

from fcdmft.dmft import bath
from fcdmft.dmft.dmft_solver import get_gf, get_sigma
from fcdmft.model._grid import get_bath_grid
from fcdmft.model.aim import AIM, _nspin, _site_ldos


def local_gf(hcore_k, sigma, freqs, delta):
    '''Average the lattice resolvent over equally weighted k points.'''
    gf = np.zeros_like(sigma, dtype=complex)
    if hcore_k.shape[1] == 1:
        # Each k contributes a scalar resolvent on the whole frequency grid.
        z = np.asarray(freqs) + 1j * delta - sigma
        for energy in hcore_k[:, 0, 0]:
            gf += 1. / (z - energy)
    else:
        for h in hcore_k:
            gf += get_gf(np.broadcast_to(h, sigma.shape[:3]), sigma, freqs, delta)
    return gf / len(hcore_k)


def kernel(dmft, mu, dm0, sigma0):
    '''Iterate the lattice and impurity Dyson equations at fixed mu.'''
    dmft.converged = False
    dmft.mu = mu
    dmft.cycles = 0
    dmft.impurity = dmft.hyb = dmft.sigma = None
    spin = _nspin(dmft.solver_type)
    nao = dmft.nao
    hcore = np.broadcast_to(dmft.hcore, (spin, nao, nao))
    freqs, wts = get_bath_grid(dmft.disc_type, dmft.nbath, dmft.wl + mu, dmft.wh + mu,
                                    dmft.log_exp, log_subdivisions=3)
    dmft.freqs = freqs
    delta = dmft.delta
    dmft._bath_delta = delta
    if dm0 is None:
        dm0 = np.eye(nao) / spin
    dm0 = np.broadcast_to(dm0, hcore.shape)
    if sigma0 is None:
        # The Hubbard Hartree potential for each spin is U times the other spin density.
        sites = np.arange(nao)
        onsite_u = dmft.eris[sites, sites, sites, sites]
        opposite = dm0[::-1].diagonal(axis1=1, axis2=2)
        hartree = onsite_u * opposite * (0.5 if spin == 1 else 1.)
        sigma = np.zeros((*hcore.shape, len(freqs)), dtype=complex)
        sigma[:, sites, sites, :] = hartree[:, :, None]
    else:
        sigma = np.broadcast_to(sigma0, (*hcore.shape, len(freqs)))
    hyb = get_sigma(get_gf(hcore, sigma, freqs, delta), local_gf(dmft.hcore_k, sigma, freqs, delta))

    diis = dmft.diis
    if diis and not isinstance(diis, lib.diis.DIIS):
        diis = lib.diis.DIIS(dmft)
        diis.space = dmft.diis_space
    residual = np.inf
    for cycle in range(dmft.max_cycle):
        if wts is not None:
            v, e = bath.get_bath(hyb, freqs, wts)
        elif dmft.disc_type == 'opt' and cycle > 0:
            # Follow the model fit schedule: refit the poles during large early
            # updates, then keep them fixed and refine their couplings.
            if cycle < 10 and residual > 0.5:
                v, e = bath.get_bath_direct(hyb, freqs, dmft.nbath)
                e, v = bath.opt_bath(e, v, hyb, freqs, delta, dmft.nbath)
            else:
                v = bath.opt_bath_v_only(e, v, hyb, freqs, delta, dmft.nbath)
        else:
            v, e = bath.get_bath_direct(hyb, freqs, dmft.nbath)

        imp = AIM(dmft.hcore, dmft.eris, e, v, dmft.solver_type)
        imp.set(verbose=dmft.verbose, stdout=dmft.stdout, max_memory=dmft.max_memory,
                gmres_tol=dmft.gmres_tol, dmrg_options=dmft.dmrg_options, scratch=dmft.scratch)
        imp.kernel(mu=mu, dm0=dm0)
        sigma = imp.get_sigma_imp(freqs, delta)
        gf_latt = local_gf(dmft.hcore_k, sigma, freqs, delta)
        hyb_new = get_sigma(get_gf(hcore, sigma, freqs, delta), gf_latt)
        if dmft.damp and (not diis or cycle < dmft.diis_start_cycle - 1):
            hyb_new = dmft.damp * hyb_new + (1 - dmft.damp) * hyb
        if diis and cycle >= dmft.diis_start_cycle:
            hyb_new = diis.update(hyb_new)
        residual = np.linalg.norm(hyb_new - hyb)
        logger.info(dmft, 'cycle = %d  |dhyb| = %.6g', cycle + 1, residual)
        dmft.cycles = cycle + 1
        dmft.impurity, dmft.sigma, dmft.hyb = imp, sigma, hyb_new
        if residual < dmft.conv_tol:
            return True
        hyb = hyb_new
        dm0 = np.asarray(imp._scf.make_rdm1())[..., :nao, :nao]
    return False


class DMFT(lib.StreamObject):
    '''Hubbard single-site or cluster DMFT on bare k-resolved hopping and onsite ERIs.

    nbath counts bath energies per impurity site. wl and wh are offsets from
    mu for bath discretization. Spectral methods take absolute frequencies.
    solver_type and the per-spin Green's function layout are the same as AIM.

    After kernel(), freqs, sigma and hyb contain the last iteration. impurity
    is the solved finite AIM, with its bath_e, bath_v and spectral observables.

    >>> from fcdmft import model
    >>> h, eri = model.get_hubbard_1d_ints(U=2., nkx=24)
    >>> dmft = model.DMFT(h, eri, nbath=3).kernel(mu=1.)
    >>> spectrum = dmft.get_ldos_latt([0., 1., 2.], delta=0.2)
    '''

    max_cycle = 20
    conv_tol = 5e-3
    gmres_tol = 1e-4
    damp = 0.7
    diis = True
    diis_space = 6
    diis_start_cycle = 1
    wl, wh = -7., 7.
    log_exp = 1.5
    delta = 0.1
    max_memory = lib.param.MAX_MEMORY
    verbose = logger.NOTE
    stdout = sys.stdout

    def __init__(self, hcore_k, eris, nbath=3, disc_type='gauss', solver_type='cc'):
        self.hcore_k = np.asarray(hcore_k)
        self.eris = np.asarray(eris)
        self.nkpts, self.nao, ncol = self.hcore_k.shape
        if not self.hcore_k.size or self.nao != ncol or self.eris.shape != (self.nao,) * 4:
            raise ValueError('hcore_k and eris must describe the same nonempty cluster')
        hcore = self.hcore_k.mean(axis=0)
        if not np.allclose(hcore.imag, 0, atol=1e-10):
            raise ValueError('The k-averaged hopping must be real for the impurity solver')
        self.hcore = hcore.real
        self.nbath = nbath
        self.disc_type = disc_type
        self.solver_type = solver_type
        self.dmrg_options = {}
        self.scratch = None
        self.mu = None
        self.impurity = self.freqs = self.sigma = self.hyb = None
        self.converged = False
        self.cycles = 0

    def kernel(self, mu=None, dm0=None, sigma0=None, delta=None, occupancy=None, mu_bounds=None, mu_tol=1e-5):
        '''Run at fixed mu (default U/2) or fit the mean occupation per site.

        dm0 is the initial local HF density. For AFM, use (2, nimp, nimp)
        alpha/beta matrices with staggered diagonals and an unrestricted solver.
        sigma0, if supplied, is on the bath grid. For a filling away from the
        initial solution, mu_bounds brackets the chemical potential.
        '''
        if mu is None:
            mu = self.eris[0, 0, 0, 0] / 2 if self.mu is None else self.mu
        if delta is not None:
            self.delta = delta
        if self.max_cycle < 1:
            raise ValueError('max_cycle must be at least one')
        if occupancy is None:
            self.converged = kernel(self, mu, dm0, sigma0)
        else:
            def objective(trial_mu):
                if not kernel(self, trial_mu, dm0, sigma0):
                    raise RuntimeError('DMFT must converge before fitting the filling')
                return np.trace(self.impurity.get_rdm_imp()) / self.nao - occupancy

            if abs(objective(mu)) > mu_tol:
                if mu_bounds is None:
                    raise ValueError('Supply mu_bounds bracketing the target filling')
                mu = brentq(objective, *mu_bounds, xtol=mu_tol)
                if self.mu != mu:
                    objective(mu)
                if abs(np.trace(self.impurity.get_rdm_imp()) / self.nao - occupancy) > mu_tol:
                    raise RuntimeError('The finite bath did not attain the requested filling')
            self.converged = True
        logger.note(self, 'Hubbard DMFT converged = %s after %d cycles at mu = %.8g',
                    self.converged, self.cycles, self.mu)
        return self

    def get_gf_latt(self, freqs=None, delta=None, sigma=None):
        '''Local lattice GF. Omitting freqs reuses the self-energy on the bath grid.'''
        if self.impurity is None and (freqs is None or sigma is None):
            raise RuntimeError('Run DMFT.kernel() or supply both freqs and sigma')
        if delta is None:
            delta = self.delta
        if freqs is None:
            freqs = self.freqs
            if sigma is None and np.array_equal(delta, self._bath_delta):
                sigma = self.sigma
        if sigma is None:
            sigma = self.impurity.get_sigma_imp(freqs, delta)
        z = np.atleast_1d(freqs) + 1j * np.asarray(delta)
        return local_gf(self.hcore_k, sigma, z, 0.)

    def get_ldos_latt(self, freqs=None, delta=None, sigma=None):
        '''Local lattice spectrum for each spin and impurity site.'''
        return _site_ldos(self.get_gf_latt(freqs, delta, sigma))

    def get_ldos_imp(self, freqs, delta=0.1):
        '''Local spectrum of the final discretized impurity, per spin and site.'''
        return self.impurity.get_ldos_imp(freqs, delta)

    def get_gf_imp(self, freqs, delta=0.1):
        '''Green's function of the final discretized impurity.'''
        return self.impurity.get_gf_imp(freqs, delta)

    def get_sigma_imp(self, freqs, delta=0.1):
        '''Full impurity self-energy on a requested grid.'''
        return self.impurity.get_sigma_imp(freqs, delta)

    def get_rdm_imp(self, spin_resolved=False):
        '''Impurity density in the cluster-site basis.'''
        return self.impurity.get_rdm_imp(spin_resolved)
