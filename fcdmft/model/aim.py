'''Finite-bath Anderson impurity models in an orthonormal site basis.'''

import sys
from functools import partial

import numpy as np

from pyscf import ao2mo, cc, fci, lib
from pyscf.lib import logger

from fcdmft.dmft import bath, dmft_solver
from fcdmft.model._grid import get_bath_grid
from fcdmft.model.hubbard import _onsite_eri


def _nspin(solver_type):
    if solver_type in ('scf', 'cc', 'fci', 'dmrg'):
        return 1
    if solver_type in ('uhf', 'ucc', 'dmrgsz'):
        return 2
    raise ValueError(f'Unknown impurity solver {solver_type!r}')


def _site_ldos(gf):
    return -np.einsum('siiw->siw', gf.imag) / np.pi


class AIM(lib.StreamObject):
    '''Anderson impurity with prescribed bath energies and real couplings.

    For one site, eps_d and U are scalars, and bath_e and bath_v are vectors.
    For a cluster, pass a local one-body matrix, spatial ERIs, and couplings
    of shape (nimp, nbath). Baths can also carry a leading spin axis.
    All energies and the frequency arguments use the same absolute zero.

    kernel() uses a fixed electron number (half filling by default).
    kernel(mu=...) fills the mean-field levels at a fixed chemical potential.
    solver_type selects scf, uhf, cc, ucc, fci, dmrg (SU2), or dmrgsz.
    Green's functions have shape (nspin, nimp, nimp, nw), per spin.
    gmres_tol controls the CC and FCI frequency solves. cc_options accepts
    PySCF CCSD iteration settings such as level_shift and diis_space. dmrg_options accepts
    Block2 sweep schedules and solver tolerances, and scratch selects its work directory.

    >>> from fcdmft import model
    >>> aim = model.AIM(eps_d=-1., U=2., bath_e=[0.], bath_v=[0.4], solver_type='fci')
    >>> gf = aim.kernel(nelec=2).get_gf_imp([0.], delta=0.1)
    '''

    gmres_tol = 1e-4
    max_memory = lib.param.MAX_MEMORY
    verbose = logger.NOTE
    stdout = sys.stdout

    def __init__(self, eps_d, U, bath_e, bath_v, solver_type='cc'):
        self.solver_type = solver_type
        self.hcore = np.atleast_2d(eps_d)
        self.nao = self.hcore.shape[0]
        self.eris = _onsite_eri(U, self.nao) if np.ndim(U) == 0 else np.asarray(U)
        if self.hcore.shape != (self.nao, self.nao) or self.eris.shape != (self.nao,) * 4:
            raise ValueError('Impurity hopping and interactions must use the same site basis')
        if any(np.iscomplexobj(a) for a in (self.hcore, self.eris, bath_e, bath_v)):
            raise ValueError('The impurity solver requires real Hamiltonian parameters')
        self.bath_e = np.atleast_2d(bath_e)
        v = np.atleast_2d(bath_v)
        self.bath_v = v[None] if v.ndim == 2 else v
        if self.bath_e.ndim != 2 or self.bath_v.shape[1:] != (self.nao, self.bath_e.shape[1]):
            raise ValueError('Supply one coupling per impurity site and bath energy')
        self.cc_options = {}
        self.dmrg_options = {}
        self.scratch = None
        self._scf = self._corr = self._cc_eris = None
        self.converged = False

    def _spin_bath(self):
        spin = _nspin(self.solver_type)
        nb = self.bath_e.shape[-1]
        return np.broadcast_to(self.bath_v, (spin, self.nao, nb)), np.broadcast_to(self.bath_e, (spin, nb))

    @classmethod
    def from_hybridization(cls, eps_d, U, hyb, nbath, disc_type='log', wl=-1., wh=1.,
                           log_exp=1.7, freqs=None, wts=None, delta=0.1, solver_type='cc'):
        '''Discretize a single-site hybridization supplied as a constant, callable, or samples.

        The flat-band example uses hyb=-1j*gamma on [wl, wh]. For supplied
        samples, freqs are increasing absolute energies. Direct, log, mix and
        opt need an equal number of mesh intervals per bath energy. Linear
        and Gaussian quadrature use one sample and a weight per bath energy.
        delta is the broadening of the target used for least-squares fitting.
        '''
        if freqs is None:
            freqs, wts = get_bath_grid(disc_type, nbath, wl, wh, log_exp)
        else:
            freqs = np.asarray(freqs)
            if nbath < 1 or freqs.ndim != 1 or not np.all(np.diff(freqs) > 0):
                raise ValueError('Supply an increasing frequency grid and positive nbath')
        spin = _nspin(solver_type)
        values = hyb(freqs) if callable(hyb) else hyb
        values = np.broadcast_to(values, (spin, len(freqs)))[:, None, None, :]
        if disc_type in ('gauss', 'linear'):
            if len(freqs) != nbath or np.shape(wts) != (nbath,):
                raise ValueError('Quadrature requires nbath nodes and weights')
            v, e = bath.get_bath(values, freqs, wts)
        elif disc_type in ('direct', 'log', 'mix', 'opt'):
            if len(freqs) <= nbath or (len(freqs) - 1) % nbath:
                raise ValueError('The number of grid intervals must be a positive multiple of nbath')
            v, e = bath.get_bath_direct(values, freqs, nbath)
            if disc_type == 'opt':
                e, v = bath.opt_bath(e, v, values, freqs, delta, nbath)
        else:
            raise ValueError(f'Unknown bath discretization {disc_type!r}')
        return cls(eps_d, U, e, v, solver_type)

    def kernel(self, mu=None, nelec=None, dm0=None):
        '''Solve the finite impurity. nelec can be a total or (nalpha, nbeta).

        dm0 is an optional local density guess, spin-summed for a restricted
        reference or resolved into alpha and beta for an unrestricted one.
        '''
        self.converged = False
        self._scf = self._corr = self._cc_eris = None
        spin = _nspin(self.solver_type)
        hcore = np.broadcast_to(self.hcore, (spin, self.nao, self.nao))
        v, e = self._spin_bath()
        h, eri = bath.imp_ham(hcore, self.eris, v, e, ncore=0)
        norb = h.shape[-1]
        if mu is None:
            if nelec is None:
                nelec = norb
            if np.ndim(nelec) == 0:
                nelec = (nelec - nelec // 2, nelec // 2)
            na, nb = nelec
            if not (0 <= na <= norb and 0 <= nb <= norb and (spin == 2 or na == nb)):
                raise ValueError('Choose a valid electron sector. Unequal spin counts require an unrestricted solver.')
        elif nelec is not None:
            raise ValueError('Choose either a fixed mu or a fixed electron number')
        guess = np.zeros_like(h)
        guess[:, :self.nao, :self.nao] = np.eye(self.nao) / spin if dm0 is None else dm0
        mf = dmft_solver.mf_kernel(h, eri, mu, self.nao, guess, self.max_memory, self.verbose, nelec=nelec)
        # The grand-canonical HF reference uses a dummy molecule. Correlated
        # solvers need the actual electron sector of this finite bath.
        occ = mf.mo_occ
        if spin == 1:
            na = nb = int(occ.sum()) // 2
        else:
            na, nb = np.sum(occ, axis=1).astype(int)
        mf.mol.nelectron = int(na + nb)
        mf.mol.spin = int(na - nb)
        mf.stdout = self.stdout
        self._scf = mf
        if self.solver_type in ('cc', 'ucc') and 0 < na + nb < 2 * norb:
            solver = cc.RCCSD(mf) if spin == 1 else cc.UCCSD(mf)
            solver.conv_tol = 1e-8
            solver.max_cycle = 200
            solver.set(**self.cc_options)
            if spin == 1:
                eris = solver.ao2mo()
            else:
                from pyscf.cc.uccsd import _make_eris_incore
                # The model supplies one spatial interaction for both spins.
                transform = partial(ao2mo.kernel, mf._eri[0], compact=False)
                eris = _make_eris_incore(solver, ao2mofn=transform)
                # EOM-EA expects the two virtual pairs in triangular storage.
                for name in ('vvvv', 'vvVV', 'VVVV'):
                    block = getattr(eris, name)
                    i, j = np.tril_indices(block.shape[0])
                    k, l = np.tril_indices(block.shape[2])
                    setattr(eris, name, block[i[:, None], j[:, None], k, l])
            solver.kernel(eris=eris)
            solver.solve_lambda(eris=eris)
            if not (solver.converged and solver.converged_lambda):
                raise RuntimeError('Impurity CCSD amplitudes or lambda equations did not converge')
            self._corr = solver
            self._cc_eris = eris
        elif self.solver_type == 'fci':
            solver = fci.FCI(mf)
            solver.kernel()
            if not solver.converged:
                raise RuntimeError('Impurity FCI ground state did not converge')
            self._corr = solver
        elif self.solver_type in ('dmrg', 'dmrgsz'):
            from fcdmft.model._block2 import Block2Impurity
            self._corr = Block2Impurity(self)
        self.converged = True
        return self

    def get_gf_imp(self, freqs, delta=0.1):
        '''Retarded impurity Green's function. delta may be scalar or per frequency.'''
        if not self.converged:
            raise RuntimeError('Run AIM.kernel() before requesting observables')
        z = np.atleast_1d(freqs) + 1j * np.asarray(delta)
        sites = range(self.nao)
        mf = self._scf
        if self._corr is None:
            # HF is also exact for single-particle propagation in the empty/full sectors.
            return dmft_solver.mf_gf(mf, z, 0., sites)
        if self.solver_type in ('cc', 'ucc'):
            if self.solver_type == 'cc':
                from fcdmft.solver.ccgf import CCGF
                solver = CCGF(self._corr, tol=self.gmres_tol)
            else:
                from fcdmft.solver.uccgf import UCCGF
                solver = UCCGF(self._corr, tol=self.gmres_tol)
            # EOM uses this impurity's already-transformed integrals for both resolvents.
            with lib.temporary_env(self._corr, ao2mo=lambda: self._cc_eris):
                ip = solver.ipccsd_ao(sites, z.conj(), mf.mo_coeff, 0.).conj()
                ea = solver.eaccsd_ao(sites, z, mf.mo_coeff, 0.)
            return (ip + ea)[None] if ip.ndim == 3 else ip + ea
        if self.solver_type == 'fci':
            if np.all(z.imag != 0):
                from fcdmft.model._fcigf import gf_orbitals
                return gf_orbitals(self._corr, mf, mf.mo_coeff[:self.nao], z, self.gmres_tol)[None]
            from fcdmft.solver.fcigf import FCIGF
            solver = FCIGF(self._corr, mf, tol=self.gmres_tol)
            nmo = len(mf.mo_energy)
            orbs = range(nmo)
            nalpha = mf.mol.nelec[0]
            gf = np.zeros((nmo, nmo, len(z)), dtype=complex)
            if nalpha > 0:
                gf += solver.ipfci_mo(orbs, orbs, z.conj(), 0.).conj()
            if nalpha < nmo:
                gf += solver.eafci_mo(orbs, orbs, z, 0.)
            mo = mf.mo_coeff[:self.nao]
            return np.einsum('pi,ijw,qj->pqw', mo, gf, mo, optimize=True)[None]
        return self._corr.get_gf(z)

    def get_gf0_imp(self, freqs, delta=0.1):
        '''Noninteracting impurity block with the same finite bath.'''
        z = np.atleast_1d(freqs) + 1j * np.asarray(delta)
        v, e = self._spin_bath()
        prop = 1. / (z - e[:, :, None])
        hyb = np.einsum('spb,sqb,sbw->spqw', v, v, prop, optimize=True)
        hcore = np.broadcast_to(self.hcore, hyb.shape[:3])
        return dmft_solver.get_gf(hcore, hyb, z, 0.)

    def get_sigma_imp(self, freqs, delta=0.1, *, gf=None):
        '''Full impurity self-energy including Hartree, optionally reusing get_gf_imp(freqs, delta).'''
        if gf is None:
            gf = self.get_gf_imp(freqs, delta)
        return dmft_solver.get_sigma(self.get_gf0_imp(freqs, delta), gf)

    def get_ldos_imp(self, freqs, delta=0.1):
        '''Site-resolved spectral density of shape (nspin, nimp, nw), per spin.'''
        return _site_ldos(self.get_gf_imp(freqs, delta))

    def get_rdm_imp(self, spin_resolved=False):
        '''Impurity 1-RDM, spin summed by default, or separate alpha/beta matrices.'''
        if not self.converged:
            raise RuntimeError('Run AIM.kernel() before requesting observables')
        mf = self._scf
        if self._corr is None:
            dm = mf.make_rdm1()
        elif self.solver_type in ('cc', 'ucc'):
            dm = self._corr.make_rdm1(ao_repr=True)
        elif self.solver_type == 'fci':
            mo = mf.mo_coeff[:self.nao]
            dm = mo @ self._corr.make_rdm1s(self._corr.ci, len(mf.mo_energy), mf.mol.nelec) @ mo.T
        else:
            dm = self._corr.rdm
        dm = np.asarray(dm)[..., :self.nao, :self.nao]
        if dm.ndim == 2:
            return np.stack((dm, dm)) * 0.5 if spin_resolved else dm
        return dm if spin_resolved else dm.sum(axis=0)
