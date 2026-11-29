'''
Spin-unrestricted G0W0 double counting self-energy term in GW+DMFT

Method:
    T. Zhu and G.K.-L. Chan, Phys. Rev. X 11, 021006 (2021)
    T. Zhu and G.K.-L. Chan, J. Chem. Theory. Comput. 17, 727-741 (2021)
    Compute polarizability on imaginary time, then transform to imag frequency
    to compute self-energy, then analytically continued to real frequency

Other useful references:
    J. Phys. Chem. Lett. 9, 306 (2018)
    Phys. Rev. B 94, 165109 (2016)
'''

import h5py
import numpy as np
import time

from pyscf import lib
from pyscf.lib import logger
from pyscf.mp.ump2 import get_nocc, get_nmo, get_frozen_mask

from fcdmft.ac.grids import _get_scaled_legendre_roots
from fcdmft.ac.pade import PadeAC
from fcdmft.ac.two_pole import TwoPoleAC
from fcdmft.gw.mol.ugw_ac import UGWAC
from fcdmft.gw.mol.gw_dc import get_mo_mask, get_occ_vir_lo, get_rho_response, get_sigma_lo, get_sigma_outcore

from mpi4py import MPI
rank = MPI.COMM_WORLD.Get_rank()
size = MPI.COMM_WORLD.Get_size()
comm = MPI.COMM_WORLD


def kernel(gw, gfomega, Lpq=None, kmf=None, C_mo_lo=None, orbs=None):
    """Compute GW double counting self-energy on real axis.

    Parameters
    ----------
    gw : UGWGF
        GW object
    gfomega : double 1d array
        real frequency grids
    Lpq : double 3d array or h5py.Dataset
        three-center density-fitting matrix in LO space
    kmf : pyscf mean-field object
        k-space mean-field object
    C_mo_lo : double or complex 4d array
        coefficient from MO to LO
    orbs : list, optional
        list of orbital indexes, by default None

    Returns
    -------
    sigma : complex 4d array
        GW double counting self-energy on real axis
    """
    assert gw.ef is not None

    # local variables for convenience
    nocc = gw.nocc
    nmoa = gw.nmo[0]
    ef = gw.ef
    gfomega = np.asarray(gfomega)

    if orbs is None:
        orbs = range(nmoa)

    # grids for integration on imaginary frequency axis
    quad_freqs, quad_wts = _get_scaled_legendre_roots(gw.nw)

    # grids for integration on imaginary time axis
    quad_time, quad_wts_t = _get_scaled_legendre_roots(gw.nt, x0=1.0)

    # compute full self-energy on imaginary axis i*[0,iw_cutoff]
    sigmaI, omega = get_sigma_full(
        gw, orbs, Lpq, kmf, C_mo_lo, quad_freqs, quad_wts, quad_time, quad_wts_t, iw_cutoff=gw.ac_iw_cutoff
    )

    # analytic continuation and real-axis self-energy
    sigma = np.zeros(shape=[2, nmoa, nmoa, len(gfomega)], dtype=np.complex128)
    acobj = [None] * 2
    for s in range(2):
        if gw.ac == 'twopole':
            acobj[s] = TwoPoleAC(orbs, nocc[s])
        elif gw.ac == 'pade':
            acobj[s] = PadeAC(npts=gw.ac_pade_npts, step_ratio=gw.ac_pade_step_ratio)
        acobj[s].ac_fit(sigmaI[s], omega, axis=-1)
        sigma[s][np.ix_(orbs, orbs)] = acobj[s].ac_eval(gfomega - ef + 1j * gw.eta, axis=-1)

    # save GW results
    gw.sigmaI = sigmaI
    gw.acobj = acobj
    gw.coeff = np.asarray((acobj[0].coeff, acobj[1].coeff))
    gw.omega_fit = acobj[0].omega_fit if gw.ac == 'pade' else None

    if rank == 0 and gw.writefile > 0:
        with h5py.File('gw_dc_sigmaI.h5', 'w') as feri:
            feri['sigmaI'] = np.asarray(sigmaI)
            feri['omega'] = np.asarray(omega)

        with h5py.File('imp_ac_coeff.h5', 'w') as feri:
            feri['coeff'] = np.asarray(gw.coeff)
            feri['fermi'] = np.asarray(ef)
            if gw.omega_fit is not None:
                feri['omega_fit'] = np.asarray(gw.omega_fit)

    return sigma


def get_sigma_full(gw, orbs, Lpq, kmf, C_mo_lo, quad_freqs, quad_wts, quad_time, quad_wts_t, iw_cutoff=None):
    """Compute GW correlation self-energy (all elements) in LO basis on imaginary axis.

    Parameters
    ----------
    gw : UGWGF
        GW object
    orbs : list
        list of orbital indexes
    Lpq : double 3d array or h5py.Dataset
        three-center density-fitting matrix in LO space
    kmf : pyscf mean-field object
        k-space mean-field object
    C_mo_lo : double or complex 4d array
        coefficient from MO to LO
    quad_freqs : double 1d array
        position of imaginary frequency grids used for integration
    quad_wts : double 1d array
        weight of imaginary frequency grids
    quad_time : double 1d array
        position of imaginary time grids used for integration
    quad_wts_t : double 1d array
        weight of imaginary time grids
    iw_cutoff : double, optional
        imaginary grid cutoff for fitting, by default None

    Returns
    -------
    sigma : complex 4d array
        self-energy on the imaginary axis
    omega : complex 1d array
        imaginary frequency grids of self-energy
    """
    ef = gw.ef
    nquadfreqs = len(quad_freqs)

    # orbital energy and MO -> LO coefficient of all k-points
    mo_energy = np.asarray(kmf.mo_energy)
    _, nkpts, nmo = mo_energy.shape
    nlo = C_mo_lo.shape[-1]
    mo_lo = np.asarray(C_mo_lo).reshape(2, nkpts, nmo, nlo)
    mo_occ = np.asarray(kmf.mo_occ)

    # freeze MOs at each k-point, LOs are not frozen
    if gw.frozen is None or isinstance(gw.frozen, (int, np.integer)):
        moidx = [get_mo_mask(nmo, gw.frozen)] * 2
    else:
        moidx = [get_mo_mask(nmo, gw.frozen[s]) for s in range(2)]
    mo_energy = [mo_energy[s][:, moidx[s]].reshape(-1) for s in range(2)]
    mo_occ = [mo_occ[s][:, moidx[s]].reshape(-1) for s in range(2)]
    mo_lo = [mo_lo[s][:, moidx[s], :].reshape(-1, nlo) for s in range(2)]

    # integration on numerical grids
    if iw_cutoff is not None:
        nw_sigma = sum(quad_freqs < iw_cutoff) + 1
    else:
        nw_sigma = nquadfreqs + 1

    omega = np.zeros(shape=[nw_sigma], dtype=np.complex128)
    omega[1:] = 1j * quad_freqs[: (nw_sigma - 1)]

    # compute time-domain density response kernel and transform to freq domain
    # factor -1.0 comes from sign of the particle Green's function
    cput0 = (time.process_time(), time.perf_counter())
    mo_occ_vir = []
    for s in range(2):
        # TODO: exact treatment of metal
        mo_occ_vir.append(
            get_occ_vir_lo(mo_energy[s], mo_lo[s], mo_occ[s] > 0.5, mo_occ[s] < 0.5, ef, nkpts)
        )
    mo_list = [(mo_energy[s] - ef, mo_lo[s]) for s in range(2)]
    if gw.outcore:
        sigma = get_sigma_outcore(
            gw, orbs, Lpq, quad_freqs, quad_wts, quad_time, quad_wts_t, omega,
            mo_occ_vir, mo_list, nkpts, -1.0
        )
        return sigma, omega

    Pi = get_rho_response(gw, quad_freqs, quad_time, quad_wts_t, Lpq, mo_occ_vir, -1.0)
    cput1 = logger.timer(gw, 'polarization', *cput0)

    # compute self-energy in freq domain
    sigma = get_sigma_lo(gw, orbs, Lpq, Pi, quad_freqs, quad_wts, omega, mo_list, nkpts)
    logger.timer(gw, 'self-energy', *cput1)

    return sigma, omega


class UGWGF(UGWAC):
    """Spin-unrestricted GW double counting self-energy in LO basis.

    frozen (count or [alpha, beta] lists of MO indexes) is applied to kmf MOs at every k-point; LOs are never frozen.
    """

    def __init__(self, mf, frozen=0):
        UGWAC.__init__(self, mf, frozen=frozen)

        # options
        self.nt = 2000  # number of imaginary time points for integration
        self.tchunk = 100  # number of imaginary time points in one chunk
        self.ac_pade_step_ratio = 2.5 / 3.0  # final/initial step size for Pade approximation
        self.writefile = 1  # write file level

        # results
        self.coeff = None  # analytical continuation coefficient
        self.omega_fit = None  # analytical continuation frequency

        return

    def dump_flags(self):
        log = logger.Logger(self.stdout, self.verbose)
        log.info('')
        log.info('******** %s ********', self.__class__)
        log.info('method = %s', self.__class__.__name__)
        nocca, noccb = self.nocc
        nmoa, nmob = self.nmo
        nvira = nmoa - nocca
        nvirb = nmob - noccb
        log.info('GW (nocca, noccb) = (%d, %d), (nvira, nvirb) = (%d, %d)', nocca, noccb, nvira, nvirb)
        log.info('frozen MO bands at each k-point = %s', self.frozen)
        log.info('outcore for self-energy = %s', self.outcore)
        if self.outcore:
            log.info('outcore segment size = %d', self.segsize)
        log.info('broadening parameter = %.3e', self.eta)
        log.info('number of frequency grids = %d', self.nw)
        log.info('number of time grids = %d', self.nt)
        log.info('analytic continuation method = %s', self.ac)
        log.info('imaginary frequency cutoff = %.1f', self.ac_iw_cutoff)
        if self.ac == 'pade':
            log.info('Pade points = %d', self.ac_pade_npts)
            log.info('Pade step ratio = %.3f', self.ac_pade_step_ratio)
        log.info('')
        return

    get_nocc = get_nocc
    get_nmo = get_nmo
    get_frozen_mask = get_frozen_mask

    def kernel(
        self, omega, Lpq=None, kmf=None, C_mo_lo=None, orbs=None, nw=None, nt=None, small_mem=None, writefile=None
    ):
        """Compute GW double counting self-energy on real axis.

        Parameters
        ----------
        omega : double 1d array
            real frequency grids
        Lpq : double 3d array or h5py.Dataset
            three-center density-fitting matrix in LO space, (naux, nlo, nlo)
        kmf : pyscf mean-field object
            k-space mean-field object
        C_mo_lo : double or complex 4d array
            coefficient from MO to LO, (spin, nkpts, nmo, nlo)
        orbs : list, optional
            list of orbital indexes, by default None
        nw : int, optional
            number of imaginary frequency points, by default None (use self.nw)
        nt : int, optional
            number of imaginary time points, by default None (use self.nt)
        small_mem : bool, optional
            compatibility option, not used; set self.outcore=True for the low-memory routine
        writefile : int, optional
            write file level, by default None (use self.writefile)

        Returns
        -------
        sigma : complex 4d array
            GW double counting self-energy on real axis, (2, nlo, nlo, nomega)
        """
        if nw is not None:
            self.nw = nw
        if nt is not None:
            self.nt = nt
        if writefile is not None:
            self.writefile = writefile

        cput0 = (time.process_time(), time.perf_counter())
        self.dump_flags()

        naux, nlo, _ = Lpq.shape
        nseg_orbs = min(self.segsize, nlo) if self.outcore else nlo
        mem_incore = ((self.nw + min(self.tchunk, self.nt)) * naux**2 + 5 * nseg_orbs * nlo * naux) * 8 / 1e6
        mem_now = lib.current_memory()[0]
        if mem_incore + mem_now > 0.95 * self.max_memory:
            logger.warn(self, 'Memory may not be enough!')

        self.sigma = kernel(self, omega, Lpq=Lpq, kmf=kmf, C_mo_lo=C_mo_lo, orbs=orbs)

        logger.timer(self, 'UGWGF', *cput0)
        return self.sigma
