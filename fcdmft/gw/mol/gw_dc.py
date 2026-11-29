'''
Spin-restricted G0W0 double counting self-energy term in GW+DMFT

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
import scipy.linalg as sla
import time

from pyscf import lib, pbc
from pyscf.lib import logger

from fcdmft.ac.grids import _get_scaled_legendre_roots
from fcdmft.ac.pade import PadeAC, pade_thiele  # pade_thiele is used by fcdmft.dmft.gwdmft
from fcdmft.ac.two_pole import TwoPoleAC
from fcdmft.utils import arraymath
from fcdmft.utils.arraymath import mkslice
from fcdmft.gw.mol.gw_ac import GWAC

from fcdmft.dmft._mpi import allreduce_inplace, comm
rank = comm.rank
size = comm.size


def kernel(gw, gfomega, Lpq=None, kmf=None, C_mo_lo=None, orbs=None):
    """Compute GW double counting self-energy on real axis.

    Parameters
    ----------
    gw : GWGF
        GW object
    gfomega : double 1d array
        real frequency grids
    Lpq : double 3d array or h5py.Dataset
        three-center density-fitting matrix in LO space
    kmf : pyscf mean-field object
        k-space or supercell mean-field object
    C_mo_lo : double or complex ndarray
        coefficient from MO to LO
    orbs : list, optional
        list of orbital indexes, by default None

    Returns
    -------
    sigma : complex 3d array
        GW double counting self-energy on real axis
    """
    assert gw.ef is not None

    # local variables for convenience
    nmo = gw.nmo
    nocc = gw.nocc
    ef = gw.ef
    gfomega = np.asarray(gfomega)

    if orbs is None:
        orbs = range(nmo)

    # grids for integration on imaginary frequency axis
    quad_freqs, quad_wts = _get_scaled_legendre_roots(gw.nw)

    # grids for integration on imaginary time axis
    quad_time, quad_wts_t = _get_scaled_legendre_roots(gw.nt, x0=1.0)

    # compute full self-energy on imaginary axis i*[0,iw_cutoff]
    sigmaI, omega = get_sigma_full(
        gw, orbs, Lpq, kmf, C_mo_lo, quad_freqs, quad_wts, quad_time, quad_wts_t, iw_cutoff=gw.ac_iw_cutoff
    )

    # analytic continuation
    if gw.ac == 'twopole':
        acobj = TwoPoleAC(orbs, nocc)
    elif gw.ac == 'pade':
        acobj = PadeAC(npts=gw.ac_pade_npts, step_ratio=gw.ac_pade_step_ratio)
    acobj.ac_fit(sigmaI, omega, axis=-1)

    # compute real-axis self-energy
    sigma = np.zeros(shape=[nmo, nmo, len(gfomega)], dtype=np.complex128)
    sigma[np.ix_(orbs, orbs)] = acobj.ac_eval(gfomega - ef + 1j * gw.eta, axis=-1)

    # save GW results
    gw.sigmaI = sigmaI
    gw.acobj = acobj
    gw.coeff = acobj.coeff
    gw.omega_fit = acobj.omega_fit if gw.ac == 'pade' else None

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
    gw : GWGF
        GW object
    orbs : list
        list of orbital indexes
    Lpq : double 3d array or h5py.Dataset
        three-center density-fitting matrix in LO space
    kmf : pyscf mean-field object
        k-space or supercell mean-field object
    C_mo_lo : double or complex ndarray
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
    sigma : complex 3d array
        self-energy on the imaginary axis
    omega : complex 1d array
        imaginary frequency grids of self-energy
    """
    ef = gw.ef
    nquadfreqs = len(quad_freqs)

    # orbital energy, occupation number and MO -> LO coefficient of all k-points
    moidx = get_mo_mask(np.asarray(kmf.mo_energy).shape[-1], gw.frozen)
    mo_energy, mo_occ, mo_lo, nkpts = get_mo_lo(kmf, C_mo_lo, moidx=moidx)

    # integration on numerical grids
    if iw_cutoff is not None:
        nw_sigma = sum(quad_freqs < iw_cutoff) + 1
    else:
        nw_sigma = nquadfreqs + 1

    omega = np.zeros(shape=[nw_sigma], dtype=np.complex128)
    omega[1:] = 1j * quad_freqs[: (nw_sigma - 1)]

    # compute time-domain density response kernel and transform to freq domain
    # factor -2.0 comes from (1) spin-up and spin-down (2) sign of the particle Green's function
    cput0 = (time.process_time(), time.perf_counter())
    mo_occ_vir = [get_occ_vir_lo(mo_energy, mo_lo, mo_occ > 0.5, mo_occ < 0.5, ef, nkpts)]
    mo_list = [(mo_energy - ef, mo_lo)]
    if gw.outcore:
        sigma = get_sigma_outcore(
            gw, orbs, Lpq, quad_freqs, quad_wts, quad_time, quad_wts_t, omega,
            mo_occ_vir, mo_list, nkpts, -2.0
        )[0]
        return sigma, omega

    Pi = get_rho_response(gw, quad_freqs, quad_time, quad_wts_t, Lpq, mo_occ_vir, -2.0)
    cput1 = logger.timer(gw, 'polarization', *cput0)

    # compute self-energy in freq domain
    sigma = get_sigma_lo(gw, orbs, Lpq, Pi, quad_freqs, quad_wts, omega, mo_list, nkpts)[0]
    logger.timer(gw, 'self-energy', *cput1)

    return sigma, omega


def get_mo_mask(nmo, frozen=None):
    """Get the active MO mask, applied identically at every k-point.

    Parameters
    ----------
    nmo : int
        number of mean-field MOs per k-point, before freezing
    frozen : int or list of int, optional
        number of lowest MOs to freeze, or a list of frozen MO indexes

    Returns
    -------
    moidx : bool 1d array
        True for active MOs
    """
    moidx = np.ones(nmo, dtype=bool)
    if isinstance(frozen, (int, np.integer)):
        moidx[:frozen] = False
    elif frozen is not None:
        moidx[list(frozen)] = False
    return moidx


def get_mo_lo(kmf, C_mo_lo, moidx=None):
    """Get orbital energy, occupation number and MO -> LO coefficient of all k-points.

    Parameters
    ----------
    kmf : pyscf mean-field object
        k-space or supercell mean-field object
    C_mo_lo : double or complex ndarray
        coefficient from MO to LO
    moidx : bool 1d array, optional
        active MO mask, applied at every k-point before projection to LO

    Returns
    -------
    mo_energy : double 1d array
        active orbital energy of all k-points
    mo_occ : double 1d array
        occupation number of all k-points, 1 for occupied orbitals and 0 for virtual orbitals
    mo_lo : double or complex 2d array
        coefficient from MO to LO of all k-points
    nkpts : int
        number of k-points
    """
    if isinstance(kmf, (pbc.scf.krhf.KRHF, pbc.dft.krks.KRKS)):
        mo_energy = np.asarray(kmf.mo_energy)
        nkpts = mo_energy.shape[0]
    elif isinstance(kmf, (pbc.scf.hf.RHF, pbc.dft.rks.RKS)):
        mo_energy = np.asarray(kmf.mo_energy)
        nkpts = 1
    else:
        raise NotImplementedError('%s as kmf is not supported.' % kmf.__class__.__name__)
    nlo = C_mo_lo.shape[-1]

    # TODO: exact treatment of metal
    mo_occ = np.asarray(kmf.mo_occ) / 2.0
    mo_occ[mo_occ > 0.5] = 1.0
    mo_occ[mo_occ < 0.5] = 0.0

    mo_energy = mo_energy.reshape(nkpts, -1)
    mo_occ = mo_occ.reshape(nkpts, -1)
    mo_lo = np.asarray(C_mo_lo[0]).reshape(nkpts, mo_energy.shape[1], nlo)
    if moidx is not None:
        mo_energy = mo_energy[:, moidx]
        mo_occ = mo_occ[:, moidx]
        mo_lo = mo_lo[:, moidx, :]

    return mo_energy.reshape(-1), mo_occ.reshape(-1), mo_lo.reshape(-1, nlo), nkpts


def get_occ_vir_lo(mo_energy, mo_lo, idx_occ, idx_vir, mu, nkpts):
    """Get decay rate and real MO -> LO coefficient of occupied and virtual orbitals,
    which define the real part of the mean-field Green's function on the imaginary time axis
    g0(-t) = lo_occ^T exp(-e_occ * t) lo_occ, g0(t) = - lo_vir^T exp(-e_vir * t) lo_vir.

    Parameters
    ----------
    mo_energy : double 1d array
        orbital energy of all k-points
    mo_lo : double or complex 2d array
        coefficient from MO to LO of all k-points
    idx_occ : bool 1d array
        mask of occupied orbitals
    idx_vir : bool 1d array
        mask of virtual orbitals
    mu : double
        chemical potential
    nkpts : int
        number of k-points

    Returns
    -------
    e_occ : double 1d array
        decay rate of occupied orbitals
    lo_occ : double 2d array
        real coefficient from occupied orbitals to LO
    e_vir : double 1d array
        decay rate of virtual orbitals
    lo_vir : double 2d array
        real coefficient from virtual orbitals to LO
    """
    e_occ = mu - mo_energy[idx_occ]
    e_vir = mo_energy[idx_vir] - mu
    lo_occ = mo_lo[idx_occ]
    lo_vir = mo_lo[idx_vir]

    # Re(C^+ g C) = Re(C)^T g Re(C) + Im(C)^T g Im(C)
    if np.iscomplexobj(mo_lo):
        e_occ = np.concatenate((e_occ, e_occ))
        e_vir = np.concatenate((e_vir, e_vir))
        lo_occ = np.concatenate((lo_occ.real, lo_occ.imag))
        lo_vir = np.concatenate((lo_vir.real, lo_vir.imag))

    lo_occ = np.ascontiguousarray(lo_occ) / np.sqrt(nkpts)
    lo_vir = np.ascontiguousarray(lo_vir) / np.sqrt(nkpts)
    return e_occ, lo_occ, e_vir, lo_vir


def get_g0_t(tau, mo_energy, mo_lo, out=None):
    """Get mean-field Green's function in LO basis at one imaginary time point,
    g0 = mo_lo^T exp(-mo_energy * tau) mo_lo.

    Parameters
    ----------
    tau : double
        imaginary time point
    mo_energy : double 1d array
        decay rate of orbitals
    mo_lo : double 2d array
        real coefficient from MO to LO
    out : double 2d array, optional
        a location into which the result is stored, by default None

    Returns
    -------
    g0 : double 2d array
        mean-field Green's function in LO basis
    """
    mo_energy = mo_energy[:, None]
    try:
        import numexpr as ne

        mo_lo_t = ne.evaluate('mo_lo * exp(-mo_energy * tau)')
    except ImportError:
        # plain numpy, numexpr not available
        mo_lo_t = mo_lo * np.exp(-mo_energy * tau)

    g0 = np.matmul(mo_lo.T, mo_lo_t, out=out)
    return g0


def get_response_t(quad_time, Lpq_t, mo_occ_vir, alpha, out=None):
    """Compute density-density response function in auxiliary basis on imaginary time.

    Parameters
    ----------
    quad_time : double 1d array
        imaginary time grids
    Lpq_t : double 3d array
        three-center density-fitting matrix in LO space, transposed as Lpq_t[i, P, j] = Lpq[P, i, j]
    mo_occ_vir : list
        (e_occ, lo_occ, e_vir, lo_vir) of each spin channel, see get_occ_vir_lo
    alpha : double
        prefactor
    out : double 3d array, optional
        a location into which the result is stored, by default None

    Returns
    -------
    Pi_t : double 3d array
        density-density response function in auxiliary basis on imaginary time
    """
    nt = len(quad_time)
    nlo, naux, _ = Lpq_t.shape
    if out is None:
        Pi_t = np.zeros(shape=[nt, naux, naux], dtype=np.double)
    else:
        Pi_t = out
        Pi_t[:] = 0.0

    g0_pos = None
    g0_neg = None
    Pil = np.zeros(shape=[nlo, naux, nlo], dtype=np.double)
    Qil = np.zeros(shape=[nlo, naux, nlo], dtype=np.double)
    for t in range(nt):
        for e_occ, lo_occ, e_vir, lo_vir in mo_occ_vir:
            # g0_neg = g0(-t), g0_pos = -g0(t)
            g0_neg = get_g0_t(quad_time[t], e_occ, lo_occ, out=g0_neg)
            g0_pos = get_g0_t(quad_time[t], e_vir, lo_vir, out=g0_pos)

            # Pil = \sum_j V^{ij}_P g0_neg_{lj}
            np.matmul(Lpq_t.reshape(nlo * naux, nlo), g0_neg.T, out=Pil.reshape(nlo * naux, nlo))

            # Qil = \sum_k g0_pos_{ki} V^{kl}_Q
            np.matmul(g0_pos.T, Lpq_t.reshape(nlo, naux * nlo), out=Qil.reshape(nlo, naux * nlo))

            for i in range(nlo):
                # Pi_t += alpha * einsum('Pl,Ql->PQ', Pil[i], Qil[i])
                sla.blas.dgemm(
                    alpha=alpha,
                    a=Qil[i].T,
                    b=Pil[i].T,
                    c=Pi_t[t].T,
                    beta=1.0,
                    trans_a=1,
                    trans_b=0,
                    overwrite_c=True,
                )

    return Pi_t


def get_response_t_outcore(gw, quad_time, Lpq, mo_occ_vir, alpha, orb_start, orb_end, out=None):
    """Compute one local-orbital segment of the imaginary-time response.

    Parameters
    ----------
    gw : GWGF or UGWGF
        GW object, segsize controls the number of local orbitals in one segment
    quad_time : double 1d array
        imaginary time grids
    Lpq : double 3d array or h5py.Dataset
        three-center density-fitting matrix in LO space
    mo_occ_vir : list
        (e_occ, lo_occ, e_vir, lo_vir) of each spin channel, see get_occ_vir_lo
    alpha : double
        prefactor
    orb_start, orb_end : int
        first and one-past-last local orbital in this segment
    out : double 3d array, optional
        a location into which the result is stored, by default None

    Returns
    -------
    Pi_t : double 3d array
        contribution of this segment to the auxiliary response on imaginary time
    """
    nt = len(quad_time)
    naux, nlo, _ = Lpq.shape
    ni = orb_end - orb_start
    segsize = min(gw.segsize, nlo)
    if out is None:
        Pi_t = np.zeros(shape=[nt, naux, naux], dtype=np.double)
    else:
        Pi_t = out
        Pi_t[:] = 0.0

    # retain the orbital segment while processing the time grids
    Lpq_i = np.ascontiguousarray(Lpq[:, orb_start:orb_end, :].transpose(1, 0, 2), dtype=np.double)
    g0_pos = None
    g0_neg = None
    Pil = np.zeros(shape=[ni, naux, nlo], dtype=np.double)
    Qil = np.zeros(shape=[ni, naux, nlo], dtype=np.double)
    for t in range(nt):
        for e_occ, lo_occ, e_vir, lo_vir in mo_occ_vir:
            g0_neg = get_g0_t(quad_time[t], e_occ, lo_occ, out=g0_neg)
            g0_pos = get_g0_t(quad_time[t], e_vir, lo_vir, out=g0_pos)
            np.matmul(Lpq_i.reshape(ni * naux, nlo), g0_neg.T, out=Pil.reshape(ni * naux, nlo))

            Qil[:] = 0.0
            for k0 in range(0, nlo, segsize):
                k1 = min(k0 + segsize, nlo)
                Lpq_k = np.ascontiguousarray(Lpq[:, k0:k1, :].transpose(1, 0, 2), dtype=np.double)
                # Qil = sum_k g0_pos_ki L_Qkl
                sla.blas.dgemm(
                    alpha=1.0,
                    a=Lpq_k.reshape(k1 - k0, naux * nlo).T,
                    b=np.ascontiguousarray(g0_pos[k0:k1, orb_start:orb_end]),
                    c=Qil.reshape(ni, naux * nlo).T,
                    beta=1.0,
                    overwrite_c=True,
                )
                del Lpq_k

            for i in range(ni):
                sla.blas.dgemm(
                    alpha=alpha,
                    a=Qil[i].T,
                    b=Pil[i].T,
                    c=Pi_t[t].T,
                    beta=1.0,
                    trans_a=1,
                    trans_b=0,
                    overwrite_c=True,
                )

    return Pi_t


def get_rho_response(gw, quad_freqs, quad_time, quad_wts_t, Lpq, mo_occ_vir, alpha):
    """Compute density-density response function in auxiliary basis at all freq iw.
    The response function is computed on imaginary time and transformed to imaginary frequency.

    Parameters
    ----------
    gw : GWGF
        GW object
    quad_freqs : double 1d array
        position of imaginary frequency grids used for integration
    quad_time : double 1d array
        position of imaginary time grids used for integration
    quad_wts_t : double 1d array
        weight of imaginary time grids
    Lpq : double 3d array
        three-center density-fitting matrix in LO space
    mo_occ_vir : list
        (e_occ, lo_occ, e_vir, lo_vir) of each spin channel, see get_occ_vir_lo
    alpha : double
        prefactor

    Returns
    -------
    Pi : double 3d array
        density-density response function in auxiliary basis at all freq iw
    """
    naux = Lpq.shape[0]
    nquadfreqs = len(quad_freqs)

    # Lpq_t[i, P, j] = Lpq[P, i, j], so matrices of one orbital index are contiguous
    Lpq_t = np.ascontiguousarray(Lpq.transpose(1, 0, 2), dtype=np.double)

    # MPI-parallelization for time grids
    quad_time = quad_time[rank::size]
    quad_wts_t = quad_wts_t[rank::size]
    nt = len(quad_time)

    mem_now = lib.current_memory()[0]
    max_memory = max(2000, (gw.max_memory - mem_now) * 0.3)
    tchunk = int(max(1, min(nt, gw.tchunk, (max_memory * 1e6 / 8) / (naux * naux))))
    logger.info(gw, 'Starting get_rho_response loop with %d time points.', nt)
    if size > 1:
        logger.info(gw, 'Rank %d processes %d time points.', rank, nt)

    Pi = np.zeros(shape=[nquadfreqs, naux, naux], dtype=np.double)
    Pi_t = np.zeros(shape=[tchunk, naux, naux], dtype=np.double)
    for t0 in range(0, nt, tchunk):
        t1 = min(t0 + tchunk, nt)
        get_response_t(quad_time[t0:t1], Lpq_t, mo_occ_vir, alpha, out=Pi_t[: t1 - t0])

        # cosine transform of even function from time to frequency
        cos_tw = 2.0 * np.cos(quad_freqs[:, None] * quad_time[None, t0:t1]) * quad_wts_t[None, t0:t1]

        # Pi += einsum('tPQ,wt->wPQ', Pi_t, cos_tw)
        sla.blas.dgemm(
            alpha=1.0,
            a=Pi_t[: t1 - t0].reshape(t1 - t0, naux * naux).T,
            b=cos_tw.T,
            c=Pi.reshape(nquadfreqs, naux * naux).T,
            beta=1.0,
            overwrite_c=True,
        )
    del Pi_t

    if size > 1:
        allreduce_inplace(comm, Pi)

    logger.info(gw, 'Finished get_rho_response loop.')
    return Pi


def get_rho_response_outcore(gw, quad_freqs, quad_time, quad_wts_t, Lpq, mo_occ_vir, alpha):
    """Accumulate the response in memory from MPI-distributed orbital segments.

    Parameters
    ----------
    gw : GWGF or UGWGF
        GW object with outcore=True
    quad_freqs : double 1d array
        imaginary frequency integration grids
    quad_time, quad_wts_t : double 1d array
        imaginary time integration grids and weights
    Lpq : double 3d array or h5py.Dataset
        three-center density-fitting matrix in LO space
    mo_occ_vir : list
        occupied and virtual orbital data, see get_occ_vir_lo
    alpha : double
        response prefactor

    Returns
    -------
    Pi : double 3d array
        auxiliary response at all imaginary integration frequencies
    """
    naux, nlo, _ = Lpq.shape
    nquadfreqs = len(quad_freqs)
    nt = len(quad_time)

    # MPI-parallelization for orbital segments, as in gw_ac.get_sigma_outcore
    comm.Barrier()
    nseg = nlo // gw.segsize + 1
    segsize_mpi = nseg // size
    if rank >= size - (nseg - segsize_mpi * size):
        start = rank * segsize_mpi + rank - (size - (nseg - segsize_mpi * size))
        stop = min(nseg, start + segsize_mpi + 1)
    else:
        start = rank * segsize_mpi
        stop = min(nseg, start + segsize_mpi)
    logger.info(gw, 'Starting get_sigma_outcore Pi loop with %d segments.', nseg)
    if size > 1:
        logger.info(gw, 'Rank %d processes segments from %d to %d.', rank, start, stop - 1)

    mem_now = lib.current_memory()[0]
    max_memory = max(2000, (gw.max_memory - mem_now) * 0.3)
    tchunk = int(max(1, min(nt, gw.tchunk, (max_memory * 1e6 / 8) / (naux * naux))))
    Pi = np.zeros(shape=[nquadfreqs, naux, naux], dtype=np.double)
    Pi_t = np.zeros(shape=[tchunk, naux, naux], dtype=np.double)
    for i in range(start, stop):
        orb_start = i * gw.segsize
        orb_end = min((i + 1) * gw.segsize, nlo)
        if orb_start == orb_end:
            continue
        for t0 in range(0, nt, tchunk):
            t1 = min(t0 + tchunk, nt)
            get_response_t_outcore(
                gw, quad_time[t0:t1], Lpq, mo_occ_vir, alpha, orb_start, orb_end, out=Pi_t[:t1 - t0]
            )
            cos_tw = 2.0 * np.cos(quad_freqs[:, None] * quad_time[None, t0:t1]) * quad_wts_t[None, t0:t1]
            sla.blas.dgemm(
                alpha=1.0,
                a=Pi_t[:t1 - t0].reshape(t1 - t0, naux * naux).T,
                b=cos_tw.T,
                c=Pi.reshape(nquadfreqs, naux * naux).T,
                beta=1.0,
                overwrite_c=True,
            )
    del Pi_t

    if size > 1:
        allreduce_inplace(comm, Pi)

    logger.info(gw, 'Finished get_sigma_outcore Pi loop.')
    return Pi


def get_sigma_outcore(
    gw, orbs, Lpq, quad_freqs, quad_wts, quad_time, quad_wts_t, omega,
    mo_occ_vir, mo_list, nkpts, alpha
):
    """Compute self-energy from MPI-distributed orbital segments, as in gw_ac.

    Parameters
    ----------
    gw : GWGF or UGWGF
        GW object with outcore=True
    orbs : list
        list of local orbital indexes
    Lpq : double 3d array or h5py.Dataset
        three-center density-fitting matrix in LO space
    quad_freqs, quad_wts : double 1d array
        imaginary frequency integration grids and weights
    quad_time, quad_wts_t : double 1d array
        imaginary time integration grids and weights
    omega : complex 1d array
        imaginary frequency grids of self-energy
    mo_occ_vir : list
        occupied and virtual orbital data, see get_occ_vir_lo
    mo_list : list
        (orbital energy relative to Fermi level, MO to LO coefficient) of each spin
    nkpts : int
        number of k-points
    alpha : double
        response prefactor, -2 for restricted and -1 for unrestricted

    Returns
    -------
    sigma : complex 4d array
        self-energy of each spin channel on the imaginary axis
    """
    cput0 = (time.process_time(), time.perf_counter())
    Pi = get_rho_response_outcore(gw, quad_freqs, quad_time, quad_wts_t, Lpq, mo_occ_vir, alpha)
    cput1 = logger.timer(gw, 'polarization (outcore)', *cput0)
    sigma = get_sigma_lo(gw, orbs, Lpq, Pi, quad_freqs, quad_wts, omega, mo_list, nkpts)
    logger.timer(gw, 'self-energy (outcore)', *cput1)

    return sigma


def get_sigma_lo(gw, orbs, Lpq, Pi, quad_freqs, quad_wts, omega, mo_list, nkpts):
    """Compute GW correlation self-energy in LO basis on imaginary axis from response function.
    See equation 27 in doi.org/10.1021/acs.jctc.0c00704,
    the mean-field Green's function is rotated from MO to LO.

    Parameters
    ----------
    gw : GWGF
        GW object
    orbs : list
        list of orbital indexes
    Lpq : double 3d array or h5py.Dataset
        three-center density-fitting matrix in LO space
    Pi : double 3d array
        density-density response function in auxiliary basis at all freq iw, will be overwritten
    quad_freqs : double 1d array
        position of imaginary frequency grids used for integration
    quad_wts : double 1d array
        weight of imaginary frequency grids
    omega : complex 1d array
        imaginary frequency grids of self-energy
    mo_list : list
        (orbital energy relative to Fermi level, coefficient from MO to LO) of each spin channel
    nkpts : int
        number of k-points

    Returns
    -------
    sigma : complex 4d array
        self-energy of each spin channel on the imaginary axis
    """
    nspin = len(mo_list)
    nquadfreqs = len(quad_freqs)
    nw_sigma = len(omega)
    naux, nlo, _ = Lpq.shape
    norbs = len(orbs)
    orbidx = mkslice(orbs)

    emo = [omega[None] - mo_energy[:, None] for mo_energy, _ in mo_list]
    # mo_lo_t[s][v, m] = C_mv, mo_lo_conj[s][u, m] = C*_mu
    mo_lo_t = [np.ascontiguousarray(mo_lo.T, dtype=np.complex128) for _, mo_lo in mo_list]
    mo_lo_conj = [np.ascontiguousarray(mo_lo.T.conj()) for _, mo_lo in mo_list]

    sigma_real = np.zeros(shape=[nspin, nw_sigma, norbs, norbs], dtype=np.double)
    sigma_imag = np.zeros(shape=[nspin, nw_sigma, norbs, norbs], dtype=np.double)

    # make density-fitting matrix for contractions
    # l_slice_t[u, P, n] = Lpq[P, n, u], so matrices of one orbital index are contiguous
    segsize = min(gw.segsize, nlo) if gw.outcore else nlo
    if not gw.outcore:
        l_slice = np.ascontiguousarray(Lpq[:, :, orbidx], dtype=np.double).reshape(naux, nlo * norbs)
        l_slice_t = np.ascontiguousarray(Lpq[:, orbidx, :].transpose(2, 0, 1), dtype=np.double)

    # self-energy is calculated as equation 27 in doi.org/10.1021/acs.jctc.0c00704
    logger.info(gw, 'Starting get_sigma_lo main loop with %d frequency points.', nquadfreqs)
    if gw.outcore:
        # MPI-parallelization for orbital segments, as in gw_ac.get_sigma_outcore
        nseg = nlo // gw.segsize + 1
        segsize_mpi = nseg // size
        if rank >= size - (nseg - segsize_mpi * size):
            start = rank * segsize_mpi + rank - (size - (nseg - segsize_mpi * size))
            stop = min(nseg, start + segsize_mpi + 1)
        else:
            start = rank * segsize_mpi
            stop = min(nseg, start + segsize_mpi)
        orb_range = range(start * gw.segsize, min(stop * gw.segsize, nlo), gw.segsize)
        freq_range = range(nquadfreqs)
        if size > 1:
            logger.info(gw, 'Rank %d processes segments from %d to %d.', rank, start, stop - 1)
    else:
        orb_range = range(0, nlo, nlo)
        freq_range = range(rank, nquadfreqs, size)
        if size > 1:
            logger.info(gw, 'Rank %d processes %d frequency points.', rank, len(freq_range))
    Qmn = np.zeros(shape=[naux, norbs], dtype=np.double)
    Wmn = np.zeros(shape=[segsize, norbs, norbs], dtype=np.double)
    g0_lo = np.zeros(shape=[segsize, nw_sigma], dtype=np.complex128)
    g0 = [None] * nspin

    # keep all screened-interaction matrices in memory for the outcore segment loop
    for w in freq_range:
        # Pi_inv = (I - Pi)^-1 - I.
        Pi[w] = arraymath.get_id_minus_pi_inv_minus_id(Pi[w], overwrite_input=True)

    # n and n' are the index of orbitals in orbs, u and v are the index of orbitals of nlo
    # reuse each integral segment across frequency grids, as in gw_ac.get_sigma_outcore
    for u0 in orb_range:
        u1 = min(u0 + segsize, nlo)
        if gw.outcore:
            l_slice_t = np.ascontiguousarray(
                Lpq[:, :, u0:u1][:, orbidx, :].transpose(2, 0, 1), dtype=np.double
            )
        for v0 in range(0, nlo, segsize):
            v1 = min(v0 + segsize, nlo)
            nv = v1 - v0
            if gw.outcore:
                l_slice = np.ascontiguousarray(
                    Lpq[:, v0:v1, :][:, :, orbidx], dtype=np.double
                ).reshape(naux, nv * norbs)

            for w in freq_range:
                if gw.verbose >= 4 and u0 == 0 and v0 == 0:
                    gw.stdout.write(f'{w:4d} ')
                    if w % 12 == 11:
                        gw.stdout.write('\n')
                    gw.stdout.flush()
                Pi_inv = Pi[w]

                # second line in equation 27
                for s in range(nspin):
                    try:
                        import numexpr as ne

                        wts_w = quad_wts[w] / nkpts
                        freqs_w = quad_freqs[w]
                        emo_s = emo[s]
                        g0[s] = ne.evaluate('wts_w * emo_s / (emo_s**2 + freqs_w**2)')
                    except ImportError:
                        g0[s] = quad_wts[w] / nkpts * emo[s] / (emo[s] ** 2 + quad_freqs[w] ** 2)

                # last line of equation 27, contraction from left to right
                for orbu in range(u0, u1):
                    # Qmn = sum_P V^{nu}_P (Pi_inv)_{PQ}
                    np.matmul(Pi_inv.T, l_slice_t[orbu - u0], out=Qmn)

                    # Wmn is actually Wvn'n = sum_Q V^{vn'}_Q Qmn
                    np.matmul(l_slice.T, Qmn, out=Wmn[:nv].reshape(nv * norbs, norbs))

                    for s in range(nspin):
                        # g0_lo = sum_m C_mv C*_mu g0_m
                        mo_lo_u = mo_lo_conj[s][orbu][:, None]
                        g0_s = g0[s]
                        try:
                            import numexpr as ne

                            g0_u = ne.evaluate('g0_s * mo_lo_u')
                        except ImportError:
                            g0_u = g0_s * mo_lo_u
                        np.matmul(mo_lo_t[s][v0:v1], g0_u, out=g0_lo[:nv])

                        # split g0 into real and imag parts to avoid costly type conversions
                        g0r = np.ascontiguousarray(g0_lo[:nv].real)
                        g0i = np.ascontiguousarray(g0_lo[:nv].imag)

                        # sigma -= einsum('vln,vw->wln', Wmn, g0_lo)/np.pi
                        sla.blas.dgemm(
                            alpha=-1.0 / np.pi,
                            a=Wmn[:nv].reshape(nv, norbs * norbs).T,
                            b=g0r.T,
                            c=sigma_real[s].reshape(nw_sigma, norbs * norbs).T,
                            trans_a=0,
                            trans_b=1,
                            beta=1.0,
                            overwrite_c=True,
                        )
                        sla.blas.dgemm(
                            alpha=-1.0 / np.pi,
                            a=Wmn[:nv].reshape(nv, norbs * norbs).T,
                            b=g0i.T,
                            c=sigma_imag[s].reshape(nw_sigma, norbs * norbs).T,
                            trans_a=0,
                            trans_b=1,
                            beta=1.0,
                            overwrite_c=True,
                        )

    if size > 1:
        allreduce_inplace(comm, sigma_real)
        allreduce_inplace(comm, sigma_imag)
    sigma = sigma_real + 1.0j * sigma_imag
    sigma = np.ascontiguousarray(sigma.transpose(0, 3, 2, 1))

    logger.info(gw, '\nFinished get_sigma_lo main loop.')

    return sigma


class GWGF(GWAC):
    """GW double counting self-energy in LO basis.

    frozen (count or list of MO indexes) is applied to kmf MOs at every k-point; LOs are never frozen.
    """

    def __init__(self, mf, frozen=0):
        GWAC.__init__(self, mf, frozen=frozen)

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
        nocc = self.nocc
        nvir = self.nmo - nocc
        log.info('GW nocc = %d, nvir = %d', nocc, nvir)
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
            k-space or supercell mean-field object
        C_mo_lo : double or complex ndarray
            coefficient from MO to LO, (spin, nkpts, nmo, nlo) or (spin, nmo, nlo)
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
        sigma : complex 3d array
            GW double counting self-energy on real axis, (nlo, nlo, nomega)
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

        logger.timer(self, 'GWGF', *cput0)
        return self.sigma
