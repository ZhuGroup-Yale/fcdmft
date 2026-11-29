import os
import sys
import time

import h5py
import numpy as np
from pyscf import ao2mo, lib
from pyscf.lib import einsum, logger, temporary_env
from pyscf.pbc import dft
from pyscf.pbc.lib import chkfile

from fcdmft.ac import load_ac
from fcdmft.ac.pade import pade_thiele
from fcdmft.dmft._mpi import comm
from fcdmft.dmft.bath import (_get_linear_freqs, _get_log_freqs, _get_scaled_legendre_roots,
                              bath_fit, bath_fit_v, get_bath, get_bath_direct, imp_ham,
                              opt_bath, opt_bath_v_only)
from fcdmft.dmft.dmft_solver import mf_kernel, \
                cc_gf, ucc_gf, dmrg_gf, udmrg_gf, cc_rdm, ucc_rdm, \
                dmrg_rdm, udmrg_rdm, fci_gf, fci_rdm, get_gf, get_gf_k,get_sigma
from fcdmft.dmft.set_ham import set_ham, load_ham
from fcdmft.gw.mol import gw_dc
from fcdmft.solver import scf_mu as scf
from fcdmft.utils import interpolate, write

rank = comm.rank
size = comm.size

# ****************************************************************************
# core routines: kernel, mu_fit
# ****************************************************************************


def kernel(dmft):
    '''DMFT self-consistency cycle at fixed mu'''
    cput0 = (time.process_time(), time.perf_counter())

    # load parameters and input matrixes from dmft object
    nval = dmft.nval
    ncore = dmft.ncore
    nb_per_e = dmft.nb_per_e
    wl, wh, nw = dmft.wl, dmft.wh, dmft.nbath
    delta = dmft.delta
    hcore_lo_k = dmft.hcore_lo_k
    JK_lo_k = dmft.JK_hf_lo_k
    dm_lo_k = dmft.dm_lo_k
    eris = dmft.eris

    nspin, nkpts, nao, _ = hcore_lo_k.shape
    hcore_cell = 1.0 / nkpts * np.sum(hcore_lo_k, axis=1)
    JK_cell = 1.0 / nkpts * np.sum(JK_lo_k, axis=1)
    dm_cell = 1.0 / nkpts * np.sum(dm_lo_k, axis=1)
    if np.iscomplexobj(hcore_cell):
        assert np.max(np.abs(hcore_cell.imag)) < 1e-6
        assert np.max(np.abs(JK_cell.imag)) < 1e-6
        assert np.max(np.abs(dm_cell.imag)) < 1e-6
        hcore_cell = hcore_cell.real
        JK_cell = JK_cell.real
        dm_cell = dm_cell.real

    # JK_00: double counting term (Hartree and exchange)
    dmft.JK_00 = JK_00 = scf._get_veff(dm_cell, eris)
    himp_cell = hcore_cell + JK_cell - JK_00

    if dmft.disc_type == 'linear':
        freqs, wts = _get_linear_freqs(wl, wh, nw)
    elif dmft.disc_type == 'gauss':
        freqs, wts = _get_scaled_legendre_roots(wl, wh, nw)
    elif dmft.disc_type == 'direct':
        nw_org = nw
        wmult = 3
        nw = nw * wmult + 1
        freqs, wts = _get_linear_freqs(wl, wh, nw)
    elif dmft.disc_type == 'log':
        nw_org = nw
        wmult = 3
        nw = nw * wmult + 1
        freqs = _get_log_freqs(wl, wh, nw)
        wts = None
    elif dmft.disc_type == 'opt':
        nw_org = nw
        wmult = 3
        # stop optimizing bath energies after max_opt_cycle
        max_opt_cycle = 3
        # choose initial guess ('direct' or 'log') and fitting grids
        opt_init = dmft.opt_init_method
        nw = nw * wmult + 1
        if opt_init == 'direct':
            freqs, wts = _get_linear_freqs(wl, wh, nw)
        elif opt_init == 'log':
            freqs = _get_log_freqs(wl, wh, nw)
            wts = None

    dmft.freqs = freqs
    dmft.wts = wts
    if rank == 0:
        logger.info(dmft, 'bath discretization wl = %s, wh = %s', wl, wh)
        logger.info(dmft, 'discretization grids = \n %s', freqs)

    if dmft.gw_dmft:
        # Compute impurity GW self-energy (DC term)
        sigma_gw_imp = dmft.get_gw_sigma(freqs, delta)

        # Compute k-point GW self-energy at given freqs and delta
        sigma_kgw = dmft.get_kgw_sigma(freqs, delta)
        if dmft.twist_average:
            sigma_kgw_band = dmft.get_kgw_sigma_TA(freqs, delta)
    else:
        sigma_gw_imp = np.zeros(shape=[nspin, nao, nao, nw], dtype=np.complex128)
        sigma_kgw = np.zeros(shape=[nspin, nkpts, nao, nao, nw], dtype=np.complex128)
        if dmft.twist_average:
            nkpts_band = dmft.hcore_k_band.shape[1]
            sigma_kgw_band = np.zeros(shape=[nspin, nkpts_band, nao, nao, nw], dtype=np.complex128)

    # write GW self-energy (trace)
    tmpdir = 'dmft_tmp'
    if rank == 0:
        if not os.path.isdir(tmpdir):
            os.mkdir(tmpdir)
        if dmft.gw_dmft:
            write.write_sigma(tmpdir + '/sigma_gw_dc', freqs, sigma_gw_imp)
            write.write_sigma(tmpdir + '/sigma_kgw', freqs, 1.0 / nkpts * sigma_kgw.sum(axis=1))
    comm.Barrier()

    # turn off comment to read saved DMFT quantities
    '''
    if os.path.isfile('DMFT_chk.h5'):
        with h5py.File(dmft.chkfile, 'r') as fh5:
            sigma0 = np.array(fh5['dmft/sigma'])
        assert (sigma0.shape == (nspin,nao,nao,nw))
        sigma = sigma0.copy()
    else:
        sigma = np.zeros([nspin,nao,nao,nw], dtype=np.complex128)
    '''
    sigma = np.zeros(shape=[nspin, nao, nao, nw], dtype=np.complex128)
    dmft.sigma = sigma

    # gf0_cell: local GF; gf_cell: lattice GF
    gf0_cell = get_gf(
        (hcore_cell + JK_cell)[:, ncore:nval, ncore:nval], sigma_gw_imp[:, ncore:nval, ncore:nval], freqs, delta
    )
    gf_cell = np.zeros(shape=[nspin, nao, nao, nw], dtype=np.complex128)
    for k in range(nkpts):
        gf_cell += 1.0 / nkpts * get_gf(hcore_lo_k[:, k] + JK_lo_k[:, k], sigma + sigma_kgw[:, k], freqs, delta)

    if dmft.twist_average:
        nkpts_band = dmft.hcore_k_band.shape[1]
        gf_cell = nkpts * gf_cell
        for k in range(nkpts_band):
            gf_cell += get_gf(
                dmft.hcore_k_band[:, k] + dmft.JK_k_band[:, k], sigma + sigma_kgw_band[:, k], freqs, delta
            )
        gf_cell = 1.0 / (nkpts + nkpts_band) * gf_cell

    if dmft.band_interpolate:
        nkpts_band = dmft.hcore_k_band.shape[1]
        gf_cell = np.zeros(shape=[nspin, nao, nao, nw], dtype=np.complex128)
        mem_now = lib.current_memory()[0]
        mem_band = nspin * nao**2 * nw * nkpts_band * 16 / 1e6
        if mem_now + mem_band < 0.5 * dmft.max_memory:
            if dmft.gw_dmft:
                sigma_kgw_diff_band = dmft.get_kgw_sigma_interpolate(freqs, delta)
            else:
                sigma_kgw_diff_band = dmft.get_khf_sigma_interpolate(freqs, delta)
            for k in range(nkpts_band):
                gf_cell += 1./nkpts_band * get_gf(dmft.hcore_k_band[:,k]+dmft.JK_k_dft_band[:,k], \
                        sigma+sigma_kgw_diff_band[:,k], freqs, delta)
        else:
            # calculate sigma_kgw_diff_band over a slice of kpts each time to save memory
            nslice = int(mem_band // (0.5*(dmft.max_memory - mem_now))) + 1
            nkpts_slice = (nkpts_band + nslice - 1) // nslice
            for i in range(nslice):
                k_range = np.arange(i*nkpts_slice, min((i+1)*nkpts_slice, nkpts_band))
                if dmft.gw_dmft:
                    sigma_kgw_diff_band = dmft.get_kgw_sigma_interpolate(freqs, delta, k_range)
                else:
                    sigma_kgw_diff_band = dmft.get_khf_sigma_interpolate(freqs, delta, k_range)
                for k in k_range:
                    gf_cell += 1./nkpts_band * get_gf(dmft.hcore_k_band[:,k]+dmft.JK_k_dft_band[:,k], \
                            sigma+sigma_kgw_diff_band[:,k-k_range[0]], freqs, delta)
        comm.Barrier()
        sigma_kgw_diff_band = None

    hyb = get_sigma(gf0_cell, gf_cell[:, ncore:nval, ncore:nval])

    if isinstance(dmft.diis, lib.diis.DIIS):
        dmft_diis = dmft.diis
    elif dmft.diis:
        dmft_diis = lib.diis.DIIS(dmft, dmft.diis_file)
        dmft_diis.space = dmft.diis_space
    else:
        dmft_diis = None
    diis_start_cycle = dmft.diis_start_cycle

    dmft_conv = False
    cycle = 0
    if rank == 0:
        cput1 = logger.timer(dmft, 'initialize DMFT', *cput0)
    while not dmft_conv and cycle < max(1, dmft.max_cycle):
        hyb_last = hyb

        if dmft.disc_type == 'direct' or dmft.disc_type == 'log':
            bath_v, bath_e = get_bath_direct(hyb, freqs, nw_org)
            if rank == 0:
                logger.info(dmft, 'bath energies = \n %s', bath_e[0][:nw_org])
        elif dmft.disc_type == 'opt':
            if cycle < max_opt_cycle:
                if cycle == 0:
                    bath_v, bath_e = get_bath_direct(hyb, freqs, nw_org)
                    bath_v = bath_v.reshape(nspin, nval - ncore, nval - ncore, nw_org)
                    bath_v = bath_v[:, :, (nval - ncore - nb_per_e) :, :].reshape(nspin, nval - ncore, -1)
                    bath_e = bath_e.reshape(nspin, nval - ncore, nw_org)
                    bath_e = bath_e[:, (nval - ncore - nb_per_e) :, :].reshape(nspin, -1)
                if rank == 0:
                    logger.info(dmft, 'initial bath energies = \n %s', bath_e[0][:nw_org])
                    bath_e, bath_v = opt_bath(bath_e, bath_v, hyb, freqs, delta, nw_org,
                                              diag_only=dmft.diag_only, orb_fit=dmft.orb_fit,
                                              max_nfev=1 if dmft.load_mf else 500)
                    logger.info(dmft, 'optimized bath energies = \n %s', bath_e[0][:nw_org])
            else:
                if rank == 0:
                    bath_v = opt_bath_v_only(bath_e, bath_v, hyb, freqs, delta, nw_org,
                                            diag_only=dmft.diag_only, orb_fit=dmft.orb_fit)
            comm.Barrier()
            bath_e = comm.bcast(bath_e,root=0)
            bath_v = comm.bcast(bath_v,root=0)
        else:
            bath_v, bath_e = get_bath(hyb, freqs, wts)

        comm.Barrier()
        bath_e = comm.bcast(bath_e, root=0)
        bath_v = comm.bcast(bath_v, root=0)

        # construct embedding Hamiltonian
        himp, eri_imp = imp_ham(himp_cell, eris, bath_v, bath_e, ncore)

        # get initial guess of impurity 1-RDM
        nimp = himp.shape[1]
        dm0 = np.zeros(shape=[nspin, nimp, nimp], dtype=np.float64)
        if cycle == 0:
            dm0[:, :nao, :nao] = dm_cell.copy()
        else:
            dm0[:, :nao, :nao] = dm_last[:, :nao, :nao].copy()

        # optimize chemical potential for correct number of impurity electrons
        if dmft.opt_mu:
            dmft.mu = mu_fit(dmft, dmft.mu, dmft.occupancy, himp, eri_imp, dm0)
            comm.Barrier()
            dmft.mu = comm.bcast(dmft.mu, root=0)
            comm.Barrier()

        # run HF for embedding problem
        dmft._scf = mf_kernel(himp, eri_imp, dmft.mu, nao, dm0, max_mem=dmft.max_memory, verbose=dmft.verbose)
        del eri_imp
        if dmft.max_cycle <= 1:
            break
        dm_last = dmft._scf.make_rdm1()
        if dm_last.ndim == 2:
            dm_last = dm_last[np.newaxis]

        '''
        Run impurity solver calculation to get self-energy.
        When delta is small, CCSD imp self-energy can be non-causal if computed directly
        from imp CCSD-GF; instead, it is safer (but more expensive) to first compute
        imp+bath self-energy, then take the imp block of self-energy.
        '''
        # TODO: implement and test DMRG solver
        if delta >= 0.05:
            # imp GF -> imp sigma
            gf_imp = dmft.get_gf_imp(freqs, delta)
            if dmft.solver_type == 'cc' or dmft.solver_type == 'ucc':
                gf_imp = 0.5 * (gf_imp + gf_imp.transpose(0, 2, 1, 3))

            sgdum = np.zeros(shape=[nspin, nimp, nimp, nw], dtype=np.complex128)
            gf0_imp = get_gf(himp, sgdum, freqs, delta)
            gf0_imp = gf0_imp[:, :nao, :nao, :]
            sigma_imp = get_sigma(gf0_imp, gf_imp)
        else:
            # imp+bath GF -> imp+bath sigma -> imp sigma
            sigma_imp = dmft.get_sigma_imp(freqs, delta)
            sigma_imp = sigma_imp[:, :nao, :nao]

        if dmft.cas and cycle == 0:
            if nspin == 1:
                dmft.nocc_act = dmft._scf.nocc_act
                dmft.nvir_act = dmft._scf.nvir_act
            else:
                dmft.nocc_act_a = dmft._scf.nocc_act_a
                dmft.nvir_act_a = dmft._scf.nvir_act_a
                dmft.nocc_act_b = dmft._scf.nocc_act_b
                dmft.nvir_act_b = dmft._scf.nvir_act_b

        # remove GW double counting term
        sigma[:] = sigma_imp - JK_00[..., None]
        sigma = sigma - sigma_gw_imp

        # update local and lattice GF
        gf0_cell = get_gf(himp_cell[:, ncore:nval, ncore:nval], sigma_imp[:, ncore:nval, ncore:nval], freqs, delta)
        gf_cell = np.zeros(shape=[nspin, nao, nao, nw], dtype=np.complex128)
        for k in range(nkpts):
            gf_cell += 1.0 / nkpts * get_gf(hcore_lo_k[:, k] + JK_lo_k[:, k], sigma + sigma_kgw[:, k], freqs, delta)

        if dmft.twist_average:
            nkpts_band = dmft.hcore_k_band.shape[1]
            gf_cell = nkpts * gf_cell
            for k in range(nkpts_band):
                gf_cell += get_gf(
                    dmft.hcore_k_band[:, k] + dmft.JK_k_band[:, k], sigma + sigma_kgw_band[:, k], freqs, delta
                )
            gf_cell = 1.0 / (nkpts + nkpts_band) * gf_cell

        if dmft.band_interpolate:
            nkpts_band = dmft.hcore_k_band.shape[1]
            gf_cell = np.zeros(shape=[nspin, nao, nao, nw], dtype=np.complex128)
            mem_now = lib.current_memory()[0]
            mem_band = nspin * nao**2 * nw * nkpts_band * 16 / 1e6
            if mem_now + mem_band < 0.5 * dmft.max_memory:
                if dmft.gw_dmft:
                    sigma_kgw_diff_band = dmft.get_kgw_sigma_interpolate(freqs, delta)
                else:
                    sigma_kgw_diff_band = dmft.get_khf_sigma_interpolate(freqs, delta)
                for k in range(nkpts_band):
                    gf_cell += 1./nkpts_band * get_gf(dmft.hcore_k_band[:,k]+dmft.JK_k_dft_band[:,k], \
                            sigma+sigma_kgw_diff_band[:,k], freqs, delta)
            else:
                # calculate sigma_kgw_diff_band over a slice of kpts each time to save memory
                nslice = int(mem_band // (0.5*(dmft.max_memory - mem_now))) + 1
                nkpts_slice = (nkpts_band + nslice - 1) // nslice
                for i in range(nslice):
                    k_range = np.arange(i*nkpts_slice, min((i+1)*nkpts_slice, nkpts_band))
                    if dmft.gw_dmft:
                        sigma_kgw_diff_band = dmft.get_kgw_sigma_interpolate(freqs, delta, k_range)
                    else:
                        sigma_kgw_diff_band = dmft.get_khf_sigma_interpolate(freqs, delta, k_range)
                    for k in k_range:
                        gf_cell += 1./nkpts_band * get_gf(dmft.hcore_k_band[:,k]+dmft.JK_k_dft_band[:,k], \
                                sigma+sigma_kgw_diff_band[:,k-k_range[0]], freqs, delta)
            comm.Barrier()
            sigma_kgw_diff_band = None

        hyb_new = get_sigma(gf0_cell, gf_cell[:, ncore:nval, ncore:nval])

        # write lattice GF and sigma during self-consistent loop
        if rank == 0:
            write.write_sigma(tmpdir + '/dmft_sigma_imp_iter', freqs, sigma)
            write.write_gf_to_dos(tmpdir + '/dmft_latt_dos_iter', freqs, gf_cell)
        comm.Barrier()

        damp = dmft.damp
        if rank == 0:
            if abs(damp) > 1e-4 and (0 <= cycle < diis_start_cycle - 1 or dmft_diis is None):
                hyb_new = damp * hyb_new + (1 - damp) * hyb
            hyb = dmft.run_diis(hyb_new, cycle, dmft_diis)
        comm.Barrier()
        hyb = comm.bcast(hyb, root=0)
        dmft.hyb = hyb
        dmft.sigma = sigma

        norm_dhyb = np.linalg.norm(hyb - hyb_last)
        dmft.cycles = cycle + 1
        dmft.hyb_residual = norm_dhyb
        if rank == 0:
            logger.info(dmft, 'cycle= %d  |dhyb|= %4.3g', cycle + 1, norm_dhyb)

        if norm_dhyb < dmft.conv_tol:
            dmft_conv = True
        if dmft.chkfile and rank == 0:
            dmft.dump_chk()
        comm.Barrier()

        if rank == 0:
            cput1 = logger.timer(dmft, 'cycle= %d' % (cycle + 1), *cput1)
        cycle += 1

    comm.Barrier()
    if rank == 0:
        logger.timer(dmft, 'DMFT_cycle', *cput0)

    if dmft.save_mf:
        if rank == 0:
            with h5py.File('dmft_scf.h5', 'w') as feri:
                feri['mo_coeff'] = np.asarray(dmft._scf.mo_coeff)
                feri['mo_energy'] = np.asarray(dmft._scf.mo_energy)
                feri['mo_occ'] = np.asarray(dmft._scf.mo_occ)
                feri['himp'] = np.asarray(himp)
                feri['eri'] = np.asarray(dmft._scf._eri)
        comm.Barrier()

    if dmft.load_mf:
        with h5py.File('dmft_scf.h5', 'r') as feri:
            dmft._scf.mo_coeff = np.array(feri['mo_coeff'])
            dmft._scf.mo_energy = np.array(feri['mo_energy'])
            dmft._scf.mo_occ = np.array(feri['mo_occ'])
            himp = np.array(feri['himp'])
            dmft._scf._eri = np.array(feri['eri'])
        dmft._scf.get_hcore = lambda *args: himp[0] if himp.shape[0] == 1 else himp

    return dmft_conv


def mu_fit(dmft, mu0, occupancy, himp, eri_imp, dm0, step=0.03, trust_region=0.05,
           nelec_tol=3e-3, max_cycle=5):
    '''
    Fit chemical potential to find target impurity occupancy
    '''
    mu_cycle = 0
    dmu = 0
    record = []
    if rank == 0:
        logger.info(dmft, '### Start chemical potential fitting ###')

    while mu_cycle < max_cycle:
        # run HF for embedding problem
        mu = mu0 + dmu
        dmft._scf = mf_kernel(himp, eri_imp, mu, dmft.nao, dm0,
                              max_mem=dmft.max_memory, verbose=4)

        # run ground-state impurity solver to get 1-rdm
        rdm = dmft.get_rdm_imp()
        nelec = np.trace(rdm)
        if mu_cycle > 0:
            dnelec_old = dnelec
        dnelec = nelec - occupancy
        if abs(dnelec) < nelec_tol * occupancy:
            break
        if mu_cycle > 0:
            if abs(dnelec - dnelec_old) < 1e-3:
                if rank == 0:
                    logger.info(dmft, 'Electron number not affected by dmu, quit mu_fit')
                break
        record.append([dmu, dnelec])

        if mu_cycle == 0:
            if dnelec > 0:
                dmu = -1. * step
            else:
                dmu = step
        elif len(record) == 2:
            # linear fit
            dmu1 = record[0][0]; dnelec1 = record[0][1]
            dmu2 = record[1][0]; dnelec2 = record[1][1]
            dmu = (dmu1*dnelec2 - dmu2*dnelec1) / (dnelec2 - dnelec1)
        else:
            # linear fit
            dmu_fit = []
            dnelec_fit = []
            for rec in record:
                dmu_fit.append(rec[0])
                dnelec_fit.append(rec[1])
            dmu_fit = np.array(dmu_fit)
            dnelec_fit = np.array(dnelec_fit)
            idx = np.argsort(np.abs(dnelec_fit))[:2]
            dmu_fit = dmu_fit[idx]
            dnelec_fit = dnelec_fit[idx]
            a,b = np.polyfit(dmu_fit, dnelec_fit, deg=1)
            dmu = -b/a

        if abs(dmu) > trust_region:
            if dmu < 0:
                dmu = -trust_region
            else:
                dmu = trust_region
        if rank == 0:
            logger.info(dmft, 'mu_cycle = %s, mu = %s, nelec = %s, dmu = %s',
                        mu_cycle+1, mu, nelec, dmu)
        mu_cycle += 1

    if rank == 0:
        logger.info(dmft, 'Optimized mu = %s, Nelec = %s, Target = %s', mu, nelec, occupancy)

    return mu


def guess_mu(dmft):
    """Initial guess for the Fermi level.
    For HF+DMFT, initial guess from HF Fermi level.
    For GW+DMFT, initial guess from GW Fermi level. Use the supplied GW result, or ac_coeff.h5 and vxc.h5 in the working directory.

    Parameters
    ----------
    dmft : DMFT
        DMFT object

    Returns
    -------
    mu : float
        initial guess for the Fermi level
    """
    kmf = dmft.kmf
    if dmft.gw_dmft:
        if dmft.kgw is None:
            from fcdmft.solver.gwgf import get_full_gw_mo_energy_k
            mo_energy = get_full_gw_mo_energy_k(kmf.mo_energy, fullsigma=True, file_path='./')
        else:
            mo_energy = np.asarray(dmft.kgw.mo_energy)
            if mo_energy.ndim == 2:
                mo_energy = mo_energy[None]  # Match the spin axis of checkpoint data.
        nspin = mo_energy.shape[0]
    else:
        mo_energy = np.asarray(kmf.mo_energy)
        nspin = 1 if mo_energy.ndim == 2 else 2
    with temporary_env(kmf, verbose=0), temporary_env(kmf.mol, verbose=0), temporary_env(kmf.with_df, verbose=0):
        if nspin == 1:
            from fcdmft.gw.pbc.krgw_ac import get_ef
            mu = get_ef(kmf, mo_energy[0])
        else:
            from fcdmft.gw.pbc.kugw_ac import get_ef
            mu = get_ef(kmf, mo_energy)
    return mu

class DMFT(lib.StreamObject):
    def __init__(self, kmf, kgw=None):
        """Build full-cell DMFT from a periodic mean field and optional full-matrix GW result."""
        if kgw is not None:
            if kgw._scf is not kmf or not kgw.fullsigma or kgw.acobj is None:
                raise ValueError('kgw must be a completed full-matrix GW calculation on kmf')
            if (not np.array_equal(kgw.kptlist, np.arange(len(kmf.kpts))) or
                    not np.array_equal(kgw.orbs, np.arange(np.shape(kmf.mo_energy)[-1]))):
                raise ValueError('kgw must include all k-points and orbitals in mean-field order')
        self.kmf = kmf  # k-point mean-field object
        self.kgw = kgw
        self.max_memory = kmf.max_memory  # max memory in MB
        self.verbose = logger.NOTE  # verbosity level
        self.omega = np.linspace(-0.3, 0.3, 61)  # DOS frequency range
        self.delta = 0.01  # broadening parameter for DMFT cycles
        self.eta = 0.01  # broadening parameter for computing DOS
        # options
        self.gw_dmft = True  # GW+DMFT
        self.mu = None  # Fermi level for DMFT calculation
        self.occupancy = None  # target average occupancy (1 is half filling)
        self.opt_mu = False  # optimize Fermi level in DMFT cycles
        self.run_imagfreq = False
        self.twist_average = False
        self.band_interpolate = False
        #   impurity Hamiltonian options
        self.imp_ham_fname = 'imp_ham.h5'  # impurity Hamiltonian file
        self.minao = 'minao'  # minimal basis for impurity Hamiltonian
        self.minao_core = None  # minimal basis for core orbitals
        self.minao_val = None  # minimal basis for valence orbitals
        self.krmf = None  # restricted k-point mean-field object for IAO construction in unrestricted calculations
        self.gw_dc = True  # do GW double-counting correction
        self.gw_fc = kgw.fc if kgw is not None else False  # finite-size correction in GW double counting
        self.gw_dc_ef = None  # Fermi level for GW double-counting correction
        #   DMFT convergence options
        self.max_cycle = 10  # maximum number of DMFT cycles
        self.conv_tol = 1e-3  # tolerance of hybridization difference
        self.damp = 0.7  # damping factor in DMFT iteration
        self.diis = True  # use DIIS
        self.diis_space = 6  # DIIS space size
        self.diis_start_cycle = 1  # start DIIS after this cycle
        self.diis_file = None  # DIIS checkpoint file
        self.chkfile = None  # DMFT checkpoint file
        #   bath options
        self.nval = None  # number of valence orbitals
        self.ncore = None  # number of core orbitals
        self.nbath = None  # number of bath orbital energies
        self.nb_per_e = None  # number of bath orbitals per bath energy
        self.wl = None  # lower-bound of bath energies
        self.wh = None  # higher-bound of bath energies
        self.disc_type = 'opt'  # bath discretization type
        self.diag_only = False  # only fit diagonal hybridization
        self.orb_fit = None
        self.opt_init_method = 'direct'  # initial bath discretization type
        #   solver options
        self.solver_type = 'cc'
        self.gmres_tol = 1e-3  # GMRES/GCROTMK convergence tolerance for solvers
        #     CAS specific parameters
        self.cas = False
        self.casno = 'gw'
        self.composite = False
        self.thresh = None
        self.thresh2 = None
        self.nvir_act = None
        self.nocc_act = None
        self.save_gf = False
        self.read_gf = False
        self.load_cas = False
        self.load_mf = False
        self.save_mf = False
        #     CAS spin-unrestricted
        self.nvir_act_a = None
        self.nocc_act_a = None
        self.nvir_act_b = None
        self.nocc_act_b = None
        #     solver: DMRG
        self.n_threads = None
        self.dyn_corr_method = None
        self.nocc_act_low = None
        self.nvir_act_high = None
        self.gs_n_steps = None
        self.gf_n_steps = None
        self.gs_tol = None
        self.gf_tol = None
        self.gs_bond_dims = None
        self.gs_noises = None
        self.gf_bond_dims = None
        self.gf_noises = None
        self.dmrg_gmres_tol = None
        self.dmrg_verbose = 1
        self.reorder_method = None
        self.dmrg_local = True
        self.n_off_diag_cg = 0
        self.load_dir = None
        self.save_dir = './gs_mps'
        self.extra_freqs = None
        self.extra_delta = None
        self.load_cps_dir = None
        self.save_cps_dir = './cps_mps'
        self.gf_mat_idxs = None
        self.add_rem = '+-'
        self.read_gf_site = False

        # flags or internal objects, do NOT modify in the input
        self.nspin = None  # number of spin channels
        self.nao = None  # number of impurity orbitals
        self.nkpts = None  # number of k-points
        self.hcore_lo_k = None  # Hcore matrix in k-LO space
        self.JK_dft_lo_k = None  # DFT JK matrix in k-LO space
        self.JK_hf_lo_k = None  # Hartree-Fock JK matrix in k-LO space
        self.dm_lo_k = None  # density matrix in k-LO space
        self.eris = None  # impurity ERI
        self.JK_00 = None
        self.converged = False
        self.cycles = 0
        self.hyb_residual = None
        self.hyb = None  # hybridization function
        self.sigma = None
        self.freqs = None
        self.wts = None

        return

    def set_ham(self):
        """Set the impurity Hamiltonian."""
        if self.gw_dmft is True:
            self.gw_dc = True
        self.C_ao_lo_k, self.C_mo_lo_k, self.hcore_lo_k, self.JK_dft_lo_k, self.JK_hf_lo_k, self.dm_lo_k, eris = \
            set_ham(
                kmf=self.kmf, fname=self.imp_ham_fname,
                # IAO+PAO options
                minao=self.minao, minao_core=self.minao_core, minao_val=self.minao_val, krmf=self.krmf,
                # GW double-counting options
                gw_dc=self.gw_dc, omega=self.omega, eta=self.eta, gw_fc=self.gw_fc, ef=self.gw_dc_ef)

        self.nspin, self.nkpts, self.nao, _ = self.hcore_lo_k.shape
        # set_ham saves the ERIs 4-fold packed, (spin pairs, npair, npair), but
        # DMFT needs the full (spin pairs, nao, nao, nao, nao) tensor
        if eris.ndim == 3:
            eris = np.asarray([ao2mo.restore(1, e, self.nao) for e in eris])
            eris_new = eris
            if eris_new.shape[0] == 3:
                eris_new = np.zeros_like(eris)
                eris_new[0] = eris[0]
                eris_new[1] = eris[2]
                eris_new[2] = eris[1]
            del eris
            self.eris = eris_new
        else:
            self.eris = eris
        return self

    def load_ham(self):
        """Load impurity Hamiltonian from disk."""
        self.C_ao_lo_k, self.C_mo_lo_k, self.hcore_lo_k, self.JK_dft_lo_k, self.JK_hf_lo_k, self.dm_lo_k, eris = \
            load_ham(self.imp_ham_fname)

        self.nspin, self.nkpts, self.nao, _ = self.hcore_lo_k.shape
        # set_ham saves the ERIs 4-fold packed, (spin pairs, npair, npair), but
        # DMFT needs the full (spin pairs, nao, nao, nao, nao) tensor
        if eris.ndim == 3:
            eris = np.asarray([ao2mo.restore(1, e, self.nao) for e in eris])
            eris_new = eris
            if eris_new.shape[0] == 3:
                eris_new = np.zeros_like(eris)
                eris_new[0] = eris[0]
                eris_new[1] = eris[2]
                eris_new[2] = eris[1]
            del eris
            self.eris = eris_new
        else:
            self.eris = eris
        return self

    def dump_flags(self):
        if self.verbose < logger.INFO:
            return self

        if rank == 0:
            logger.info(self, '\n')
            logger.info(self, '******** %s flags ********', self.__class__)
            logger.info(self, 'impurity solver = %s', self.solver_type)
            logger.info(self, 'discretization method = %s', self.disc_type)
            logger.info(self, 'n impurity orbitals = %d', self.nao)
            logger.info(self, 'n core orbitals = %d', self.ncore)
            logger.info(self, 'n bath orbital energies = %d', self.nbath)
            logger.info(self, 'n bath orbitals per bath energy = %d', self.nb_per_e)
            logger.info(self, 'n bath orbitals total = %d', self.nbath*self.nb_per_e)
            logger.info(self, 'nkpts in lattice = %d', self.nkpts)
            if self.opt_mu:
                logger.info(self, 'mu will be optimized, init guess = %s, target occupancy = %s',
                            self.mu, self.occupancy)
            else:
                logger.info(self, 'mu is fixed, mu = %g', self.mu)
            logger.info(self, 'damping factor = %g', self.damp)
            logger.info(self, 'DMFT convergence tol = %g', self.conv_tol)
            logger.info(self, 'max. DMFT cycles = %d', self.max_cycle)
            logger.info(self, 'GMRES convergence tol = %g', self.gmres_tol)
            logger.info(self, 'delta for discretization = %g', self.delta)
            logger.info(self, 'using diis = %s', self.diis)
            if self.diis:
                logger.info(self, 'diis_space = %d', self.diis_space)
                logger.info(self, 'diis_start_cycle = %d', self.diis_start_cycle)
            if self.chkfile:
                logger.info(self, 'chkfile to save DMFT result = %s', self.chkfile)
        return self

    def dump_chk(self):
        if self.chkfile:
            with h5py.File(self.chkfile, 'w') as fh5:
                fh5['dmft/hyb'] = self.hyb
                fh5['dmft/sigma'] = self.sigma
                fh5['dmft/solver_type'] = self.solver_type
                fh5['dmft/disc_type'] = self.disc_type
                fh5['dmft/mu'] = self.mu
                fh5['dmft/delta'] = self.delta
                fh5['dmft/freqs'] = self.freqs
                fh5['dmft/wts'] = self.wts
        return self

    def check_parameter(self):
        """Check the parameter shapes."""
        if self.mu is None:
            self.mu = guess_mu(self)
        if self.opt_mu:
            assert self.occupancy is not None
        if self.wl is None and self.wh is None:
            self.wl, self.wh = -0.4 + self.mu, 0.4 + self.mu
        else:
            self.wl, self.wh = self.wl + self.mu, self.wh + self.mu

        if self.hcore_lo_k.ndim == 3:
            self.hcore_lo_k = self.hcore_lo_k[np.newaxis]
        if self.JK_dft_lo_k.ndim == 3:
            self.JK_dft_lo_k = self.JK_dft_lo_k[np.newaxis]
        if self.JK_hf_lo_k.ndim == 3:
            self.JK_hf_lo_k = self.JK_hf_lo_k[np.newaxis]
        if self.dm_lo_k.ndim == 3:
            self.dm_lo_k = self.dm_lo_k[np.newaxis]
        if self.eris.ndim == 4:
            self.eris = self.eris[np.newaxis]

        assert self.hcore_lo_k.shape == (self.nspin, self.nkpts, self.nao, self.nao)
        assert self.JK_dft_lo_k.shape == (self.nspin, self.nkpts, self.nao, self.nao)
        assert self.JK_hf_lo_k.shape == (self.nspin, self.nkpts, self.nao, self.nao)
        assert self.dm_lo_k.shape == (self.nspin, self.nkpts, self.nao, self.nao)
        assert self.eris.shape == (self.nspin * (self.nspin + 1) // 2, self.nao, self.nao, self.nao, self.nao)
        return self

    def get_kgw_sigma(self, freqs, eta):
        """
        Get k-point GW-AC self-energy in LO basis.
        Use the supplied GW object and MO-to-LO transformation, or read the
        coefficients from ac_coeff.h5 and the transformation from the Hamiltonian file.

        Parameters
        ----------
        freqs : array
            frequency to evaluate self-energy
        eta : float
            broadening parameter

        Returns
        -------
        sigma_lo : array
            k-point GW-AC self-energy in LO basis
        """
        if self.kgw is None:
            acobj = load_ac('ac_coeff.h5')
            with h5py.File(self.imp_ham_fname, 'r') as feri:
                C_mo_lo = np.asarray(feri['C_mo_lo_k'])
        else:
            acobj = self.kgw.acobj
            C_mo_lo = self.C_mo_lo_k

        nw = len(freqs)
        nspin, nkpts, _, nlo = C_mo_lo.shape
        sigma = acobj.ac_eval(freqs + 1j * eta)
        if sigma.ndim == 4:
            sigma = sigma[np.newaxis, ...]

        sigma_lo = np.zeros([nspin, nkpts, nlo, nlo, nw], dtype=np.complex128)
        for s in range(nspin):
            for k in range(nkpts):
                C_mo_lo_s_k_conj_T = np.ascontiguousarray(C_mo_lo[s, k].T.conj())
                for iw in range(len(freqs)):
                    sigma_lo[s, k, :, :, iw] = C_mo_lo_s_k_conj_T @ sigma[s, k, :, :, iw] @ C_mo_lo[s, k]

        return sigma_lo

    def get_kgw_sigma_interpolate(self, freqs, eta, k_range=None):
        '''
        Get interpolated k-point GW-AC self-energy in LO basis
        NOTE: sigma = v_hf + sigma_gw - v_xc, must be used together with DFT Fock
        '''
        acobj = load_ac('ac_coeff.h5')

        with h5py.File(self.imp_ham_fname, 'r') as feri:
            C_mo_lo = np.asarray(feri['C_mo_lo_k'])
            C_ao_lo = np.asarray(feri['C_ao_lo_k'])

        with h5py.File('vxc.h5', 'r') as feri:
            vk = np.array(feri['vk'])
            v_mf = np.array(feri['v_mf'])

        with h5py.File('hcore_JK_iao_k_dft_band.h5', 'r') as feri:
            kpts_band = np.array(feri['kpts'])

        # load cell and kmf
        cell = chkfile.load_cell('cell.chk')
        kpts = [[0,0,0]]
        kmf = dft.KRKS(cell, kpts).density_fit()
        data = chkfile.load('kmf.chk', 'scf')
        kmf.__dict__.update(data)

        nw = len(freqs)
        nspin, _, _, nlo = C_mo_lo.shape
        sigma = acobj.ac_eval(freqs + 1j * eta)
        if sigma.ndim == 4:
            sigma = sigma[np.newaxis]
        if vk.ndim == 3:
            vk = vk[np.newaxis]
            v_mf = v_mf[np.newaxis]
        sigma += vk[:, :, :, :, None] - v_mf[:, :, :, :, None]

        if k_range is not None:
            kpts_band = kpts_band[k_range]
        nkpts_band = len(kpts_band)
        if nspin == 1:
            sigma_lo = interpolate.interpolate_selfenergy(kmf, kpts_band, sigma[0], C_ao_lo=C_ao_lo[0])
            sigma_lo = sigma_lo.reshape(1, *sigma_lo.shape)
        else:
            sigma_lo = np.zeros([nspin, nkpts_band, nlo, nlo, nw], dtype=np.complex128)
            for s in range(nspin):
                sigma_lo[s] = interpolate.interpolate_selfenergy(kmf, kpts_band, sigma[s], C_ao_lo=C_ao_lo[s])

        return sigma_lo

    def get_khf_sigma_interpolate(self, freqs, eta, k_range=None):
        '''
        Get interpolated k-point HF self-energy in LO basis
        NOTE: sigma = v_hf - v_xc, must be used together with DFT Fock
        '''
        from fcdmft.utils import interpolate
        from pyscf.pbc import dft
        from pyscf.pbc.lib import chkfile

        with h5py.File(self.imp_ham_fname, 'r') as feri:
            C_mo_lo = np.asarray(feri['C_mo_lo_k'])
            C_ao_lo = np.asarray(feri['C_ao_lo_k'])

        with h5py.File('vxc.h5', 'r') as feri:
            vk = np.array(feri['vk'])
            v_mf = np.array(feri['v_mf'])

        with h5py.File('hcore_JK_iao_k_dft_band.h5', 'r') as feri:
            kpts_band = np.array(feri['kpts'])

        # load cell and kmf
        cell = chkfile.load_cell('cell.chk')
        kpts = [[0,0,0]]
        kmf = dft.KRKS(cell, kpts).density_fit()
        data = chkfile.load('kmf.chk', 'scf')
        kmf.__dict__.update(data)

        nw = len(freqs)
        spin, nkpts, nao, nlo = C_mo_lo.shape
        sigma = np.zeros(shape=[spin, nkpts, nao, nao, 1], dtype=np.complex128)
        if vk.ndim == 3:
            vk = vk[np.newaxis]
            v_mf = v_mf[np.newaxis]
        sigma[:, :, :, :, 0] = vk - v_mf

        if k_range is not None:
            kpts_band = kpts_band[k_range]
        nkpts_band = len(kpts_band)
        if spin == 1:
            sigma_lo = interpolate.interpolate_selfenergy(kmf, kpts_band, sigma[0], C_ao_lo=C_ao_lo[0])
            sigma_lo = sigma_lo.reshape(1, *sigma_lo.shape)
        else:
            sigma_lo = np.zeros([spin, nkpts_band, nlo, nlo, 1], dtype=np.complex128)
            for s in range(spin):
                sigma_lo[s] = interpolate.interpolate_selfenergy(kmf, kpts_band, sigma[s], C_ao_lo=C_ao_lo[s])

        sigma_lo_w = np.zeros([spin, nkpts_band, nlo, nlo, nw], dtype=np.complex128)
        for iw in range(nw):
            sigma_lo_w[:, :, :, :, iw] = sigma_lo[:, :, :, :, 0]

        return sigma_lo_w

    def get_kgw_sigma_TA(self, freqs, eta):
        '''
        Get twist average k-point GW-AC self-energy in LO basis
        '''
        center_list = self.center_list
        sigma_TA = []
        for i in range(len(center_list)):
            center = center_list[i]

            fn = 'ac_coeff_%d_%d_%d.h5'%(center[0],center[1],center[2])
            feri = h5py.File(fn, 'r')
            coeff = np.asarray(feri['coeff'])
            ef = np.asarray(feri['fermi'])
            omega_fit = np.asarray(feri['omega_fit'])
            feri.close()

            fn = 'C_mo_lo_%d_%d_%d.h5'%(center[0],center[1],center[2])
            feri = h5py.File(fn, 'r')
            C_mo_lo = np.asarray(feri['C_mo_lo'])
            feri.close()

            nw = len(freqs)
            spin, nkpts, nao, nlo = C_mo_lo.shape
            sigma = np.zeros([spin,nkpts,nao,nao,nw], dtype=np.complex128)
            if coeff.ndim == 4:
                coeff = coeff[np.newaxis, ...]
            for s in range(spin):
                for k in range(nkpts):
                    for p in range(nao):
                        for q in range(nao):
                            sigma[s,k,p,q] = pade_thiele(freqs-ef+1j*eta, omega_fit, coeff[s,k,:,p,q])

            sigma_lo = np.zeros([spin,nkpts,nlo,nlo,nw], dtype=np.complex128)
            for s in range(spin):
                for iw in range(len(freqs)):
                    for k in range(nkpts):
                        sigma_lo[s,k,:,:,iw] = np.dot(np.dot(C_mo_lo[s,k].T.conj(),
                                                       sigma[s,k,:,:,iw]), C_mo_lo[s,k])
            sigma_TA.append(sigma_lo)

        sigma_TA = np.array(sigma_TA)
        sigma_TA = sigma_TA.transpose(1,0,2,3,4,5).reshape(spin, len(center_list)*nkpts, nlo, nlo, nw)

        return sigma_TA

    def get_gw_sigma(self, freqs, eta):
        '''
        Get local GW double counting self-energy
        '''
        nspin, nao, _ = self.nspin, self.nao, self.nbath
        nw = len(freqs)

        fn = 'imp_ac_coeff.h5'
        feri = h5py.File(fn, 'r')
        coeff = np.asarray(feri['coeff'])
        ef = np.asarray(feri['fermi'])
        omega_fit = np.asarray(feri['omega_fit'])
        feri.close()

        sigma = np.zeros(shape=[nspin, nao, nao, nw], dtype=np.complex128)
        if coeff.ndim == 3:
            coeff = coeff[np.newaxis]
        for s in range(nspin):
            for p in range(nao):
                for q in range(nao):
                    sigma[s, p, q] = gw_dc.pade_thiele(freqs - ef + 1j * eta, omega_fit, coeff[s, :, p, q])

        return sigma

    def kernel(self):
        ''' main routine for DMFT'''
        cput0 = (time.process_time(), time.perf_counter())
        self.check_parameter()
        if rank == 0:
            self.dump_flags()
        self.converged = kernel(self)
        if rank == 0:
            self._finalize()
            logger.timer(self, 'DMFT', *cput0)
        return self

    def dmft(self, **kwargs):
        return self.kernel(**kwargs)

    def _finalize(self):
        '''Hook for dumping results and clearing up the object.'''
        if self.converged:
            logger.info(self, '%s converged', self.__class__.__name__)
        else:
            logger.note(self, '%s not converged', self.__class__.__name__)
        return self

    def run_diis(self, hyb, istep, adiis):
        if adiis and istep >= self.diis_start_cycle:
            hyb = adiis.update(hyb)
            logger.debug1(self, 'DIIS for step %d', istep)
        return hyb

    def get_rdm_imp(self):
        '''Calculate the interacting local RDM from the impurity problem'''
        if self.solver_type == 'cc':
            return cc_rdm(self._scf, ao_orbs=range(self.nao), cas=self.cas, casno=self.casno,
                          composite=self.composite, thresh=self.thresh, nvir_act=self.nvir_act,
                          nocc_act=self.nocc_act, load_cas=self.load_cas)
        elif self.solver_type == 'ucc':
            return ucc_rdm(self._scf, ao_orbs=range(self.nao), cas=self.cas, casno=self.casno,
                          composite=self.composite, thresh=self.thresh, nvir_act_a=self.nvir_act_a,
                          nocc_act_a=self.nocc_act_a, nvir_act_b=self.nvir_act_b,
                          nocc_act_b=self.nocc_act_b)
        elif self.solver_type == 'fci':
            return fci_rdm(self._scf, ao_orbs=range(self.nao))
        elif self.solver_type == 'dmrg':
            return dmrg_rdm(self._scf, ao_orbs=range(self.nao), n_threads=self.n_threads,
                            cas=self.cas, casno=self.casno, composite=self.composite, thresh=self.thresh,
                            nvir_act=self.nvir_act, nocc_act=self.nocc_act,
                            reorder_method=self.reorder_method, gs_n_steps=self.gs_n_steps,
                            gs_tol=self.gs_tol, gs_bond_dims=self.gs_bond_dims, gs_noises=self.gs_noises,
                            local=self.dmrg_local, load_dir=self.load_dir, save_dir=self.save_dir,
                            dyn_corr_method=self.dyn_corr_method, ncore=self.nocc_act_low,
                            nvirt=self.nvir_act_high, load_cas=self.load_cas)
        elif self.solver_type == 'dmrgsz':
            return udmrg_rdm(self._scf, ao_orbs=range(self.nao), n_threads=self.n_threads,
                            cas=self.cas, casno=self.casno, composite=self.composite, thresh=self.thresh,
                            nvir_act_a=self.nvir_act_a, nocc_act_a=self.nocc_act_a,
                            nvir_act_b=self.nvir_act_b, nocc_act_b=self.nocc_act_b,
                            reorder_method=self.reorder_method, gs_n_steps=self.gs_n_steps,
                            gs_tol=self.gs_tol, gs_bond_dims=self.gs_bond_dims, gs_noises=self.gs_noises,
                            local=self.dmrg_local, load_dir=self.load_dir, save_dir=self.save_dir,
                            load_cas=self.load_cas)

    def get_gf_imp(self, freqs, delta, extra_freqs=None, extra_delta=None):
        '''Calculate the interacting local GF from the impurity problem'''
        if self.solver_type == 'cc':
            return cc_gf(self._scf, freqs, delta, ao_orbs=range(self.nao), gmres_tol=self.gmres_tol,
                         cas=self.cas, casno=self.casno, composite=self.composite, thresh=self.thresh,
                         nvir_act=self.nvir_act, nocc_act=self.nocc_act, load_cas=self.load_cas)
        elif self.solver_type == 'ucc':
            return ucc_gf(self._scf, freqs, delta, ao_orbs=range(self.nao), gmres_tol=self.gmres_tol,
                         cas=self.cas, casno=self.casno, composite=self.composite, thresh=self.thresh,
                         nvir_act_a=self.nvir_act_a, nocc_act_a=self.nocc_act_a, nvir_act_b=self.nvir_act_b,
                         nocc_act_b=self.nocc_act_b)
        elif self.solver_type == 'fci':
            # TODO: CASCI
            return fci_gf(self._scf, freqs, delta, ao_orbs=range(self.nao),
                          gmres_tol=self.gmres_tol)
        elif self.solver_type == 'dmrg':
            return dmrg_gf(self._scf, freqs, delta, ao_orbs=range(self.nao), n_threads=self.n_threads,
                    cas=self.cas, casno=self.casno, composite=self.composite,
                    thresh=self.thresh, nvir_act=self.nvir_act, nocc_act=self.nocc_act,
                    reorder_method=self.reorder_method, cc_gmres_tol=self.gmres_tol, gf_n_steps=self.gf_n_steps,
                    gs_n_steps=self.gs_n_steps, gs_tol=self.gs_tol, dmrg_verbose=self.dmrg_verbose,
                    gs_bond_dims=self.gs_bond_dims, gf_bond_dims=self.gf_bond_dims, gf_tol=self.gf_tol,
                    gmres_tol=self.dmrg_gmres_tol, gs_noises=self.gs_noises, gf_noises=self.gf_noises,
                    n_off_diag_cg=self.n_off_diag_cg, local=self.dmrg_local, extra_freqs=extra_freqs,
                    extra_delta=extra_delta, load_cas=self.load_cas, thresh2=self.thresh2,
                    dyn_corr_method=self.dyn_corr_method, ncore=self.nocc_act_low, nvirt=self.nvir_act_high,
                    load_cps_dir=self.load_cps_dir, save_cps_dir=self.save_cps_dir,
                    gf_mat_idxs=self.gf_mat_idxs, add_rem=self.add_rem, read_gf_site=self.read_gf_site)
        elif self.solver_type == 'dmrgsz':
            return udmrg_gf(self._scf, freqs, delta, ao_orbs=range(self.nao), n_threads=self.n_threads,
                    cas=self.cas, casno=self.casno, composite=self.composite,
                    thresh=self.thresh, nvir_act_a=self.nvir_act_a, nocc_act_a=self.nocc_act_a,
                    nvir_act_b=self.nvir_act_b, nocc_act_b=self.nocc_act_b,
                    reorder_method=self.reorder_method, cc_gmres_tol=self.gmres_tol, gf_n_steps=self.gf_n_steps,
                    gs_n_steps=self.gs_n_steps, gs_tol=self.gs_tol, dmrg_verbose=self.dmrg_verbose,
                    gs_bond_dims=self.gs_bond_dims, gf_bond_dims=self.gf_bond_dims, gf_tol=self.gf_tol,
                    gmres_tol=self.dmrg_gmres_tol, gs_noises=self.gs_noises, gf_noises=self.gf_noises,
                    n_off_diag_cg=self.n_off_diag_cg, local=self.dmrg_local, extra_freqs=extra_freqs,
                    extra_delta=extra_delta, load_cas=self.load_cas, thresh2=self.thresh2,
                    load_cps_dir=self.load_cps_dir, save_cps_dir=self.save_cps_dir,
                    gf_mat_idxs=self.gf_mat_idxs, add_rem=self.add_rem, read_gf_site=self.read_gf_site)

    def get_gf0_imp(self, freqs, delta):
        '''Calculate the noninteracting local GF from the impurity problem'''
        himp = self._scf.get_hcore()
        if himp.ndim == 2:
            himp = himp[np.newaxis, ...]
        nspin, nb = himp.shape[0:2]
        nw = len(freqs)
        sig_dum = np.zeros(shape=[nspin, nb, nb, nw], dtype=np.complex128)
        gf = get_gf(himp, sig_dum, freqs, delta)
        return gf

    def get_sigma_imp(self, freqs, delta, load_dir=None, save_dir=None, save_gf=False,
                      read_gf=False, extra_freqs=None, extra_delta=None, mor_freqs=None):
        '''Calculate the local self-energy from the impurity problem'''
        if mor_freqs is not None and self.solver_type != 'cc':
            raise ValueError('MOR training frequencies require the restricted CC solver')
        nspin = self.nspin
        if nspin == 1:
            nmo = len(self._scf.mo_energy)
        else:
            nmo = len(self._scf.mo_energy[0])
        if extra_delta is not None:
            freqs_comp = np.array(extra_freqs).reshape(-1)
            gf0 = self.get_gf0_imp(freqs_comp, extra_delta)
        else:
            freqs_comp = freqs
            gf0 = self.get_gf0_imp(freqs, delta)

        if self.solver_type == 'cc':
            options = {} if mor_freqs is None else dict(MOR=True, omega_mor_ip=mor_freqs, omega_mor_ea=mor_freqs)
            gf = cc_gf(self._scf, freqs, delta, ao_orbs=range(nmo), gmres_tol=self.gmres_tol,
                       nimp=self.nao, cas=self.cas, casno=self.casno, composite=self.composite,
                       thresh=self.thresh, nvir_act=self.nvir_act, nocc_act=self.nocc_act,
                       save_gf=save_gf, read_gf=read_gf, load_cas=self.load_cas, **options)
        elif self.solver_type == 'ucc':
            gf = ucc_gf(self._scf, freqs, delta, ao_orbs=range(nmo), gmres_tol=self.gmres_tol,
                       nimp=self.nao, cas=self.cas, casno=self.casno, composite=self.composite,
                       thresh=self.thresh, nvir_act_a=self.nvir_act_a, nocc_act_a=self.nocc_act_a,
                       nvir_act_b=self.nvir_act_b, nocc_act_b=self.nocc_act_b,
                       save_gf=save_gf, read_gf=read_gf)
        elif self.solver_type == 'fci':
            # TODO: CASCI
            gf = self.get_gf_imp(freqs, delta)
        elif self.solver_type == 'dmrg':
            gf = dmrg_gf(self._scf, freqs, delta, ao_orbs=range(nmo), n_threads=self.n_threads,
                    nimp=self.nao, cas=self.cas, casno=self.casno, composite=self.composite,
                    thresh=self.thresh, nvir_act=self.nvir_act, nocc_act=self.nocc_act,
                    reorder_method=self.reorder_method, cc_gmres_tol=self.gmres_tol, gf_n_steps=self.gf_n_steps,
                    gs_n_steps=self.gs_n_steps, gs_tol=self.gs_tol, dmrg_verbose=self.dmrg_verbose,
                    gs_bond_dims=self.gs_bond_dims, gf_bond_dims=self.gf_bond_dims, gf_tol=self.gf_tol,
                    gmres_tol=self.dmrg_gmres_tol, gs_noises=self.gs_noises, gf_noises=self.gf_noises,
                    save_gf=save_gf, read_gf=read_gf, load_dir=load_dir, save_dir=save_dir,
                    n_off_diag_cg=self.n_off_diag_cg, local=self.dmrg_local, extra_freqs=extra_freqs,
                    extra_delta=extra_delta, load_cas=self.load_cas, thresh2=self.thresh2,
                    dyn_corr_method=self.dyn_corr_method, ncore=self.nocc_act_low, nvirt=self.nvir_act_high,
                    load_cps_dir=self.load_cps_dir, save_cps_dir=self.save_cps_dir,
                    gf_mat_idxs=self.gf_mat_idxs, add_rem=self.add_rem, read_gf_site=self.read_gf_site)
        elif self.solver_type == 'dmrgsz':
            gf = udmrg_gf(self._scf, freqs, delta, ao_orbs=range(nmo), n_threads=self.n_threads,
                    nimp=self.nao, cas=self.cas, casno=self.casno, composite=self.composite,
                    thresh=self.thresh, nvir_act_a=self.nvir_act_a, nocc_act_a=self.nocc_act_a,
                    nvir_act_b=self.nvir_act_b, nocc_act_b=self.nocc_act_b,
                    reorder_method=self.reorder_method, cc_gmres_tol=self.gmres_tol, gf_n_steps=self.gf_n_steps,
                    gs_n_steps=self.gs_n_steps, gs_tol=self.gs_tol, dmrg_verbose=self.dmrg_verbose,
                    gs_bond_dims=self.gs_bond_dims, gf_bond_dims=self.gf_bond_dims, gf_tol=self.gf_tol,
                    gmres_tol=self.dmrg_gmres_tol, gs_noises=self.gs_noises, gf_noises=self.gf_noises,
                    save_gf=save_gf, read_gf=read_gf, load_dir=load_dir, save_dir=save_dir,
                    n_off_diag_cg=self.n_off_diag_cg, local=self.dmrg_local, extra_freqs=extra_freqs,
                    extra_delta=extra_delta, load_cas=self.load_cas, thresh2=self.thresh2,
                    load_cps_dir=self.load_cps_dir, save_cps_dir=self.save_cps_dir,
                    gf_mat_idxs=self.gf_mat_idxs, add_rem=self.add_rem, read_gf_site=self.read_gf_site)

        if self.solver_type == 'cc' or self.solver_type == 'ucc':
            gf = 0.5 * (gf+gf.transpose(0,2,1,3))

        tmpdir = 'dmft_dos'
        if rank == 0:
            if not os.path.isdir(tmpdir):
                os.mkdir(tmpdir)
            if isinstance(freqs_comp[-1], float):
                write.write_gf_to_dos(tmpdir+'/dmft_imp_dos', freqs_comp, gf)

        return get_sigma(gf0, gf)

    def get_ldos_imp(self, freqs, delta):
        """Calculate the local DOS from the impurity problem"""
        nao = self.nao
        gf = self.get_gf_imp(freqs, delta, extra_freqs=self.extra_freqs, extra_delta=self.extra_delta)
        ldos = -1.0 / np.pi * np.trace(gf[:, :nao, :nao, :].imag, axis1=1, axis2=2)
        return ldos

    def get_ldos_latt(self, freqs, delta, sigma=None, *, mor_freqs=None):
        '''Calculate lattice DOS, optionally sampling the restricted CCGF on mor_freqs.

        mor_freqs contains the absolute training energies in Hartree for both
        IP and EA. The final spectrum uses freqs and broadening delta.
        '''
        if self.extra_delta is not None:
            freqs_comp = np.array(self.extra_freqs).reshape(-1)
            delta_comp = self.extra_delta
        else:
            freqs_comp = freqs
            delta_comp = delta
        nw = len(freqs_comp)
        nao = self.nao
        nkpts = self.nkpts
        nspin = self.nspin

        if sigma is not None and mor_freqs is not None:
            raise ValueError('MOR requires computing the impurity self-energy')
        if sigma is None:
            options = {} if mor_freqs is None else dict(mor_freqs=mor_freqs)
            sigma = self.get_sigma_imp(
                freqs, delta, save_gf=self.save_gf, read_gf=self.read_gf, load_dir=self.load_dir,
                save_dir=self.save_dir, extra_freqs=self.extra_freqs, extra_delta=self.extra_delta, **options,
            )
        sigma = sigma[:, :nao, :nao, :]
        JK_00 = self.JK_00

        if self.gw_dmft:
            # Compute impurity GW self-energy (DC term)
            sigma_gw_imp = self.get_gw_sigma(freqs_comp, delta_comp)

            # Compute k-point GW self-energy at given freqs and delta
            sigma_kgw = self.get_kgw_sigma(freqs_comp, delta_comp)
            if self.twist_average:
                sigma_kgw_band = self.get_kgw_sigma_TA(freqs_comp, delta_comp)
        else:
            sigma_gw_imp = np.zeros(shape=[nspin, nao, nao, nw], dtype=np.complex128)
            sigma_kgw = np.zeros(shape=[nspin, nkpts, nao, nao, nw], dtype=np.complex128)
            if self.twist_average:
                nkpts_band = self.hcore_k_band.shape[1]
                sigma_kgw_band = np.zeros(shape=[nspin, nkpts_band, nao, nao, nw], dtype=np.complex128)

        # remove GW double counting
        sigma -= JK_00[..., None]
        sigma = sigma - sigma_gw_imp

        if rank == 0:
            with h5py.File('dmft_self_energy.h5', 'w') as f:
                f['delta'] = delta_comp
                f['omega'] = np.asarray(freqs_comp)
                f['JK_00'] = np.asarray(JK_00)
                f['sigma_gw_imp'] = np.asarray(sigma_gw_imp)
                f['sigma'] = np.asarray(sigma)
                f['sigma_kgw'] = np.asarray(sigma_kgw)
                if self.twist_average:
                    f['sigma_kgw_band'] = np.asarray(sigma_kgw_band)

        # k-point GW GF and DOS
        gf_gw_k = get_gf_k(self.hcore_lo_k + self.JK_hf_lo_k, sigma_kgw, freqs_comp, delta_comp)
        gf_gw = 1.0 / nkpts * np.sum(gf_gw_k, axis=1)
        dos_gw_k = -1.0 / np.pi * np.trace(gf_gw_k.imag, axis1=2, axis2=3)
        dos_gw = -1.0 / np.pi * np.trace(gf_gw.imag, axis1=1, axis2=2)
        # orbital-resolved DOS
        dos_gw_orb = np.zeros(shape=[nspin, nao, nw], dtype=np.float64)
        for i in range(nao):
            dos_gw_orb[:, i] = -1.0 / np.pi * gf_gw[:, i, i, :].imag

        if self.twist_average:
            nkpts_band = self.hcore_k_band.shape[1]
            gf_gw_band_k = get_gf_k(self.hcore_k_band + self.JK_k_band, sigma_kgw_band, freqs_comp, delta_comp)
            dos_gw_band_k = -1.0 / np.pi * np.trace(gf_gw_band_k.imag, axis1=2, axis2=3)
            # add contribution from regular k-points to band
            gf_gw_twist = (np.sum(gf_gw_k, axis=1) + np.sum(gf_gw_band_k, axis=1)) / (nkpts + nkpts_band)
            dos_gw_twist = -1.0 / np.pi * np.trace(gf_gw_twist.imag, axis1=1, axis2=2)

        # DMFT GF and DOS
        gf_dmft_k = get_gf_k(self.hcore_lo_k + self.JK_hf_lo_k, sigma[:, None] + sigma_kgw, freqs_comp, delta_comp)
        gf_dmft = 1.0 / nkpts * np.sum(gf_dmft_k, axis=1)
        dos_dmft_k = -1.0 / np.pi * np.trace(gf_dmft_k.imag, axis1=2, axis2=3)
        dos_dmft = -1.0 / np.pi * np.trace(gf_dmft.imag, axis1=1, axis2=2)
        # orbital-resolved DOS
        dos_dmft_orb = np.zeros(shape=[nspin, nao, nw], dtype=np.float64)
        for i in range(nao):
            dos_dmft_orb[:, i] = -1.0 / np.pi * gf_dmft[:, i, i, :].imag

        if self.twist_average:
            nkpts_band = self.hcore_k_band.shape[1]
            gf_dmft_band_k = get_gf_k(self.hcore_k_band + self.JK_k_band, sigma[:, None] + sigma_kgw_band, freqs_comp, delta_comp)
            dos_dmft_band_k = -1.0 / np.pi * np.trace(gf_dmft_band_k.imag, axis1=2, axis2=3)
            # add contribution from regular k-points to band
            gf_dmft_twist = (np.sum(gf_dmft_k, axis=1) + np.sum(gf_dmft_band_k, axis=1)) / (nkpts + nkpts_band)
            dos_dmft_twist = -1.0 / np.pi * np.trace(gf_dmft_twist.imag, axis1=1, axis2=2)

        if rank == 0:
            with h5py.File('dmft_dos.h5', 'w') as f:
                f['delta'] = delta_comp
                f['omega'] = np.asarray(freqs_comp)
                if self.gw_dmft:
                    f['dos_gw_k'] = np.asarray(dos_gw_k)
                    f['dos_gw'] = np.asarray(dos_gw)
                    f['dos_gw_orb'] = np.asarray(dos_gw_orb)
                else:
                    f['dos_hf_k'] = np.asarray(dos_gw_k)
                    f['dos_hf'] = np.asarray(dos_gw)
                    f['dos_hf_orb'] = np.asarray(dos_gw_orb)
                f['dos_dmft_k'] = np.asarray(dos_dmft_k)
                f['dos_dmft'] = np.asarray(dos_dmft)
                f['dos_dmft_orb'] = np.asarray(dos_dmft_orb)
                if self.twist_average:
                    if self.gw_dmft:
                        f['dos_gw_band_k'] = np.asarray(dos_gw_band_k)
                        f['dos_gw_twist'] = np.asarray(dos_gw_twist)
                    else:
                        f['dos_hf_band_k'] = np.asarray(dos_gw_band_k)
                        f['dos_hf_twist'] = np.asarray(dos_gw_twist)
                    f['dos_dmft_band_k'] = np.asarray(dos_dmft_band_k)
                    f['dos_dmft_twist'] = np.asarray(dos_dmft_twist)

        # TODO: refactor band interpolation
        if self.band_interpolate:
            nkpts_band = self.hcore_k_band.shape[1]
            gf_loc_gw = np.zeros([nspin, nao, nao, nw], np.complex128)
            gf_loc = np.zeros([nspin, nao, nao, nw], np.complex128)
            mem_now = lib.current_memory()[0]
            mem_band = nspin * nao**2 * nw * nkpts_band * 16/1e6
            if mem_now+mem_band < 0.5 * self.max_memory:
                if self.gw_dmft:
                    sigma_kgw_diff_band = self.get_kgw_sigma_interpolate(freqs_comp, delta_comp)
                else:
                    sigma_kgw_diff_band = self.get_khf_sigma_interpolate(freqs_comp, delta_comp)
                for k in range(nkpts_band):
                    gf_gw = get_gf(self.hcore_k_band[:,k]+self.JK_k_dft_band[:,k], sigma_kgw_diff_band[:,k], freqs_comp, delta_comp)
                    gf_loc_gw += 1./nkpts_band * gf_gw
                    gf = get_gf(self.hcore_k_band[:,k]+self.JK_k_dft_band[:,k], sigma+sigma_kgw_diff_band[:,k], freqs_comp, delta_comp)
                    gf_loc += 1./nkpts_band * gf
                    if rank == 0:
                        if self.gw_dmft:
                            write.write_gf_to_dos('gw_band_dos_k-%d'%(k), freqs_comp, gf_gw)
                        else:
                            write.write_gf_to_dos('hf_band_dos_k-%d'%(k), freqs_comp, gf_gw)
                        write.write_gf_to_dos('dmft_band_dos_k-%d'%(k), freqs_comp, gf)
                    comm.Barrier()
            else:
                nslice = int(mem_band // (0.5*(self.max_memory - mem_now))) + 1
                nkpts_slice = (nkpts_band + nslice - 1) // nslice
                for i in range(nslice):
                    k_range = np.arange(i*nkpts_slice, min((i+1)*nkpts_slice, nkpts_band))
                    if self.gw_dmft:
                        sigma_kgw_diff_band = self.get_kgw_sigma_interpolate(freqs_comp, delta_comp, k_range)
                    else:
                        sigma_kgw_diff_band = self.get_khf_sigma_interpolate(freqs_comp, delta_comp, k_range)
                    for k in k_range:
                        gf_gw = get_gf(self.hcore_k_band[:,k]+self.JK_k_dft_band[:,k], \
                                sigma_kgw_diff_band[:,k-k_range[0]], freqs_comp, delta_comp)
                        gf_loc_gw += 1./nkpts_band * gf_gw
                        gf = get_gf(self.hcore_k_band[:,k]+self.JK_k_dft_band[:,k], \
                                sigma+sigma_kgw_diff_band[:,k-k_range[0]], freqs_comp, delta_comp)
                        gf_loc += 1./nkpts_band * gf
                        if rank == 0:
                            if self.gw_dmft:
                                write.write_gf_to_dos('gw_band_dos_k-%d'%(k), freqs_comp, gf_gw)
                            else:
                                write.write_gf_to_dos('hf_band_dos_k-%d'%(k), freqs_comp, gf_gw)
                            write.write_gf_to_dos('dmft_band_dos_k-%d'%(k), freqs_comp, gf)
                        comm.Barrier()
            comm.Barrier()
            sigma_kgw_diff_band = None

        return dos_dmft, dos_gw
