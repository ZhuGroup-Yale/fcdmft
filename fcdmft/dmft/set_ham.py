import h5py
import numpy as np
from libdmet.basis_transform import eri_transform
from libdmet.basis_transform.make_basis import get_C_ao_lo_iao
from libdmet.lo import iao
from libdmet.system import lattice
from fcdmft.dmft._mpi import comm
from pyscf import gto as gto_mol
from pyscf import scf as scf_mol
from pyscf.pbc import dft, scf
from pyscf.pbc.tools import k2gamma

from fcdmft.gw.mol.gw_dc import GWGF
from fcdmft.utils import cholesky

rank = comm.rank


def set_ham(
        kmf, fname="imp_ham.h5", minao="minao", minao_core=None, minao_val=None, krmf=None, gw_dc=True, omega=None,
        eta=0.01, gw_fc=False, ef=None):
    """Set up impurity Hamiltonian for full-cell DMFT.

    Parameters
    ----------
    kmf : KRHF/KRKS/KUKS
        k-point mean-field object
    fname : str, optional
        filename for the impurity Hamiltonian, by default "imp_ham.h5"
    minao : str/dict, optional
        minimal AO basis for the IAO transformation, by default "minao"
    minao_core : str/dict, optional
        minimal AO basis for the core IAO transformation, by default None
    minao_val : str/dict, optional
        minimal AO basis for the valence IAO transformation, by default None
    gw_dc : bool, optional
        GW double-counting correction, by default True
    omega : array, optional
        frequency grid for GW, by default None
    eta : float, optional
        broadening parameter, by default 0.01
    gw_fc : bool, optional
        use finite-size correction in GW, by default False
    ef : float, optional
        Fermi energy, by default None

    Returns
    -------
    C_ao_lo_k : complex ndarray
        coefficient matrix from k-AO to k-LO
    C_mo_lo_k : complex ndarray
        coefficient matrix from k-MO to k-LO
    hcore_lo_k : complex ndarray
        core Hamiltonian in the LO basis
    JK_dft_lo_k : complex ndarray
        DFT exchange-correlation potential in the LO basis
    JK_hf_lo_k : complex ndarray
        HF exchange-correlation potential in the LO basis
    dm_lo_k : complex ndarray
        density matrix in the LO basis
    eris : complex ndarray
        electron repulsion integrals
    """
    if isinstance(kmf, scf.khf.KRHF) and not isinstance(kmf, scf.krohf.KROHF):
        nspin = 1
        kmf_iao = kmf
    elif isinstance(kmf, dft.kuks.KUKS):
        nspin = 2
        assert krmf is not None
        kmf_iao = krmf
    else:
        raise NotImplementedError('%s as kmf is not supported.' % kmf.__class__.__name__)
    mo_energy = np.ascontiguousarray(kmf.mo_energy)
    mo_coeff = np.ascontiguousarray(kmf.mo_coeff)
    if mo_energy.ndim == 2:
        mo_energy = mo_energy[np.newaxis]
        mo_coeff = mo_coeff[np.newaxis]

    nao = kmf.cell.nao_nr()
    nkpts = len(kmf.kpts)
    kmesh = k2gamma.kpts_to_kmesh(kmf.cell, kmf.kpts)
    Lat = lattice.Lattice(kmf.cell, kmesh)
    Lat.kpts = kmf.kpts

    # get IAO basis
    if minao_val is not None and minao_core is not None:
        pmol_core, pmol_val = iao.build_pmol_core_val(kmf_iao.cell, minao_core, minao_val)
        ncore = len(pmol_core.ao_labels())  # the number of core IAOs
        nval = pmol_val.nao_nr()  # the number of valence IAOs
        nvirt = nao - ncore - nval  # the number of PAOs
        Lat.set_val_virt_core(nval, nvirt, ncore)
        C_ao_lo_k, C_ao_lo_val_k, C_ao_lo_vir_k, C_ao_lo_core_k = get_C_ao_lo_iao(
            Lat, kmf_iao, minao=minao, full_return=True, pmol_val=pmol_val, pmol_core=pmol_core, tol=1e-9,
            allow_smearing=False)
        if nspin == 1:
            C_ao_lo_k = C_ao_lo_k[np.newaxis]
            C_ao_lo_val_k = C_ao_lo_val_k[np.newaxis]
            C_ao_lo_vir_k = C_ao_lo_vir_k[np.newaxis]
            C_ao_lo_core_k = C_ao_lo_core_k[np.newaxis]
        else:
            C_ao_lo_k = np.ascontiguousarray([C_ao_lo_k, C_ao_lo_k])
            C_ao_lo_val_k = np.ascontiguousarray([C_ao_lo_val_k, C_ao_lo_val_k])
            C_ao_lo_vir_k = np.ascontiguousarray([C_ao_lo_vir_k, C_ao_lo_vir_k])
            C_ao_lo_core_k = np.ascontiguousarray([C_ao_lo_core_k, C_ao_lo_core_k])
    else:
        C_ao_lo_k, _, _ = get_C_ao_lo_iao(Lat, kmf_iao, minao=minao, full_return=True)
        if nspin == 1:
            C_ao_lo_k = C_ao_lo_k[np.newaxis]
        else:
            C_ao_lo_k = np.ascontiguousarray([C_ao_lo_k, C_ao_lo_k])

    nlo = C_ao_lo_k.shape[-1]
    nmo = mo_coeff.shape[-1]
    S_ao_ao_k = np.ascontiguousarray(kmf.get_ovlp())
    C_mo_lo_k = np.zeros(shape=[nspin, nkpts, nmo, nlo], dtype=np.complex128)
    for s in range(nspin):
        for k in range(nkpts):
            C_mo_lo_k[s][k] = mo_coeff[s][k].T.conj() @ S_ao_ao_k[k] @ C_ao_lo_k[s][k]

    # get DFT density matrix in IAO basis
    dm_ao_k = np.ascontiguousarray(kmf.make_rdm1())
    if len(dm_ao_k.shape) == 3:
        dm_ao_k = dm_ao_k[np.newaxis]
    dm_lo_k = np.zeros(shape=[nspin, nkpts, nlo, nlo], dtype=dm_ao_k.dtype)
    for s in range(nspin):
        for k in range(nkpts):
            Cinv = C_ao_lo_k[s][k].T.conj() @ S_ao_ao_k[k]
            dm_lo_k[s][k] = Cinv @ dm_ao_k[s][k] @ Cinv.T.conj()

    if rank == 0:
        for s in range(nspin):
            if nspin == 1:
                print('Nelec imp', np.trace(dm_lo_k[s].sum(axis=0) / nkpts).real)
            else:
                print('spin %d Nelec imp' % s, np.trace(dm_lo_k[s].sum(axis=0) / nkpts).real)

    # get 4-index ERI
    eris = eri_transform.get_unit_eri_fast(kmf.cell, kmf.with_df, C_ao_lo=C_ao_lo_k, feri=kmf.with_df._cderi)

    # get one-electron integrals
    hcore_ao_k = np.ascontiguousarray(kmf.get_hcore())
    JK_dft_ao_k = np.ascontiguousarray(kmf.get_veff())
    if JK_dft_ao_k.ndim == 3:
        JK_dft_ao_k = JK_dft_ao_k[np.newaxis]
    hcore_lo_k = np.zeros(shape=[nspin, nkpts, nlo, nlo], dtype=hcore_ao_k.dtype)
    JK_dft_lo_k = np.zeros(shape=[nspin, nkpts, nlo, nlo], dtype=JK_dft_ao_k.dtype)
    for s in range(nspin):
        for k in range(nkpts):
            hcore_lo_k[s, k] = C_ao_lo_k[s, k].T.conj() @ hcore_ao_k[k] @ C_ao_lo_k[s, k]
            JK_dft_lo_k[s, k] = C_ao_lo_k[s, k].T.conj() @ JK_dft_ao_k[s, k] @ C_ao_lo_k[s, k]
    assert np.max(np.abs(hcore_lo_k.sum(axis=1).imag / nkpts)) < 1e-6
    assert np.max(np.abs(JK_dft_lo_k.sum(axis=1).imag / nkpts)) < 1e-6

    # get HF JK term using DFT density
    if nspin == 1:
        kmf_hf = scf.KRHF(kmf.cell, kmf.kpts, exxdiv=None)
    else:
        kmf_hf = scf.KUHF(kmf.cell, kmf.kpts, exxdiv=None)
    kmf_hf.with_df = kmf.with_df
    kmf_hf.with_df._cderi = kmf.with_df._cderi
    kmf_hf.max_cycle = 0
    JK_hf_ao_k = np.ascontiguousarray(kmf_hf.get_veff(dm_kpts=dm_ao_k[0] if nspin == 1 else dm_ao_k))
    if JK_hf_ao_k.ndim == 3:
        JK_hf_ao_k = JK_hf_ao_k[np.newaxis]

    # set gw_fc to True if finite size correction is used in kgw
    if gw_fc is True:
        # finite size correction to exchange
        vk_corr = -2.0 / np.pi * (6.0 * np.pi**2 / kmf.cell.vol / nkpts) ** (1.0 / 3.0)
        if nspin == 1:
            nocc = [kmf.cell.nelectron // 2]
        else:
            nocc = [int(np.sum(kmf.mo_occ[s][0])) for s in range(nspin)]
        JK_hf_mo_k = np.zeros(shape=[nspin, nkpts, nao, nao], dtype=JK_hf_ao_k.dtype)
        for s in range(nspin):
            for k in range(nkpts):
                JK_hf_mo_k[s, k] = mo_coeff[s, k].T.conj() @ JK_hf_ao_k[s, k] @ mo_coeff[s, k]
                for i in range(nocc[s]):
                    JK_hf_mo_k[s, k][i, i] = JK_hf_mo_k[s, k][i, i] + vk_corr

        JK_hf_lo_k = np.zeros(shape=[nspin, nkpts, nlo, nlo], dtype=JK_hf_ao_k.dtype)
        for s in range(nspin):
            for k in range(nkpts):
                JK_hf_lo_k[s, k] = C_mo_lo_k[s, k].T.conj() @ JK_hf_mo_k[s, k] @ C_mo_lo_k[s, k]
        del vk_corr, nocc, JK_hf_mo_k
    else:
        JK_hf_lo_k = np.zeros(shape=[nspin, nkpts, nlo, nlo], dtype=JK_hf_ao_k.dtype)
        for s in range(nspin):
            for k in range(nkpts):
                JK_hf_lo_k[s, k] = C_ao_lo_k[s, k].T.conj() @ JK_hf_ao_k[s, k] @ C_ao_lo_k[s, k]

    if rank == 0:
        with h5py.File(f'{fname}', 'w') as feri:
            feri['C_ao_lo_k'] = np.asarray(C_ao_lo_k)
            feri['C_mo_lo_k'] = np.asarray(C_mo_lo_k)
            feri['hcore_lo_k'] = np.asarray(hcore_lo_k)
            feri['JK_dft_lo_k'] = np.asarray(JK_dft_lo_k)
            feri['JK_hf_lo_k'] = np.asarray(JK_hf_lo_k)
            feri['dm_lo_k'] = np.asarray(dm_lo_k)
            feri['eris'] = np.asarray(eris.real)
    comm.Barrier()

    # GW double-counting
    if gw_dc is True:
        assert omega is not None

        # Cholesky decomposition for generating 3-index density-fitted ERI (required by gw_dc)
        cd = cholesky.cholesky(eris[0], err_tol=1e-5, aosym='s4')
        cderi = cd.kernel()
        cderi = cderi.reshape(-1, nao, nao)
        if rank == 0:
            print('Cholesky decomposition done.')
            print('3-index ERI shape', cderi.shape)

        # GW double counting self-energy
        if nspin == 1:
            nocc = kmf.cell.nelectron // 2
            mol = gto_mol.M()
            mol.verbose = kmf.verbose if rank == 0 else 0
            mol.max_memory = kmf.cell.max_memory
            mf = scf_mol.RHF(mol)
            gw = GWGF(mf)
            gw.nmo = nao
            gw.nocc = nocc
            gw.eta = eta
            gw.ac = 'pade'
            if ef is not None:
                gw.ef = ef
            else:
                homo = np.max(mo_energy[0, :, nocc - 1])
                lumo = np.min(mo_energy[0, :, nocc])
                gw.ef = 0.5 * (homo + lumo)
            gw.fullsigma = True
            gw.kernel(Lpq=cderi, omega=omega, kmf=kmf, C_mo_lo=C_mo_lo_k, nw=100, nt=2000)
        else:
            nocc = [int(np.sum(kmf.mo_occ[s][0])) for s in range(nspin)]
            mol = gto_mol.M()
            mol.verbose = kmf.verbose if rank == 0 else 0
            mol.max_memory = kmf.cell.max_memory
            mf = scf_mol.UHF(mol)
            from fcdmft.gw.mol.ugw_dc import UGWGF
            gw = UGWGF(mf)
            gw.nmo = (nao, nao)
            gw.nocc = (nocc[0], nocc[1])
            gw.eta = eta
            gw.ac = 'pade'
            if ef is not None:
                gw.ef = ef
            else:
                homo = max(np.max(mo_energy[0, :, nocc[0] - 1]), np.max(mo_energy[1, :, nocc[1] - 1]))
                lumo = min(np.min(mo_energy[0, :, nocc[0]]), np.min(mo_energy[1, :, nocc[1]]))
                gw.ef = 0.5 * (homo + lumo)
            gw.fullsigma = True
            gw.kernel(Lpq=cderi, omega=omega, kmf=kmf, C_mo_lo=C_mo_lo_k, nw=100, nt=2000)

    return C_ao_lo_k, C_mo_lo_k, hcore_lo_k, JK_dft_lo_k, JK_hf_lo_k, dm_lo_k, eris



def load_ham(fname="imp_ham.h5"):
    """Load impurity hamiltonian.

    Parameters
    ----------
    fname : str, optional
        file name, by default "imp_ham.h5"

    Returns
    -------
    C_ao_lo_k : complex ndarray
        coefficient matrix from k-AO to k-LO
    C_mo_lo_k : complex ndarray
        coefficient matrix from k-MO to k-LO
    hcore_lo_k : complex ndarray
        core Hamiltonian in the LO basis
    JK_dft_lo_k : complex ndarray
        DFT exchange-correlation potential in the LO basis
    JK_hf_lo_k : complex ndarray
        HF exchange-correlation potential in the LO basis
    dm_lo_k : complex ndarray
        density matrix in the LO basis
    eris : complex ndarray
        electron repulsion integrals
    """
    with h5py.File(f'{fname}', 'r') as feri:
        C_ao_lo_k = np.asarray(feri['C_ao_lo_k'])
        C_mo_lo_k = np.asarray(feri['C_mo_lo_k'])
        hcore_lo_k = np.asarray(feri['hcore_lo_k'])
        JK_dft_lo_k = np.asarray(feri['JK_dft_lo_k'])
        JK_hf_lo_k = np.asarray(feri['JK_hf_lo_k'])
        dm_lo_k = np.asarray(feri['dm_lo_k'])
        eris = np.asarray(feri['eris'])
    comm.Barrier()
    return C_ao_lo_k, C_mo_lo_k, hcore_lo_k, JK_dft_lo_k, JK_hf_lo_k, dm_lo_k, eris
