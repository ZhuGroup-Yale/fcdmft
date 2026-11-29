import os

import h5py
import numpy as np
import scipy
from fcdmft.dmft._mpi import comm

from fcdmft.ac import load_ac

rank = comm.rank

def get_full_gw_mo_energy_k(mf_mo_energy, fullsigma=True, file_path='./'):
    """Get k-space GW quasiparticle energy from saved AC coefficient.
    Note that this function assumes no frozen orbital and uses self-consistent quasiparticle equation.

    Parameters
    ----------
    mf_mo_energy : double ndarray
        mean-field orbital energy
    fullsigma : bool, optional
        have off-diagonal self-energy elements, by default True
    file_path : str, optional
        file path to 'ac_coeff.h5' and 'vxc.h5', by default './'

    Returns
    -------
    mo_energy : double ndarray
        quasiparticle energy
    """
    mf_mo_energy = np.asarray(mf_mo_energy)
    if mf_mo_energy.ndim == 2:
        mf_mo_energy = mf_mo_energy[np.newaxis]
    nspin, nkpts, nmo = mf_mo_energy.shape

    assert os.path.exists(file_path+'/ac_coeff.h5'), "ac_coeff.h5 file is not existed."
    acobj = load_ac(file_path+'/ac_coeff.h5')

    assert os.path.exists(file_path+'/vxc.h5'), "vxc.h5 file is not existed."
    with h5py.File(name=file_path+'/vxc.h5', mode='r') as feri:
        vk = np.asarray(feri['vk'])
        v_mf = np.asarray(feri['v_mf'])

    if vk.ndim == 3:
        vk = vk[np.newaxis]
    if v_mf.ndim == 3:
        v_mf = v_mf[np.newaxis]

    if fullsigma:
        if nspin == 1:
            diag_acobj = acobj.diagonal(axis1=1, axis2=2)
        else:
            diag_acobj = acobj.diagonal(axis1=2, axis2=3)
    else:
        diag_acobj = acobj

    mo_energy = np.zeros_like(mf_mo_energy)
    for s in range(nspin):
        for k in range(nkpts):
            for p in range(nmo):
                # self-consistently solve QP equation
                def quasiparticle(omega):
                    sigmaR = diag_acobj[k, p].ac_eval(omega) if nspin == 1 else diag_acobj[s, k, p].ac_eval(omega)
                    return omega - mf_mo_energy[s, k, p] - (sigmaR + vk[s, k, p, p] - v_mf[s, k, p, p]).real

                try:
                    mo_energy[s, k, p] = scipy.optimize.newton(
                        quasiparticle, mf_mo_energy[s, k, p], tol=1.0e-5, maxiter=2000
                    )
                except RuntimeError:
                    if rank == 0:
                        print('QPE for k=%d orbital=%d not converged! Use z-shot method.' % (k, p))
                    de = 1e-6
                    ep = mf_mo_energy[s, k, p]
                    if nspin == 1:
                        sigmaR = diag_acobj[k, p].ac_eval(ep).real
                        dsigma = diag_acobj[k, p].ac_eval(ep + de).real - sigmaR
                    else:
                        diag_acobj[s, k, p].ac_eval(ep).real
                        dsigma = diag_acobj[s, k, p].ac_eval(ep + de).real - sigmaR
                    zn = 1.0 / (1.0 - dsigma / de)
                    mo_energy[s, k, p] = ep + zn * (sigmaR + vk[s, k, p, p] - v_mf[s, k, p, p]).real

    if rank == 0:
        with np.printoptions(threshold=mo_energy.shape[-1]):
            if nspin == 1:
                for k in range(nkpts):
                    print('  GW mo_energy @ k%d =\n%s' % (k, mo_energy[0, k]))
            else:
                for k in range(nkpts):
                    print('  GW mo_energy spin-up @ k%d =\n%s' % (k, mo_energy[0, k]))
                for k in range(nkpts):
                    print('  GW mo_energy spin-down @ k%d =\n%s' % (k, mo_energy[1, k]))
        print('GW QP energies may not be sorted from min to max')
    return mo_energy
