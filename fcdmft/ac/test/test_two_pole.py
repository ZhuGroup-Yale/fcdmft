from scipy.optimize import least_squares
import numpy as np
from fcdmft.ac.two_pole import two_pole_fit, AC_twopole_diag, AC_twopole_full, TwoPoleAC
from fcdmft.ac import load_ac
from pyscf.lib import logger

import os

def AC_twopole_diag_old(sigma, omega, orbs, nocc):
    """
    Analytic continuation to real axis using a two-pole model

    Args:
        sigma : 2D array (norbs, nomega)
        omega : 1D array (nomega)
        orbs : list
        nocc : integer

    Returns:
        coeff: 2D array (ncoeff, norbs)
    """
    norbs = sigma.shape[0]
    coeff = np.zeros((10, norbs))
    for p in range(norbs):
        # randomly generated initial guess
        if orbs[p] < nocc:
            x0 = np.array([0, 1, 1, 1, -1, 0, 0, 0, -1.0, -0.5])
        else:
            x0 = np.array([0, 1, 1, 1, -1, 0, 0, 0, 1.0, 0.5])
        #TODO: analytic gradient
        xopt = least_squares(two_pole_fit, x0, jac='3-point', method='trf', xtol=1e-10,
                             gtol = 1e-10, max_nfev=1000, verbose=0, args=(omega, sigma[p]))
        if not xopt.success:
            log = logger.Logger()
            log.warn('2P-Fit Orb %d not converged, cost function %e'%(p,xopt.cost))
        coeff[:, p] = xopt.x.copy()
    return coeff


def AC_twopole_full_old(sigma, omega, orbs, nocc):
    """
    Analytic continuation to real axis using a two-pole model

    Args:
        sigma : 3D array (norbs, norbs, nomega)
        omega : 1D array (nomega)
        orbs : list
        nocc : integer

    Returns:
        coeff: 3D array (ncoeff, norbs, norbs)
    """
    norbs, norbs, _ = sigma.shape
    coeff = np.zeros((10, norbs, norbs))
    for p in range(norbs):
        for q in range(norbs):
            if orbs[p] < nocc:
                x0 = np.array([0, 1, 1, 1, -1, 0, 0, 0, -1.0, -0.5])
            else:
                x0 = np.array([0, 1, 1, 1, -1, 0, 0, 0, 1.0, 0.5])
            #TODO: analytic gradient
            xopt = least_squares(two_pole_fit, x0, jac='3-point', method='trf', xtol=1e-10,
                             gtol = 1e-10, max_nfev=1000, verbose=0, args=(omega, sigma[p, q]))
            if not xopt.success:
                log = logger.Logger()
                log.warn('2P-Fit Orbs (%d,%d) not converged, cost function %e'%(p, q, xopt.cost))
            coeff[:, p, q] = xopt.x.copy()
    return coeff

def test_twopole_diag():
    sigmadiag = np.random.rand(10, 18) + 1j * np.random.rand(10, 18)
    omega = np.linspace(0, 10, 18)
    orbs = np.arange(10, dtype=int)
    nocc = 5
    coeff_good = AC_twopole_diag_old(sigmadiag, omega, orbs, nocc)
    coeff_new = AC_twopole_diag(sigmadiag, omega, orbs, nocc)
    assert np.allclose(coeff_good, coeff_new)

def test_twopole_full():
    sigmafull = np.random.rand(5, 5, 18) + 1j * np.random.rand(5, 5, 18)
    omega = np.linspace(0, 10, 18)
    orbs = np.arange(5, dtype=int)
    nocc = 2
    coeff_good = AC_twopole_full_old(sigmafull, omega, orbs, nocc)
    coeff_new = AC_twopole_full(sigmafull, omega, orbs, nocc)
    assert np.allclose(coeff_good, coeff_new)

def test_twopole_ac_class():
    sigmafull = np.random.rand(5, 5, 100) + 1j * np.random.rand(5, 5, 100)
    omega = np.linspace(0, 10, 100)
    acobj = TwoPoleAC(range(5), 5)
    acobj.ac_fit(sigmafull, omega)
    assert acobj.shape == (5, 5)
    diag_acobj = acobj.diagonal()
    assert diag_acobj.shape == (5,)
    assert acobj[0,0].shape == ()
    assert np.allclose(acobj[0,0].ac_eval(omega),
                       diag_acobj.ac_eval(omega)[0])
    assert np.allclose(acobj[0,0].ac_eval(omega),
                       acobj.ac_eval(omega)[0,0])

def test_saveload():
    sigmafull = np.random.rand(5, 5, 100) + 1j * np.random.rand(5, 5, 100)
    omega = np.linspace(0, 10, 100)
    acobj = TwoPoleAC(range(5), 5)
    acobj.ac_fit(sigmafull, omega)
    acobj.save('test_saveload_two_pole.h5')
    acobj_loaded = load_ac('test_saveload_two_pole.h5')
    os.remove('test_saveload_two_pole.h5')
    assert np.allclose(acobj.coeff, acobj_loaded.coeff)
    assert np.allclose(acobj.ac_eval(omega), acobj_loaded.ac_eval(omega))
    assert acobj.shape == acobj_loaded.shape
    assert acobj.nocc == acobj_loaded.nocc
