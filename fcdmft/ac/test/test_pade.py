import numpy as np
from fcdmft.ac.pade import AC_pade_thiele_diag, AC_pade_thiele_full, thiele, _get_ac_idx, PadeAC
from fcdmft.ac.grids import _get_scaled_legendre_roots
from fcdmft.ac import load_ac
import os

def AC_pade_thiele_diag_old(sigma, omega, npts=18, step_ratio=2.0/3.0):
    """
    Analytic continuation to real axis using a Pade approximation
    from Thiele's reciprocal difference method
    Reference: J. Low Temp. Phys. 29, 179 (1977)

    Args:
        sigma : 2D array (norbs, nomega)
        omega : 1D array (nomega)

    Returns:
        coeff : 2D array (ncoeff, norbs)
        omega : 1D array (ncoeff)
    """
    idx = _get_ac_idx(omega.shape[-1], npts=npts, step_ratio=step_ratio)
    omega = omega[idx]
    sigma = sigma[:, idx]
    norbs, nw = sigma.shape
    npade = nw // 2 # take even number of points.
    coeff = np.zeros((npade*2, norbs),dtype=np.complex128)
    for p in range(norbs):
        coeff[:, p] = thiele(sigma[p,:npade*2], omega[:npade*2])
    return coeff, omega[:npade*2]


def AC_pade_thiele_full_old(sigma, omega, npts=18, step_ratio=2.0/3.0):
    """
    Analytic continuation to real axis using a Pade approximation

    Args:
        sigma : 3D array (norbs, norbs, nomega)
        omega : 1D array (nomega)

    Returns:
        coeff: 2D array (ncoeff, norbs, norbs)
        omega : 1D array (ncoeff)
    """
    idx = _get_ac_idx(omega.shape[-1], npts=npts, step_ratio=step_ratio)
    omega = omega[idx]
    sigma = sigma[:,:,idx]
    norbs, norbs, nw = sigma.shape
    npade = nw // 2 # take even number of points.
    coeff = np.zeros((npade*2, norbs, norbs),dtype=np.complex128)
    for p in range(norbs):
        for q in range(norbs):
            coeff[:,p,q] = thiele(sigma[p,q,:npade*2], omega[:npade*2])
    return coeff, omega[:npade*2]

def test_pade_diag():
    sigmadiag = np.random.rand(10, 100) + 1j * np.random.rand(10, 100)
    omega, _ = _get_scaled_legendre_roots(100)
    coeff_good, _ = AC_pade_thiele_diag_old(sigmadiag, omega)
    coeff_new, _ = AC_pade_thiele_diag(sigmadiag, omega)
    assert np.allclose(coeff_good, coeff_new)

def test_pade_full():
    sigmafull = np.random.rand(10, 10, 100) + 1j * np.random.rand(10, 10, 100)
    omega, _ = _get_scaled_legendre_roots(100)
    coeff_good, _ = AC_pade_thiele_full_old(sigmafull, omega)
    coeff_new, _ = AC_pade_thiele_full(sigmafull, omega)
    assert np.allclose(coeff_good, coeff_new)

def test_pade_ac_class():
    sigmafull = np.random.rand(10, 10, 100) + 1j * np.random.rand(10, 10, 100)
    omega, _ = _get_scaled_legendre_roots(100)
    acobj = PadeAC()
    acobj.ac_fit(sigmafull, omega)
    assert acobj.shape == (10, 10)
    diag_acobj = acobj.diagonal()
    assert diag_acobj.shape == (10,)
    assert acobj[0,0].shape == ()
    assert np.allclose(acobj[0,0].ac_eval(omega),
                       diag_acobj.ac_eval(omega)[0])
    assert np.allclose(acobj[0,0].ac_eval(omega),
                       acobj.ac_eval(omega)[0,0])

def test_saveload():
    sigmafull = np.random.rand(10, 10, 100) + 1j * np.random.rand(10, 10, 100)
    omega, _ = _get_scaled_legendre_roots(100)
    acobj = PadeAC()
    acobj.ac_fit(sigmafull, omega)
    acobj.save('test_pade_saveload.h5')
    acobj2 = load_ac('test_pade_saveload.h5')
    os.remove('test_pade_saveload.h5')
    assert np.allclose(acobj.coeff, acobj2.coeff)
    assert np.allclose(acobj.omega, acobj2.omega)
    assert acobj.shape == acobj2.shape
