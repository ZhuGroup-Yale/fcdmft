# Adapted from the Zhu group ibDMFT implementation (GPL-3.0).
import numpy as np
import scipy
from pyscf.lib import einsum
from pyscf.pbc.tools import k2gamma
from libdmet.basis_transform import make_basis
from libdmet.system import lattice


def FT_k_to_R(cell, kpts, mat_k, stripe_only=False):
    """Fourier transform matrix from k-space to real space.

    Args:
        cell (pyscf.pbc.gto.Cell): cell object.
        kpts (double ndarray): k-point list.
        mat_k (complex ndarray): matrix in k-space.
        stripe_only (bool, optional): only transform a column/stripe in the matrix. Defaults to False.

    Returns:
        mat_R (complex ndarray): matrix in real space.
    """
    _, phase = k2gamma.get_phase(cell, kpts)
    nkpts, nao, _ = mat_k.shape
    if stripe_only:
        mat_R = 1./np.sqrt(nkpts) * einsum('Rk, kij -> Rij', phase, mat_k)
        mat_R = mat_R.reshape(nkpts*nao, nao)
    else:
        mat_R = einsum('Rk, kij, Sk -> RiSj', phase, mat_k, phase.conj())
        mat_R = mat_R.reshape(nkpts*nao, nkpts*nao)
    return mat_R


def FT_R_to_k(cell, kpts, mat_R, stripe_only=False):
    """Fourier transform matrix from real space to k-space.

    Args:
        cell (pyscf.pbc.gto.Cell): cell object.
        kpts (double ndarray): k-point list.
        mat_R (complex ndarray): matrix in real space.
        stripe_only (bool, optional): only transform a column/stripe in the matrix. Defaults to False.

    Returns:
        mat_k (complex ndarray): matrix in k-space.
    """
    _, phase = k2gamma.get_phase(cell, kpts)
    nkpts = len(kpts)
    nao = cell.nao_nr()
    if stripe_only:
        mat_R = mat_R.reshape(nkpts, nao, nao)
        mat_k = np.sqrt(nkpts) * einsum('Rk, Rij -> kij', phase.conj(), mat_R)
    else:
        mat_R = mat_R.reshape(nkpts, nao, nkpts, nao)
        mat_k = einsum('Rk, RiSj, Sk -> kij', phase.conj(), mat_R, phase)
    return mat_k


def FT_half_R_to_k(cell, kpts, mat_R):
    """Fourier transform half side of matrix from real space to k-space,
    i.e., C_{Ru, i} -> C_{ku, i}, index i remains in real space.

    Args:
        cell (pyscf.pbc.gto.Cell): cell object.
        kpts (double ndarray): k-point list.
        mat_R (complex ndarray): matrix in real space.

    Returns:
        mat_kR (complex ndarray): matrix that the first two indexes in k-space and the third index in R-space.
    """
    _, phase = k2gamma.get_phase(cell, kpts)
    nkpts = len(kpts)
    nao = cell.nao_nr()
    mat_kR = einsum('Rk, Rui -> kui', phase.conj(), mat_R.reshape(nkpts, nao, -1))
    return mat_kR


def get_k_iao_basis(kmf, minao):
    """Return AO-to-IAO and IAO-to-canonical transformations on the k mesh."""
    cell, kpts = kmf.cell, kmf.kpts
    lat = lattice.Lattice(cell, k2gamma.kpts_to_kmesh(cell, kpts))
    lat.kpts = kpts
    iao = make_basis.get_C_ao_lo_iao(lat, kmf, minao=minao)
    iao_mo = iao.conj().transpose(0, 2, 1) @ kmf.get_ovlp() @ kmf.mo_coeff
    return iao[None], iao_mo[None]


def fit_qp_peak(x, y):
    """Lorentzian fitting for the peak of the given curve.

    Parameters
    ----------
    x : double array
        freqeuncy grids
    y : double array
        density of states

    Returns
    -------
    peak: double
        peak position
    """
    x = np.array(x)
    y = np.array(y)
    assert y.shape[0] > 3

    # Lorentzian function
    def lorentzian(x, x0, eta, A):
        y = A / np.pi * eta / ((x - x0) ** 2 + eta**2)
        return y

    peak = scipy.optimize.curve_fit(lorentzian, x, y)[0][0]
    return peak


def find_all_peaks(x, y, sharp=1):
    """Fit all peaks of the given curve.

    Parameters
    ----------
    x : double array
        x variable
    y : double array
        y = f(x)
    sharp : int, optional
        numbers of used neighbors to find peaks, by default 1

    Returns
    -------
    peaks : double array
        peak positions
    """
    npt = len(x)
    peaks = []
    for m in range(sharp, npt - sharp, 1):
        is_peak = True
        # forward
        for i in range(m + 1, m + sharp + 1, 1):
            if y[i] > y[i - 1]:
                is_peak = False
        # backward
        for i in range(m - 1, m - sharp - 1, -1):
            if y[i] > y[i + 1]:
                is_peak = False
        if is_peak is True:
            my_x = [x[m]]
            my_y = [y[m]]
            i = 1
            # forward
            while i <= 3 and m + i < npt:
                if y[m + i] < y[m + i - 1]:
                    my_x.append(x[m + i])
                    my_y.append(y[m + i])
                i = i + 1
            i = 1
            # backward
            while i <= 3 and (m - i) > 0:
                if y[m - i] < y[m - i + 1]:
                    my_x.insert(0, x[m - i])
                    my_y.insert(0, y[m - i])
                i = i + 1
            my_x = np.asarray(my_x)
            my_y = np.asarray(my_y)
            try:
                peaks.append(fit_qp_peak(x=my_x, y=my_y))
            except RuntimeError:
                pass
    peaks = np.asarray(peaks)
    return peaks
