#!/usr/bin/env python
# Adapted from the Zhu group ibDMFT implementation (GPL-3.0).
#
# Author: Tianyu Zhu
#

"""Quasiparticle peak positions from a sampled density of states.

Locate local maxima and fit each peak and its neighboring points
to a Lorentzian.
"""

import numpy as np
from scipy.optimize import curve_fit


def fit_qp_peak(x, y):
    """Lorentzian fitting for the peak of the given curve.

    Parameters
    ----------
    x : double array
        frequency grid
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

    peak = curve_fit(lorentzian, x, y)[0][0]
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
