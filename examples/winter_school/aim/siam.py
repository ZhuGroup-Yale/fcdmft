"""Shared SIAM parameters and observables for the workshop exercises.

Part 3 uses the logarithmic baths from the DMRG benchmark in Sec. 2 of the
supplement to https://doi.org/10.1126/science.adq7402.
"""

import csv

import numpy as np

D = 1.0
DELTA0 = 0.015 * D


def log_spectrum_grid(bath_e):
    """Frequency grid and spacing-dependent broadening used in the DMRG benchmark."""
    poles = bath_e[1:-1]
    widths = np.minimum(0.04 * D, (bath_e[2:] - bath_e[:-2]) / 2)
    grid = list(poles)
    for left, gap in zip(poles, np.diff(poles)):
        if gap > 0.02 * D:
            grid.extend(left + gap * np.array([0.25, 0.5, 0.75]))
        elif gap > 0.005 * D:
            grid.append(left + gap / 2)
    omega = np.sort(grid)
    return omega, np.interp(omega, poles, widths)


def spectrum_grid(disc_type, bath_e):
    """Observation frequencies and broadenings in half-bandwidth units."""
    if disc_type == 'log':
        return log_spectrum_grid(bath_e)
    # Include the Hubbard satellites at U/D=0.4 and resolve the inner peaks.
    positive = np.r_[np.linspace(0., 0.003, 31), np.linspace(0.004, 0.03, 27),
                     np.linspace(0.032, 0.20, 85), np.linspace(0.202, 0.30, 50)]
    omega = D * np.r_[-positive[:0:-1], positive]
    eta = np.minimum(0.01 * D, 0.0002 * D + 0.1 * abs(omega))
    return omega, eta


def spectrum_rows(nbath, disc_type, solver_type, U, n_d, omega, eta, dos, sigma, log_exp=None):
    """Format one impurity spectrum for the workshop CSV, with one row per frequency."""
    log_exp = log_exp if disc_type == 'log' else None
    return [(nbath, disc_type, solver_type, U, U/DELTA0, n_d, w, width, a, s.real, s.imag, log_exp)
            for w, width, a, s in zip(omega, eta, dos, sigma)]


def write_spectra(filename, rows):
    """Write the per-spin spectral density and the full self-energy for each case."""
    with open(filename, 'w', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(('nbath', 'disc', 'solver', 'U', 'U_over_Delta0', 'n_d',
                         'omega', 'eta', 'A', 'ReSigma', 'ImSigma', 'log_exp'))
        writer.writerows(rows)
    print(f'Spectra  {filename}')
