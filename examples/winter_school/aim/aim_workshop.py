"""Workshop exercises on the half-filled Anderson impurity model."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from fcdmft import model

from plot_spectra import DMRG_REFERENCE, plot_part1, plot_part2, plot_part3, read_spectra
from siam import D, DELTA0, spectrum_grid, spectrum_rows, write_spectra


def solve_siam(U, nbath, disc_type, solver_type, cc_options=None, log_exp=3.):
    """Solve the half-filled impurity and return one row per frequency."""
    start = perf_counter()
    aim = model.AIM.from_hybridization(
        eps_d=-U/2, U=U, hyb=-1j*DELTA0, nbath=nbath,
        disc_type=disc_type, wl=-D, wh=D, log_exp=log_exp, solver_type=solver_type)
    aim.set(verbose=0, gmres_tol=1e-9)
    if cc_options:
        aim.cc_options.update(cc_options)
    aim.kernel(nelec=nbath + 1)

    omega, eta = spectrum_grid(disc_type, aim.bath_e[0])
    gf = aim.get_gf_imp(omega, eta)
    # Reuse G for the Dyson self-energy. The restricted spin block is index 0.
    sigma = aim.get_sigma_imp(omega, eta, gf=gf)[0, 0, 0]
    spectral = -gf[0, 0, 0].imag / np.pi  # per spin
    n_d = aim.get_rdm_imp()[0, 0]         # both spins
    solver_name = {'scf': 'RHF', 'cc': 'CCSD', 'fci': 'FCI'}[solver_type]
    print(f'{nbath:2d} bath  {disc_type:6s}  {solver_name:4s}  U/D={U/D:g}  '
          f'n_d={n_d:.7f}  {perf_counter() - start:.1f} s', flush=True)
    if U == 0:
        gf0 = aim.get_gf0_imp(omega, eta)
        error = np.max(abs(gf - gf0))
        print(f'    max |G - G0| = {error:.2e}', flush=True)
        np.testing.assert_allclose(gf, gf0, rtol=1e-6, atol=1e-7)

    return spectrum_rows(nbath, disc_type, solver_type, U, n_d, omega, eta, spectral, sigma, log_exp)


# Part 1 — Compare the impurity DOS from FCI and CCSD
def part1():
    """How closely does CCSD reproduce the FCI impurity DOS as U increases?"""
    rows = []
    for u_over_d in (0.1, 0.2, 0.4):
        for solver in ('scf', 'fci', 'cc'):
            rows.extend(solve_siam(u_over_d * D, nbath=9, disc_type='direct', solver_type=solver))
    write_spectra('aim_9bath.csv', rows)
    plot_part1(read_spectra('aim_9bath.csv'))


# Part 2 — Analysis of bath discretization error
def part2():
    """How close to the Fermi level do the inner peaks move as the direct bath grows?"""
    rows = []
    for nbath in (9, 19, 29, 39):
        rows.extend(solve_siam(0.2 * D, nbath=nbath, disc_type='direct', solver_type='cc'))
    write_spectra('aim_bath_size.csv', rows)
    plot_part2(read_spectra('aim_bath_size.csv'))


# Part 3 — The Kondo peak on a 39-orbital logarithmic bath
def part3():
    """How well does CCSD reproduce the height and width of the archived DMRG peak?"""
    rows = []
    # The small RHF gap calls for a denominator shift and a larger CCSD DIIS space.
    log_options = {'level_shift': 0.003, 'diis_space': 35, 'max_cycle': 1000,
                   'conv_tol': 1e-9, 'conv_tol_normt': 1e-6}
    for u_over_d, log_exp in ((0.1, 1.7), (0.2, 1.8)):
        rows.extend(solve_siam(u_over_d * D, nbath=39, disc_type='log', solver_type='cc',
                               log_exp=log_exp, cc_options=log_options))
    write_spectra('aim_39bath.csv', rows)
    plot_part3(read_spectra('aim_39bath.csv'), read_spectra(DMRG_REFERENCE))


if __name__ == '__main__':
    parts = {1: part1, 2: part2, 3: part3}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=int, choices=parts, required=True,
                        help='1: restricted HF, FCI and CCSD, 2: direct bath size, 3: Kondo peak vs. DMRG')
    args = parser.parse_args()
    exercise = parts[args.part]
    print(f'AIM part {args.part} · {exercise.__doc__}', flush=True)
    exercise()
    print(f'Results in {Path.cwd()}')
