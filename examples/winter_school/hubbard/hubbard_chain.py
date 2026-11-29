"""Half-filled Hubbard chain workshop. Run one exercise with python hubbard_chain.py --part N.

For live DMRG, run --part 1 --nimp 1 --solvers cc fci dmrg.
Part 1 compares impurity solvers on 1+9 and 2+8, following Fig. 1 of
Phys. Rev. B 100, 115154 (2019) with direct baths. Part 2 compares the
1+29 and 2+28 embeddings with CCSD. All energies are in units of t = 1.
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from fcdmft import model

ETA = 0.5  # real-axis broadening in both the DMFT loop and the final DOS
OMEGA = np.linspace(-7., 7., 57)
NU = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.4, 1.8, 2.4, 3., 4., 5., 6., 8., 10.])
SOLVER_LABELS = {'fci': 'FCI', 'cc': 'CCSD', 'dmrg': 'DMRG'}
SMALL_BATH = {1: 9, 2: 4}  # impurity sites -> direct bath bins per site

# Ground-state optimization allows two extra zero-noise sweeps at M=400.
GS_DIMS = [200] * 4 + [400] * 6
GS_NOISE = [1e-3, 1e-3, 1e-5, 1e-5, 1e-7, 1e-7, 0., 0., 0., 0.]
DMRG_OPTIONS = dict(gs_bond_dims=GS_DIMS, gs_noises=GS_NOISE, gs_n_steps=10, gs_tol=1e-12,
                    cps_bond_dims=GS_DIMS[:8], cps_noises=GS_NOISE[:8], cps_n_steps=8, cps_tol=1e-12,
                    gf_bond_dims=[200], gf_noises=[1e-4, 1e-5, 0., 0.], gf_n_steps=4,
                    gf_tol=1e-4, gmres_tol=1e-8, n_threads=1)


def solve_case(U, nimp, solver, nbath=None):
    """Converge an embedding with nbath bath energies per impurity, then sample its DOS and self-energy."""
    start = perf_counter()
    if nbath is None:
        nbath = SMALL_BATH[nimp]
    label = SOLVER_LABELS[solver]
    print(f'Running {label} at U/t={U:g} with {nimp} impurity + {nimp * nbath} bath orbitals', flush=True)
    h, eri = model.get_hubbard_1d_ints(U, nimp=nimp, nkx=100)
    dmft = model.DMFT(h, eri, nbath=nbath, disc_type='direct', solver_type=solver)
    dmft.set(wl=-7., wh=7., conv_tol=1e-3, verbose=1)
    if solver == 'dmrg':
        dmft.set(max_memory=2000, max_cycle=10)
        dmft.dmrg_options.update(DMRG_OPTIONS)
    mu = U / 2
    dmft.kernel(mu=mu, delta=ETA)
    if not dmft.converged:
        raise RuntimeError(f'DMFT did not converge for U={U}, nimp={nimp}, solver={solver}')
    density = dmft.get_rdm_imp().diagonal().real
    np.testing.assert_allclose(density, 1., atol=1e-4, rtol=0.)
    solve_s = perf_counter() - start

    # The model API takes absolute frequencies. Plot the DOS per site and spin.
    dos = dmft.get_ldos_imp(mu + OMEGA, delta=ETA)[0].mean(axis=0)
    dos_s = perf_counter() - start - solve_s
    sigma_im = dmft.get_sigma_imp(mu + 1j * NU, delta=0.)[0, 0, 0].imag
    total_s = perf_counter() - start
    timing = (dmft.cycles, density.mean(), solve_s, total_s - solve_s, total_s,
              dos_s, total_s - solve_s - dos_s)
    print(f'  Converged in {dmft.cycles} cycles  n/site={density.mean():.6f}  '
          f't rho_imp(mu)={dos[OMEGA == 0].item():.4f} per spin/site  total {total_s:.1f} s',
          flush=True)
    return dos, sigma_im, timing


# Part 1 — Benchmark the impurity solvers on 1+9 and 2+8
def part1(solvers=('cc', 'fci'), nimp=None):
    """How does the choice of impurity solver affect the one- and two-site DMFT spectra?"""
    results = {}
    # nbath counts bins per site: four bins for the dimer give eight bath orbitals.
    for sites, nbath in SMALL_BATH.items():
        if nimp is not None and sites != nimp:
            continue
        for u in (2, 6):
            for solver in solvers:
                results[u, sites, sites * nbath, solver] = solve_case(u, sites, solver, nbath)
    prefix = f'hubbard_fig1_{nimp}imp' if nimp else 'hubbard_fig1'
    if tuple(solvers) != ('cc', 'fci'):
        prefix += '_' + '_'.join(solvers)
    write_tables(results, prefix)
    plot_comparison(results, f'{prefix}.png')


# Part 2 — Compare single-site and two-site spectra with 30 orbitals
def part2(nimp=None):
    """How does the impurity DOS change when the direct bath is enlarged?"""
    results = {}
    for sites, nbath in ((1, 29), (2, 14)):
        if nimp is not None and sites != nimp:
            continue
        for u in (2, 6):
            results[u, sites, sites * nbath, 'cc'] = solve_case(u, sites, 'cc', nbath=nbath)
    prefix = f'hubbard_bath_size_{nimp}imp' if nimp else 'hubbard_bath_size'
    write_tables(results, prefix)
    plot_bath_sizes(results, prefix)


def write_tables(results, prefix):
    """Write cases indexed by U, impurity sites, total bath orbitals and solver."""
    for field, grid, axis, name, index in (('dos', OMEGA, 'omega_minus_mu', 'dos_per_spin_site', 0),
                                          ('sigma', NU, 'nu', 'im_sigma11', 1)):
        with open(f'{prefix}_{field}.csv', 'w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('U_over_t', 'nimp', 'nbath_total', 'solver', axis, name))
            for key, case in results.items():
                writer.writerows((*key, x, y) for x, y in zip(grid, case[index]))
    with open(f'{prefix}_timings.csv', 'w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('U_over_t', 'nimp', 'nbath_total', 'solver', 'cycles', 'n_per_site',
                         'dmft_s', 'observables_s', 'total_s', 'dos_s', 'sigma_s'))
        for key, (_, _, timing) in results.items():
            writer.writerow((*key, *timing))
    print(f'Tables in {Path.cwd()}\n  {prefix}_dos.csv, {prefix}_sigma.csv, {prefix}_timings.csv')


def read_bath_dos(U):
    """Return the supplied CCSD (frequency, DOS) curves keyed by site and bath counts."""
    path = Path(__file__).parent / 'reference' / 'hubbard_bath_size_dos.csv'
    rows = np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf-8')
    rows = rows[rows['U_over_t'] == U]
    curves = {}
    for sites, bath in set(zip(rows['nimp'], rows['nbath_total'])):
        case = rows[(rows['nimp'] == sites) & (rows['nbath_total'] == bath)]
        curves[sites, bath] = case['omega_minus_mu'], case['dos_per_spin_site']
    return curves


def format_dos_axis(ax, omega):
    """Mark the Fermi level and show the full frequency grid."""
    ax.axvline(0, color='0.78', lw=0.8, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.15)
    ax.set_xlim(omega[0], omega[-1])


def plot_dos_and_sigma(curves):
    """Overlay the impurity DOS and site-diagonal imaginary self-energy."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4), layout='constrained')
    for label, dos, sigma, style, color in curves:
        left.plot(OMEGA, dos, style, color=color, ms=4, mfc='none', label=label)
        right.plot(NU, sigma, style, color=color, ms=4, mfc='none')
        print(f'{label:12s}  tρ(μ) = {dos[OMEGA == 0].item():.5f}')
    format_dos_axis(left, OMEGA)
    left.set(xlabel='Frequency (ω − μ)/t', ylabel='DOS', ylim=(0, None))
    right.set(xlabel='ν/t', ylabel='Im Σ₁₁(μ + iν)/t')
    right.spines[['top', 'right']].set_visible(False)
    right.grid(axis='y', alpha=0.15)
    fig.legend(loc='outside upper center', ncols=len(curves), frameon=False)
    plt.show()


def plot_comparison(results, filename):
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.0), layout='constrained')
    axes[0, 1].sharey(axes[0, 0])
    fig.suptitle('Hubbard chain part 1 · Direct bath discretization')
    for col, U in enumerate((2, 6)):
        ax_dos, ax_sigma = axes[:, col]
        ax_dos.set_title(f'$U/t={U}$')
        for (u, nimp, bath, solver), (dos, sigma, _) in results.items():
            if u != U:
                continue
            cluster = f'{nimp}+{bath}'
            color = '#265f88' if nimp == 1 else '#af4b28'
            label = f'{SOLVER_LABELS[solver]} ({cluster})'
            for ax, x, y, stride in ((ax_dos, OMEGA, dos, 2), (ax_sigma, NU, sigma, 1)):
                if solver == 'fci':
                    ax.plot(x[::stride], y[::stride], 'o', color=color, mfc='white',
                            ms=4, label=label, zorder=3)
                elif solver == 'dmrg':
                    ax.plot(x[stride//2::stride], y[stride//2::stride], 'x', color=color,
                            ms=4, label=label, zorder=4)
                else:
                    ax.plot(x, y, '-', color=color, lw=1.7, label=label)
        ax_dos.set(xlim=(-7, 7), xlabel=r'$(\omega-\mu)/t$')
        ax_sigma.set(xlim=(0, 10), xlabel=r'$\nu/t$')
        ax_sigma.axhline(0., color='0.7', lw=0.7)
    axes[0, 0].set(ylim=(0, None), ylabel=r'Impurity DOS $t\rho$ per site and spin')
    axes[1, 0].set_ylabel(r'$\mathrm{Im}\,\Sigma_{11}(\mu+i\nu)/t$')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=len(labels), frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.18)
    fig.savefig(filename, dpi=180)
    plt.close(fig)
    print(f'Figure  {filename}')


def plot_bath_sizes(results, prefix):
    for index, (observable, grid, xlabel, ylabel) in enumerate((
            ('dos', OMEGA, r'$(\omega-\mu)/t$', r'$t\rho_{\rm imp}$ per site and spin'),
            ('sigma', NU, r'$\nu/t$', r'$\mathrm{Im}\,\Sigma_{11}(\mu+i\nu)/t$'))):
        fig, axes = plt.subplots(1, 2, sharey=(observable == 'dos'), figsize=(8.5, 3.7), layout='constrained')
        for ax, u in zip(axes, (2, 6)):
            for (case_u, sites, bath, _), case in results.items():
                if case_u == u:
                    style, color = ('-', '#265f88') if sites == 1 else ('--', '#af4b28')
                    ax.plot(grid, case[index], style, color=color, lw=1.8, label=f'{sites} + {bath}')
            ax.set(title=f'$U/t={u}$', xlabel=xlabel)
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=0.18)
            if observable == 'dos':
                ax.set(xlim=(-7, 7), ylim=(0, None))
            else:
                ax.set(xlim=(0, 10), ylim=(None, 0))
        axes[0].set_ylabel(ylabel)
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=2,
                   frameon=False, title='Impurity + bath')
        fig.suptitle('Hubbard chain part 2 · CCSD with 30 orbitals')
        fig.savefig(f'{prefix}_{observable}.png', dpi=180)
        plt.close(fig)
        print(f'Figure  {prefix}_{observable}.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=int, choices=(1, 2), default=1,
                        help='1: small-bath solver benchmark (default), 2: large-bath CCSD spectra')
    parser.add_argument('--nimp', choices=(1, 2), type=int, help='run one embedding')
    parser.add_argument('--solvers', nargs='+', choices=SOLVER_LABELS,
                        help='Part 1 impurity solvers (default: cc fci). Part 2 uses cc.')
    args = parser.parse_args()
    if args.part == 1:
        print(part1.__doc__, flush=True)
        part1(args.solvers or ('cc', 'fci'), args.nimp)
    elif args.solvers is None or args.solvers == ['cc']:
        print(part2.__doc__, flush=True)
        part2(args.nimp)
    else:
        parser.error('Part 2 uses CCSD. Use --part 1 to select FCI or DMRG.')
