"""Plot the SIAM solver, bath-size, and Kondo-peak comparisons."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks

from siam import D

REFERENCE_DIR = Path(__file__).resolve().parent / 'reference'
DMRG_REFERENCE = REFERENCE_DIR / 'dmrg_39bath.csv'


def read_spectra(path):
    return np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf-8')


def plot_pair(ax, cc, ref, field, label):
    scale = D if field == 'A' else 1 / D
    ax.plot(cc['omega']/D, scale*cc[field], color='#08783e', lw=1.6, label='CCSD')
    ax.plot(ref['omega']/D, scale*ref[field], '--', color='0.35', lw=1.3, label=label,
            marker='o' if label == 'DMRG' else None, ms=3, mfc='white')


def format_spectrum_figure(fig, axes):
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.2)
        ax.ticklabel_format(axis='x', scilimits=(-3, 3), useMathText=True)
    fig.supxlabel(r'Frequency $(\omega-\mu)/D$')


def save_figure(fig, axes, filename):
    format_spectrum_figure(fig, axes)
    fig.savefig(filename, dpi=160, facecolor='white')
    plt.close(fig)
    print(f'Figure  {filename}')
    return fig


def plot_part1(direct):
    interactions = np.unique(direct['U'])
    fig, axes = plt.subplots(1, len(interactions), figsize=(9, 3.5), sharex=True,
                             sharey=True, squeeze=False, layout='constrained')
    fig.suptitle('Impurity DOS with 9 direct bath orbitals')
    for ax, U in zip(axes.flat, interactions):
        case = direct[direct['U'] == U]
        hf = case[case['solver'] == 'scf']
        cc, fci = case[case['solver'] == 'cc'], case[case['solver'] == 'fci']
        difference = cc['A'] - fci['A']
        error = trapezoid(abs(difference), cc['omega']) / trapezoid(fci['A'], fci['omega'])
        print(f'U/D={U/D:g}  integrated |CCSD − FCI| / FCI spectral weight = {error:.2%}')
        ax.set_title(f'$U/D={U/D:g}$')
        ax.fill_between(fci['omega']/D, 0, D*fci['A'], color='gray', alpha=0.7, label='FCI')
        if hf.size:
            ax.plot(hf['omega']/D, D*hf['A'], 'k:', lw=1.6, label='Restricted HF')
        ax.plot(cc['omega']/D, D*cc['A'], color='#08783e', lw=1.6, label='CCSD')
        ax.set_ylim(bottom=0)
        ax.set_xlim(fci['omega'][0]/D, fci['omega'][-1]/D)
        ax.locator_params(axis='x', nbins=5)
    axes[0, -1].legend(loc='upper right', frameon=False, fontsize=8, handlelength=1.5)
    axes[0, 0].set_ylabel('DOS')
    save_figure(fig, axes, 'aim_scan.png')


def plot_part2(direct, filename='aim_bath_size.png'):
    """Overlay the direct-bath spectra and resolve their innermost peaks."""
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2), sharey=True, layout='constrained')
    fig.suptitle(r'CCSD with direct bath orbitals at $U/D=0.2$')
    for ax in axes:
        ax.set_prop_cycle(color=['#b04c20', '#385a8a', '#753f87', '#007b80'],
                          linestyle=['-', '--', '-.', ':'])
    for nbath in np.unique(direct['nbath']):
        case = direct[direct['nbath'] == nbath]
        omega, a = case['omega']/D, D*case['A']
        peaks, _ = find_peaks(a)
        inner = peaks[omega[peaks] > 0][0]
        center = a[np.argmin(abs(omega))]
        print(f'{nbath:2d} bath  inner peak |omega|/D={omega[inner]:.3f}  '
              f'D A_d(0)={center:.3f}  A_d(0)/A_d(inner peak)={center/a[inner]:.2%}')
        for ax in axes:
            ax.plot(omega, a, lw=1.8, label=str(nbath))
    for ax, title, window in zip(axes, ('Impurity spectrum', 'Near the Fermi level'), (0.30, 0.03)):
        ax.set(title=title, xlim=(-window, window))
        ax.axvline(0, color='0.65', lw=0.8, zorder=0)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel('DOS')
    axes[0].legend(title='Bath orbitals', frameon=False)
    return save_figure(fig, axes, filename)


def kondo_peak(spectrum):
    """Return the Fermi-level height and full width at half height on the sampled grid."""
    omega, a = spectrum['omega'], spectrum['A']
    center = np.argmin(abs(omega))
    half_height = a[center] / 2
    crossings = []
    for wing in (slice(center, None, -1), slice(center, None)):
        w, heights = omega[wing], a[wing]
        i = np.flatnonzero(heights < half_height)[0]
        crossings.append(np.interp(half_height, [heights[i], heights[i-1]], [w[i], w[i-1]]))
    return a[center], crossings[1] - crossings[0]


def plot_part3(logarithmic, dmrg, filename='aim_kondo.png'):
    """Compare the broadened impurity spectra and the width of their central peaks."""
    zoom_windows = {0.1: 0.02, 0.2: 0.004}
    interactions = np.unique(logarithmic['U'])
    fig, axes = plt.subplots(2, len(interactions), figsize=(8.6, 5.4), sharey='row',
                             squeeze=False, layout='constrained')
    fig.suptitle('Kondo peak with 39 logarithmic bath orbitals')
    for col, U in enumerate(interactions):
        cc = logarithmic[logarithmic['U'] == U]
        log_exp = cc['log_exp'][0]
        ref = dmrg[(dmrg['U'] == U) & (dmrg['log_exp'] == log_exp)]
        axes[0, col].set_title(rf'$U/D={U/D:g},\ \Lambda={log_exp:g}$')
        for label, spectrum in (('CCSD', cc), ('DMRG', ref)):
            height, width = kondo_peak(spectrum)
            print(f'U/D={U/D:g}  {label}  D A_d(0)={D*height:.3f}  FWHM/D={width/D:.4g}')
        for row, window in enumerate((0.2, zoom_windows[U/D])):
            ax = axes[row, col]
            plot_pair(ax, cc, ref, 'A', 'DMRG')
            ax.set_xlim(-window, window)
            ax.locator_params(axis='x', nbins=5)
            ax.set_ylim(bottom=0)
    axes[0, 0].legend(frameon=False)
    for ax in axes[:, 0]:
        ax.set_ylabel('DOS')
    return save_figure(fig, axes, filename)


def plot_self_energy(direct, logarithmic, dmrg):
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.2), sharex=True, layout='constrained')
    fig.suptitle(r'Impurity self-energy at $U/D=0.2$')
    for row, (data, reference, label, bath) in enumerate((
            (direct, direct[direct['solver'] == 'fci'], 'FCI', '9 direct'),
            (logarithmic, dmrg, 'DMRG', '39 log'))):
        cc = data[(data['solver'] == 'cc') & (data['U'] == 0.2 * D)]
        ref = reference[reference['U'] == 0.2 * D]
        for col, field in enumerate(('ReSigma', 'ImSigma')):
            ax = axes[row, col]
            plot_pair(ax, cc, ref, field, label)
            ax.set_xlim(-0.2, 0.2)
        axes[row, 0].axhline(0.1, color='0.5', ls=':', lw=1)
        axes[row, 0].set_ylabel(bath + ' bath orbitals')
        axes[row, 0].legend(frameon=False)
    axes[0, 0].set_title(r'Re $\Sigma_d/D$')
    axes[0, 1].set_title(r'Im $\Sigma_d/D$')
    save_figure(fig, axes, 'aim_self_energy.png')


if __name__ == '__main__':
    files = [Path(name) for name in ('aim_9bath.csv', 'aim_bath_size.csv', 'aim_39bath.csv')]
    if not any(path.is_file() for path in files):
        raise SystemExit('Run python aim_workshop.py --part 1, 2 or 3 first, then replot in its output directory.')
    if files[0].is_file():
        direct = read_spectra(files[0])
        plot_part1(direct)
    if files[1].is_file():
        plot_part2(read_spectra(files[1]))
    if files[2].is_file():
        logarithmic, dmrg = read_spectra(files[2]), read_spectra(DMRG_REFERENCE)
        plot_part3(logarithmic, dmrg)
        if files[0].is_file():
            plot_self_energy(direct, logarithmic, dmrg)
