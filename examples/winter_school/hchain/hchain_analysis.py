"""Lattice filling, DOS plots and band edges for the periodic H-chain workshop."""

import csv

import h5py
import matplotlib.pyplot as plt
import numpy as np
from pyscf import lib
from pyscf.data.nist import HARTREE2EV
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from fcdmft.ac.grids import _get_scaled_legendre_roots
from fcdmft.dmft.dmft_solver import get_gf_k
from fcdmft.gw.pbc.krgw_ac import get_g0_k

def lattice_electron_count(dmft, nfreq=24):
    """Count both spins per cell from the restricted lattice Green's function at zero temperature."""
    nu, weights = _get_scaled_legendre_roots(nfreq, x0=1.0)
    z = dmft.mu + 1j * nu
    # Tighten only this imaginary-axis solve to resolve small deviations from two electrons.
    with lib.temporary_env(dmft, gmres_tol=1e-9):
        sigma_imp = dmft.get_sigma_imp(z, 0.)[:, :dmft.nao, :dmft.nao, :]
    # Replace the local GW contribution with the impurity self-energy, as in the lattice DOS.
    correction = sigma_imp - dmft.JK_00[..., None] - dmft.get_gw_sigma(z, 0.)
    sigma_k = dmft.get_kgw_sigma(z, 0.) + correction[:, None]
    gf_k = get_gf_k(dmft.hcore_lo_k + dmft.JK_hf_lo_k, sigma_k, z, 0.)
    trace = np.trace(gf_k[0], axis1=1, axis2=2).mean(axis=0)
    # Each spatial orbital contributes 1/2 per spin plus the positive imaginary-axis integral.
    return dmft.nao + (2 / np.pi) * np.dot(weights, trace.real)


def branch_spectra(name, kmf, embedded, baseline, energy_eV, midgap_eV, eta_eV,
                   dos_file='dmft_dos.h5', gw=True, *, k_indices=slice(None)):
    """Collect this run's mean-field, baseline and embedded DOS and band edges."""
    w = midgap_eV + energy_eV
    kz = kmf.cell.get_scaled_kpts(kmf.kpts)[:, 2]
    energies = np.asarray(kmf.mo_energy) * HARTREE2EV
    occ = np.asarray(kmf.mo_occ) > 0
    ip = -np.where(occ, energies, -np.inf).max(axis=1)
    ea = -np.where(~occ, energies, np.inf).min(axis=1)
    gaps = {name: minimum_gap(ip[k_indices], ea[k_indices], kz[k_indices])}
    curves = {}
    parent = name
    if gw:
        # Trace over orbitals and average over k to get the DOS per cell and spin.
        gf0 = get_g0_k(w / HARTREE2EV, kmf.mo_energy, eta_eV / HARTREE2EV)
        curves[name] = -np.trace(gf0.imag, axis1=1, axis2=2).mean(axis=0) / (np.pi * HARTREE2EV)
        parent = 'GW@' + name
        gaps[parent] = spectral_gap('dos_gw_k', w, midgap_eV, kz, eta_eV, dos_file, k_indices=k_indices)
    curves[parent] = baseline[0] / HARTREE2EV
    method = parent + '+DMFT'
    curves[method] = embedded[0] / HARTREE2EV
    gaps[method] = spectral_gap('dos_dmft_k', w, midgap_eV, kz, eta_eV, dos_file, k_indices=k_indices)
    return curves, gaps


def minimum_gap(ip, ea, kz):
    v, c = np.argmin(ip), np.argmax(ea)
    return dict(IP_eV=ip[v], EA_eV=ea[c], gap_eV=ip[v]-ea[c],
                abs_kz_IP_fraction=abs(kz[v]), abs_kz_EA_fraction=abs(kz[c]))


def spectral_gap(dataset, w, mu, kz, eta_eV, dos_file='dmft_dos.h5', *, k_indices=slice(None)):
    """Fit the gap-adjacent DOS peaks on the selected k-points (default: full mesh)."""
    def lorentz(x, center, height, a, b, c):
        return height / (1 + ((x-center)/eta_eV)**2) + a + b*x + c*x**2

    # The periodic driver writes spin-, k- and frequency-resolved DOS in Hartree units.
    with h5py.File(dos_file) as f:
        dos_k = f[dataset][0, k_indices] / HARTREE2EV
    kz = np.asarray(kz)[k_indices]
    edges = []
    for k, y in enumerate(dos_k):
        peaks = find_peaks(y, prominence=0.002)[0]
        below, above = peaks[w[peaks] < mu], peaks[w[peaks] > mu]
        if not (len(below) and len(above)):
            raise ValueError(f'Could not resolve both gap edges at kz={kz[k]:.3f} in {dataset}. '
                             'Inspect the k-resolved DOS and the frequency window.')
        edges.append((below[-1], above[0], y))
    # Fit all k-points tied at the sampled valence maximum or conduction minimum.
    ip = np.full(len(kz), np.inf)
    ea = np.full(len(kz), -np.inf)
    for side, target, result in [(0, max(e[0] for e in edges), ip), (1, min(e[1] for e in edges), ea)]:
        for k, edge in enumerate(edges):
            if edge[side] == target:
                x, y = w - w[target], edge[2]
                mask = abs(x) <= 1.2 + 1e-8
                fit, _ = curve_fit(lorentz, x[mask], y[mask], p0=[0., y[target], 0., 0., 0.],
                                   bounds=([-.31, 0., -np.inf, -np.inf, -np.inf],
                                           [.31, np.inf, np.inf, np.inf, np.inf]))
                result[k] = -(w[target] + fit[0])
    return minimum_gap(ip, ea, kz)


def plot_live_dos(ax, energy_eV, curves, reference='HF', *, eom_edges_eV=()):
    """Draw the DOS within 12 eV of the named mean-field midgap."""
    styles = {'PBE': ('#576775', '--'), 'HF': ('#576775', '--'),
              'GW@PBE': ('#b06c25', '-.'), 'GW@HF': ('#b06c25', '-.'),
              'GW@PBE+DMFT': ('#00766e', '-'), 'GW@HF+DMFT': ('#76468b', '-')}
    for name, y in curves.items():
        color, style = styles[name]
        ax.plot(energy_eV, y, color=color, ls=style, lw=1.8, label=name)
    for i, edge in enumerate(eom_edges_eV):
        ax.axvline(edge, color='#48525b', ls=':', lw=1.3, label='EOM-CCSD edges' if i == 0 else None)
    visible = np.abs(energy_eV) <= 12.
    ymax = max(np.max(np.asarray(y)[visible]) for y in curves.values())
    ax.axvline(0., lw=0.8, color='0.75', zorder=0)
    ax.set(xlabel=f'Energy relative to {reference} midgap (eV)', ylabel='DOS (states/eV/cell/spin)',
           xlim=(-12, 12), xticks=np.arange(-12, 13, 4), ylim=(0, 1.08 * ymax))
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper center', frameon=False, fontsize=9)


def show_dos(energy_eV, curves, title, filename, *, eom_edges_eV=(), display=True, reference='HF'):
    """Save and display a workshop DOS figure relative to the chosen midgap."""
    fig, ax = plt.subplots(figsize=(7.7, 3.6), layout='constrained')
    plot_live_dos(ax, energy_eV, curves, reference, eom_edges_eV=eom_edges_eV)
    ax.set_title(title)
    fig.savefig(filename, dpi=180)
    if display:
        plt.show()
    else:
        plt.close(fig)


def save_comparison(folder, energy_eV, curves, gaps, eom, *, eom_source='supplied', reference='HF'):
    """Write the live DOS and the signed edge errors, and return a notebook table."""
    np.savetxt(folder / 'dos.csv', np.column_stack([energy_eV, *curves.values()]), delimiter=',',
               header=','.join([f'energy_minus_{reference}_midgap_eV', *curves]), comments='')
    fields = ('IP_eV', 'EA_eV', 'gap_eV')
    table = ['| Method | IP | EA | Gap | ΔIP | ΔEA | Δgap |',
             '|:---|---:|---:|---:|---:|---:|---:|']
    with (folder / 'gaps.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method', *fields, 'delta_IP_eV', 'delta_EA_eV', 'delta_gap_eV',
                         'abs_kz_IP_fraction', 'abs_kz_EA_fraction', 'source'])
        for name, row in {**gaps, 'EOM-CCSD': eom}.items():
            values = [row[k] for k in fields]
            errors = [row[k] - eom[k] for k in fields]
            source = eom_source if name == 'EOM-CCSD' else 'live'
            writer.writerow([name, *values, *errors, row['abs_kz_IP_fraction'], row['abs_kz_EA_fraction'], source])
            numbers = [f'{x:.3f}' for x in values] + [f'{x:+.3f}' for x in errors]
            label = name if source == 'live' else 'EOM-CCSD (supplied)'
            table.append('| ' + ' | '.join([label, *numbers]) + ' |')
    return '\n'.join(table)
