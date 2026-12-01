"""Periodic H-chain GW+DMFT workshop. Run all three parts or select one with --part."""

import argparse
from contextlib import chdir, contextmanager
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import lib
from pyscf.data.nist import HARTREE2EV
from pyscf.pbc import cc, df, dft, gto, scf
from pyscf.pbc.cc.eom_kccsd_rhf import EOMEA, EOMIP

from fcdmft.dmft.gwdmft import DMFT
from fcdmft.gw.pbc.krgw_ac import KRGWAC, get_ef

from hchain_analysis import branch_spectra, minimum_gap, save_comparison, show_dos


# Saved periodic EOM-CCSD IP and EA (eV) for 1.2/1.3 Å on the 12-point mesh at |kz| = 1/2.
WEAK_CHAIN_EOM = minimum_gap([7.0022949147], [2.5263075079], [0.5])


@contextmanager
def timed_step(timings, name):
    print(f'  {name} ...', flush=True)
    start = perf_counter()
    yield
    timings[name] = perf_counter() - start


def chain_integrals(short_bond=1.0):
    """Build the dimerized chain and the k-point pair integrals needed for GW."""
    atoms = [('H', (5., 5., 0.75)), ('H', (5., 5., 0.75 + short_bond))]
    cell = gto.Cell(atom=atoms, a=np.diag([10., 10., 2.5]),
                    unit='angstrom', basis='gth-dzvp', pseudo='gth-hf-rev',
                    precision=1e-8, max_memory=3000, verbose=2).build()
    kpts = cell.make_kpts([1, 1, 12], wrap_around=True)
    rsdf = df.RSDF(cell, kpts)
    rsdf.auxbasis = df.aug_etb(cell, beta=2.0)
    rsdf.build(j_only=False)
    return rsdf


def mean_field(name, rsdf):
    if name == 'PBE':
        kmf = dft.KRKS(rsdf.cell, rsdf.kpts, xc='PBE', exxdiv=None)
    else:
        kmf = scf.KRHF(rsdf.cell, rsdf.kpts, exxdiv=None)
    kmf.set(with_df=rsdf, conv_tol=1e-9).run()
    if not kmf.converged:
        raise RuntimeError(f'Periodic {name} did not converge')
    return kmf


def band_edge_eom(hf, edge_k):
    """Compute the lowest periodic IP and EA at the selected momentum."""
    kcc = cc.KRCCSD(hf).set(keep_exxdiv=True, conv_tol=1e-9, conv_tol_normt=1e-7)
    eris = kcc.ao2mo()
    kcc.kernel(eris=eris)
    if not kcc.converged:
        raise RuntimeError('Periodic CCSD did not converge')
    ip = EOMIP(kcc).set(conv_tol=1e-9, verbose=1)
    ea = EOMEA(kcc).set(conv_tol=1e-9, verbose=1)
    ip_roots, _ = ip.kernel(kptlist=[edge_k], nroots=1, eris=eris)
    ea_roots, _ = ea.kernel(kptlist=[edge_k], nroots=1, eris=eris)
    if not (np.all(ip.converged) and np.all(ea.converged)):
        raise RuntimeError('A band-edge EOM root did not converge')
    kz = hf.cell.get_scaled_kpts(hf.kpts)[:, 2]
    # PySCF returns E(N+1) − E(N) for the addition root, which equals −EA.
    return minimum_gap(ip_roots[:, 0] * HARTREE2EV, -ea_roots[:, 0] * HARTREE2EV, kz[[edge_k]])


def run(parts):
    if lib.num_threads() != 1:
        lib.num_threads(1)
    energy_eV = np.linspace(-12., 12., 121)
    eta_eV = 0.4
    hf = eom = None
    embeddings = {}
    integrals = {}

    for part in parts:
        start = perf_counter()
        timings = {}
        name = {1: 'PBE', 2: 'HF', 3: 'PBE'}[part]
        short_bond = 1.2 if part == 3 else 1.0
        if short_bond not in integrals:
            with timed_step(timings, 'Density-fitting integrals'):
                integrals[short_bond] = chain_integrals(short_bond)
        rsdf = integrals[short_bond]
        kz = rsdf.cell.get_scaled_kpts(rsdf.kpts)[:, 2]
        edge_k = np.flatnonzero(np.isclose(np.abs(kz), 0.5)).item()
        method = f'GW@{name}+DMFT'
        folder = Path(f'hchain_part{part}')
        folder.mkdir(exist_ok=True)
        print(f'Part {part}: {short_bond:.1f}/{2.5-short_bond:.1f} Å · {name} → GW@{name} → {method}', flush=True)

        # Steps 1 and 2. Each starting point has its own GW and DMFT files.
        with chdir(folder):
            if name == 'HF' and hf is not None:
                kmf = hf
            else:
                with timed_step(timings, name):
                    kmf = mean_field(name, rsdf)
            if name == 'HF':
                hf = kmf
            with timed_step(timings, f'GW@{name}'):
                gw = KRGWAC(kmf).set(fullsigma=True, fc=False).run()

            # Steps 3 and 4. Allocate two bath orbitals per energy bin for the two valence IAOs.
            dmft = DMFT(kmf, kgw=gw).set(
                minao={'H': 'gth-szv'}, ncore=0, nval=2, disc_type='direct', nbath=8,
                nb_per_e=2, wl=-0.5, wh=1., delta=0.1, solver_type='cc',
                gmres_tol=1e-4, conv_tol=1e-3, verbose=2)
            with timed_step(timings, 'Embedding Hamiltonian'):
                dmft.set_ham()
            with timed_step(timings, 'DMFT self-consistency'):
                dmft.kernel()
            if not dmft.converged:
                raise RuntimeError(f'{method} did not converge in {dmft.cycles} cycles')

            # Step 5. Parts I and II share the HF midgap. Part III uses its own PBE midgap.
            if part != 3 and hf is None:
                with timed_step(timings, 'HF'):
                    hf = mean_field('HF', rsdf)
            reference = 'PBE' if part == 3 else 'HF'
            ref_mf = kmf if part == 3 else hf
            midgap_eV = get_ef(ref_mf, ref_mf.mo_energy) * HARTREE2EV
            omega = (energy_eV + midgap_eV) / HARTREE2EV
            mor_freqs = np.linspace(omega[0], omega[-1], 12)
            with timed_step(timings, 'Lattice DOS'):
                dos, gw_dos = dmft.get_ldos_latt(omega, eta_eV / HARTREE2EV, mor_freqs=mor_freqs)
            curves, gaps = branch_spectra(name, kmf, dos, gw_dos, energy_eV, midgap_eV,
                                          eta_eV, k_indices=[edge_k])
            if part != 3 and eom is None:
                with timed_step(timings, 'Periodic EOM-CCSD'):
                    eom = band_edge_eom(hf, edge_k)

        show_dos(energy_eV, curves, f'{name} starting point', folder / 'dos.png', reference=reference, display=False)
        table = save_comparison(folder, energy_eV, curves, gaps, WEAK_CHAIN_EOM if part == 3 else eom,
                                eom_source='supplied' if part == 3 else 'live', reference=reference)
        elapsed = perf_counter() - start
        summary = dict(method=method, mu_Ha=float(dmft.mu),
                       cycles=dmft.cycles, hyb_residual_Ha=float(dmft.hyb_residual),
                       stage_times_s=timings, total_with_analysis_s=elapsed)
        summary[f'{reference.lower()}_midgap_eV'] = float(midgap_eV)
        (folder / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(f'{dmft.cycles} DMFT cycles, |Δhyb| = {dmft.hyb_residual:.2e} Ha')
        print(f'IP, EA and gap at kz = 1/2 (eV)\n{table}')
        print(f'Part {part} finished in {elapsed:.1f} s. Results in {folder.resolve()}', flush=True)
        if part != 3:
            embeddings[method] = curves[method]
            hf_midgap_eV = midgap_eV

    if len(embeddings) == 2:
        edges = -np.array([eom['IP_eV'], eom['EA_eV']]) - hf_midgap_eV
        show_dos(energy_eV, embeddings, 'GW+DMFT from the two starting points',
                 Path('hchain_part2/embedding-dos.png'), eom_edges_eV=edges, display=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=int, choices=(1, 2, 3),
                        help='1: PBE, 2: HF, 3: PBE for the 1.2/1.3 Å chain (default: run all three)')
    part = parser.parse_args().part
    run((1, 2, 3) if part is None else (part,))
