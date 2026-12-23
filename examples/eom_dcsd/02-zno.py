#!/usr/bin/env python
#
# Author: Jiachen Li (ibDET)
#         Chaoqun Zhang (EOM-DCSD)
#         Tianyu Zhu
#

"""EOM-DCSD-X spectrum of zinc-blende ZnO with periodic ibDET.

Embed 65 occupied and 195 virtual orbitals on a 5 x 5 x 5 KRHF mesh,
compute the k-resolved density of states, and fit the gap at Gamma.
"""

import argparse
from pathlib import Path
import numpy as np
from mpi4py import MPI
from pyscf.pbc import gto, scf
from fcdmft.ibdet import make_embedding
from fcdmft.solver.dcsd.greens import impurity_sigma
from fcdmft.utils.spectrum import find_all_peaks

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--quick', action='store_true',
                    help='Run a 2 x 1 x 1 ZnO check at two frequencies and print the Gamma DOS.')
quick = parser.parse_args().quick

if quick:
    kmesh, nocc, nvir = [2, 1, 1], 18, 49
    omega = np.array([0.33, 0.48])
    eta = 0.05
    ip_samples, ea_samples = omega[:1], omega[1:]
else:
    kmesh, nocc, nvir = [5, 5, 5], 65, 195
    omega = np.linspace(0.25, 0.55, 151)
    eta = 0.2 / 27.211386
    ip_samples = np.linspace(0.25, 0.45, 11)
    ea_samples = np.linspace(0.40, 0.55, 11)

cell = gto.Cell()
cell.a = [[0, 2.29, 2.29], [2.29, 0, 2.29], [2.29, 2.29, 0]]
cell.atom = 'Zn 0 0 0; O 1.145 1.145 1.145'
cell.unit = 'Angstrom'
cell.basis = {'Zn': 'cc-pVDZ-PP', 'O': 'gth-cc-dzvp'}
cell.ecp = {'Zn': 'cc-pVDZ-PP'}
cell.pseudo = {'O': 'gth-hf-rev'}
cell.precision = 1e-14
cell.max_memory = 8000 if quick else 350000
cell.build()

kpts = cell.make_kpts(kmesh)
kmf = scf.KRHF(cell, kpts, exxdiv=None).rs_density_fit()
# Write density-fitting integrals once, then open them read-only on all ranks.
cderi = 'zno_cderi.h5'
comm = MPI.COMM_WORLD
state = error = None
if comm.rank == 0:
    try:
        if Path(cderi).exists():
            raise FileExistsError('Choose a fresh work directory for the ZnO example')
        kmf.with_df._cderi_to_save = cderi
        kmf.with_df.build()
        kmf.with_df._cderi = cderi
        kmf.chkfile = None
        kmf.conv_tol = 1e-10
        kmf.kernel()
        if not kmf.converged:
            raise RuntimeError('Periodic RHF did not converge')
        state = (kmf.mo_coeff, kmf.mo_energy, kmf.mo_occ, kmf.e_tot)
    except Exception as exc:
        error = str(exc)
error = comm.bcast(error)
if error is not None:
    raise RuntimeError(error)
kmf.mo_coeff, kmf.mo_energy, kmf.mo_occ, kmf.e_tot = comm.bcast(state)
kmf.converged = True
kmf.with_df._cderi = cderi

minao = {'Zn': 'cc-pVDZ-PP@2s2p1d', 'O': 'gth-szv'}
embedding = make_embedding(kmf, minao, nocc=nocc, nvir=nvir)
sigma = impurity_sigma(embedding.mf, omega, eta, ip_samples=ip_samples, ea_samples=ea_samples)
dos = embedding.get_dos_k(omega, eta, sigma)
if comm.rank == 0:
    np.savez('zno_dos.npz', energy_eV=omega*27.211386, dos_k=dos)
    if quick:
        print('Gamma DOS (states per hartree):', dos[0])
    else:
        peaks = find_all_peaks(omega * 27.211386, dos[0])
        print('Gamma gap (eV):', min(peaks[peaks > 11.5]) - max(peaks[peaks < 11.5]))
