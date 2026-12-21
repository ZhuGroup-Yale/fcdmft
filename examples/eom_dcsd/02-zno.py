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

from pathlib import Path
import numpy as np
from mpi4py import MPI
from pyscf.pbc import gto, scf
from fcdmft.ibdet import build_embedding
from fcdmft.eom_dcsd.greens import impurity_sigma
from fcdmft.utils.spectrum import find_all_peaks

basis = Path(__file__).resolve().parent / 'basis'
cell = gto.Cell()
cell.a = [[0, 2.29, 2.29], [2.29, 0, 2.29], [2.29, 2.29, 0]]
cell.atom = 'Zn 0 0 0; O 1.145 1.145 1.145'
cell.unit = 'Angstrom'
cell.basis = {'Zn': 'cc-pVDZ-PP', 'O': str(basis / 'ccpvdz-lc.dat')}
cell.ecp = {'Zn': 'cc-pVDZ-PP'}
cell.pseudo = {'O': 'gth-hf-rev'}
cell.precision = 1e-14
cell.max_memory = 350000
cell.build()

kpts = cell.make_kpts([5, 5, 5])
kmf = scf.KRHF(cell, kpts, exxdiv=None).rs_density_fit()
kmf.with_df.auxbasis = {'Zn': str(basis / 'cc-pwcvdz-pp-rifit.dat'),
                         'O': str(basis / 'ccpvdz-lc-fit-normal.dat')}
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

minao = {'Zn': str(basis / 'cc-pvdz-pp-minao.dat'), 'O': 'gth-szv'}
embedding = build_embedding(kmf, minao, nocc=65, nvir=195)
omega = np.linspace(0.25, 0.55, 151)
eta = 0.2 / 27.211386
sigma = impurity_sigma(embedding.mf, omega, eta, ip_samples=np.linspace(0.25, 0.45, 11),
                       ea_samples=np.linspace(0.40, 0.55, 11))
dos = embedding.density_of_states(omega, eta, sigma)
if comm.rank == 0:
    np.savez('zno_dos.npz', energy_eV=omega*27.211386, dos_k=dos)
    peaks = find_all_peaks(omega * 27.211386, dos[0])
    print('Gamma gap (eV):', min(peaks[peaks > 11.5]) - max(peaks[peaks < 11.5]))
