from pyscf import gto, dft, scf
from fcdmft.gw.mol.qsgw_exact import QSGWExact
import pytest
import numpy as np

@pytest.fixture
def mf():
    mol = gto.Mole()
    mol.verbose = 5
    mol.atom = [[8, (0.0, 0.0, 0.0)], [1, (0.0, -0.7571, 0.5861)], [1, (0.0, 0.7571, 0.5861)]]
    mol.basis = 'def2-svp'
    mol.build()

    mf = dft.RKS(mol)
    mf.xc = 'pbe0'
    mf.kernel()
    return mf

def test_qsgw_exact(mf):
    gw = QSGWExact(mf)
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.45766166) < 1e-4
    assert abs(gw.mo_energy[5] - 0.16255341) < 1e-4

    # Galitskii-Migdal total energy
    # numerically not stable because it's highly sensitive to final quasiparticle energy and orbital
    e_tot, e_hf, e_c = gw.energy_tot()

    # density matrix
    dm = gw.make_rdm1()

    # generate Green's function on real axis and print density of states
    omega = np.linspace(-0.5, 0.5, 101)
    gf, gf0, _ = gw.make_gf(omega=omega, eta=0.01)
    print('\nDOS: KS, GW')
    for iw in range(len(omega)):
        print(omega[iw], -np.trace(gf0[:, :, iw].imag) / np.pi, -np.trace(gf[:, :, iw].imag) / np.pi)

    print('passed tests!')
