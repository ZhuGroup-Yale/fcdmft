from pyscf import gto, dft
from fcdmft.gw.mol.uqsgw_exact import UQSGWExact
import pytest
import numpy as np

@pytest.fixture
def mf():
    mol = gto.Mole()
    mol.verbose = 5
    mol.atom = [[8, (0.0, 0.0, 0.0)], [1, (0.0, -0.7571, 0.5861)], [1, (0.0, 0.7571, 0.5861)]]
    mol.basis = 'def2-svp'
    mol.charge = 1
    mol.spin = 1
    mol.build()

    mf = dft.UKS(mol)
    mf.xc = 'pbe0'
    mf.kernel()
    return mf

def test_uqsgw_exact(mf):
    gw = UQSGWExact(mf)
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.06508525) < 1e-4
    assert abs(gw.mo_energy[0][5] - -0.15976937) < 1e-4
    assert abs(gw.mo_energy[1][3] - -1.02365107) < 1e-4
    assert abs(gw.mo_energy[1][4] - -0.42253155) < 1e-4

    # Galitskii-Migdal total energy
    # numerically not stable because it's highly sensitive to final quasiparticle energy and orbital
    e_tot, e_hf, e_c = gw.energy_tot()

    # density matrix
    dm = gw.make_rdm1()

    # generate Green's function on real axis and print density of states
    omega = np.linspace(-0.5, 0.5, 101)
    gf, gf0, _ = gw.make_gf(omega=omega, eta=0.01)
    print('\nalpha DOS: KS, GW')
    for iw in range(len(omega)):
        print(omega[iw], -np.trace(gf0[0, :, :, iw].imag) / np.pi, -np.trace(gf[0, :, :, iw].imag) / np.pi)

    print('passed tests!')
