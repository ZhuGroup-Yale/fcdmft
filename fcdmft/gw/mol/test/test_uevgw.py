from pyscf import gto, dft, scf
from fcdmft.gw.mol.uevgw import UEVGW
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

# evGW
def test_uevgw(mf):
    gw = UEVGW(mf)
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.04870918) < 1e-4
    assert abs(gw.mo_energy[0][5] - -0.15114275) < 1e-4
    assert abs(gw.mo_energy[1][3] - -1.00827479) < 1e-4
    assert abs(gw.mo_energy[1][4] - -0.40647955) < 1e-4

# evGW frozen core
def test_frozen(mf):
    gw = UEVGW(mf)
    gw.frozen = 1
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.04885844) < 1e-4
    assert abs(gw.mo_energy[0][5] - -0.15120952) < 1e-4
    assert abs(gw.mo_energy[1][3] - -1.00839501) < 1e-4
    assert abs(gw.mo_energy[1][4] - -0.40659242) < 1e-4

# evGW0
def test_uevgw0(mf):
    gw = UEVGW(mf)
    gw.W0 = True
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.03698593) < 1e-4
    assert abs(gw.mo_energy[0][5] - -0.15367663) < 1e-4
    assert abs(gw.mo_energy[1][3] - -0.99999623) < 1e-4
    assert abs(gw.mo_energy[1][4] - -0.41602081) < 1e-4

# generate Green's function on real axis and print density of states
def test_gf_dos(mf):
    gw = UEVGW(mf)
    gw.kernel()
    omega = np.linspace(-0.5, 0.5, 101)
    gf, gf0, _ = gw.make_gf(omega=omega, eta=0.01, mode='dyson')
    print('\nalpha DOS: KS, GW')
    for iw in range(len(omega)):
        print(omega[iw], -np.trace(gf0[0, :, :, iw].imag) / np.pi, -np.trace(gf[0, :, :, iw].imag) / np.pi)
