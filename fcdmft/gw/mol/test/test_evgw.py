from pyscf import gto, dft
from fcdmft.gw.mol.evgw import EVGW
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

# evGW
def test_incore(mf):
    gw = EVGW(mf)
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.44302542) < 1e-4
    assert abs(gw.mo_energy[5] - 0.1681912) < 1e-4

# evGW outcore
def test_outcore(mf):
    gw = EVGW(mf)
    gw.outcore = True
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.44302542) < 1e-4
    assert abs(gw.mo_energy[5] - 0.1681912) < 1e-4

# evGW frozen core
def test_frozen(mf):
    gw = EVGW(mf)
    gw.frozen = 1
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.44322502) < 1e-4
    assert abs(gw.mo_energy[5] - 0.16812461) < 1e-4

# evGW0
def test_evgw0(mf):
    gw = EVGW(mf)
    gw.W0 = True
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.43324833) < 1e-4
    assert abs(gw.mo_energy[5] - 0.16626621) < 1e-4

# generate Green's function on real axis and print density of states
def test_gf_dos(mf):
    gw = EVGW(mf)
    gw.kernel()
    omega = np.linspace(-0.5, 0.5, 101)
    gf, gf0, _ = gw.make_gf(omega=omega, eta=0.01, mode='dyson')
    print('\nDOS: KS, GW')
    for iw in range(len(omega)):
        print(omega[iw], -np.trace(gf0[:, :, iw].imag) / np.pi, -np.trace(gf[:, :, iw].imag) / np.pi)
