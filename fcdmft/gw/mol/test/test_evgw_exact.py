from pyscf import gto, dft
from fcdmft.gw.mol.evgw_exact import EVGWExact
import pytest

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
def test_evgwexact(mf):
    gw = EVGWExact(mf)
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.44293498) < 1e-4
    assert abs(gw.mo_energy[5] - 0.16822268) < 1e-4

# evGW0
def test_evgw0(mf):
    gw = EVGWExact(mf)
    gw.W0 = True
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.43324186) < 1e-4
    assert abs(gw.mo_energy[5] - 0.16626025) < 1e-4
