from pyscf import gto, dft
from fcdmft.gw.mol.uevgw_exact import UEVGWExact
import pytest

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
def test_uevgw_exact(mf):
    gw = UEVGWExact(mf)
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.04866247) < 1e-4
    assert abs(gw.mo_energy[0][5] - -0.15108235) < 1e-4
    assert abs(gw.mo_energy[1][3] - -1.00823012) < 1e-4
    assert abs(gw.mo_energy[1][4] - -0.40657385) < 1e-4

# evGW0
def test_uevgw0_exact(mf):
    gw = UEVGWExact(mf)
    gw.W0 = True
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.03700493) < 1e-4
    assert abs(gw.mo_energy[0][5] - -0.15367477) < 1e-4
    assert abs(gw.mo_energy[1][3] - -0.99996820) < 1e-4
    assert abs(gw.mo_energy[1][4] - -0.41598473) < 1e-4
