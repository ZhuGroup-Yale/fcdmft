from pyscf import dft, gto
from fcdmft.gw.mol.ugw_cd import UGWCD
import pytest

@pytest.fixture
def mf():
    mol = gto.Mole()
    mol.verbose = 5
    mol.atom = [[8, (0.0, 0.0, 0.0)], [1, (0.0, -0.7571, 0.5861)], [1, (0.0, 0.7571, 0.5861)]]
    mol.charge = 1
    mol.spin = 1
    mol.basis = 'def2-svp'
    mol.build()

    mf = dft.UKS(mol)
    mf.xc = 'pbe0'
    mf.kernel()
    return mf

def test_ugwcd(mf):
    ugw = UGWCD(mf)
    ugw.orbs = range(0, 8)
    ugw.kernel()
    assert abs(ugw.mo_energy[0][0] - -20.32245841) < 1e-5
    assert abs(ugw.mo_energy[1][0] - -20.28545214) < 1e-5
    print('passed tests!')
