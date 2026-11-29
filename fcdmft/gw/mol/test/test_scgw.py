from pyscf import gto, dft
from fcdmft.gw.mol.scgw import SCGW
import pytest

@pytest.fixture
def mf():
    mol = gto.Mole()
    mol.verbose = 5
    mol.atom = [[8, (0.0, 0.0, 0.0)], [1, (0.0, -0.7571, 0.5861)], [1, (0.0, 0.7571, 0.5861)]]
    mol.basis = 'def2-svp'
    mol.build()

    mf = dft.RKS(mol)
    mf.xc = 'pbe'
    mf.kernel()
    return mf

def test_basic(mf):
    gw = SCGW(mf)
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.44602409) < 1e-4
    # assert abs(gw.mo_energy[5] - 0.15313415) < 1e-4

    # Galitskii-Migdal total energy
    e_tot, e_hf, e_c = gw.energy_tot()
    assert abs(e_c - -0.41049904) < 1.0e-7

