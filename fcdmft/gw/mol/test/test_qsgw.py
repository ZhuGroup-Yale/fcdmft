import numpy as np
from pyscf import dft, gto
from fcdmft.gw.mol.qsgw import QSGW
import pytest
import os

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

def test_basic(mf):
    gw = QSGW(mf)
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.45770292) < 1e-4
    assert abs(gw.mo_energy[5] - 0.16254796) < 1e-4

    # use fewer points in integration
def test_smaller_nw(mf):
    gw = QSGW(mf)
    gw.nw2 = 30
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.45770292) < 1e-4
    assert abs(gw.mo_energy[5] - 0.16254796) < 1e-4

    # outcore, low-memory mode
def test_outcore(mf):
    gw = QSGW(mf)
    gw.outcore = True
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.45770292) < 1e-4
    assert abs(gw.mo_energy[5] - 0.16254796) < 1e-4

    # An example for using chkfile
def test_chkfile(mf):
    gw = QSGW(mf)
    # set chkfile for saving qsgw results
    gw.chkfile = 'h2o_qsgw.chk'
    gw.max_cycle = 5
    gw.kernel()

    gw = QSGW(mf)
    # load qsgw chkfile
    gw.load_chkfile = True
    gw.chkfile = 'h2o_qsgw.chk'
    gw.kernel()
    os.remove('h2o_qsgw.chk')
    assert abs(gw.mo_energy[4] - -0.45770292) < 1e-4
    assert abs(gw.mo_energy[5] - 0.16254796) < 1e-4

    # make density matrix and density of states
def test_dm_dos(mf):
    gw = QSGW(mf)
    gw.rdm = True
    gw.kernel()
    dm = gw.make_rdm1(ao_repr=False)
    print('QSGW density matrix in MO\n', dm)
    omega = np.linspace(-0.5, 0.5, 101)
    gf, gf0, sigma = gw.make_gf(omega=omega, eta=0.01)
    print('\nDOS: KS, GW')
    for iw in range(len(omega)):
        print(omega[iw], -np.trace(gf0[:, :, iw].imag) / np.pi, -np.trace(gf[:, :, iw].imag) / np.pi)

