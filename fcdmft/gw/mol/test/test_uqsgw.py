import numpy as np
from pyscf import dft, gto
from fcdmft.gw.mol.uqsgw import UQSGW
import pytest
import os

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

def test_basic(mf):
    gw = UQSGW(mf)
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.06510471) < 1e-4
    assert abs(gw.mo_energy[0][5] - -0.15976838) < 1e-4
    assert abs(gw.mo_energy[1][3] - -1.02368349) < 1e-4
    assert abs(gw.mo_energy[1][4] - -0.42241723) < 1e-4

    # An example for using chkfile
def test_chkfile(mf):
    gw = UQSGW(mf)
    # set chkfile for saving qsgw results
    gw.chkfile = 'h2o_qsgw.chk'
    gw.max_cycle = 5
    gw.kernel()

    gw = UQSGW(mf)
    # load qsgw chkfile
    gw.load_chkfile = True
    gw.chkfile = 'h2o_qsgw.chk'
    gw.kernel()
    os.remove('h2o_qsgw.chk')
    assert abs(gw.mo_energy[0][4] - -1.06510471) < 1e-4
    assert abs(gw.mo_energy[0][5] - -0.15976838) < 1e-4
    assert abs(gw.mo_energy[1][3] - -1.02368349) < 1e-4
    assert abs(gw.mo_energy[1][4] - -0.42241723) < 1e-4

    # generate Green's function on real axis and print density of states
def test_make_gf_dos(mf):
    gw = UQSGW(mf)
    gw.kernel()
    omega = np.linspace(-0.5, 0.5, 101)
    gf, gf0, _ = gw.make_gf(omega=omega, eta=0.01, mode='dyson')
    print('\nalpha DOS: KS, GW')
    for iw in range(len(omega)):
        print(omega[iw], -np.trace(gf0[0, :, :, iw].imag) / np.pi, -np.trace(gf[0, :, :, iw].imag) / np.pi)

