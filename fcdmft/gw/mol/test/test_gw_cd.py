import numpy as np
from pyscf import dft, gto
import h5py
import os
from fcdmft.gw.mol.gw_cd import GWCD

import pytest

@pytest.fixture
def test_mol():
    mol = gto.Mole()
    mol.verbose = 5
    mol.atom = [[8, (0.0, 0.0, 0.0)], [1, (0.0, -0.7571, 0.5861)], [1, (0.0, 0.7571, 0.5861)]]
    mol.basis = 'def2-svp'
    mol.build()
    return mol

@pytest.fixture
def test_mf(test_mol):
    mf = dft.RKS(test_mol)
    mf.xc = 'pbe'
    mf.kernel()
    return mf

def test_gwcd_basic(test_mf):
    gw = GWCD(test_mf)
    nocc = gw.nocc
    gw.orbs = range(0, nocc + 3)
    gw.kernel()
    assert abs(gw.mo_energy[nocc-1] - -0.41284735) < 1e-5
    assert abs(gw.mo_energy[nocc] - 0.16574524) < 1e-5
    assert abs(gw.mo_energy[0] - -19.53387986) < 1e-5

def test_gwcd_chkfile(test_mf):
    gw = GWCD(test_mf, chkfile="gwcd_test_test_test.chk")
    nocc = gw.nocc
    gw.orbs = range(0, nocc + 3)
    gw.kernel()

    with h5py.File("gwcd_test_test_test.chk", 'r') as f:
        g = f['gwcd']
        chk_mo_energy = g['mo_energy'][()]
        chk_conv_inds = g['conv_inds'][()]
    os.remove("gwcd_test_test_test.chk")
    assert (abs(chk_mo_energy[nocc-1]--0.41284735)<1e-5)
    assert (abs(chk_mo_energy[nocc]-0.16574524)<1e-5)
    assert (abs(chk_mo_energy[0]--19.53387986)<1e-5)
    assert np.all(chk_conv_inds[:nocc+3]==1)