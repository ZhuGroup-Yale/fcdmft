import numpy as np
from pyscf import dft, scf, gto
from fcdmft.gw.mol.gw_ac import GWAC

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
    mf.xc = 'pbe0'
    mf.conv_tol = 1e-12  # Resolve the virtual-state GW reference energy.
    mf.kernel()
    return mf

def test_diag_selfen_incore(test_mf):
    gw = GWAC(test_mf)
    gw.orbs=range(4, 6)
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.42657296) < 1e-5
    assert abs(gw.mo_energy[5] - 0.16495549) < 1e-5

def test_full_selfen_incore(test_mf):
    gw = GWAC(test_mf)
    gw.fullsigma = True
    gw.orbs=range(4, 6)
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.42657296) < 1e-5
    assert abs(gw.mo_energy[5] - 0.16495549) < 1e-5

def test_diag_selfen_outcore(test_mf):
    gw = GWAC(test_mf)
    gw.orbs = range(4, 6)
    gw.outcore = True
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.42657296) < 1e-5
    assert abs(gw.mo_energy[5] - 0.16495549) < 1e-5

def test_full_selfen_outcore(test_mf):
    gw = GWAC(test_mf)
    gw.orbs = range(4, 6)
    gw.fullsigma = True
    gw.outcore = True
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.42657296) < 1e-5
    assert abs(gw.mo_energy[5] - 0.16495549) < 1e-5

def test_frozen_core(test_mf):
    gw = GWAC(test_mf)
    gw.orbs = range(4, 6)
    gw.frozen = 1
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.42667346) < 1e-5
    assert abs(gw.mo_energy[5] - 0.16490656) < 1e-5

def test_frozen_list(test_mf):
    gw = GWAC(test_mf)
    gw.orbs = [4, 7]
    gw.frozen = [0, 5]
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.43309464) < 1e-5
    assert abs(gw.mo_energy[7] - 0.73675504) < 1e-5

def test_gw_density_matrix(test_mf):
    gw = GWAC(test_mf)
    gw.fullsigma = True
    gw.rdm = True
    gw.kernel()
    assert abs(gw.mo_energy[4] - -0.42657296) < 1e-5
    assert abs(gw.mo_energy[5] - 0.16495549) < 1e-5
