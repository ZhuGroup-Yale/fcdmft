from pyscf import gto, dft
from fcdmft.gw.mol.ugw_ac import UGWAC
import numpy as np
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

# diag self-energy, incore
def test_diag_selfen_incore(mf):
    gw = UGWAC(mf)
    gw.orbs = range(2, 8)
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.02679347) < 1e-5
    assert abs(gw.mo_energy[0][5] - -0.15525786) < 1e-5
    assert abs(gw.mo_energy[1][3] - -0.99401046) < 1e-5
    assert abs(gw.mo_energy[1][4] - -0.42543725) < 1e-5

# full self-energy, incore
def test_full_selfen_incore(mf):
    gw = UGWAC(mf)
    gw.orbs = range(2, 8)
    gw.fullsigma = True
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.02679347) < 1e-5
    assert abs(gw.mo_energy[0][5] - -0.15525786) < 1e-5
    assert abs(gw.mo_energy[1][3] - -0.99401046) < 1e-5
    assert abs(gw.mo_energy[1][4] - -0.42543725) < 1e-5

# diag self-energy, outcore
def test_diag_selfen_outcore(mf):
    gw = UGWAC(mf)
    gw.orbs = range(2, 8)
    gw.outcore = True
    gw.segsize = 2
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.02679347) < 1e-5
    assert abs(gw.mo_energy[0][5] - -0.15525786) < 1e-5
    assert abs(gw.mo_energy[1][3] - -0.99401046) < 1e-5
    assert abs(gw.mo_energy[1][4] - -0.42543725) < 1e-5

# full self-energy, outcore
def test_full_selfen_outcore(mf):
    gw = UGWAC(mf)
    gw.orbs = range(2, 8)
    gw.fullsigma = True
    gw.outcore = True
    gw.segsize = 2
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.02679347) < 1e-5
    assert abs(gw.mo_energy[0][5] - -0.15525786) < 1e-5
    assert abs(gw.mo_energy[1][3] - -0.99401046) < 1e-5
    assert abs(gw.mo_energy[1][4] - -0.42543725) < 1e-5

# frozen core
def test_frozen_core(mf):
    gw = UGWAC(mf)
    gw.orbs = range(2, 8)
    gw.frozen = 1
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.02691881) < 1e-5
    assert abs(gw.mo_energy[0][5] - -0.15532719) < 1e-5
    assert abs(gw.mo_energy[1][3] - -0.99412291) < 1e-5
    assert abs(gw.mo_energy[1][4] - -0.42554567) < 1e-5

# frozen list
def test_frozen_list(mf):
    gw = UGWAC(mf)
    gw.orbs = range(2, 8)
    gw.frozen = [0, 22, 23]
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.02338374) < 1e-5
    assert abs(gw.mo_energy[0][5] - -0.15422661) < 1e-5
    assert abs(gw.mo_energy[1][3] - -0.9903492) < 1e-5
    assert abs(gw.mo_energy[1][4] - -0.42045482) < 1e-5

# get GW density matrix
def test_gw_density_matrix(mf):
    gw = UGWAC(mf)
    gw.fullsigma = True
    gw.rdm = True
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.02679347) < 1e-5
    assert abs(gw.mo_energy[0][5] - -0.15525786) < 1e-5
    assert abs(gw.mo_energy[1][3] - -0.99401046) < 1e-5
    assert abs(gw.mo_energy[1][4] - -0.42543725) < 1e-5
    print('\nGW density matrix\n', gw.make_rdm1())

# generate Green's function on real axis and print density of states
def test_generate_gf_print_dos(mf):
    gw = UGWAC(mf)
    gw.fullsigma = True
    gw.kernel()
    assert abs(gw.mo_energy[0][4] - -1.02679347) < 1e-5
    assert abs(gw.mo_energy[0][5] - -0.15525786) < 1e-5
    assert abs(gw.mo_energy[1][3] - -0.99401046) < 1e-5
    assert abs(gw.mo_energy[1][4] - -0.42543725) < 1e-5
    omega = np.linspace(-0.5, 0.5, 101)
    gf, gf0, _ = gw.make_gf(omega=omega, eta=0.01, mode='dyson')
    print('\nalpha DOS: KS, GW')
    for iw in range(len(omega)):
        print(omega[iw], -np.trace(gf0[0, :, :, iw].imag) / np.pi, -np.trace(gf[0, :, :, iw].imag) / np.pi)
