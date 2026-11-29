import numpy as np
from pyscf import dft, gto, scf
from fcdmft.gw.mol.gw_exact import GWExact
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

@pytest.fixture
def water_gw(mf):
    gw = GWExact(mf)
    gw.eta = 1.0e-5
    gw.qpe_linearized = False
    gw.kernel()
    return gw

def test_basic(water_gw):
    assert abs(water_gw.mo_energy[4] - -0.42657296) < 1e-5
    assert abs(water_gw.mo_energy[5] - 0.16495549) < 1e-5

# Galitskii-Migdal total energy
def test_tot_e(water_gw):
    e_tot, e_hf, e_c = water_gw.energy_tot()
    assert abs(e_c - -0.49425105) < 1.0e-7

# density matrix
def test_make_dm(water_gw):
    water_gw.make_rdm1()


# generate Green's function on real axis and print density of states
def test_make_gf(water_gw):
    omega = np.linspace(-0.5, 0.5, 101)
    gf, gf0, _ = water_gw.make_gf(omega=omega, eta=0.01, fullsigma=True, mode='dyson')
    print('\nDOS: KS, GW')
    for iw in range(len(omega)):
        print(omega[iw], -np.trace(gf0[:, :, iw].imag) / np.pi, -np.trace(gf[:, :, iw].imag) / np.pi)

# orbital-resolved and total density of states using diagonal self-energy
def test_dos(water_gw):
    omega = np.linspace(-0.5, 0.5, 101)
    dos_orb = water_gw.make_diag_dos(omega=omega, eta=0.01)
    print('\nDOS: HOMO, LUMO')
    for iw in range(len(omega)):
        print(omega[iw], dos_orb[4, iw], dos_orb[5, iw])

# G0W0 test charge-test charge
def test_test_charge(mf):
    mf = scf.RHF(mf.mol)
    mf.kernel()

    gw = GWExact(mf)
    gw.eta = 1.0e-5
    gw.qpe_linearized = False
    gw.RPAE = True
    gw.kernel()
