import numpy as np
import os
from pyscf import dft, gto, scf, data
from fcdmft.gw.mol.gw_ac import GWAC
from fcdmft.gw.mol.gw_exact import GWExact
from fcdmft.gw.mol.ugw_exact import UGWExact
from fcdmft.gw.mol.bse import BSE, bse_lanczos, lanczos_estimate_spectrum

import pytest

HARTREE2EV = data.nist.HARTREE2EV

@pytest.fixture
def water_pbe():
    mol = gto.Mole()
    mol.verbose = 0
    mol.atom = [[8, (0.0, 0.0, 0.0)], [1, (0.7571, 0.0, 0.5861)], [1, (-0.7571, 0.0, 0.5861)]]
    mol.basis = 'def2-svp'
    mol.build()


    rmf = dft.RKS(mol)
    rmf.xc = 'pbe'
    rmf.kernel()
    return rmf

@pytest.fixture
def water_pbeh():
    mol = gto.Mole()
    mol.verbose = 0
    mol.atom = [[8, (0.0, 0.0, 0.0)], [1, (0.7571, 0.0, 0.5861)], [1, (-0.7571, 0.0, 0.5861)]]
    mol.basis = 'def2-svp'
    mol.build()


    rmf = dft.RKS(mol)
    rmf.xc = '0.45 * HF + 0.55*PBE,PBE'
    rmf.kernel()
    return rmf

def test_water_gwexact_bse(water_pbe):
    rmf = water_pbe
    # GW-exact/BSE
    rgw = GWExact(rmf)
    rgw.eta = 1.0e-5
    rgw.qpe_linearized = True
    rgw.kernel()
    rbse = BSE(rgw)
    rbse.verbose = 5
    exci_s = rbse.kernel('s')[0]
    # dipole, oscillator_strength = rbse.get_oscillator_strength()
    # print("oscillator strength\n", oscillator_strength)
    # rbse.analyze()
    exci_t = rbse.kernel('t')[0]
    # rbse.analyze()
    print('GWExact@PBE/BSE singlet excitation energy (eV)\n', exci_s * 27.21138)
    print('GWExact@PBE/BSE triplet excitation energy (eV)\n', exci_t * 27.21138)
    assert abs(exci_s[0] - 0.26302056) < 1e-5
    assert abs(exci_t[0] - 0.22831865) < 1e-5

    # full diagonalization, N6 scaling
    exci_s_full = rbse.full_diagonalization(multi='s')[0]
    # rbse.analyze()
    assert abs(exci_s[0] - exci_s_full[0]) < 1e-5
    exci_t_full = rbse.full_diagonalization(multi='t')[0]
    # rbse.analyze()
    assert abs(exci_t[0] - exci_t_full[0]) < 1e-5



    # GW-Exact/BSE with TDA
    rbse = BSE(rgw)
    rbse.TDA = True
    rbse.verbose = 5
    exci_s = rbse.kernel('s')[0]
    exci_s_full = rbse.full_diagonalization('s')[0]
    assert abs(exci_s[0] - exci_s_full[0]) < 1e-5
    rbse = BSE(rgw)
    exci_t = rbse.kernel('t')[0]
    exci_t_full = rbse.full_diagonalization('t')[0]
    assert abs(exci_t[0] - exci_t_full[0]) < 1e-5


# GW-AC with BSE
def test_water_gwac_bse(water_pbe):
    rmf = water_pbe
    rgw = GWAC(rmf)
    rgw.kernel()
    rbse = BSE(rgw)
    exci_s = rbse.kernel('s')[0]
    # rbse.analyze()
    exci_t = rbse.kernel('t')[0]
    # rbse.analyze()
    print('GWAC@PBE/BSE singlet excitation energy (eV)\n', exci_s * 27.21138)
    print('GWAC@PBE/BSE triplet excitation energy (eV)\n', exci_t * 27.21138)
    assert abs(exci_s[0] - 0.25749397) < 1e-5
    assert abs(exci_t[0] - 0.22299263) < 1e-5

# unrestricted
def test_unrestricted():
    mol = gto.Mole()
    mol.verbose = 5
    mol.atom = [[8, (0.0, 0.0, 0.0)], [1, (0.7571, 0.0, 0.5861)], [1, (-0.7571, 0.0, 0.5861)]]
    mol.charge = 1
    mol.spin = 1
    mol.basis = 'def2-svp'
    mol.build()
    umf = dft.UKS(mol)
    umf.xc = 'pbe'
    umf.kernel()

    # UGW-exact/BSE
    ugw = UGWExact(umf)
    ugw.eta = 1.0e-5
    ugw.qpe_linearized = True
    ugw.kernel()

    ubse = BSE(ugw)
    ubse.max_vec = 200
    exci = ubse.kernel('u')[0]
    # ubse.analyze()
    assert abs(exci[0] - 0.02389373016455585) < 1e-5
    print('GWExact@PBE/BSE unrestricted excitation energy (eV)\n', exci * 27.21138)

    # UGW-AC/BSE
    from fcdmft.gw.mol.ugw_ac import UGWAC

    ugw = UGWAC(umf)
    ugw.kernel()

    ubse = BSE(ugw)
    ubse.max_vec = 200
    exci = ubse.kernel('u')[0]
    # ubse.analyze()
    assert abs(exci[0] - 0.02114003) < 1e-5
    print('GWAC@PBE/BSE unrestricted excitation energy (eV)\n', exci * 27.21138)

# Energy-specific BSE
def test_energy_specific(water_pbe):
    rmf = water_pbe
    rgw = GWAC(rmf)
    rgw.kernel()
    rbse = BSE(rgw)
    rbse.verbose = 5
    exci_s = rbse.kernel('s', e_min=0.4)[0]
    # rbse.analyze()
    exci_t = rbse.kernel('t', e_min=0.4)[0]
    # rbse.analyze()
    print('GWAC@PBE/BSE singlet excitation energy (eV)\n', exci_s * HARTREE2EV)
    print('GWAC@PBE/BSE triplet excitation energy (eV)\n', exci_t * HARTREE2EV)
    assert abs(exci_s[0] - 0.42691789) < 1e-5
    assert abs(exci_t[0] - 0.45195324) < 1e-5

@pytest.fixture
def gwexact_water_pbeh(water_pbeh):
    rmf = water_pbeh
    rgw = GWExact(rmf)
    rgw.linearized = False
    rgw.kernel()
    return rgw

# Energy-specific BSE for core excitations
def test_especific_core(gwexact_water_pbeh):
    rgw = gwexact_water_pbeh
    rbse = BSE(rgw).set(init_ntri=4)
    rbse.verbose = 5

    exci_s = rbse.kernel('s', core_orbs='O 1s', e_min=400 / HARTREE2EV, delta=-1, expand_only_core=True)[0]
    # rbse.analyze()
    print('GWExact@PBEh(45)/BSE O1s exci (eV)\n', exci_s * HARTREE2EV)
    assert abs(exci_s[0] * HARTREE2EV - 534.674) < 1e-2

def test_checkpoint(gwexact_water_pbeh):
    rgw = gwexact_water_pbeh
    # Test checkpointing
    rbse = BSE(rgw).set(chkfile='bsetest1.chk')
    rbse.verbose = 5
    exci_s = rbse.kernel('s', e_min=0.4)[0]

    # Test restoring from checkpoint
    rbse = BSE(rgw)
    rbse.verbose = 5
    exci_s_2 = rbse.kernel('s', e_min=0.4, init_from_chkfile='bsetest1.chk')[0]
    os.remove('bsetest1.chk')
    assert np.allclose(exci_s, exci_s_2)


# Test get all energies
def test_get_all_energies(gwexact_water_pbeh):
    rgw = gwexact_water_pbeh
    rbse = BSE(rgw)
    rbse.verbose = 5
    nocc = rgw.nocc
    nvir = rgw.nmo - nocc
    rbse.nroot = nocc * nvir
    rbse.init_ntri = 1
    exci_s = rbse.kernel('s', e_min=0.4)[0]

    # Test get all energies TDA
    rbse = BSE(rgw).set(TDA=True)
    rbse.verbose = 5
    nocc = rgw.nocc
    nvir = rgw.nmo - nocc
    rbse.nroot = nocc * nvir
    rbse.init_ntri = 1
    exci_s = rbse.kernel('s', e_min=0.4)[0]
    assert abs(exci_s[0] - 0.4593736) < 1e-5

# Test Lanczos
def test_lanczos(gwexact_water_pbeh):
    rgw = gwexact_water_pbeh
    rbse = BSE(rgw)
    alphas, betas = bse_lanczos(rbse, multi='s', nsteps=100)
    freqs, density = lanczos_estimate_spectrum(alphas, betas, (0, 1), 0.005, 1000, TDA=True)
