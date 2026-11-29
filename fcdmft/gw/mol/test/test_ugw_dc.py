import numpy as np
from pyscf import gto, scf, lib
from pyscf.pbc import gto as pbcgto
from pyscf.pbc import scf as pbcscf
from fcdmft.gw.mol.ugw_dc import UGWGF

import pytest

NMO = 12
NLO = 6
NOCC = (5, 3)
NAUX = 10
EF = 0.1

# reference values from the original einsum implementation (commit a2d876d)
REF_KPTS_SIGMAI = 0.050618279410 - 1.824001524736j
REF_KPTS_SIGMAI_0125 = -0.0026200654858242137 - 0.0005829240521054286j
REF_KPTS_SIGMAI_1125 = 0.010592785351237359 - 0.0008876384411874681j
REF_KPTS_SIGMA = -0.3347188912 - 0.0148835352j


def make_mo(rng, nmo, nlo, nocc, real=False):
    """Model orbital energies and MO -> LO coefficients (orthonormal columns) at one k-point."""
    mo_energy = np.concatenate((np.sort(rng.uniform(-1.0, -0.2, nocc)), np.sort(rng.uniform(0.2, 2.5, nmo - nocc))))
    c = rng.normal(size=(nmo, nlo))
    if real is False:
        c = c + 1j * rng.normal(size=(nmo, nlo))
    c = np.linalg.qr(c)[0]
    return mo_energy + EF, c


@pytest.fixture
def test_cell():
    cell = pbcgto.Cell()
    cell.verbose = 0
    cell.atom = 'He 0.0 0.0 0.0'
    cell.a = np.eye(3) * 4.0
    cell.basis = 'gth-szv'
    cell.pseudo = 'gth-pade'
    cell.build()
    return cell


@pytest.fixture
def test_kmf(test_cell):
    # 4 k-points: two real ones and one time-reversal pair
    rng = np.random.default_rng(3)
    kmf = pbcscf.KUHF(test_cell, test_cell.make_kpts([1, 1, 4]))
    mo_energy = np.zeros(shape=[2, 4, NMO], dtype=np.double)
    C_mo_lo = np.zeros(shape=[2, 4, NMO, NLO], dtype=np.complex128)
    for s in range(2):
        e0, c0 = make_mo(rng, NMO, NLO, NOCC[s], real=True)
        e1, c1 = make_mo(rng, NMO, NLO, NOCC[s])
        e3, c3 = make_mo(rng, NMO, NLO, NOCC[s], real=True)
        mo_energy[s] = [e0, e1, e1, e3]
        C_mo_lo[s] = [c0, c1, c1.conj(), c3]
    kmf.mo_energy = mo_energy
    kmf.mo_occ = np.zeros(shape=[2, 4, NMO], dtype=np.double)
    for s in range(2):
        kmf.mo_occ[s, :, :NOCC[s]] = 1.0
    Lpq = 0.2 * rng.normal(size=(NAUX, NLO, NLO))
    Lpq = Lpq + Lpq.transpose(0, 2, 1)
    return kmf, C_mo_lo, Lpq


def run_ugw_dc(kmf, C_mo_lo, Lpq, ac='pade', outcore=False, segsize=4, orbs=None, frozen=0):
    mol = gto.M()
    mol.verbose = 0
    gw = UGWGF(scf.UHF(mol), frozen=frozen)
    gw.nmo = (NLO, NLO)
    gw.nocc = NOCC
    gw.eta = 1.0e-2
    gw.ac = ac
    gw.ef = EF
    gw.outcore = outcore
    gw.segsize = segsize
    gw.tchunk = 17
    omega = np.linspace(-0.5, 0.7, 7)
    sigma = gw.kernel(omega, Lpq=Lpq, kmf=kmf, C_mo_lo=C_mo_lo, orbs=orbs, nw=40, nt=300, writefile=0)
    return gw, sigma


@pytest.mark.parametrize('outcore', [False, True])
def test_kpts(test_kmf, outcore):
    gw, sigma = run_ugw_dc(*test_kmf, outcore=outcore)
    assert gw.sigmaI.shape == (2, NLO, NLO, 33)
    assert abs(lib.fp(gw.sigmaI) - REF_KPTS_SIGMAI) < 1e-8
    assert abs(gw.sigmaI[0, 1, 2, 5] - REF_KPTS_SIGMAI_0125) < 1e-8
    assert abs(gw.sigmaI[1, 1, 2, 5] - REF_KPTS_SIGMAI_1125) < 1e-8
    assert sigma.shape == (2, NLO, NLO, 7)
    # Pade continuation amplifies round-off errors of sigmaI
    assert abs(lib.fp(sigma) - REF_KPTS_SIGMA) < 1e-4


def test_omega_fit(test_kmf):
    gw, sigma = run_ugw_dc(*test_kmf)
    assert gw.coeff.shape == (2, 18, NLO, NLO)
    assert gw.omega_fit.shape == (18,)


@pytest.mark.parametrize('segsize', [1, 4, 20])
@pytest.mark.parametrize('ondisk', [False, True])
def test_outcore(test_kmf, segsize, ondisk):
    kmf, C_mo_lo, Lpq = test_kmf
    orbs = [1, 4, 5]
    ref, _ = run_ugw_dc(*test_kmf, orbs=orbs)
    with lib.H5TmpFile() as feri:
        integrals = feri.create_dataset('Lpq', data=Lpq) if ondisk else Lpq
        gw, sigma = run_ugw_dc(kmf, C_mo_lo, integrals, outcore=True, segsize=segsize, orbs=orbs)
    np.testing.assert_allclose(gw.sigmaI, ref.sigmaI, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize('outcore', [False, True])
@pytest.mark.parametrize('frozen, indexes', [
    (1, ([0], [0])),
    (([0, 11], [1, 11]), ([0, 11], [1, 11])),
])
def test_frozen_mo(test_kmf, frozen, indexes, outcore):
    kmf, C_mo_lo, Lpq = test_kmf
    C_ref = C_mo_lo.copy()
    for s in range(2):
        C_ref[s][:, indexes[s], :] = 0.0
    ref, _ = run_ugw_dc(kmf, C_ref, Lpq)
    with lib.H5TmpFile() as feri:
        lpq = feri.create_dataset('Lpq', data=Lpq) if outcore else Lpq
        gw, sigma = run_ugw_dc(kmf, C_mo_lo, lpq, frozen=frozen, outcore=outcore)
    np.testing.assert_allclose(gw.sigmaI, ref.sigmaI, atol=1e-11, rtol=1e-11)
    assert sigma.shape == (2, NLO, NLO, 7)
    assert gw.nmo == (NLO, NLO)
    assert gw.nocc == NOCC
    assert np.max(np.abs(gw.sigmaI[:, 0])) > 1e-5


def test_mo_occupations(test_kmf):
    kmf, C_mo_lo, Lpq = test_kmf
    ref, _ = run_ugw_dc(*test_kmf)
    # permuting the MOs must preserve G even if occupied bands are no longer first
    order = [11] + list(range(11))
    kmf.mo_energy = kmf.mo_energy[:, :, order]
    kmf.mo_occ = kmf.mo_occ[:, :, order]
    gw, _ = run_ugw_dc(kmf, C_mo_lo[:, :, order, :], Lpq)
    np.testing.assert_allclose(gw.sigmaI, ref.sigmaI, atol=1e-11, rtol=1e-11)
