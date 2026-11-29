import numpy as np
from pyscf import gto, scf, lib
from pyscf.pbc import gto as pbcgto
from pyscf.pbc import scf as pbcscf
from fcdmft.gw.mol.gw_dc import GWGF

import pytest

NMO = 12
NLO = 6
NOCC = 4
NAUX = 10
EF = 0.1

# reference values from the original einsum implementation (commit a2d876d)
REF_KPTS_SIGMAI = -0.774848892635 - 0.118090658194j
REF_KPTS_SIGMAI_125 = -0.016095781489785476 - 0.0008207201987606441j
REF_KPTS_SIGMA = -0.4077873289 - 0.0077563904j
REF_GAMMA_SIGMAI = -0.337969264740 + 0.064816400066j
REF_GAMMA_SIGMAI_125 = 0.13339846596128985 + 0.0015030079011345893j
REF_GAMMA_SIGMA = -0.4576278519 + 0.0023455605j


def make_mo(rng, nmo, nlo, nocc, real=False):
    """Model orbital energies and MO -> LO coefficients (orthonormal columns) at one k-point."""
    mo_energy = np.concatenate((np.sort(rng.uniform(-1.0, -0.2, nocc)), np.sort(rng.uniform(0.2, 2.5, nmo - nocc))))
    c = rng.normal(size=(nmo, nlo))
    if real is False:
        c = c + 1j * rng.normal(size=(nmo, nlo))
    c = np.linalg.qr(c)[0]
    return mo_energy + EF, c


def make_lpq(rng, naux, nlo):
    """Model symmetric three-center integrals in LO."""
    Lpq = 0.2 * rng.normal(size=(naux, nlo, nlo))
    return Lpq + Lpq.transpose(0, 2, 1)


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
    rng = np.random.default_rng(1)
    kmf = pbcscf.KRHF(test_cell, test_cell.make_kpts([1, 1, 4]))
    e0, c0 = make_mo(rng, NMO, NLO, NOCC, real=True)
    e1, c1 = make_mo(rng, NMO, NLO, NOCC)
    e3, c3 = make_mo(rng, NMO, NLO, NOCC, real=True)
    mo_occ = np.zeros(shape=[NMO], dtype=np.double)
    mo_occ[:NOCC] = 2.0
    kmf.mo_energy = [e0, e1, e1, e3]
    kmf.mo_occ = [mo_occ] * 4
    C_mo_lo = np.asarray([c0, c1, c1.conj(), c3])[np.newaxis]
    Lpq = make_lpq(rng, NAUX, NLO)
    return kmf, C_mo_lo, Lpq


@pytest.fixture
def test_mf(test_cell):
    rng = np.random.default_rng(2)
    mf = pbcscf.RHF(test_cell)
    mf.mo_energy, c0 = make_mo(rng, NMO, NLO, NOCC, real=True)
    mf.mo_occ = np.zeros(shape=[NMO], dtype=np.double)
    mf.mo_occ[:NOCC] = 2.0
    C_mo_lo = c0[np.newaxis]
    Lpq = make_lpq(rng, NAUX, NLO)
    return mf, C_mo_lo, Lpq


def run_gw_dc(kmf, C_mo_lo, Lpq, ac='pade', outcore=False, segsize=4, orbs=None, frozen=0):
    mol = gto.M()
    mol.verbose = 0
    gw = GWGF(scf.RHF(mol), frozen=frozen)
    gw.nmo = NLO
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
    gw, sigma = run_gw_dc(*test_kmf, outcore=outcore)
    assert gw.sigmaI.shape == (NLO, NLO, 33)
    assert abs(lib.fp(gw.sigmaI) - REF_KPTS_SIGMAI) < 1e-8
    assert abs(gw.sigmaI[1, 2, 5] - REF_KPTS_SIGMAI_125) < 1e-8
    assert sigma.shape == (NLO, NLO, 7)
    # Pade continuation amplifies round-off errors of sigmaI
    assert abs(lib.fp(sigma) - REF_KPTS_SIGMA) < 1e-4


@pytest.mark.parametrize('outcore', [False, True])
def test_gamma(test_mf, outcore):
    gw, sigma = run_gw_dc(*test_mf, outcore=outcore)
    assert abs(lib.fp(gw.sigmaI) - REF_GAMMA_SIGMAI) < 1e-8
    assert abs(gw.sigmaI[1, 2, 5] - REF_GAMMA_SIGMAI_125) < 1e-8
    assert abs(lib.fp(sigma) - REF_GAMMA_SIGMA) < 1e-4


def test_omega_fit(test_kmf):
    gw, sigma = run_gw_dc(*test_kmf)
    assert gw.coeff.shape == (18, NLO, NLO)
    assert gw.omega_fit.shape == (18,)
    sigma2 = gw.acobj.ac_eval(np.linspace(-0.5, 0.7, 7) - gw.ef + 1j * gw.eta)
    assert abs(sigma - sigma2).max() < 1e-12


@pytest.mark.parametrize('segsize', [1, 4, 20])
@pytest.mark.parametrize('ondisk', [False, True])
def test_outcore(test_kmf, segsize, ondisk):
    kmf, C_mo_lo, Lpq = test_kmf
    orbs = [1, 4, 5]
    ref, _ = run_gw_dc(*test_kmf, orbs=orbs)
    with lib.H5TmpFile() as feri:
        integrals = feri.create_dataset('Lpq', data=Lpq) if ondisk else Lpq
        gw, sigma = run_gw_dc(kmf, C_mo_lo, integrals, outcore=True, segsize=segsize, orbs=orbs)
    np.testing.assert_allclose(gw.sigmaI, ref.sigmaI, atol=1e-11, rtol=1e-11)


def test_outcore_idle_ranks(test_kmf):
    from fcdmft.ac.grids import _get_scaled_legendre_roots
    from fcdmft.gw.mol import gw_dc

    kmf, C_mo_lo, Lpq = test_kmf
    mol = gto.M()
    mol.verbose = 0
    gw = GWGF(scf.RHF(mol))
    gw.nmo = NLO
    gw.nocc = NOCC
    gw.ef = EF
    gw.max_memory = 0
    gw.segsize = 4
    # three MPI ranks leave an idle frequency rank (incore) or orbital rank (outcore)
    quad_freqs, quad_wts = _get_scaled_legendre_roots(2)
    quad_time, quad_wts_t = _get_scaled_legendre_roots(2, x0=1.0)
    args = (gw, [1, 4], Lpq, kmf, C_mo_lo, quad_freqs, quad_wts, quad_time, quad_wts_t)
    ref, omega_ref = gw_dc.get_sigma_full(*args)
    gw.outcore = True
    sigma, omega = gw_dc.get_sigma_full(*args)
    np.testing.assert_allclose(sigma, ref, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(omega, omega_ref)


@pytest.mark.parametrize('outcore', [False, True])
@pytest.mark.parametrize('frozen, indexes', [(1, [0]), ([0, 10], [0, 10])])
@pytest.mark.parametrize('model', ['test_kmf', 'test_mf'])
def test_frozen_mo(request, model, frozen, indexes, outcore):
    kmf, C_mo_lo, Lpq = request.getfixturevalue(model)
    # zero MO -> LO coefficients give the same result as frozen MOs
    C_ref = C_mo_lo.copy()
    C_ref[..., indexes, :] = 0.0
    ref, _ = run_gw_dc(kmf, C_ref, Lpq)
    with lib.H5TmpFile() as feri:
        lpq = feri.create_dataset('Lpq', data=Lpq) if outcore else Lpq
        gw, sigma = run_gw_dc(kmf, C_mo_lo, lpq, frozen=frozen, outcore=outcore)
    np.testing.assert_allclose(gw.sigmaI, ref.sigmaI, atol=1e-11, rtol=1e-11)
    assert sigma.shape == (NLO, NLO, 7)
    assert gw.nmo == NLO
    assert gw.nocc == NOCC
    assert np.max(np.abs(gw.sigmaI[0])) > 1e-5
