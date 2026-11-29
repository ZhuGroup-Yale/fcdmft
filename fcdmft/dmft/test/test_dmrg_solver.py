'''
DMRG impurity solvers (solver_type 'dmrg' and 'dmrgsz') against exact diagonalization.

The impurity problem is an H6 chain in Lowdin-orthogonalized STO-3G, passed through mf_kernel exactly as
the DMFT loop does. With 6 orbitals the DMRG bond dimension covers the full Hilbert space, so the 1-RDM and
the Green's function must match exact diagonalization to solver tolerance. Every DMRG parameter is left at
its default, which is how the DMFT object calls the solvers.

Needs block2 built with MPI (pip install block2-mpi); skipped otherwise.
'''
import numpy as np
import pytest
from pyscf import gto, scf, ao2mo, fci, lo

pytest.importorskip('block2')

from fcdmft.dmft import dmft_solver

NELEC = 6
FREQS = np.linspace(-1.0, 1.0, 11)
DELTA = 0.1


@pytest.fixture(scope='module')
def ham():
    mol = gto.M(atom=[['H', (0., 0., 1.0 * i)] for i in range(6)], basis='sto-3g', unit='angstrom',
                verbose=0)
    c = lo.orth_ao(mol, 'lowdin')
    h1 = c.T @ scf.hf.get_hcore(mol) @ c
    n = h1.shape[0]
    eri = ao2mo.restore(1, ao2mo.kernel(mol, c), n)
    mf0 = scf.RHF(mol).run()
    mu = 0.5 * (mf0.mo_energy[NELEC // 2 - 1] + mf0.mo_energy[NELEC // 2])
    return h1, eri, mu


def exact_rdm_gf(h1, eri, nelec, freqs, delta):
    '''Exact 1-RDM and retarded-like GF G_pq(w) = <0|a_p (w+i d-(H-E0))^-1 a_q^+|0> + <0|a_q^+ (w+i d+(H-E0))^-1 a_p|0>.'''
    n = h1.shape[0]
    neleca = nelecb = nelec // 2
    e0, c0 = fci.direct_spin1.kernel(h1, eri, n, (neleca, nelecb), tol=1e-12)
    dm = fci.direct_spin1.make_rdm1(c0, n, (neleca, nelecb))

    def dense_h(ne):
        na = fci.cistring.num_strings(n, ne[0])
        nb = fci.cistring.num_strings(n, ne[1])
        h2 = fci.direct_spin1.absorb_h1e(h1, eri, n, ne, 0.5)
        hm = np.zeros((na * nb, na * nb))
        for i in range(na * nb):
            v = np.zeros(na * nb); v[i] = 1.
            hm[:, i] = fci.direct_spin1.contract_2e(h2, v.reshape(na, nb), n, ne).ravel()
        return hm

    hp = dense_h((neleca + 1, nelecb))
    hm = dense_h((neleca - 1, nelecb))
    ep, vp = np.linalg.eigh(hp)
    em, vm = np.linalg.eigh(hm)
    # alpha-spin creation / annihilation amplitudes on every orbital
    cre = np.array([fci.addons.cre_a(c0, n, (neleca, nelecb), p).ravel() for p in range(n)]) @ vp
    des = np.array([fci.addons.des_a(c0, n, (neleca, nelecb), p).ravel() for p in range(n)]) @ vm
    gf = np.zeros((n, n, len(freqs)), dtype=np.complex128)
    for iw, w in enumerate(freqs):
        z = w + 1j * delta
        gf[:, :, iw] = np.einsum('pk,qk,k->pq', cre, cre, 1. / (z - (ep - e0))) + \
                       np.einsum('pk,qk,k->pq', des, des, 1. / (z + (em - e0)))
    return dm, gf


@pytest.fixture(scope='module')
def exact(ham):
    h1, eri, _ = ham
    return exact_rdm_gf(h1, eri, NELEC, FREQS, DELTA)


def rhf(ham):
    h1, eri, mu = ham
    n = h1.shape[0]
    dm0 = np.diag([2.] * (NELEC // 2) + [0.] * (n - NELEC // 2))[None]
    return dmft_solver.mf_kernel(h1[None], eri[None], mu, n, dm0, 4000)


def uhf(ham):
    h1, eri, mu = ham
    n = h1.shape[0]
    dm0 = np.array([np.diag([1.] * (NELEC // 2) + [0.] * (n - NELEC // 2))] * 2)
    return dmft_solver.mf_kernel(np.array([h1, h1]), np.array([eri, eri, eri]), mu, n, dm0, 4000)


def test_dmrg_rdm(ham, exact, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mf = rhf(ham)
    dm = dmft_solver.dmrg_rdm(mf, ao_orbs=range(mf.mo_coeff.shape[0]))
    assert np.abs(dm - exact[0]).max() < 1e-5


def test_udmrg_rdm(ham, exact, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mf = uhf(ham)
    dm = dmft_solver.udmrg_rdm(mf, ao_orbs=range(mf.mo_coeff[0].shape[0]))
    assert np.abs(dm - exact[0]).max() < 1e-5


def test_dmrg_gf(ham, exact, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mf = rhf(ham)
    gf = dmft_solver.dmrg_gf(mf, FREQS, DELTA, ao_orbs=range(mf.mo_coeff.shape[0]), save_cps_dir='./cps_mps')
    assert gf.shape == (1,) + exact[1].shape
    assert np.abs(gf[0] - exact[1]).max() < 1e-4


def test_udmrg_gf(ham, exact, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mf = uhf(ham)
    gf = dmft_solver.udmrg_gf(mf, FREQS, DELTA, ao_orbs=range(mf.mo_coeff[0].shape[0]))
    assert gf.shape == (2,) + exact[1].shape
    assert np.abs(gf[0] - exact[1]).max() < 1e-4
    assert np.abs(gf[1] - exact[1]).max() < 1e-4


def _roundtrip(gf_fn, mf, tmp_path, monkeypatch):
    '''GF with save_cps_dir (as gwdmft.DMFT calls it), then again from the saved ground state and compressed states.'''
    monkeypatch.chdir(tmp_path)
    orbs = range(mf.mo_coeff.shape[-1])
    gf_save = gf_fn(mf, FREQS, DELTA, ao_orbs=orbs, save_dir='./gs_mps', save_cps_dir='./cps_mps')
    gf_load = gf_fn(mf, FREQS, DELTA, ao_orbs=orbs, load_dir='./gs_mps', load_cps_dir='./cps_mps')
    return gf_save, gf_load


def _diag(gf):
    return np.diagonal(gf, axis1=-3, axis2=-2)


# Reloading the compressed states reproduces the diagonal of the GF but not the off-diagonal elements, in the
# restricted and the unrestricted solver alike (already so before this test was added). Tracked by the strict
# xfail tests below; the diagonal round trip is checked here.
LOAD_OFFDIAG = 'GF from load_cps_dir: off-diagonal elements do not match the run that saved the states'


@pytest.fixture(scope='module')
def rhf_roundtrip(ham, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        yield _roundtrip(dmft_solver.dmrg_gf, rhf(ham), tmp_path_factory.mktemp('rt'), mp)
    finally:
        mp.undo()


def test_dmrg_gf_cps_roundtrip_diag(rhf_roundtrip, exact):
    gf_save, gf_load = rhf_roundtrip
    assert np.abs(gf_save[0] - exact[1]).max() < 1e-4
    assert np.abs(_diag(gf_load[0]) - _diag(exact[1])).max() < 1e-4


@pytest.mark.xfail(strict=True, reason=LOAD_OFFDIAG)
def test_dmrg_gf_cps_roundtrip_offdiag(rhf_roundtrip, exact):
    assert np.abs(rhf_roundtrip[1][0] - exact[1]).max() < 1e-4


def test_dmrg_h1e_asymmetry(ham, exact, tmp_path, monkeypatch):
    '''h1e from a k-point sum is symmetric only to rounding: accept that, refuse a real asymmetry.'''
    from fcdmft.solver.gfdmrg import GFDMRGError
    monkeypatch.chdir(tmp_path)
    h1, eri, mu = ham
    skew = np.triu(np.ones_like(h1), 1)
    skew = skew - skew.T
    mf = rhf(ham)   # converge with the symmetric h1, then hand DMRG a skewed one
    for eps, ok in ((1e-12, True), (1e-6, False)):
        mf.get_hcore = lambda *args, eps=eps: h1 + eps * skew
        if ok:
            dm = dmft_solver.dmrg_rdm(mf, ao_orbs=range(mf.mo_coeff.shape[0]))
            assert np.abs(dm - exact[0]).max() < 1e-5
        else:
            with pytest.raises(GFDMRGError):
                dmft_solver.dmrg_rdm(mf, ao_orbs=range(mf.mo_coeff.shape[0]))


# ---------------------------------------------------------------------------------------------------------------
# Spin-polarized impurity: the two spin channels differ, so a UDMRG that mixed up alpha and beta, or the
# (aa, bb, ab) integral order, would fail here although it passes the closed-shell checks above.
# ---------------------------------------------------------------------------------------------------------------
NELEC_AB = (3, 3)
FIELD = 0.15   # staggered Zeeman field (Ha): +FIELD on alpha / -FIELD on beta at even sites, opposite at odd sites


@pytest.fixture(scope='module')
def ham_sp():
    '''Stretched H6 (1.8 A) in Lowdin STO-3G with a staggered spin field: an antiferromagnetic impurity.'''
    mol = gto.M(atom=[['H', (0., 0., 1.8 * i)] for i in range(6)], basis='sto-3g', unit='angstrom',
                verbose=0)
    c = lo.orth_ao(mol, 'lowdin')
    h1 = c.T @ scf.hf.get_hcore(mol) @ c
    n = h1.shape[0]
    eri = ao2mo.restore(1, ao2mo.kernel(mol, c), n)
    stag = np.diag([FIELD * (-1) ** i for i in range(n)])
    ha, hb = h1 - stag, h1 + stag
    return ha, hb, eri


def exact_uhf_rdm_gf(ha, hb, eri, nelec, freqs, delta):
    '''Exact spin-resolved 1-RDMs and GFs (same convention as exact_rdm_gf) for spin-dependent h1.'''
    from pyscf.fci import direct_uhf, cistring, addons
    n = ha.shape[0]
    g = (eri, eri, eri)

    def dense_h(ne):
        na = cistring.num_strings(n, ne[0])
        nb = cistring.num_strings(n, ne[1])
        h2 = direct_uhf.absorb_h1e((ha, hb), g, n, ne, 0.5)
        hm = np.zeros((na * nb, na * nb))
        for i in range(na * nb):
            v = np.zeros(na * nb); v[i] = 1.
            hm[:, i] = direct_uhf.contract_2e(h2, v.reshape(na, nb), n, ne).ravel()
        return hm

    e, v = np.linalg.eigh(dense_h(nelec))
    e0, c0 = e[0], v[:, 0].reshape(cistring.num_strings(n, nelec[0]), cistring.num_strings(n, nelec[1]))
    assert e[1] - e[0] > 1e-6, 'degenerate ground state: the reference would be ill-defined'
    dma, dmb = direct_uhf.make_rdm1s(c0, n, nelec)

    gfs = []
    for spin, (cre_op, des_op) in enumerate(((addons.cre_a, addons.des_a), (addons.cre_b, addons.des_b))):
        dp = (1, 0) if spin == 0 else (0, 1)
        ep, vp = np.linalg.eigh(dense_h((nelec[0] + dp[0], nelec[1] + dp[1])))
        em, vm = np.linalg.eigh(dense_h((nelec[0] - dp[0], nelec[1] - dp[1])))
        cre = np.array([cre_op(c0, n, nelec, p).ravel() for p in range(n)]) @ vp
        des = np.array([des_op(c0, n, nelec, p).ravel() for p in range(n)]) @ vm
        gf = np.zeros((n, n, len(freqs)), dtype=np.complex128)
        for iw, w in enumerate(freqs):
            z = w + 1j * delta
            gf[:, :, iw] = np.einsum('pk,qk,k->pq', cre, cre, 1. / (z - (ep - e0))) + \
                           np.einsum('pk,qk,k->pq', des, des, 1. / (z + (em - e0)))
        gfs.append(gf)
    return np.array([dma, dmb]), np.array(gfs)


@pytest.fixture(scope='module')
def exact_sp(ham_sp):
    ha, hb, eri = ham_sp
    return exact_uhf_rdm_gf(ha, hb, eri, NELEC_AB, FREQS, DELTA)


def uhf_sp(ham_sp):
    '''Broken-symmetry UHF through mf_kernel, with the integrals in the DMFT order (aa, bb, ab).'''
    ha, hb, eri = ham_sp
    n = ha.shape[0]
    dm0 = np.array([np.diag([1., 0.] * (n // 2)), np.diag([0., 1.] * (n // 2))])
    # chemical potential in the gap of a plain UHF with the target occupation
    mol = gto.M(verbose=0)
    mol.nelectron = sum(NELEC_AB)
    mol.spin = NELEC_AB[0] - NELEC_AB[1]
    ref = scf.UHF(mol)
    ref.get_hcore = lambda *args: np.array([ha, hb])
    ref.get_ovlp = lambda *args: np.eye(n)
    ref._eri = ao2mo.restore(8, eri, n)
    ref.kernel(dm0)
    ea, eb = ref.mo_energy
    mu = 0.5 * (max(ea[NELEC_AB[0] - 1], eb[NELEC_AB[1] - 1]) + min(ea[NELEC_AB[0]], eb[NELEC_AB[1]]))
    mf = dmft_solver.mf_kernel(np.array([ha, hb]), np.array([eri, eri, eri]), mu, n, dm0, 4000)
    assert tuple(int(round(mf.mo_occ[s].sum())) for s in range(2)) == NELEC_AB
    return mf


def test_spin_polarized_reference(exact_sp):
    '''The fixture is really magnetic: the alpha and beta densities differ on every site.'''
    dm, gf = exact_sp
    assert np.abs(np.diag(dm[0]) - np.diag(dm[1])).min() > 0.05
    assert np.abs(gf[0] - gf[1]).max() > 0.1


def test_udmrg_rdm_spin_polarized(ham_sp, exact_sp, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mf = uhf_sp(ham_sp)
    dm = dmft_solver.udmrg_rdm(mf, ao_orbs=range(mf.mo_coeff[0].shape[0]))
    # like ucc_rdm, udmrg_rdm returns the spin-summed density; the spin-resolved check is the GF test below
    assert dm.shape == exact_sp[0].shape[1:]
    assert np.abs(dm - exact_sp[0].sum(axis=0)).max() < 1e-5


def test_udmrg_gf_spin_polarized(ham_sp, exact_sp, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mf = uhf_sp(ham_sp)
    # save_cps_dir as gwdmft.DMFT passes it by default (the directory need not exist yet)
    gf = dmft_solver.udmrg_gf(mf, FREQS, DELTA, ao_orbs=range(mf.mo_coeff[0].shape[0]),
                              save_cps_dir='./cps_mps')
    assert gf.shape == exact_sp[1].shape
    # alpha and beta differ by far more than the tolerance (see the reference test), so a spin mix-up fails here.
    # The correction-vector error scales with |G| near a pole: tolerance 1e-4 relative to the largest
    # element at each frequency.
    scale = np.maximum(1., np.abs(exact_sp[1]).max(axis=(0, 1, 2)))
    assert (np.abs(gf - exact_sp[1]).max(axis=(0, 1, 2)) / scale).max() < 1e-4


@pytest.fixture(scope='module')
def uhf_sp_roundtrip(ham_sp, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        yield _roundtrip(dmft_solver.udmrg_gf, uhf_sp(ham_sp), tmp_path_factory.mktemp('rt_sp'), mp)
    finally:
        mp.undo()


def test_udmrg_gf_spin_polarized_cps_roundtrip_diag(uhf_sp_roundtrip, exact_sp):
    # alpha and beta compressed states are saved under separate names; with shared names the beta run
    # overwrote the alpha states and the reload crashed (segfault in block2)
    gf_save, gf_load = uhf_sp_roundtrip
    scale = np.maximum(1., np.abs(exact_sp[1]).max(axis=(0, 1, 2)))
    assert (np.abs(gf_save - exact_sp[1]).max(axis=(0, 1, 2)) / scale).max() < 1e-4
    assert gf_load.shape == exact_sp[1].shape
    assert (np.abs(_diag(gf_load) - _diag(exact_sp[1])).max(axis=(0, 2)) / scale).max() < 1e-4  # _diag: (spin, freq, orb)


@pytest.mark.xfail(strict=True, reason=LOAD_OFFDIAG)
def test_udmrg_gf_spin_polarized_cps_roundtrip_offdiag(uhf_sp_roundtrip, exact_sp):
    scale = np.maximum(1., np.abs(exact_sp[1]).max(axis=(0, 1, 2)))
    assert (np.abs(uhf_sp_roundtrip[1] - exact_sp[1]).max(axis=(0, 1, 2)) / scale).max() < 1e-4
