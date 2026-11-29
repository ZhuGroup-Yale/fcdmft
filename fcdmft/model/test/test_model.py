import numpy as np
import pytest

from fcdmft import model


def test_cluster_hopping():
    h, u = model.get_hubbard_2d_ints(3., nx=2, ny=3, nkx=8, nky=6, t=0.7)
    kx, ky = np.meshgrid(np.arange(8)*2*np.pi/8, np.arange(6)*2*np.pi/6)
    free_bands = -1.4 * (np.cos(kx) + np.cos(ky))
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(h).ravel()), np.sort(free_bands.ravel()), atol=1e-12)
    # At (pi/2, 0), x-neighbors have an intra-cell bond and a bond across the boundary.
    np.testing.assert_allclose(h[2, 3, 0], -0.7 * (1 - 1j))
    np.testing.assert_array_equal(u[np.arange(6), np.arange(6), np.arange(6), np.arange(6)], 3.)
    assert np.count_nonzero(u) == 6
    with pytest.raises(ValueError, match='multiple'):
        model.get_hubbard_1d_ints(1., 3, nkx=8)


def test_free_cluster_dyson():
    h, eri = model.get_hubbard_1d_ints(0., 2, nkx=16)
    dmft = model.DMFT(h, eri, solver_type='scf').set(verbose=0).kernel(mu=0.)
    z = dmft.freqs + 1j*dmft.delta
    reference = np.linalg.inv(z[:, None, None, None]*np.eye(2) - h[None]).mean(axis=1)
    assert dmft.converged
    np.testing.assert_allclose(dmft.sigma, 0, atol=1e-10)
    np.testing.assert_allclose(dmft.get_gf_latt()[0], reference.transpose(1, 2, 0), atol=1e-12)
    assert dmft.get_ldos_latt().shape == (1, 2, len(z))


@pytest.mark.parametrize('builder,args,expected', [
    (model.get_hubbard_1d_ints, (2., 1, 24), [0.01484463, 0.19034276, 0.20164798, 0.18710597]),
    (model.get_hubbard_2d_ints, (2., 1, 1, 8, 6), [0.08831627, 0.11004780, 0.22943780, 0.14980558]),
])
def test_interacting_legacy_spectrum(builder, args, expected):
    # potato-model a49792e, restricted CCSD, three Gaussian bath energies, U/t=2.
    dmft = model.DMFT(*builder(*args), nbath=3, disc_type='gauss', solver_type='cc')
    dmft.set(verbose=0, conv_tol=1e-7, gmres_tol=1e-9).kernel(mu=1., delta=0.2)
    assert dmft.converged
    np.testing.assert_allclose(dmft.get_ldos_latt([-2., -1., 0., 1.])[0, 0], expected, atol=2e-6)


@pytest.mark.parametrize('solver_type', ['cc', 'ucc', 'fci'])
def test_anderson_exact_spectrum(solver_type):
    U, v = 2., 0.4
    aim = model.AIM(-U/2, U, [0.], [v]).set(solver_type=solver_type, verbose=0, gmres_tol=1e-10).kernel()
    w = np.array([-0.8, 0., 0.4])
    eta = np.array([0.2, 0.2, 0.13])
    z = w + 1j * eta
    # Exact self-energy of the symmetric two-site Anderson model.
    sigma = U/2 + (U/2)**2 * z / (z**2 - 9*v**2)
    gf = 1 / (z + U/2 - v**2/z - sigma)
    nspin = 2 if solver_type == 'ucc' else 1
    response = aim.get_gf_imp(w, eta)
    np.testing.assert_allclose(response[:, 0, 0], np.tile(gf, (nspin, 1)), atol=2e-8)
    np.testing.assert_allclose(aim.get_sigma_imp(w, eta, gf=response)[0, 0, 0], sigma, atol=2e-8)
    np.testing.assert_allclose(aim.get_sigma_imp(z, 0.)[0, 0, 0], sigma, atol=2e-8)
    np.testing.assert_allclose(aim.get_rdm_imp(spin_resolved=True)[:, 0, 0], [0.5, 0.5], atol=2e-8)
    np.testing.assert_allclose(aim.get_rdm_imp(), [[1.]], atol=2e-8)


@pytest.mark.parametrize('disc_type', ['direct', 'log', 'mix', 'gauss'])
def test_fixed_flat_bath(disc_type):
    aim = model.AIM.from_hybridization(-1., 2., -0.015j, 7, disc_type=disc_type, log_exp=3.)
    np.testing.assert_allclose(np.sum(aim.bath_v**2), 2 * 0.015/np.pi)
    np.testing.assert_allclose(aim.bath_e[0], -aim.bath_e[0, ::-1], atol=1e-13)


@pytest.mark.parametrize('h,bath_e,bath_v', [
    (-0.12, [-0.3, 0.02, 0.5], [0.15, 0.07, 0.11]),
    ([[-0.12, -0.21], [-0.21, 0.08]], [-0.3, 0.5], [[0.15, 0.07], [0.04, -0.11]]),
])
def test_fci_projected_resolvent(h, bath_e, bath_v):
    from fcdmft.solver.fcigf import FCIGF

    # Away from particle-hole symmetry, the IP and EA weights are distinct.
    aim = model.AIM(h, 0.4, bath_e, bath_v, 'fci')
    aim.set(verbose=0, gmres_tol=1e-11).kernel(nelec=4)
    z = np.array([-0.22 + 0.03j, 0.004j, 0.15 + 0.01j])
    solver = FCIGF(aim._corr, aim._scf, tol=aim.gmres_tol)
    orbs = range(4)
    gf = solver.ipfci_mo(orbs, orbs, z.conj(), 0.).conj() + solver.eafci_mo(orbs, orbs, z, 0.)
    coeff = aim._scf.mo_coeff[:aim.nao]
    expected = np.einsum('ip,pqw,jq->ijw', coeff, gf, coeff)
    np.testing.assert_allclose(aim.get_gf_imp(z, 0.)[0], expected, atol=1e-9, rtol=1e-9)


def test_empty_interval_and_electron_sector():
    aim = model.AIM.from_hybridization(2., 1., [0j, 0j, -0.1j], 2, freqs=[0., 1., 2.], disc_type='direct')
    np.testing.assert_allclose(aim.bath_e, [[0.5, 2.]])
    np.testing.assert_allclose(aim.bath_v[0, 0, 0], 0.)
    aim = model.AIM(2., 1., [3.], [0.2], solver_type='fci').set(verbose=0)
    aim.kernel(nelec=2)
    assert aim.get_rdm_imp()[0, 0] > 0.5
    aim.kernel(mu=0.)
    np.testing.assert_allclose(aim.get_rdm_imp(), [[0.]])
    np.testing.assert_allclose(aim.get_gf_imp([0.5]), aim.get_gf0_imp([0.5]), atol=1e-10)


def test_optimized_pole():
    freqs = np.linspace(-1., 1., 13)
    target = 0.16 / (freqs + 0.2j)
    aim = model.AIM.from_hybridization(-1., 2., target, 3, 'opt', freqs=freqs, delta=0.2)
    fit = (aim.bath_v[0, 0]**2 / (freqs[:, None] + 0.2j - aim.bath_e[0])).sum(axis=1)
    np.testing.assert_allclose(fit, target, atol=1e-6)


def test_target_filling():
    dmft = model.DMFT(*model.get_hubbard_1d_ints(0., nkx=24), nbath=3, solver_type='scf').set(verbose=0)
    dmft.kernel(mu=0.2)
    occupancy = dmft.get_rdm_imp()[0, 0]
    dmft.kernel(mu=0., occupancy=occupancy, mu_bounds=(0.05, 0.45))
    assert dmft.converged
    np.testing.assert_allclose(dmft.mu, 0.2, atol=1e-5)
    np.testing.assert_allclose(dmft.get_rdm_imp()[0, 0], occupancy, atol=1e-5)


def test_staggered_plaquette():
    h, eri = model.get_hubbard_2d_ints(4., 2, 2, 8, 8)
    alpha = np.array([0.7, 0.3, 0.3, 0.7])
    seed = np.array([np.diag(alpha), np.diag(1-alpha)])
    dmft = model.DMFT(h, eri, nbath=3, solver_type='uhf').set(verbose=0, delta=0.3)
    dmft.kernel(dm0=seed)
    assert dmft.converged
    up, down = dmft.impurity.get_rdm_imp(spin_resolved=True)
    m = np.diag(up-down)
    assert m[0] > 0.1
    np.testing.assert_allclose(m, [m[0], -m[0], -m[0], m[0]], atol=1e-5)


@pytest.mark.parametrize('solver_type', ['dmrg', 'dmrgsz'])
def test_block2_anderson_spectrum(solver_type):
    try:
        import block2.su2
    except ImportError as err:
        pytest.skip(str(err))
    aim = model.AIM(-1., 2., [0.], [0.4], solver_type=solver_type).set(verbose=0, max_memory=120)
    aim.dmrg_options.update(n_threads=1, gs_bond_dims=[16], gf_bond_dims=[16], cps_bond_dims=[16])
    aim.kernel()
    w = np.array([0.4, 0., 0.4])
    eta = np.array([0.13, 0.2, 0.13])
    z = w + 1j*eta
    exact = 1 / (z - 0.4**2/z - z/(z**2-9*0.4**2))
    gf = aim.get_gf_imp(w, eta)[:, 0, 0]
    np.testing.assert_allclose(gf, np.broadcast_to(exact, gf.shape), atol=1e-5)
    np.testing.assert_allclose(aim.get_rdm_imp(spin_resolved=True)[:, 0, 0], [0.5, 0.5], atol=1e-5)
