import unittest
from types import MethodType, SimpleNamespace
from unittest import mock

import numpy as np
import scipy.integrate
import scipy.linalg

from fcdmft.gw.pbc import kbse


class KnownValues(unittest.TestCase):
    def setUp(self):
        self.cell = SimpleNamespace(vol=125.0)
        self.bse = SimpleNamespace(
            cell=self.cell,
            kpts=np.zeros((8, 3)),
            nkpts=8,
            coulomb_correction=True,
            coulomb_head_model='spherical',
            coulomb_head=0.0,
        )

    def test_spherical_coulomb_weights(self):
        qcut = (6.0 * np.pi ** 2 / self.cell.vol / self.bse.nkpts) ** (1.0 / 3.0)
        head = kbse.KBSE._coulomb_head_value(self.bse)
        wing = kbse.KBSE._coulomb_wing_value(self.bse, head)
        self.assertAlmostEqual(head, 2.0 / np.pi * qcut, 14)
        self.assertAlmostEqual(
            wing,
            np.sqrt(self.cell.vol / (4.0 * np.pi ** 3)) * qcut ** 2,
            14,
        )

    def test_explicit_positive_coulomb_head(self):
        self.bse.coulomb_head_model = 0.25
        self.assertEqual(kbse.KBSE._coulomb_head_value(self.bse), 0.25)
        self.assertAlmostEqual(
            kbse.KBSE._coulomb_wing_value(self.bse, 0.25),
            np.sqrt(0.25 / self.bse.nkpts),
            14,
        )

    def test_unknown_coulomb_model_is_rejected(self):
        self.bse.coulomb_head_model = 'unsupported'
        with self.assertRaises(ValueError):
            kbse.KBSE._coulomb_head_value(self.bse)

    def test_public_api(self):
        self.assertEqual(
            kbse.__all__,
            ['KBSE', 'BSE', 'get_rho_response_static'],
        )


class _ScaledCell(object):
    def get_scaled_kpts(self, kpts):
        return np.asarray(kpts)


def _mesh(n, shift=0.0):
    grid = np.arange(n, dtype=float) / n + shift
    return np.asarray(np.meshgrid(grid, grid, grid, indexing='ij')).reshape(3, -1).T


class MomentumMaps(unittest.TestCase):
    def _check_mesh(self, kpts):
        qscaled, kminus, kplus, pair_q = kbse._kpoint_maps(
            _ScaledCell(), kpts,
        )
        nkpts = len(kpts)
        self.assertEqual(kminus.shape, (nkpts, nkpts))
        self.assertEqual(kplus.shape, (nkpts, nkpts))
        for iq, q in enumerate(qscaled):
            for ik, k in enumerate(kpts):
                km = kpts[kminus[iq, ik]]
                kp = kpts[kplus[iq, ik]]
                np.testing.assert_allclose(
                    kbse._wrap_scaled(km - k + q), 0.0, atol=1e-12,
                )
                np.testing.assert_allclose(
                    kbse._wrap_scaled(kp - k - q), 0.0, atol=1e-12,
                )
                self.assertEqual(kminus[iq, kplus[iq, ik]], ik)
        for ik in range(nkpts):
            for jk in range(nkpts):
                iq = pair_q[ik, jk]
                self.assertEqual(kminus[iq, ik], jk)

    def test_gamma_centered_mesh(self):
        self._check_mesh(_mesh(2))

    def test_uniformly_shifted_mesh(self):
        self._check_mesh(_mesh(3, shift=1.0 / 11.0))

    def test_incomplete_mesh_is_rejected(self):
        with self.assertRaises(ValueError):
            kbse._kpoint_maps(_ScaledCell(), _mesh(2)[:-1])


class FiniteQHelpers(unittest.TestCase):
    def test_option_validation(self):
        bse = SimpleNamespace(
            qkpt=1, nkpts=4, TDA=True,
            dielectric_wing=False, dielectric_correction=False,
            davidson_cache='auto', velocity_operator='full',
        )
        kbse.KBSE._check_supported_options(bse)
        bse.TDA = False
        with self.assertRaises(NotImplementedError):
            kbse.KBSE._check_supported_options(bse)
        bse.TDA = True
        bse.qkpt = 4
        with self.assertRaises(ValueError):
            kbse.KBSE._check_supported_options(bse)
        bse.qkpt = 0.5
        with self.assertRaises(TypeError):
            kbse.KBSE._check_supported_options(bse)
        bse.qkpt = 0
        bse.davidson_cache = 'unknown'
        with self.assertRaises(ValueError):
            kbse.KBSE._check_supported_options(bse)
        bse.davidson_cache = 'auto'
        bse.velocity_operator = 'position'
        with self.assertRaises(ValueError):
            kbse.KBSE._check_supported_options(bse)

    def test_transition_energy_uses_k_plus_q(self):
        bse = SimpleNamespace(
            _transition_kc=np.array([2, 0, 1]),
            _qp_energy=np.array([
                [-3.0, -1.0, 2.0, 4.0],
                [-2.0, -0.5, 3.0, 5.0],
                [-4.0, -1.5, 1.0, 6.0],
            ]),
            _occ=np.array([1]),
            _vir=np.array([2, 3]),
        )
        result = kbse.KBSE._transition_energy_block(bse, 0)
        np.testing.assert_allclose(result, [[2.0, 7.0]])

    def test_finite_q_direct_block_k_pairs(self):
        bse = SimpleNamespace(
            qkpt=1,
            _transition_kc=np.array([1, 2, 0]),
            _mo_coeff=np.arange(3 * 2 * 3, dtype=float).reshape(3, 2, 3),
            _occ=np.array([0]),
            _vir=np.array([1, 2]),
            _cderi=object(),
            kpts=np.arange(9, dtype=float).reshape(3, 3),
        )
        calls = []

        def transform(cderi, kpts, ki, kj, left, right):
            calls.append((ki, kj, left.shape[1], right.shape[1]))
            return np.zeros((5, left.shape[1], right.shape[1]), complex)

        with mock.patch.object(kbse, '_transform_cderi', side_effect=transform):
            loo, lvv, lovq = kbse.KBSE._active_direct_blocks(
                bse, 0, 2, with_transition=True,
            )
        self.assertEqual(calls, [
            (0, 2, 1, 1),  # occupied pair (kv1, kv2)
            (1, 0, 2, 2),  # virtual pair (kc1, kc2)
            (0, 1, 1, 2),  # external-Q transition (kv1, kc1)
        ])
        self.assertEqual(loo.shape, (5, 1, 1))
        self.assertEqual(lvv.shape, (5, 2, 2))
        self.assertEqual(lovq.shape, (5, 1, 2))

    def test_transition_reset_preserves_screening(self):
        screening = [np.eye(2)]
        bse = SimpleNamespace(
            _prepared=True,
            _cache_signature=(0,),
            _pair_cache=object(),
            _direct_rows=object(),
            _direct_k=object(),
            _davidson_cache_mode='transition',
            _lovq=object(),
            _transition_kv=np.array([0]),
            _transition_kc=np.array([0]),
            excitation_q_scaled=np.zeros(3),
            excitation_q_abs=np.zeros(3),
            A=np.eye(1), B=None, exci=np.zeros(1),
            X_vec=np.zeros(1), Y_vec=np.zeros(1),
            hermiticity_error=0.0, b_symmetry_error=None,
            eps_inv=screening,
        )
        kbse.KBSE._reset_transition_cache(bse)
        self.assertIs(bse.eps_inv, screening)
        self.assertIsNone(bse._pair_cache)
        self.assertIsNone(bse._direct_rows)
        self.assertIsNone(bse._direct_k)
        self.assertIsNone(bse._davidson_cache_mode)
        self.assertIsNone(bse._lovq)
        self.assertFalse(bse._prepared)

    def test_davidson_cache_auto_selection(self):
        cderi = SimpleNamespace(load=lambda *args: np.zeros((7, 3)))
        bse = SimpleNamespace(
            davidson_cache='auto', _cderi=cderi,
            kpts=np.zeros((2, 3)), _occ=np.arange(2), _vir=np.arange(3),
        )
        with mock.patch.object(kbse.lib.logger, 'info'):
            self.assertEqual(
                kbse.KBSE._choose_davidson_cache(bse), 'transition',
            )
            cderi.load = lambda *args: np.zeros((1, 3))
            self.assertEqual(
                kbse.KBSE._choose_davidson_cache(bse), 'factors',
            )
        bse.davidson_cache = 'w'
        self.assertEqual(kbse.KBSE._choose_davidson_cache(bse), 'transition')
        bse.davidson_cache = 'factor'
        self.assertEqual(kbse.KBSE._choose_davidson_cache(bse), 'factors')

    def test_transition_cache_streams_final_w_blocks(self):
        def direct_blocks(k1, k2, with_transition=False):
            loo = np.full((1, 1, 1), 1.0 + k1, complex)
            lvv = np.full((1, 1, 1), 2.0 + k2, complex)
            if with_transition:
                lovq = np.full((1, 1, 1), 5.0 + k1, complex)
                return loo, lvv, lovq
            return loo, lvv

        bse = SimpleNamespace(
            _direct_rows=None, _direct_k=None, _lovq=None,
            _davidson_cache_mode=None, _pair_cache=None,
            nkpts=2, _dim_k=1, _dim=2, max_memory=1000.0, qkpt=1,
            _pair_q=np.array([[0, 1], [1, 0]]),
            eps_inv=[np.array([[9.0]]), np.array([[4.0]])],
            eps_inv_body_q0=np.array([[2.0]]),
            _active_direct_blocks=direct_blocks,
            _add_q0_charge_mode=lambda *args: None,
        )
        bse._gather_lovq = MethodType(kbse.KBSE._gather_lovq, bse)
        with mock.patch.object(kbse.lib.logger, 'info'):
            kbse.KBSE._prepare_transition_cache(bse)
        np.testing.assert_allclose(bse._direct_rows, [[2.0, 6.0], [8.0, 6.0]])
        np.testing.assert_array_equal(bse._direct_k, [0, 1])
        np.testing.assert_allclose(bse._lovq[0], 5.0)
        np.testing.assert_allclose(bse._lovq[1], 6.0)
        self.assertEqual(bse._davidson_cache_mode, 'transition')
        self.assertIsNone(bse._pair_cache)

    def test_factor_cache_fallback(self):
        def direct_blocks(k1, k2, with_transition=False):
            loo = np.full((1, 1, 1), 1.0 + k1, complex)
            lvv = np.full((1, 1, 1), 2.0 + k2, complex)
            if with_transition:
                return loo, lvv, np.ones((1, 1, 1), complex)
            return loo, lvv

        bse = SimpleNamespace(
            _pair_cache=None, _lovq=None, _davidson_cache_mode=None,
            nkpts=2, max_memory=1000.0, qkpt=1,
            _active_direct_blocks=direct_blocks,
        )
        bse._gather_lovq = MethodType(kbse.KBSE._gather_lovq, bse)
        with mock.patch.object(kbse.lib.logger, 'info'):
            kbse.KBSE._prepare_pair_cache(bse)
        self.assertEqual(bse._davidson_cache_mode, 'factors')
        np.testing.assert_allclose(bse._pair_cache[1][0][0], 2.0)
        np.testing.assert_allclose(bse._pair_cache[1][0][1], 2.0)
        self.assertEqual(len(bse._lovq), 2)

    def test_transition_cache_matvec(self):
        bse = SimpleNamespace(
            nkpts=2, _occ=np.array([0]), _vir=np.array([1]), _dim_k=1,
            _davidson_cache_mode='transition',
            _direct_rows=np.array([[2.0, 6.0], [8.0, 6.0]], complex),
            _direct_k=np.array([0, 1]), _lovq=None,
            _transition_energy_block=lambda k: np.array([[10.0 + k]]),
        )
        vector = np.array([1.0 + 2.0j, -0.5j])
        result = kbse.KBSE._tda_matvec(bse, vector, 0.0)
        expected = (
            -np.dot(bse._direct_rows, vector)
            + np.array([10.0, 11.0]) * vector
        )
        np.testing.assert_allclose(result, expected)


def _random_full_bse(rng, dim, ndeg=3):
    """Hermitian A and complex-symmetric B with an exactly ``ndeg``-fold lowest root."""
    unitary = scipy.linalg.qr(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))[0]
    diag = np.r_[np.full(ndeg, 1.0), np.linspace(1.3, 3.0, dim - ndeg)]
    coupling = np.r_[np.full(ndeg, 0.2), rng.uniform(0.0, 0.3, dim - ndeg)]
    return (unitary * diag) @ unitary.conj().T, (unitary * coupling) @ unitary.T


class FullBSESolver(unittest.TestCase):
    def setUp(self):
        self.amat, self.bmat = _random_full_bse(np.random.default_rng(3), 12)
        self.hmat = np.block([[self.amat, self.bmat], [-self.bmat.conj(), -self.amat.conj()]])

    def test_hermitian_reformulation(self):
        exci, x, y = kbse._full_bse_eigh(self.amat, self.bmat, 12)
        ref = np.sort(np.linalg.eigvals(self.hmat).real)[12:]
        np.testing.assert_allclose(exci, ref, atol=1e-10)
        z = np.hstack([x, y])
        np.testing.assert_allclose(self.hmat @ z.T, z.T * exci, atol=1e-10)
        metric = x.conj() @ x.T - y.conj() @ y.T
        np.testing.assert_allclose(metric, np.eye(12), atol=1e-10)

    def test_indefinite_matrix_is_rejected(self):
        self.assertIsNone(kbse._full_bse_eigh(self.amat - 2.0 * np.eye(12), self.bmat, 3))

    def test_eig_fallback_is_metric_orthonormalized(self):
        eig, vec = scipy.linalg.eig(self.hmat)
        good = np.where(eig.real > 0.0)[0]
        good = good[np.argsort(eig[good].real)]
        exci = eig[good].real
        x, y = vec[:12, good].T, vec[12:, good].T
        norm = np.sqrt(np.einsum('si,si->s', x.conj(), x).real - np.einsum('si,si->s', y.conj(), y).real)
        x, y = kbse._metric_orthonormalize(exci, x / norm[:, None], y / norm[:, None])
        np.testing.assert_allclose(x.conj() @ x.T - y.conj() @ y.T, np.eye(12), atol=1e-8)

    def test_tda_degenerate_ritz_vectors_are_orthonormalized(self):
        # Mimics ARPACK's non-Hermitian driver: valid but non-orthogonal Ritz
        # vectors inside a degenerate eigenspace of a Hermitian TDA matrix.
        rng = np.random.default_rng(13)
        exact = np.linalg.eigh(self.amat)[1][:, :4].T
        mix = np.eye(4, dtype=np.complex128)
        mix[:3, :3] += 0.3 * (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        x = mix @ exact
        x /= np.linalg.norm(x, axis=1)[:, None]
        exci = np.einsum('si,ij,sj->s', x.conj(), self.amat, x).real
        x, y = kbse._metric_orthonormalize(exci, x, np.zeros_like(x))
        np.testing.assert_allclose(x.conj() @ x.T, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(x @ self.amat.T, x * exci[:, None], atol=1e-12)
        self.assertFalse(np.any(y))


class OpticalMoments(unittest.TestCase):
    def test_pairing_static_response_and_sum_rule(self):
        # 2 sum_S |t_S|^2 / w_S = G^+ M^-1 G and sum_S w_S |t_S|^2 = G_-^+ M G_- / 2,
        # with t_S = sum (X r + Y r*), G = (r*; r), G_- = (r*; -r), M = [[A, B], [B*, A*]].
        rng = np.random.default_rng(5)
        nkpts, nocc, nvir = 2, 2, 3
        dim = nkpts * nocc * nvir
        amat, bmat = _random_full_bse(rng, dim)
        exci, x, y = kbse._full_bse_eigh(amat, bmat, dim)
        shape = (dim, nkpts, nocc, nvir)
        op = rng.normal(size=(nkpts, 3, nocc, nvir)) + 1j * rng.normal(size=(nkpts, 3, nocc, nvir))
        moments = kbse._get_transition_moments(x.reshape(shape), y.reshape(shape), op)
        mmat = np.block([[amat, bmat], [bmat.conj(), amat.conj()]])
        for comp in range(3):
            r = op[:, comp].reshape(-1)
            weight = np.abs(moments[:, comp]) ** 2 * nkpts / 2.0
            gvec = np.concatenate([r.conj(), r])
            static = np.real(gvec.conj() @ np.linalg.solve(mmat, gvec))
            self.assertAlmostEqual(2.0 * np.sum(weight / exci), static, 10)
            gvec = np.concatenate([r.conj(), -r])
            self.assertAlmostEqual(np.sum(exci * weight), 0.5 * np.real(gvec.conj() @ mmat @ gvec), 10)

    def test_independent_particle_limit(self):
        rng = np.random.default_rng(7)
        nkpts, nocc, nvir, vol = 2, 1, 2, 80.0
        e_occ = rng.uniform(-1.0, -0.5, (nkpts, nocc))
        e_vir = rng.uniform(0.3, 1.0, (nkpts, nvir))
        vel = rng.normal(size=(nkpts, 3, nocc, nvir)) + 1j * rng.normal(size=(nkpts, 3, nocc, nvir))
        dip = kbse._velocity_to_dipole(vel, e_occ, e_vir)
        de = (e_vir[:, None, :] - e_occ[:, :, None]).reshape(-1)
        order = np.argsort(de)
        exci = de[order]
        x = np.eye(de.size)[order].reshape(-1, nkpts, nocc, nvir)
        d_len = kbse._get_transition_moments(x, np.zeros_like(x), dip)
        d_vel = kbse._get_transition_moments(x, None, vel)
        f_len = kbse._get_oscillator_strength(exci, d_len, 'length')
        np.testing.assert_allclose(f_len, kbse._get_oscillator_strength(exci, d_vel, 'velocity'), rtol=1e-12)
        r2 = np.sum(np.abs(dip) ** 2, axis=1).reshape(-1)[order]
        np.testing.assert_allclose(f_len, 2.0 / 3.0 * exci * 2.0 / nkpts * r2, rtol=1e-12)
        eps_inf = kbse._get_static_dielectric(exci, d_len, vol)
        rx2 = np.abs(dip[:, 0]).reshape(-1)[order] ** 2
        self.assertAlmostEqual(eps_inf[0], 1.0 + 16.0 * np.pi / (vol * nkpts) * np.sum(rx2 / exci), 12)

    def test_spectrum_normalization(self):
        exci = np.array([0.3, 0.5])
        moments = np.array([[0.2 + 0.1j, 0.0, 0.3], [0.1, 0.4j, 0.0]])
        omega = np.linspace(0.0, 1.5, 30001)
        eps2 = kbse._get_absorption_spectrum(omega, exci, moments, 50.0, 0.01, 'length', 'gaussian')
        integral = scipy.integrate.trapezoid(omega[:, None] * eps2, omega, axis=0)
        expected = 2.0 * np.pi**2 / 50.0 * np.sum(2.0 * exci[:, None] * np.abs(moments) ** 2, axis=0)
        np.testing.assert_allclose(integral, expected, rtol=1e-6)
        lorentz = kbse._get_absorption_spectrum(omega[1:], exci, moments, 50.0, 0.01, 'velocity')
        self.assertTrue(np.all(np.isfinite(lorentz)))
        with self.assertRaises(ValueError):
            kbse._get_absorption_spectrum(omega, exci, moments, 50.0, 0.0)

    def test_degenerate_groups(self):
        groups = kbse._group_degenerate(np.array([0.1, 0.1 + 1e-7, 0.2, 0.3, 0.3]), tol=1e-5)
        self.assertEqual([g.tolist() for g in groups], [[0, 1], [2], [3, 4]])

    def test_kbse_transition_dipole_wiring(self):
        rng = np.random.default_rng(11)
        nkpts, nocc, nvir = 2, 1, 2
        vel = rng.normal(size=(nkpts, 3, nocc, nvir)) + 1j * rng.normal(size=(nkpts, 3, nocc, nvir))
        x = rng.normal(size=(3, nkpts, nocc, nvir)) + 1j * rng.normal(size=(3, nkpts, nocc, nvir))
        bse = SimpleNamespace(
            exci=np.array([0.2, 0.3, 0.4]),
            X_vec=x,
            Y_vec=0.1 * x.conj(),
            multi='s',
            qkpt=0,
            oscillator_gauge='length',
            _occ=np.array([0]),
            _vir=np.array([1, 2]),
            _mf_energy=np.array([[-0.5, 0.2, 0.4], [-0.6, 0.3, 0.5]]),
            _ensure_prepared=lambda: None,
            _active_velocity=lambda: vel,
        )
        dip = kbse._velocity_to_dipole(vel, bse._mf_energy[:, :1], bse._mf_energy[:, 1:])
        np.testing.assert_allclose(
            kbse.KBSE.get_transition_dipole(bse), kbse._get_transition_moments(x, bse.Y_vec, dip), rtol=1e-12
        )
        np.testing.assert_allclose(
            kbse.KBSE.get_transition_dipole(bse, 'velocity'),
            kbse._get_transition_moments(x, bse.Y_vec, vel),
            rtol=1e-12,
        )
        with self.assertRaises(ValueError):
            kbse.KBSE.get_transition_dipole(bse, 'acceleration')
        bse.qkpt = 1
        self.assertFalse(np.any(kbse.KBSE.get_transition_dipole(bse)))
        bse.qkpt, bse.multi = 0, 't'
        self.assertFalse(np.any(kbse.KBSE.get_transition_dipole(bse)))


class VelocityOperator(unittest.TestCase):
    def test_hermitian_and_grid_consistent(self):
        from pyscf.pbc import gto

        cell = gto.Cell()
        cell.build(
            a=1.7834 * (np.ones((3, 3)) - np.eye(3)),
            atom='C 0 0 0; C 0.8917 0.8917 0.8917',
            basis='gth-szv',
            pseudo='gth-pade',
            verbose=0,
        )
        kpts = cell.make_kpts([2, 1, 1], scaled_center=[0.1, 0.2, 0.3])
        eye = [np.eye(cell.nao_nr())] * len(kpts)
        full = kbse._get_velocity_mo(cell, kpts, eye, eye, velocity='full')
        momentum = kbse._get_velocity_mo(cell, kpts, eye, eye, velocity='momentum', max_memory=1e-3)
        grid = kbse._get_velocity_mo(cell, kpts, eye, eye, velocity='grid', grid_level=5)
        np.testing.assert_allclose(full, full.conj().transpose(0, 1, 3, 2), atol=1e-12)
        np.testing.assert_allclose(momentum, grid, atol=2e-3)
        self.assertGreater(np.linalg.norm(full - momentum), 1e-3)


if __name__ == '__main__':
    unittest.main()
