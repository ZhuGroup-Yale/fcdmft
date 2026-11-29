import io
import unittest
from types import SimpleNamespace

import numpy as np

from fcdmft.gw.mol import bse as mol_bse
from fcdmft.gw.pbc import bse as pbc_bse


class FiniteSizeWeights(unittest.TestCase):
    def setUp(self):
        self.obj = SimpleNamespace(
            cell=SimpleNamespace(vol=125.0),
            coulomb_correction=True,
            coulomb_head_model='spherical',
            coulomb_head=0.0,
        )

    def test_spherical_weights_match_kbse_nk_one(self):
        qcut = (6.0 * np.pi ** 2 / self.obj.cell.vol) ** (1.0 / 3.0)
        head = pbc_bse.BSE._coulomb_head_value(self.obj)
        wing = pbc_bse.BSE._coulomb_wing_value(self.obj, head)
        self.assertAlmostEqual(head, 2.0 / np.pi * qcut, 14)
        self.assertAlmostEqual(
            wing,
            np.sqrt(self.obj.cell.vol / (4.0 * np.pi ** 3)) * qcut ** 2,
            14,
        )

    def test_numerical_head(self):
        self.obj.coulomb_head_model = 0.25
        self.assertEqual(pbc_bse.BSE._coulomb_head_value(self.obj), 0.25)
        self.assertEqual(pbc_bse.BSE._coulomb_wing_value(self.obj, 0.25), 0.5)


class Contraction(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.nocc = np.array([2])
        self.mo_energy = np.array([[-1.2, -0.7, 0.4, 1.1]])
        self.lia = [rng.normal(size=(3, 2, 2))]
        self.laa = [rng.normal(size=(3, 2, 2))]
        self.lii = [rng.normal(size=(3, 2, 2))]
        self.lii_bar, self.lia_bar = mol_bse._get_lpq_bar_by_block(
            self.nocc, self.mo_energy, self.lii, self.lia,
        )
        self.tri = rng.normal(size=(4, 4))

    def test_correction_off_is_molecular_contraction(self):
        obj = SimpleNamespace(coulomb_correction=False)
        got = pbc_bse.BSE.contract(
            obj, 's', self.nocc, self.mo_energy, self.lia, self.laa,
            self.lii_bar, self.lia_bar, self.tri, TDA=False,
        )
        ref = mol_bse._bse_contraction(
            's', self.nocc, self.mo_energy, self.lia, self.laa,
            self.lii_bar, self.lia_bar, self.tri, TDA=False,
        )
        np.testing.assert_allclose(got[0], ref[0], atol=1e-13)
        np.testing.assert_allclose(got[1], ref[1], atol=1e-13)

    def test_head_and_wing_low_rank_action(self):
        wing = np.array([0.12, -0.07, 0.03])
        obj = SimpleNamespace(
            coulomb_correction=True,
            coulomb_head=0.4,
            eps_inv_head=0.6,
            coulomb_wing=0.2,
            eps_inv_wing=wing,
            _finite_lii=self.lii[0],
        )
        got_apb, got_amb, _ = pbc_bse.BSE.contract(
            obj, 't', self.nocc, self.mo_energy, self.lia, self.laa,
            self.lii_bar, self.lia_bar, self.tri, TDA=False,
        )
        ref_apb, ref_amb, _ = mol_bse._bse_contraction(
            't', self.nocc, self.mo_energy, self.lia, self.laa,
            self.lii_bar, self.lia_bar, self.tri, TDA=False,
        )
        cvv = np.einsum('P,Pab->ab', wing, self.laa[0])
        doo = np.einsum('Pij,P->ij', self.lii[0], wing)
        cvv = (cvv + cvv.T) * 0.5
        doo = (doo + doo.T) * 0.5
        for ivec, vector in enumerate(self.tri):
            z = vector.reshape(2, 2)
            correction = 0.4 * 0.6 * z + 0.2 * (
                np.dot(doo, z) + np.dot(z, cvv.T)
            )
            ref_apb[ivec] -= correction.ravel()
            ref_amb[ivec] -= correction.ravel()
        np.testing.assert_allclose(got_apb, ref_apb, atol=1e-13)
        np.testing.assert_allclose(got_amb, ref_amb, atol=1e-13)


class FakePeriodicGW(unittest.TestCase):
    def test_dense_and_davidson_without_finite_size(self):
        rng = np.random.default_rng(11)
        cell = SimpleNamespace(
            vol=100.0, dimension=3, verbose=0, max_memory=1000,
            stdout=io.StringIO(),
        )
        mf = SimpleNamespace(
            cell=cell, mol=cell, kpt=np.zeros(3),
            mo_energy=np.array([-1.0, -0.5, 0.4, 0.9]),
            mo_occ=np.array([2.0, 2.0, 0.0, 0.0]),
            with_df=None,
        )
        lpq = rng.normal(size=(5, 4, 4)) * 0.05
        lpq = (lpq + lpq.transpose(0, 2, 1)) * 0.5
        gw = SimpleNamespace(
            _scf=mf, mol=cell, mo_energy=mf.mo_energy.copy(),
            mo_coeff=np.eye(4), Lpq=lpq,
            frozen=None, max_memory=1000,
            get_frozen_mask=lambda: np.ones(4, dtype=bool),
        )
        obj = pbc_bse.BSE(gw)
        obj.coulomb_correction = False
        obj.TDA = True
        obj.nroot = 2
        obj.init_ntri = 2
        obj.max_vec = 12
        dense = obj.full_diagonalization('s')[0][:2].copy()
        obj.nroot = 2
        davidson = obj.kernel('s')[0]
        np.testing.assert_allclose(davidson, dense, atol=1e-9)

        obj.TDA = False
        full_dense = obj.full_diagonalization('t')[0][:2].copy()
        obj.nroot = 2
        full_davidson = obj.kernel('t')[0]
        np.testing.assert_allclose(full_davidson, full_dense, atol=1e-9)

        # Gamma-point oscillator strengths: D = sqrt(2) sum (X + Y) r, r = i v / dE.
        self.assertFalse(np.any(obj.get_oscillator_strength()[1]))
        exci, xvec, yvec = obj.full_diagonalization('s')
        velocity = 1j * rng.normal(size=(3, 2, 2))
        obj._q0_momentum = velocity
        dipole, strength = obj.get_oscillator_strength()
        de = mf.mo_energy[2:][None, :] - mf.mo_energy[:2][:, None]
        ref = np.sqrt(2.0) * np.einsum('sia,xia->xs', xvec[0] + yvec[0], (1j * velocity / de).real)
        np.testing.assert_allclose(dipole, ref, atol=1e-12)
        np.testing.assert_allclose(strength, 2.0 / 3.0 * exci * np.sum(ref**2, axis=0), atol=1e-12)
        f_vel = obj.get_oscillator_strength('velocity')[1]
        self.assertEqual(f_vel.shape, strength.shape)
        obj.velocity_operator = 'momentum'
        with self.assertRaises(RuntimeError):
            obj.get_transition_dipole()


if __name__ == '__main__':
    unittest.main()
