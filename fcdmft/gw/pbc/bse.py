r"""Gamma-point Bethe--Salpeter equation for periodic supercells.

The iterative eigensolvers, restart machinery, and analysis routines are
inherited from :mod:`fcdmft.gw.mol.bse`.  This module supplies only the
periodic density-fitting transformation and the long-wavelength Coulomb and
dielectric corrections required for a three-dimensional supercell.
"""

import time

import numpy as np
import scipy.linalg

from pyscf import lib
from pyscf.data import nist
from pyscf.pbc.tools import pbc as pbc_tools

from fcdmft.gw.mol import bse as mol_bse
from fcdmft.gw.pbc import kbse


def _hermitian_inverse(matrix, threshold=1e-11):
    """Return the inverse and eigenvalues of a positive Hermitian matrix."""
    matrix = (matrix + matrix.conj().T) * 0.5
    eig = scipy.linalg.eigvalsh(matrix)
    if eig[0] <= threshold:
        raise np.linalg.LinAlgError(
            'Static dielectric matrix is not positive definite; smallest eigenvalue %.6e.' % eig[0]
        )
    inverse = scipy.linalg.solve(
        matrix,
        np.eye(matrix.shape[0], dtype=np.complex128),
        assume_a='her',
        check_finite=False,
    )
    return inverse, eig


def _as_real(array, name, tolerance=1e-9):
    """Convert a Gamma-point tensor to real form with a phase diagnostic."""
    array = np.asarray(array)
    if np.iscomplexobj(array):
        scale = max(float(np.max(np.abs(array))), 1.0)
        error = float(np.max(np.abs(array.imag))) / scale
        if error > tolerance:
            raise ValueError('%s has a non-negligible imaginary component (%.3e).' % (name, error))
        array = array.real
    return np.ascontiguousarray(array, dtype=np.double)


class BSE(mol_bse.BSE):
    """Spin-restricted Gamma-point periodic BSE.

    Parameters
    ----------
    gw : :class:`fcdmft.gw.pbc.gw_ac.GWAC`
        A completed Gamma-point periodic GW calculation.
    frozen : optional
        Override the frozen-orbital setting of ``gw``.
    """

    def __init__(self, gw, frozen=None):
        if gw is None or not hasattr(gw, '_scf'):
            raise TypeError('Periodic BSE must be initialized with a GW object.')
        mf = gw._scf
        cell = getattr(mf, 'cell', getattr(mf, 'mol', None))
        if cell is None or not hasattr(cell, 'vol'):
            raise TypeError('A periodic PySCF mean-field object is required.')
        if getattr(cell, 'dimension', 3) != 3:
            raise NotImplementedError('Periodic BSE currently supports only 3D cells.')
        kpt = np.asarray(getattr(mf, 'kpt', np.zeros(3)))
        if np.max(np.abs(kpt)) > 1e-9:
            raise NotImplementedError('This module supports only the Gamma point.')
        if np.asarray(gw.mo_energy).ndim != 1:
            raise NotImplementedError('Only spin-restricted periodic GW is supported.')

        old_frozen = getattr(gw, 'frozen', None)
        if frozen is not None:
            gw.frozen = frozen
        try:
            if hasattr(gw, 'get_frozen_mask'):
                mask = np.asarray(gw.get_frozen_mask(), dtype=bool)
            else:
                mask = np.ones(len(gw.mo_energy), dtype=bool)
        finally:
            if frozen is not None:
                gw.frozen = old_frozen
        self.frozen = old_frozen if frozen is None else frozen

        mo_coeff = np.asarray(gw.mo_coeff)[:, mask]
        mo_energy = np.asarray(gw.mo_energy)[mask]
        mf_energy = np.asarray(mf.mo_energy)[mask]
        mo_occ = np.asarray(mf.mo_occ)[mask]
        computed_orbitals = getattr(gw, 'orbs', None)
        if computed_orbitals is not None:
            required = np.flatnonzero(mask)
            computed_orbitals = np.asarray(list(computed_orbitals), dtype=int)
            if not np.all(np.isin(required, computed_orbitals)):
                raise ValueError(
                    'GW quasiparticle energies were not computed for every '
                    'non-frozen BSE orbital.'
                )
        if np.any((mo_occ > 1e-8) & (np.abs(mo_occ - 2.0) > 1e-8)):
            raise NotImplementedError('Fractional occupations are not supported.')
        nocc = int(np.count_nonzero(mo_occ > 1e-8))
        if nocc == 0 or nocc == len(mo_energy):
            raise ValueError('BSE requires occupied and virtual orbitals.')

        lpq = getattr(gw, 'Lpq', None)
        if lpq is None or np.asarray(lpq).shape[-1] != len(mo_energy):
            lpq = gw.ao2mo(mo_coeff)
        lpq = _as_real(lpq, 'Gamma-point density-fitting integrals')
        if lpq.ndim != 3 or lpq.shape[1:] != (len(mo_energy),) * 2:
            raise ValueError('The periodic GW density-fitting matrix is inconsistent.')

        super().__init__(nocc=nocc, mo_energy=mo_energy, Lpq=lpq, verbose=getattr(cell, 'verbose', 5))
        self.gw = gw
        self._scf = self.mf = mf
        self.mol = self.cell = cell
        self.stdout = cell.stdout
        self.max_memory = getattr(gw, 'max_memory', cell.max_memory)
        self.with_df = getattr(gw, 'with_df', getattr(mf, 'with_df', None))
        self.mo_coeff = mo_coeff[np.newaxis]
        self._mf_energy = mf_energy
        self._kpt = np.zeros(3)

        # Keep these names and defaults identical to KBSE.
        self.coulomb_correction = True
        self.coulomb_head_model = 'spherical'
        self.dielectric_correction = True
        self.dielectric_wing = False
        self.q0_directions = np.eye(3)
        self.q0_step = 1e-3
        self.q0_grid_level = 4
        self.dielectric_eig_threshold = 1e-11
        self.velocity_operator = 'full'  # full (p - i[r, V_NL]), momentum (p), or grid (legacy Becke-grid p)
        self.oscillator_gauge = 'length'  # length (r = i v / dE_MF) or velocity

        self.coulomb_head = 0.0
        self.coulomb_wing = 0.0
        self.eps_inv = None
        self.eps_eig = None
        self.eps_inv_head = 1.0
        self.eps_inv_wing = None
        self.eps_inv_body_q0 = None
        self.eps00 = None
        self._q0_momentum = None
        self._finite_signature = None
        self._finite_lia = None
        self._finite_lii = None
        self._keys.update([
            'coulomb_correction', 'coulomb_head_model',
            'dielectric_correction', 'dielectric_wing', 'q0_directions',
            'q0_step', 'q0_grid_level', 'velocity_operator', 'oscillator_gauge',
        ])

    def _configuration_signature(self):
        model = self.coulomb_head_model
        if isinstance(model, (float, int, np.floating, np.integer)):
            model = float(model)
        else:
            model = str(model).lower()
        return (
            bool(self.coulomb_correction), model,
            bool(self.dielectric_correction), bool(self.dielectric_wing),
            tuple(np.asarray(self.q0_directions, dtype=float).ravel()),
            float(self.q0_step), int(self.q0_grid_level), str(self.velocity_operator),
        )

    def reset(self):
        """Discard finite-size and solver results while retaining DF integrals."""
        self.coulomb_head = 0.0
        self.coulomb_wing = 0.0
        self.eps_inv = None
        self.eps_eig = None
        self.eps_inv_head = 1.0
        self.eps_inv_wing = None
        self.eps_inv_body_q0 = None
        self.eps00 = None
        self._q0_momentum = None
        self._finite_signature = None
        self._finite_lia = None
        self._finite_lii = None
        self.exci = self.X_vec = self.Y_vec = None
        return self

    def _check_options(self):
        if self.dielectric_wing and not self.dielectric_correction:
            raise ValueError('dielectric_wing=True requires dielectric_correction=True.')
        directions = np.asarray(self.q0_directions, dtype=float).reshape(-1, 3)
        if not len(directions) or np.any(np.linalg.norm(directions, axis=1) < 1e-14):
            raise ValueError('Every q->0 direction must be nonzero.')
        if self.q0_step <= 0:
            raise ValueError('q0_step must be positive.')
        if self.velocity_operator not in kbse._VELOCITY_OPERATORS:
            raise ValueError(f'velocity_operator must be one of {kbse._VELOCITY_OPERATORS}.')

    def _coulomb_head_value(self):
        if not self.coulomb_correction:
            return 0.0
        model = self.coulomb_head_model
        if isinstance(model, (float, int, np.floating, np.integer)):
            value = float(model)
            if value <= 0:
                raise ValueError('A numerical Coulomb head must be positive.')
            return value
        model = str(model).lower()
        if model == 'ewald':
            return float(pbc_tools.madelung(self.cell, np.zeros((1, 3))))
        if model == 'spherical':
            qcut = (6.0 * np.pi ** 2 / self.cell.vol) ** (1.0 / 3.0)
            return float(2.0 / np.pi * qcut)
        raise ValueError('Unknown Coulomb head model %r.' % self.coulomb_head_model)

    def _coulomb_wing_value(self, head_value=None):
        if not self.coulomb_correction:
            return 0.0
        model = self.coulomb_head_model
        if isinstance(model, str) and model.lower() == 'spherical':
            qcut = (6.0 * np.pi ** 2 / self.cell.vol) ** (1.0 / 3.0)
            return float(
                np.sqrt(self.cell.vol / (4.0 * np.pi ** 3)) * qcut ** 2
            )
        if head_value is None:
            head_value = self.coulomb_head
        return float(np.sqrt(head_value))

    def _velocity_mo(self):
        """Occupied--virtual velocity matrices, shape (3, nocc, nvir)."""
        if self._q0_momentum is None:
            coeff = self.mo_coeff[0]
            self._q0_momentum = kbse._get_velocity_mo(
                self.cell,
                self._kpt,
                [coeff[:, : self.nocc[0]]],
                [coeff[:, self.nocc[0] :]],
                velocity=self.velocity_operator,
                grid_level=self.q0_grid_level,
                max_memory=self.max_memory,
            )[0]
        return self._q0_momentum

    def _qij(self, q_abs):
        """Long-wavelength occupied--virtual densities from the velocity operator."""
        q_abs = np.asarray(q_abs, dtype=float)
        if np.linalg.norm(q_abs) < 1e-14:
            raise ValueError('The long-wavelength probe q cannot be zero.')
        q_momentum = lib.einsum('x,xia->ia', q_abs, self._velocity_mo())
        de = (
            self._mf_energy[self.nocc[0]:][None, :]
            - self._mf_energy[:self.nocc[0]][:, None]
        )
        return (q_momentum / de) / np.sqrt(self.cell.vol)

    def _body_inverse(self, lia):
        naux = lia.shape[0]
        de = self._mf_energy[: self.nocc[0], None] - self._mf_energy[None, self.nocc[0] :]
        polar = 4.0 * np.dot((lia * (1.0 / de)[None]).reshape(naux, -1), lia.reshape(naux, -1).conj().T)
        eps = np.eye(naux, dtype=np.complex128) - polar
        return _hermitian_inverse(eps, self.dielectric_eig_threshold)

    def build_finite_size(self, lia=None):
        """Build the static dielectric body and q->0 head and wings."""
        self._check_options()
        signature = self._configuration_signature()
        if self._finite_signature == signature and self.eps_inv_body_q0 is not None:
            return self.coulomb_head, self.eps_inv_head, self.eps_inv_wing
        if self._finite_signature is not None and self._finite_signature != signature:
            self._q0_momentum = None
        if lia is None:
            lia = self.Lpq[0, :, :self.nocc[0], self.nocc[0]:]
        lia = np.asarray(lia)
        body_inverse, body_eig = self._body_inverse(lia)
        self.eps_inv = body_inverse
        self.eps_eig = body_eig
        self.coulomb_head = self._coulomb_head_value()
        self.coulomb_wing = self._coulomb_wing_value(self.coulomb_head)

        naux = lia.shape[0]
        if not self.coulomb_correction:
            head = 1.0
            wing = np.zeros(naux, dtype=np.complex128)
            body = body_inverse
            eps00_values = []
        else:
            heads, wings, bodies, eps00_values = [], [], [], []
            de = self._mf_energy[: self.nocc[0], None] - self._mf_energy[None, self.nocc[0] :]
            directions = np.asarray(self.q0_directions, dtype=float).reshape(-1, 3)
            for direction in directions:
                q_scaled = self.q0_step * direction / np.linalg.norm(direction)
                q_abs = np.asarray(self.cell.get_abs_kpts(q_scaled))
                qnorm = np.linalg.norm(q_abs)
                qij = self._qij(q_abs)
                pi00 = 4.0 * np.einsum('ia,ia,ia->', 1.0 / de, qij.conj(), qij)
                eps00 = 1.0 - 4.0 * np.pi / qnorm ** 2 * pi00
                eps00_values.append(eps00)
                if self.dielectric_correction:
                    pi_p0 = 4.0 * np.einsum('Pia,ia,ia->P', lia, 1.0 / de, qij.conj())
                    eps_p0 = -np.sqrt(4.0 * np.pi) / qnorm * pi_p0
                    dinv_c = np.dot(body_inverse, eps_p0)
                    hval = 1.0 / (eps00 - np.vdot(eps_p0, dinv_c))
                    if self.dielectric_wing:
                        wval = -hval * dinv_c
                        bval = body_inverse + hval * np.outer(dinv_c, dinv_c.conj())
                    else:
                        wval = np.zeros(naux, dtype=np.complex128)
                        bval = body_inverse
                else:
                    hval = 1.0 / eps00
                    wval = np.zeros(naux, dtype=np.complex128)
                    bval = body_inverse
                heads.append(hval)
                wings.append(wval)
                bodies.append(bval)
            head = np.mean(heads)
            wing = np.mean(wings, axis=0)
            body = np.mean(bodies, axis=0)
            body = (body + body.conj().T) * 0.5

        self.eps_inv_head = np.real_if_close(head).item()
        self.eps_inv_wing = np.asarray(wing)
        self.eps_inv_body_q0 = np.asarray(body)
        self.eps00 = eps00_values
        self._finite_signature = signature
        lib.logger.info(self, 'Coulomb q=0 charge-mode weight = %.12f Ha', self.coulomb_head)
        lib.logger.info(self, 'Coulomb q=0 one-wing weight = %.12f', self.coulomb_wing)
        lib.logger.info(self, 'inverse dielectric q->0 head = %s', str(self.eps_inv_head))
        lib.logger.info(self, 'inverse dielectric q->0 wing norm = %.12e', np.linalg.norm(self.eps_inv_wing))
        return self.coulomb_head, self.eps_inv_head, self.eps_inv_wing

    def get_lpq_bar_by_block(self, nocc, mo_energy, Lii, Lia):
        """Build periodic screened factors for molecular-style contractions."""
        if len(Lia) != 1:
            raise NotImplementedError('Only restricted periodic BSE is supported.')
        self.build_finite_size(Lia[0])
        naux = Lia[0].shape[0]
        nocc0, nvir = Lia[0].shape[1:]
        body = self.eps_inv_body_q0
        lii_bar = np.dot(body, Lii[0].reshape(naux, -1)).reshape(naux, nocc0, nocc0)
        lia_bar = np.dot(body, Lia[0].reshape(naux, -1)).reshape(naux, nocc0, nvir)
        self._finite_lii = np.asarray(Lii[0])
        self._finite_lia = np.asarray(Lia[0])
        return [
            _as_real(lii_bar.transpose(1, 0, 2), 'screened Lii')
        ], [
            _as_real(lia_bar.transpose(1, 0, 2), 'screened Lia')
        ]

    def contract(self, multi, nocc, mo_energy, Lia, Laa, Lii_bar,
                 Lia_bar, tri_vec, TDA=False):
        """Apply molecular BSE plus the missing periodic charge mode."""
        apb, amb, work = mol_bse._bse_contraction(
            multi=multi, nocc=nocc, mo_energy=mo_energy, Lia=Lia,
            Laa=Laa, Lii_bar=Lii_bar, Lia_bar=Lia_bar,
            tri_vec=tri_vec, TDA=TDA,
        )
        if not self.coulomb_correction:
            return apb, amb, work

        nocc0 = int(nocc[0])
        nvir = Lia[0].shape[2]
        head = float(np.real(self.coulomb_head * self.eps_inv_head))
        wing = self.eps_inv_wing
        if np.any(wing):
            charge_vv = np.einsum('P,Pab->ab', wing.conj(), Laa[0], optimize=True)
            oo_charge = np.einsum('Pij,P->ij', self._finite_lii.conj(), wing, optimize=True)
            charge_vv = _as_real((charge_vv + charge_vv.conj().T) * 0.5, 'dielectric virtual wing')
            oo_charge = _as_real((oo_charge + oo_charge.conj().T) * 0.5, 'dielectric occupied wing')
        else:
            charge_vv = oo_charge = None

        for ivec, vector in enumerate(tri_vec):
            z = vector.reshape(nocc0, nvir)
            correction = head * z
            if charge_vv is not None:
                correction = correction + self.coulomb_wing * (np.dot(oo_charge, z) + np.dot(z, charge_vv.T))
                work += nocc0 * nocc0 * nvir + nocc0 * nvir * nvir
            apb[ivec] -= correction.ravel()
            if amb is not None:
                amb[ivec] -= correction.ravel()
            work += nocc0 * nvir
        return apb, amb, work

    def dump_flags(self):
        super().dump_flags()
        log = lib.logger.Logger(self.stdout, self.verbose)
        log.info('periodic Gamma-point supercell BSE')
        log.info('Coulomb finite-size correction = %s', self.coulomb_correction)
        if self.coulomb_correction:
            log.info('Coulomb head model = %s', str(self.coulomb_head_model))
        log.info('dielectric finite-size correction = %s', self.dielectric_correction)
        log.info('dielectric wing correction = %s', self.dielectric_wing)
        log.info('velocity operator = %s', self.velocity_operator)
        log.info('oscillator gauge = %s', self.oscillator_gauge)
        return self

    def kernel(self, multi, e_min=0.0, delta=0.0, **kwargs):
        if kwargs.get('precond_exact_diag', False):
            raise NotImplementedError(
                'Exact-diagonal preconditioning is not available with '
                'periodic finite-size corrections.'
            )
        return super().kernel(multi, e_min=e_min, delta=delta, **kwargs)

    def full_diagonalization(self, multi):
        """Fully diagonalize the corrected Gamma-point BSE matrix."""
        cput0 = (time.process_time(), time.perf_counter())
        multi = str(multi)[0].lower()
        if multi not in ('s', 't'):
            raise ValueError("Multiplicity must be 's' or 't'.")
        self.multi = multi
        nocc = int(self.nocc[0])
        nvir = self.nmo - nocc
        dim = nocc * nvir
        self.nroot = dim
        lia = [np.ascontiguousarray(self.Lpq[0, :, :nocc, nocc:])]
        laa = [np.ascontiguousarray(self.Lpq[0, :, nocc:, nocc:])]
        lii_bar, lia_bar = self.get_lpq_bar_by_block(
            self.nocc, self.mo_energy,
            [self.Lpq[0, :, :nocc, :nocc]], lia,
        )
        identity = np.eye(dim)
        apb, amb, _ = self.contract(
            multi, self.nocc, self.mo_energy, lia, laa,
            lii_bar, lia_bar, identity, TDA=self.TDA,
        )
        apb = (apb + apb.T) * 0.5
        if self.TDA:
            exci, xpy = scipy.linalg.eigh(apb)
            xvec = xpy.T
            yvec = np.zeros_like(xvec)
        else:
            amb = (amb + amb.T) * 0.5
            exci_sqr, xpy_w = scipy.linalg.eigh(apb, amb, type=3)
            exci = np.sqrt(exci_sqr)
            xpy = xpy_w / np.sqrt(exci)[None, :]
            xmy = np.dot(apb, xpy) / exci[None, :]
            xvec = ((xpy + xmy).T * 0.5)
            yvec = ((xpy - xmy).T * 0.5)
        self.exci = exci
        self.X_vec = [xvec.reshape(-1, nocc, nvir)]
        self.Y_vec = [yvec.reshape(-1, nocc, nvir)]
        lib.logger.timer(self, 'periodic BSE full diagonalization', *cput0)
        return self.exci, self.X_vec, self.Y_vec

    def get_transition_dipole(self, gauge=None):
        """Supercell transition moments of the solved roots, shape (nroot, 3).

        The velocity operator ``p - i[r, V_NL]`` replaces the position operator
        of the molecular BSE; see :meth:`fcdmft.gw.pbc.kbse.KBSE.get_transition_dipole`.
        """
        if self.exci is None:
            raise RuntimeError('Run the BSE solver before computing transition moments.')
        if self._finite_signature not in (None, self._configuration_signature()):
            raise RuntimeError('Velocity or finite-size options changed after the BSE solve; rerun it.')
        gauge = self.oscillator_gauge if gauge is None else gauge
        if gauge not in kbse._GAUGES:
            raise ValueError(f'oscillator gauge must be one of {kbse._GAUGES}.')
        nroot = len(self.exci)
        if self.multi != 's':
            return np.zeros((nroot, 3), dtype=np.complex128)
        nocc = self.nocc[0]
        op = self._velocity_mo()[None]
        if gauge == 'length':
            op = kbse._velocity_to_dipole(op, self._mf_energy[None, :nocc], self._mf_energy[None, nocc:])
        x = np.asarray(self.X_vec[0])[:nroot, None]
        y = np.asarray(self.Y_vec[0])[:nroot, None]
        return kbse._get_transition_moments(x, y, op)

    def get_oscillator_strength(self, gauge=None):
        """Supercell transition moments ``(3, nroot)`` and isotropic oscillator strengths."""
        gauge = self.oscillator_gauge if gauge is None else gauge
        moments = self.get_transition_dipole(gauge)
        return moments.T, kbse._get_oscillator_strength(self.exci, moments, gauge)

    def get_absorption_spectrum(self, omega, eta=0.15 / nist.HARTREE2EV, gauge=None, broadening='lorentzian'):
        """Imaginary macroscopic dielectric function, shape ``(nomega, 3)``, in Hartree units."""
        gauge = self.oscillator_gauge if gauge is None else gauge
        moments = self.get_transition_dipole(gauge)
        if len(self.exci) < self.nocc[0] * (self.nmo - self.nocc[0]) and np.max(omega) > self.exci[-1]:
            lib.logger.warn(self, 'eps_2 above %.4f eV misses unsolved roots.', self.exci[-1] * nist.HARTREE2EV)
        return kbse._get_absorption_spectrum(omega, self.exci, moments, self.cell.vol, eta, gauge, broadening)

    def analyze(self, thresh=0.1, oscillator=True, s2=False, e_min=0.0):
        """Analyze excitations; oscillator strengths use the periodic velocity operator."""
        super().analyze(thresh=thresh, oscillator=False, s2=False, e_min=e_min)
        if not oscillator:
            return
        if self.multi != 's':
            lib.logger.info(self, 'Optical oscillator strengths vanish for triplets.')
            return
        dipole, strength = self.get_oscillator_strength()
        eps_inf = None
        if len(self.exci) == self.nocc[0] * (self.nmo - self.nocc[0]):
            eps_inf = kbse._get_static_dielectric(self.exci, self.get_transition_dipole('length'), self.cell.vol)
        first = np.searchsorted(self.exci, e_min, side='left')
        kbse._dump_oscillator_strength(
            self, self.exci[first:], dipole[:, first:], strength[first:], self.oscillator_gauge, eps_inf
        )


__all__ = ['BSE']
