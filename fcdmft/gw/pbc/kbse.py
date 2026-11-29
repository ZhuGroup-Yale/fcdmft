r"""Bethe--Salpeter equation for three-dimensional periodic systems.

This module implements the spin-restricted, k-point sampled BSE on top of a
periodic :class:`~fcdmft.gw.pbc.krgw_ac.KRGWAC` calculation.  All two-electron
quantities are constructed from PySCF periodic Gaussian density-fitting
integrals.  No four-center integral file or code generated outside PySCF is
required.

For an excitation with crystal momentum ``Q``, a transition is labelled by
``(k, i, a)`` and promotes ``i(k)`` to ``a(k+Q)``.  ``Q`` is restricted to
the momentum differences represented by the sampled uniform k-point mesh.
In the Tamm--Dancoff approximation the resonant block is

.. math::

   A^Q_{ia\mathbf{k},jb\mathbf{k}'} =
   (E^{QP}_{a,\mathbf{k}+\mathbf{Q}}-E^{QP}_{i\mathbf{k}})\delta
   + \alpha^{S/T} V^Q_{ia\mathbf{k},jb\mathbf{k}'}
   - W^Q_{ij\mathbf{k}\mathbf{k}',ab\mathbf{k}\mathbf{k}'},

where ``alpha=2`` for a singlet and zero for a triplet.  The external exciton
momentum ``Q`` must not be confused with the internal momentum transfer
``q = k-k'``: the static screened interaction is evaluated independently at
every internal ``q``.  Nonzero-``Q`` calculations currently use TDA; the
full resonant--antiresonant BSE remains available at ``Q=0``.

The charge mode omitted from standard periodic density-fitting integrals can
be restored explicitly at ``q=0``.  By default its finite-cell weight is the
analytic spherical-cell quadrature used by periodic fcdmft GW; PySCF's Ewald
value or a positive user-supplied value may also be selected.  The long-
wavelength dielectric block is inverted by a Schur complement.  When
requested, both inverse-dielectric wings and their rank-one correction to the
body are included in the screened interaction.

Optical oscillator strengths and absorption spectra of Q=0 singlets use the
velocity operator ``v = i[H, r] = p - i[r, V_NL]``, whose GTH nonlocal
commutator comes from PySCF.  Length-gauge dipoles follow from the mean-field
commutator, ``r_ia = i v_ia / (e_a - e_i)``, which a quasiparticle scissor
leaves unchanged; transition moments are per unit cell (``sqrt(2/Nk)`` for
singlets).  The same operator supplies the long-wavelength pair densities of
the dielectric head, so the BSE spectrum and the screening share one set of
dipoles.  Velocity-gauge spectra follow Eq. 26 of Zhou et al.

References
----------
R. Zhou et al., J. Chem. Theory Comput. 21, 291--306 (2025).
X. Ren et al., Phys. Rev. Materials 5, 013807 (2021).
"""

import time

import numpy as np
import scipy.linalg
import scipy.sparse.linalg

from pyscf import lib
from pyscf.ao2mo import _ao2mo
from pyscf.ao2mo.incore import _conc_mos
from pyscf.data import nist
from pyscf.pbc import dft
from pyscf.pbc.gto.pseudo.ppnl_velgauge import get_gth_pp_nl_velgauge_commutator
from pyscf.pbc.mp.kmp2 import get_frozen_mask
from pyscf.pbc.tools import pbc as pbc_tools

from mpi4py import MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

HARTREE2EV = nist.HARTREE2EV


def _wrap_scaled(k):
    """Wrap scaled reciprocal coordinates to ``[-1/2, 1/2)``."""
    return np.asarray(k) - np.floor(np.asarray(k) + 0.5)


def _kpoint_maps(cell, kpts, tol=1e-9):
    """Construct momentum-transfer maps for a complete uniform k mesh.

    ``qpts[q]`` is represented by ``kpts[q] - kpts[0]``.  ``kminus[q, k]``
    gives the index of ``k-q``, ``kplus[q, k]`` gives the index of ``k+q``,
    and ``pair_q[k1, k2]`` gives the q index for ``k1-k2``.  This convention
    matches the periodic GW implementation in :mod:`fcdmft.gw.pbc.krgw_ac`
    and also works for uniformly shifted meshes.
    """
    kpts = np.asarray(kpts)
    nkpts = len(kpts)
    scaled = np.asarray(cell.get_scaled_kpts(kpts))
    qscaled = _wrap_scaled(scaled - scaled[0])

    kminus = np.empty((nkpts, nkpts), dtype=np.int64)
    kplus = np.empty((nkpts, nkpts), dtype=np.int64)
    pair_q = np.empty((nkpts, nkpts), dtype=np.int64)

    for iq, q in enumerate(qscaled):
        for ik in range(nkpts):
            delta = _wrap_scaled(scaled[ik] - scaled - q)
            err = np.linalg.norm(delta, axis=1)
            jk = int(np.argmin(err))
            if err[jk] > tol:
                raise ValueError(
                    'The supplied k points do not form a complete uniform mesh: '
                    'cannot find k-q for k=%d q=%d (error %.3e).'
                    % (ik, iq, err[jk])
                )
            kminus[iq, ik] = jk
            pair_q[ik, jk] = iq

            delta = _wrap_scaled(scaled[ik] + q - scaled)
            err = np.linalg.norm(delta, axis=1)
            jk = int(np.argmin(err))
            if err[jk] > tol:
                raise ValueError(
                    'The supplied k points do not form a complete uniform mesh: '
                    'cannot find k+q for k=%d q=%d (error %.3e).'
                    % (ik, iq, err[jk])
                )
            kplus[iq, ik] = jk

    # Every ordered pair must have been assigned exactly once.
    for ik in range(nkpts):
        for jk in range(nkpts):
            iq = pair_q[ik, jk]
            if kminus[iq, ik] != jk:
                raise ValueError('Inconsistent momentum-transfer map.')

    for iq in range(nkpts):
        for ik in range(nkpts):
            jk = int(kplus[iq, ik])
            if kminus[iq, jk] != ik:
                raise ValueError('Inconsistent k+q and k-q maps.')

    return qscaled, kminus, kplus, pair_q


def _unpack_cderi(cderi, nao):
    """Return a C-contiguous ``(naux, nao*nao)`` CDERI array."""
    cderi = np.asarray(cderi)
    npair = cderi.shape[-1]
    if npair == nao * (nao + 1) // 2:
        cderi = lib.unpack_tril(cderi).reshape(-1, nao * nao)
    elif npair != nao * nao:
        raise ValueError(
            'Unexpected CDERI pair dimension %d; expected %d or %d.'
            % (npair, nao * nao, nao * (nao + 1) // 2)
        )
    return np.asarray(cderi, dtype=np.complex128, order='C')


def _transform_cderi(cderi_array, kpts, ki, kj, mo_left, mo_right):
    """AO-to-MO transform one k-pair of PySCF density-fitting integrals."""
    nao = mo_left.shape[0]
    if mo_right.shape[0] != nao:
        raise ValueError('Left and right MO coefficients use different AO spaces.')
    cderi = _unpack_cderi(cderi_array.load(kpts[ki], kpts[kj]), nao)
    moij, ijslice = _conc_mos(mo_left, mo_right)[2:]
    out = _ao2mo.r_e2(cderi, moij, ijslice, tao=[], ao_loc=None)
    return np.asarray(
        out.reshape(-1, mo_left.shape[1], mo_right.shape[1]),
        dtype=np.complex128,
        order='C',
    )


def _transform_cderi_blocks(cderi_array, kpts, ki, kj, orbital_pairs):
    """Transform several MO blocks after loading one AO CDERI k-pair.

    This is used by the iterative BSE direct kernel, which needs only the
    occupied--occupied and virtual--virtual blocks.  Loading and transforming
    the combined active space would also construct the two occupied--virtual
    cross blocks, although they never enter that kernel.
    """
    orbital_pairs = tuple(orbital_pairs)
    if not orbital_pairs:
        return ()

    nao = orbital_pairs[0][0].shape[0]
    for mo_left, mo_right in orbital_pairs:
        if mo_left.shape[0] != nao or mo_right.shape[0] != nao:
            raise ValueError('MO blocks use different AO spaces.')

    cderi = _unpack_cderi(cderi_array.load(kpts[ki], kpts[kj]), nao)
    blocks = []
    for mo_left, mo_right in orbital_pairs:
        moij, ijslice = _conc_mos(mo_left, mo_right)[2:]
        out = _ao2mo.r_e2(cderi, moij, ijslice, tao=[], ao_loc=None)
        blocks.append(np.asarray(
            out.reshape(-1, mo_left.shape[1], mo_right.shape[1]),
            dtype=np.complex128,
            order='C',
        ))
    return tuple(blocks)


def _as_index_array(selection, available, occupied):
    """Normalize an orbital selection.

    An integer selects the highest ``n`` occupied orbitals or the lowest ``n``
    virtual orbitals.  A sequence is interpreted as explicit full-space band
    indices.
    """
    available = np.asarray(available, dtype=np.int64)
    if selection is None:
        return available.copy()
    if isinstance(selection, (int, np.integer)):
        nsel = int(selection)
        if nsel <= 0 or nsel > len(available):
            raise ValueError('Invalid active-space size %d.' % nsel)
        if occupied:
            return available[-nsel:].copy()
        return available[:nsel].copy()

    selected = np.asarray(selection, dtype=np.int64).ravel()
    if selected.size == 0:
        raise ValueError('An active orbital list cannot be empty.')
    if len(np.unique(selected)) != len(selected):
        raise ValueError('Active orbital indices must be unique.')
    if not np.all(np.isin(selected, available)):
        kind = 'occupied' if occupied else 'virtual'
        raise ValueError('The active %s list contains unavailable bands.' % kind)
    return selected


def _hermitian_inverse(matrix, threshold=1e-11):
    """Invert a Hermitian dielectric matrix with a diagnostic eigenvalue test."""
    matrix = (matrix + matrix.conj().T) * 0.5
    eig = scipy.linalg.eigvalsh(matrix)
    if eig[0] <= threshold:
        raise np.linalg.LinAlgError(
            'Static dielectric matrix is not positive definite; '
            'smallest eigenvalue %.6e.' % eig[0]
        )
    return scipy.linalg.solve(
        matrix, np.eye(matrix.shape[0], dtype=np.complex128),
        assume_a='her', check_finite=False,
    ), eig


def _full_bse_eigh(amat, bmat, nroot):
    """Lowest full-BSE roots with eigenvectors orthonormal in X^H X - Y^H Y.

    For positive-definite ``M = [[A, B], [B*, A*]] = L L^H`` the Hermitian
    ``L^H sigma_3 L`` has eigenvalues ``+-omega``; its eigenvectors ``u`` give
    ``(X; Y) = sigma_3 L u / sqrt(omega)``.  Degenerate excitons therefore stay
    metric-orthonormal, unlike eigenvectors of ``[[A, B], [-B*, -A*]]``.
    Returns None when ``M`` is not positive definite.
    """
    dim = amat.shape[0]
    mmat = np.block([[amat, bmat], [bmat.conj(), amat.conj()]])
    try:
        low = scipy.linalg.cholesky(mmat, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return None
    del mmat
    s3_low = low.copy()
    s3_low[dim:] *= -1.0
    kmat = np.dot(low.conj().T, s3_low)
    del low
    kmat = (kmat + kmat.conj().T) * 0.5
    exci, vec = scipy.linalg.eigh(kmat, subset_by_index=(dim, dim + nroot - 1), check_finite=False)
    if exci[0] <= 0.0:
        return None
    vec = np.dot(s3_low, vec) / np.sqrt(exci)[None, :]
    return exci, np.ascontiguousarray(vec[:dim].T), np.ascontiguousarray(vec[dim:].T)


def _metric_orthonormalize(exci, x, y, tol=1e-6):
    """Loewdin-orthonormalize near-degenerate roots in the X^H X - Y^H Y metric.

    Any orthonormal basis of a degenerate eigenspace is valid; non-orthogonal
    ones (from non-Hermitian eigensolvers) bias multiplet oscillator strengths.
    """
    for group in _group_degenerate(exci, tol):
        if len(group) < 2:
            continue
        smat = np.dot(x[group].conj(), x[group].T) - np.dot(y[group].conj(), y[group].T)
        eig, vec = np.linalg.eigh(smat)
        if eig[0] <= 0.0:
            raise np.linalg.LinAlgError('Degenerate full-BSE roots have an indefinite metric.')
        trans = np.dot(vec / np.sqrt(eig), vec.conj().T)
        x[group] = np.dot(trans.T, x[group])
        y[group] = np.dot(trans.T, y[group])
    return x, y


_VELOCITY_OPERATORS = ('full', 'momentum', 'grid')
_GAUGES = ('length', 'velocity')


def _group_degenerate(exci, tol=1e-5):
    """Split sorted excitation energies into multiplets separated by more than ``tol``."""
    exci = np.asarray(exci)
    if exci.size == 0:
        return []
    return np.split(np.arange(exci.size), np.flatnonzero(np.diff(exci) > tol) + 1)


def _get_velocity_mo(cell, kpts, mo_left, mo_right, velocity='full', grid_level=4, max_memory=2000):
    """Velocity matrices ``<left k|v|right k>``, shape ``(nkpts, 3, nleft, nright)``.

    ``full`` is ``p - i[r, V_NL]`` from analytic lattice-summed gradient
    integrals, ``momentum`` drops the pseudopotential commutator, and ``grid``
    is the Becke-grid quadrature of ``p`` formerly used for the q->0 head.
    """
    kpts = np.reshape(kpts, (-1, 3))
    nkpts = len(kpts)
    out = np.empty((nkpts, 3, mo_left[0].shape[1], mo_right[0].shape[1]), dtype=np.complex128)
    if velocity == 'grid':
        with lib.temporary_env(cell, verbose=0):
            coords, weights = dft.gen_grid.get_becke_grids(cell, level=grid_level)
        for k, kpt in enumerate(kpts):
            ao = dft.numint.eval_ao(cell, coords, kpt=kpt, deriv=1)
            ao_p = -1j * lib.einsum('g,gm,xgn->xmn', weights, ao[0].conj(), ao[1:4])
            out[k] = lib.einsum('mi,xmn,na->xia', mo_left[k].conj(), ao_p, mo_right[k], optimize=True)
        return out
    if velocity not in _VELOCITY_OPERATORS:
        raise ValueError(f'Unknown velocity operator {velocity!r}.')

    nao = cell.nao_nr()
    nonlocal_pp = velocity == 'full' and bool(cell.pseudo)
    # The gradient and commutator AO blocks are (nk, 3, nao, nao) complex each.
    blksize = max(1, min(nkpts, int(max_memory * 1e6 / (2 * 3 * nao**2 * 16))))
    for k0, k1 in lib.prange(0, nkpts, blksize):
        ints = cell.pbc_intor('int1e_ipovlp', comp=3, hermi=0, kpts=kpts[k0:k1])
        ints = np.asarray(ints).reshape(k1 - k0, 3, nao, nao)
        if nonlocal_pp:
            r_vnl = get_gth_pp_nl_velgauge_commutator(cell, q=np.zeros(3), kpts=kpts[k0:k1])
            ints = ints - np.asarray(r_vnl).reshape(k1 - k0, 3, nao, nao)
        # int1e_ipovlp = (nabla mu|nu) = <mu|p|nu> / i, so v = i (ipovlp - [r, V_NL]).
        for k in range(k0, k1):
            out[k] = 1j * lib.einsum('mi,xmn,na->xia', mo_left[k].conj(), ints[k - k0], mo_right[k], optimize=True)
    return out


def _velocity_to_dipole(velocity, e_left, e_right):
    """Length-gauge dipoles ``r_ia = i v_ia / (e_a - e_i)`` from mean-field energies."""
    de = np.asarray(e_right)[:, None, None, :] - np.asarray(e_left)[:, None, :, None]
    if np.min(np.abs(de)) < 1e-8:
        raise ValueError('A vanishing orbital-energy difference prevents the length-gauge dipole.')
    return 1j * velocity / de


def _get_transition_moments(x, y, op):
    """Per-cell singlet moments ``sqrt(2/Nk) sum_kia (X O + Y O^*)``, shape ``(nroot, 3)``.

    ``x`` and ``y`` have shape ``(nroot, nkpts, nocc, nvir)`` and ``op`` holds
    ``O_kia = <ik|O|ak>`` with shape ``(nkpts, 3, nocc, nvir)``.  The Y term
    pairs with ``<ak|O|ik> = O_kia^*`` of the Hermitian operator ``O``.
    """
    moments = lib.einsum('skia,kxia->sx', x, op)
    if y is not None:
        moments += lib.einsum('skia,kxia->sx', y, op.conj())
    return moments * np.sqrt(2.0 / op.shape[0])


def _get_oscillator_strength(exci, moments, gauge='length'):
    """Isotropic ``f = 2/3 w |D|^2`` (length) or ``2/3 |V|^2 / w`` (velocity)."""
    weight = np.sum(np.abs(moments) ** 2, axis=1)
    if gauge == 'length':
        return 2.0 / 3.0 * np.asarray(exci) * weight
    if gauge == 'velocity':
        return 2.0 / 3.0 * weight / np.asarray(exci)
    raise ValueError(f'oscillator gauge must be one of {_GAUGES}.')


def _get_absorption_spectrum(omega, exci, moments, vol, eta, gauge='length', broadening='lorentzian'):
    """Imaginary dielectric function for x, y, z polarization, shape ``(nomega, 3)``.

    Length gauge: ``4 pi^2 / vol sum_S |D_S|^2 [L(w - w_S) - L(w + w_S)]``.
    Velocity gauge (Eq. 26 of Zhou et al.): the same with ``|V_S|^2 / w^2``.
    """
    omega = np.asarray(omega, dtype=float).ravel()
    exci = np.asarray(exci, dtype=float)
    if not eta > 0.0:
        raise ValueError('The spectral broadening eta must be positive.')
    if broadening == 'lorentzian':

        def line(d):
            return eta / np.pi / (d**2 + eta**2)
    elif broadening == 'gaussian':

        def line(d):
            return np.exp(-0.5 * (d / eta) ** 2) / (np.sqrt(2.0 * np.pi) * eta)
    else:
        raise ValueError("broadening must be 'lorentzian' or 'gaussian'.")
    shape = line(omega[:, None] - exci[None]) - line(omega[:, None] + exci[None])
    eps2 = 4.0 * np.pi**2 / vol * np.dot(shape, np.abs(moments) ** 2)
    if gauge == 'velocity':
        inv_omega2 = np.zeros_like(omega)
        np.divide(1.0, omega**2, out=inv_omega2, where=omega > 1e-12)
        eps2 *= inv_omega2[:, None]
    elif gauge != 'length':
        raise ValueError(f'oscillator gauge must be one of {_GAUGES}.')
    return eps2


def _get_static_dielectric(exci, dipole, vol):
    """``eps_inf = 1 + 8 pi / vol sum_S |D_S|^2 / w_S`` along x, y, z (needs every root)."""
    return 1.0 + 8.0 * np.pi / vol * np.sum(np.abs(dipole) ** 2 / np.asarray(exci)[:, None], axis=0)


def _dump_oscillator_strength(obj, exci, dipole, strength, gauge, eps_inf=None, tol=1e-5):
    """Log per-root and per-multiplet oscillator strengths."""
    log = lib.logger.new_logger(obj)
    log.info('-' * 68)
    log.info('oscillator strengths per unit cell (%s gauge)', gauge)
    log.info('  root     energy (eV)             f       |d_x|       |d_y|       |d_z|')
    for n, (energy, f) in enumerate(zip(exci, strength)):
        log.info('%6d %15.8f %13.8f %11.6f %11.6f %11.6f', n + 1, energy * HARTREE2EV, f, *np.abs(dipole[:, n]))
    log.info('multiplets (|dE| <= %.1e Ha)', tol)
    for group in _group_degenerate(exci, tol):
        log.info(
            '  roots %4d-%-4d %15.8f eV   sum f = %.8f',
            group[0] + 1,
            group[-1] + 1,
            np.mean(exci[group]) * HARTREE2EV,
            np.sum(strength[group]),
        )
    if eps_inf is not None:
        log.info('eps_inf from all roots (xx, yy, zz) = %.8f %.8f %.8f', *eps_inf)


def get_rho_response_static(mo_energy, lia, kminus_q, nkpts):
    """Static independent-particle response in the Coulomb-orthonormal DF basis.

    Parameters
    ----------
    mo_energy : ndarray
        Mean-field orbital energies, shape ``(nkpts, nmo)``.
    lia : sequence of ndarray
        For each k, ``L[P,i,a](k,k-q)``.
    kminus_q : ndarray
        Index map from k to k-q.
    nkpts : int
        Number of k points.

    Returns
    -------
    ndarray
        ``sqrt(v) chi0(q,0) sqrt(v)``.  It is negative semidefinite for an
        insulating reference.
    """
    naux = lia[0].shape[0]
    polar = np.zeros((naux, naux), dtype=np.complex128)
    for ik, l_ia in enumerate(lia):
        jk = int(kminus_q[ik])
        nocc = l_ia.shape[1]
        nvir = l_ia.shape[2]
        de = (
            mo_energy[ik, :nocc, None]
            - mo_energy[jk, None, nocc:nocc + nvir]
        )
        weighted = l_ia * (1.0 / de)[None, :, :]
        polar += (4.0 / nkpts) * np.dot(
            weighted.reshape(naux, -1),
            l_ia.reshape(naux, -1).conj().T,
        )
    return (polar + polar.conj().T) * 0.5


class KBSE(lib.StreamObject):
    """Spin-restricted periodic BSE with explicit k-point sampling.

    Parameters
    ----------
    gw : KRGWAC-like object
        A completed periodic restricted GW object.  The mean-field energies
        and orbitals on ``gw._scf`` are used for RPA screening; ``gw.mo_energy``
        supplies the quasiparticle energy differences.
    frozen : optional
        Override ``gw.frozen`` for the BSE and screening orbital spaces.
    """

    def __init__(self, gw, frozen=None):
        if gw is None or not hasattr(gw, '_scf'):
            raise TypeError('KBSE must be initialized with a periodic GW object.')

        self.gw = gw
        self._scf = gw._scf
        self.mol = getattr(gw, 'mol', self._scf.cell)
        self.cell = getattr(self._scf, 'cell', self.mol)
        self.stdout = self.cell.stdout
        self.verbose = self.cell.verbose
        self.max_memory = getattr(gw, 'max_memory', self.cell.max_memory)

        self.kpts = np.asarray(gw.kpts)
        self.nkpts = len(self.kpts)
        if self.nkpts < 1:
            raise ValueError('At least one k point is required.')
        if getattr(self.cell, 'dimension', 3) != 3:
            raise NotImplementedError('KBSE currently supports 3D periodic cells only.')

        self.with_df = getattr(gw, 'with_df', getattr(self._scf, 'with_df', None))
        if self.with_df is None or not hasattr(self.with_df, 'cderi_array'):
            raise NotImplementedError('KBSE requires PySCF GDF/RSDF integrals.')

        self.frozen = getattr(gw, 'frozen', None) if frozen is None else frozen

        # Active BSE space.  Integers select frontier bands, while sequences
        # give explicit full-space band indices.
        self.occ_indices = None
        self.vir_indices = None
        self.nocc_act = None
        self.nvir_act = None

        # The RPA screening space is independent of the BSE active space.
        self.screening_occ_indices = None
        self.screening_vir_indices = None

        # Solver controls.
        self.TDA = True
        self.solver = 'auto'       # auto, dense, or davidson
        self.nroot = 10
        self.max_dense = 5000
        self.conv_tol = 1e-8
        self.max_cycle = 100
        # Iterative screened-direct representation.  ``transition`` stores
        # the final distributed W_(ia,jb) rows; ``factors`` retains L_oo and
        # L_vv.  ``auto`` chooses the smaller estimated representation.
        self.davidson_cache = 'auto'
        # External exciton momentum.  qkpt indexes the mesh momentum list
        # qscaled[q] = kpts[q] - kpts[0], and transitions are
        # v(k) -> c(k + qscaled[qkpt]).
        self.qkpt = 0

        # Finite-size controls.  Coulomb restoration includes scalar q->0
        # screening.  The dielectric correction adds local-field coupling.
        self.coulomb_correction = True
        self.coulomb_head_model = 'spherical'
        self.dielectric_correction = True
        self.dielectric_wing = False
        self.q0_directions = np.eye(3)
        self.q0_step = 1e-3
        self.q0_grid_level = 4

        # Optical properties.  The velocity operator also enters the q->0 head.
        self.velocity_operator = 'full'  # full (p - i[r, V_NL]), momentum (p), or grid (legacy Becke-grid p)
        self.oscillator_gauge = 'length'  # length (r = i v / dE_MF) or velocity

        # Numerical diagnostics.
        self.hermiticity_tol = 1e-7
        self.dielectric_eig_threshold = 1e-11

        # Results and reusable intermediates.
        self.multi = None
        self.exci = None
        self.X_vec = None
        self.Y_vec = None
        self.A = None
        self.B = None
        self.eps_inv = None
        self.eps_eig = None
        self.eps_inv_head = 1.0
        self.eps_inv_wing = None
        self.eps_inv_body_q0 = None
        self.eps00 = None
        self.coulomb_head = 0.0
        self.coulomb_wing = 0.0
        self.hermiticity_error = None
        self.b_symmetry_error = None
        self.excitation_q_scaled = None
        self.excitation_q_abs = None

        self._prepared = False
        self._cache_signature = None
        self._pair_cache = None
        self._direct_rows = None
        self._direct_k = None
        self._davidson_cache_mode = None
        self._lovq = None
        self._transition_kv = None
        self._transition_kc = None
        self._q0_momentum = None
        self._velocity_mo = None
        self._keys.update([
            'with_df', 'occ_indices', 'vir_indices', 'nocc_act', 'nvir_act',
            'screening_occ_indices', 'screening_vir_indices', 'TDA',
            'solver', 'nroot', 'max_dense', 'conv_tol', 'max_cycle',
            'davidson_cache', 'qkpt',
            'coulomb_correction', 'coulomb_head_model',
            'dielectric_correction', 'dielectric_wing', 'q0_directions',
            'q0_step', 'q0_grid_level', 'velocity_operator', 'oscillator_gauge',
        ])

    @property
    def nstates(self):
        return self.nroot

    @nstates.setter
    def nstates(self, value):
        self.nroot = int(value)

    def set_active_space(
            self, nocc=None, nvir=None, occ_indices=None, vir_indices=None):
        """Select the BSE transition space independently of RPA screening.

        ``nocc`` selects the highest occupied bands and ``nvir`` the lowest
        virtual bands at every k point.  Explicit zero-based full-space band
        indices may instead be supplied with ``occ_indices`` and
        ``vir_indices``.  A ``None`` selection uses the complete corresponding
        occupied or virtual space.

        The screening space is deliberately unchanged.  Consequently,
        For example, ``set_active_space(nocc=4, nvir=5)`` selects four
        frontier valence and five frontier conduction bands while retaining
        full-space RPA screening and full-space GW quasiparticle energies.
        """
        if nocc is not None and occ_indices is not None:
            raise ValueError('Specify either nocc or occ_indices, not both.')
        if nvir is not None and vir_indices is not None:
            raise ValueError('Specify either nvir or vir_indices, not both.')

        self.occ_indices = occ_indices if occ_indices is not None else nocc
        self.vir_indices = vir_indices if vir_indices is not None else nvir
        # Clear the legacy aliases so there is one unambiguous selection.
        self.nocc_act = None
        self.nvir_act = None
        return self.reset()

    def set_active_window(self, nocc, nvir):
        """Select a frontier-band BSE window by occupied/virtual counts."""
        return self.set_active_space(nocc=nocc, nvir=nvir)

    def set_screening_space(
            self, nocc=None, nvir=None, occ_indices=None, vir_indices=None):
        """Select the RPA screening space independently of the BSE window.

        The default ``None, None`` restores full-space screening.  Restricting
        this space is intended for controlled convergence tests; production
        active-space BSE calculations should normally leave it full.
        """
        if nocc is not None and occ_indices is not None:
            raise ValueError(
                'Specify either screening nocc or occ_indices, not both.'
            )
        if nvir is not None and vir_indices is not None:
            raise ValueError(
                'Specify either screening nvir or vir_indices, not both.'
            )
        self.screening_occ_indices = (
            occ_indices if occ_indices is not None else nocc
        )
        self.screening_vir_indices = (
            vir_indices if vir_indices is not None else nvir
        )
        return self.reset()

    def reset(self):
        """Discard integral, screening, matrix, and eigenvector caches."""
        self._prepared = False
        self._cache_signature = None
        self._pair_cache = None
        self._direct_rows = None
        self._direct_k = None
        self._davidson_cache_mode = None
        self._lovq = None
        self._transition_kv = None
        self._transition_kc = None
        self.excitation_q_scaled = None
        self.excitation_q_abs = None
        self._q0_momentum = None
        self._velocity_mo = None
        self.eps_inv = None
        self.eps_eig = None
        self.eps_inv_head = 1.0
        self.eps_inv_wing = None
        self.eps_inv_body_q0 = None
        self.eps00 = None
        self.coulomb_head = 0.0
        self.coulomb_wing = 0.0
        self.A = None
        self.B = None
        self.exci = None
        self.X_vec = None
        self.Y_vec = None
        self.hermiticity_error = None
        self.b_symmetry_error = None
        return self

    def _reset_transition_cache(self):
        """Discard Q-dependent data while retaining material screening."""
        self._prepared = False
        self._cache_signature = None
        self._pair_cache = None
        self._direct_rows = None
        self._direct_k = None
        self._davidson_cache_mode = None
        self._lovq = None
        self._transition_kv = None
        self._transition_kc = None
        self.excitation_q_scaled = None
        self.excitation_q_abs = None
        self.A = None
        self.B = None
        self.exci = None
        self.X_vec = None
        self.Y_vec = None
        self.hermiticity_error = None
        self.b_symmetry_error = None
        return self

    @staticmethod
    def _selection_signature(selection):
        if selection is None:
            return None
        if isinstance(selection, (int, np.integer)):
            return int(selection)
        return tuple(np.asarray(selection, dtype=np.int64).ravel().tolist())

    def _configuration_signature(self):
        """Hashable signature for intermediates affected by user options."""
        frozen = self.frozen
        if isinstance(frozen, (list, tuple, np.ndarray)):
            frozen = tuple(np.asarray(frozen).ravel().tolist())
        return (
            frozen,
            self._selection_signature(self.occ_indices),
            self._selection_signature(self.vir_indices),
            self.nocc_act,
            self.nvir_act,
            self._selection_signature(self.screening_occ_indices),
            self._selection_signature(self.screening_vir_indices),
            int(self.qkpt),
            bool(self.coulomb_correction),
            str(self.coulomb_head_model),
            bool(self.dielectric_correction),
            bool(self.dielectric_wing),
            tuple(np.asarray(self.q0_directions, dtype=float).ravel().tolist()),
            float(self.q0_step),
            int(self.q0_grid_level),
            str(self.velocity_operator),
        )

    def _check_supported_options(self):
        if isinstance(self.qkpt, (bool, np.bool_)) or not isinstance(
                self.qkpt, (int, np.integer)):
            raise TypeError('qkpt must be an integer k-mesh momentum index.')
        if int(self.qkpt) < 0 or int(self.qkpt) >= self.nkpts:
            raise ValueError(
                'qkpt=%d is outside the valid range [0, %d).'
                % (int(self.qkpt), self.nkpts)
            )
        if int(self.qkpt) != 0 and not self.TDA:
            raise NotImplementedError(
                'Finite-Q KBSE currently supports only the '
                'Tamm--Dancoff approximation.'
            )
        cache = str(getattr(self, 'davidson_cache', 'auto')).lower()
        if cache not in ('auto', 'transition', 'w', 'factors', 'factor'):
            raise ValueError(
                "davidson_cache must be 'auto', 'transition', or 'factors'."
            )
        if self.dielectric_wing and not self.dielectric_correction:
            raise ValueError(
                'dielectric_wing=True requires dielectric_correction=True.'
            )
        if self.velocity_operator not in _VELOCITY_OPERATORS:
            raise ValueError(f'velocity_operator must be one of {_VELOCITY_OPERATORS}.')

    def _orbital_arrays(self):
        mf = self._scf
        mo_coeff = getattr(self.gw, 'mo_coeff', None)
        if mo_coeff is None:
            mo_coeff = mf.mo_coeff
        qp_energy = getattr(self.gw, 'mo_energy', None)
        if qp_energy is None:
            qp_energy = mf.mo_energy

        mo_coeff = np.asarray(mo_coeff)
        qp_energy = np.asarray(qp_energy)
        mf_energy = np.asarray(mf.mo_energy)
        mo_occ = np.asarray(mf.mo_occ)

        if mo_coeff.ndim != 3 or mo_coeff.shape[0] != self.nkpts:
            raise ValueError('Restricted k-point MO coefficients are required.')
        if qp_energy.ndim != 2 or qp_energy.shape[0] != self.nkpts:
            raise ValueError('Restricted k-point quasiparticle energies are required.')
        if mf_energy.shape != qp_energy.shape or mo_occ.shape != qp_energy.shape:
            raise ValueError('Inconsistent mean-field/GW orbital array shapes.')

        nmo = qp_energy.shape[1]
        if mo_coeff.shape[2] != nmo:
            raise ValueError('MO coefficient and orbital-energy dimensions differ.')

        if self.frozen is None:
            masks = np.ones((self.nkpts, nmo), dtype=bool)
        else:
            old_frozen = getattr(self.gw, 'frozen', None)
            try:
                self.gw.frozen = self.frozen
                masks = np.asarray(get_frozen_mask(self.gw), dtype=bool)
            finally:
                self.gw.frozen = old_frozen

        occ_by_k = []
        vir_by_k = []
        for k in range(self.nkpts):
            occ_by_k.append(np.where((mo_occ[k] > 1e-8) & masks[k])[0])
            vir_by_k.append(np.where((mo_occ[k] < 1e-8) & masks[k])[0])
        if any(not np.array_equal(occ_by_k[0], x) for x in occ_by_k[1:]):
            raise NotImplementedError('k-dependent occupations are not supported.')
        if any(not np.array_equal(vir_by_k[0], x) for x in vir_by_k[1:]):
            raise NotImplementedError('k-dependent frozen masks are not supported.')
        if len(occ_by_k[0]) == 0 or len(vir_by_k[0]) == 0:
            raise ValueError('KBSE requires both occupied and virtual bands.')

        return mo_coeff, mf_energy, qp_energy, occ_by_k[0], vir_by_k[0]

    def _ensure_prepared(self):
        """Prepare intermediates, invalidating them after option changes."""
        self._check_supported_options()
        signature = self._configuration_signature()
        if self._prepared and signature != self._cache_signature:
            old_without_q = (
                self._cache_signature[:7] + self._cache_signature[8:]
            )
            new_without_q = signature[:7] + signature[8:]
            if old_without_q == new_without_q:
                self._reset_transition_cache()
            else:
                self.reset()
        if not self._prepared:
            self._prepare()

    def _prepare(self):
        self._check_supported_options()
        mo_coeff, mf_energy, qp_energy, occ_all, vir_all = self._orbital_arrays()

        if self.occ_indices is not None and self.nocc_act is not None:
            raise ValueError(
                'occ_indices and the legacy nocc_act alias cannot both be set.'
            )
        if self.vir_indices is not None and self.nvir_act is not None:
            raise ValueError(
                'vir_indices and the legacy nvir_act alias cannot both be set.'
            )

        occ_sel = self.occ_indices
        if occ_sel is None and self.nocc_act is not None:
            occ_sel = self.nocc_act
        vir_sel = self.vir_indices
        if vir_sel is None and self.nvir_act is not None:
            vir_sel = self.nvir_act

        self._occ = _as_index_array(occ_sel, occ_all, occupied=True)
        self._vir = _as_index_array(vir_sel, vir_all, occupied=False)
        self._socc = _as_index_array(
            self.screening_occ_indices, occ_all, occupied=True,
        )
        self._svir = _as_index_array(
            self.screening_vir_indices, vir_all, occupied=False,
        )

        # KRGW permits computing QP energies for a band/k-point subset and
        # leaves all other entries at zero.  Fail early if such an incomplete
        # result does not cover the requested BSE transition space.
        computed_bands = getattr(self.gw, 'orbs', None)
        if computed_bands is not None:
            computed_bands = np.asarray(list(computed_bands), dtype=np.int64)
            required_bands = np.unique(np.r_[self._occ, self._vir])
            if not np.all(np.isin(required_bands, computed_bands)):
                raise ValueError(
                    'GW quasiparticle energies were not computed for every '
                    'active BSE band.'
                )
        computed_kpts = getattr(self.gw, 'kptlist', None)
        if computed_kpts is not None:
            computed_kpts = np.asarray(list(computed_kpts), dtype=np.int64)
            if not np.array_equal(np.sort(computed_kpts), np.arange(self.nkpts)):
                raise ValueError(
                    'GW quasiparticle energies are required at every BSE k point.'
                )

        self._mo_coeff = mo_coeff
        self._mf_energy = mf_energy
        self._qp_energy = qp_energy
        self._qscaled, self._kminus, self._kplus, self._pair_q = _kpoint_maps(
            self.cell, self.kpts,
        )
        self._transition_kv = np.arange(self.nkpts, dtype=np.int64)
        self._transition_kc = np.asarray(
            self._kplus[int(self.qkpt)], dtype=np.int64,
        )
        # Retain the former private name as the valence-k transition index.
        self._transition_k = self._transition_kv
        self.excitation_q_scaled = np.asarray(
            self._qscaled[int(self.qkpt)], dtype=float,
        )
        self.excitation_q_abs = np.asarray(
            self.cell.get_abs_kpts(self.excitation_q_scaled), dtype=float,
        )
        self._cderi = self.with_df.cderi_array()
        self._dim_k = len(self._occ) * len(self._vir)
        self._dim = self.nkpts * self._dim_k
        self._prepared = True
        self._cache_signature = self._configuration_signature()

    def dump_flags(self, verbose=None):
        self._ensure_prepared()
        log = lib.logger.new_logger(self, verbose)
        log.info('')
        log.info('******** %s ********', self.__class__)
        log.info('nkpts = %d', self.nkpts)
        log.info('excitation momentum Q index = %d', int(self.qkpt))
        log.info('excitation momentum Q (scaled) = %s', self.excitation_q_scaled)
        log.info('excitation momentum Q (1/Bohr) = %s', self.excitation_q_abs)
        log.info('transitions = v(k) -> c(k+Q)')
        log.info('active occupied bands = %s', self._occ.tolist())
        log.info('active virtual bands = %s', self._vir.tolist())
        log.info(
            'active-space strategy = %d frontier occupied x %d frontier virtual',
            len(self._occ), len(self._vir),
        )
        log.info('BSE dimension = %d', self._dim)
        log.info('screening occupied bands = %s', self._socc.tolist())
        log.info('screening virtual bands = %s', self._svir.tolist())
        log.info('Tamm-Dancoff approximation = %s', self.TDA)
        log.info('solver = %s', self.solver)
        log.info('Davidson direct cache = %s', self.davidson_cache)
        log.info('number of roots = %d', self.nroot)
        log.info('Coulomb finite-size correction = %s', self.coulomb_correction)
        if self.coulomb_correction:
            log.info('Coulomb head model = %s', str(self.coulomb_head_model))
        log.info('dielectric finite-size correction = %s', self.dielectric_correction)
        log.info('dielectric wing correction = %s', self.dielectric_wing)
        log.info('velocity operator = %s', self.velocity_operator)
        log.info('oscillator gauge = %s', self.oscillator_gauge)
        return self

    def _screening_for_q(self, iq):
        """Build the body of the inverse static dielectric matrix at one q."""
        lia = []
        for ik in range(self.nkpts):
            jk = int(self._kminus[iq, ik])
            l_ia = _transform_cderi(
                self._cderi, self.kpts, ik, jk,
                self._mo_coeff[ik][:, self._socc],
                self._mo_coeff[jk][:, self._svir],
            )
            lia.append(l_ia)

        naux = lia[0].shape[0]
        if any(x.shape[0] != naux for x in lia):
            raise ValueError('Auxiliary dimension changes within one q sector.')

        polar = np.zeros((naux, naux), dtype=np.complex128)
        for ik, l_ia in enumerate(lia):
            jk = int(self._kminus[iq, ik])
            de = (
                self._mf_energy[ik, self._socc][:, None]
                - self._mf_energy[jk, self._svir][None, :]
            )
            if np.any(np.abs(de) < 1e-10):
                raise ValueError('Zero occupied-virtual denominator in screening.')
            weighted = l_ia * (1.0 / de)[None, :, :]
            polar += (4.0 / self.nkpts) * np.dot(
                weighted.reshape(naux, -1),
                l_ia.reshape(naux, -1).conj().T,
            )

        eps = np.eye(naux, dtype=np.complex128) - polar
        return _hermitian_inverse(eps, self.dielectric_eig_threshold)

    def build_screening(self):
        """Build and cache ``epsilon(q,0)^-1`` for every momentum transfer."""
        self._ensure_prepared()
        if self.eps_inv is not None:
            return self.eps_inv

        cput0 = (time.process_time(), time.perf_counter())
        local = {}
        for iq in range(rank, self.nkpts, size):
            lib.logger.debug(
                self, 'Building static dielectric matrix q=%d/%d on rank %d',
                iq + 1, self.nkpts, rank,
            )
            local[iq] = self._screening_for_q(iq)

        gathered = comm.allgather(local)
        eps_inv = [None] * self.nkpts
        eps_eig = [None] * self.nkpts
        for part in gathered:
            for iq, (inv, eig) in part.items():
                eps_inv[iq] = inv
                eps_eig[iq] = eig
        if any(x is None for x in eps_inv):
            raise RuntimeError('Failed to gather all dielectric matrices.')

        self.eps_inv = eps_inv
        self.eps_eig = eps_eig
        if rank == 0:
            lib.logger.timer(self, 'static dielectric matrices', *cput0)
        return self.eps_inv

    def _qij(self, q_abs):
        """Long-wavelength occupied-virtual pair densities from the velocity operator."""
        q_abs = np.asarray(q_abs, dtype=float)
        qnorm = np.linalg.norm(q_abs)
        if qnorm < 1e-14:
            raise ValueError('The long-wavelength probe q cannot be zero.')

        if self._q0_momentum is None:
            self._q0_momentum = _get_velocity_mo(
                self.cell,
                self.kpts,
                [c[:, self._socc] for c in self._mo_coeff],
                [c[:, self._svir] for c in self._mo_coeff],
                velocity=self.velocity_operator,
                grid_level=self.q0_grid_level,
                max_memory=self.max_memory,
            )

        q_momentum = lib.einsum('x,kxia->kia', q_abs, self._q0_momentum)
        de = (
            self._mf_energy[:, self._svir][:, None, :]
            - self._mf_energy[:, self._socc][:, :, None]
        )
        return (q_momentum / de) / np.sqrt(self.cell.vol)

    def _compute_q0_dielectric(self):
        """Return inverse-dielectric head, wing, and body at q->0.

        The scalar RPA head is required to screen the restored Coulomb charge
        mode and is therefore always evaluated.  ``dielectric_correction``
        adds its coupling to the q=0 dielectric body (local-field effect).
        With ``dielectric_wing=True``, the full block inverse is retained:

        ``eps^-1_P0 = -eps^-1_00 D^-1 eps_P0`` and

        ``eps^-1_PP = D^-1 + eps^-1_00 (D^-1 eps_P0)(...)^H``.
        """
        self._check_supported_options()
        directions = np.asarray(self.q0_directions, dtype=float).reshape(-1, 3)
        if len(directions) == 0:
            raise ValueError('At least one q->0 direction is required.')

        # q=0 body transition integrals are needed for the Schur-complement
        # local-field correction.
        lia0 = None
        if self.dielectric_correction:
            lia0 = []
            for ik in range(self.nkpts):
                lia0.append(_transform_cderi(
                    self._cderi, self.kpts, ik, ik,
                    self._mo_coeff[ik][:, self._socc],
                    self._mo_coeff[ik][:, self._svir],
                ))

        heads = []
        wings = []
        bodies = []
        eps00_values = []
        body_inverse = self.eps_inv[0]
        for direction in directions:
            norm = np.linalg.norm(direction)
            if norm < 1e-14:
                raise ValueError('A q->0 direction cannot be zero.')
            q_scaled = self.q0_step * direction / norm
            q_abs = np.asarray(self.cell.get_abs_kpts(q_scaled))
            qnorm = np.linalg.norm(q_abs)
            qij = self._qij(q_abs)

            pi00 = 0.0j
            for ik in range(self.nkpts):
                de = (
                    self._mf_energy[ik, self._socc][:, None]
                    - self._mf_energy[ik, self._svir][None, :]
                )
                pi00 += (4.0 / self.nkpts) * np.einsum(
                    'ia,ia,ia->', 1.0 / de, qij[ik].conj(), qij[ik],
                )
            eps00 = 1.0 - 4.0 * np.pi / qnorm ** 2 * pi00
            eps00_values.append(eps00)

            if self.dielectric_correction:
                pi_p0 = np.zeros(lia0[0].shape[0], dtype=np.complex128)
                for ik, l_ia in enumerate(lia0):
                    de = (
                        self._mf_energy[ik, self._socc][:, None]
                        - self._mf_energy[ik, self._svir][None, :]
                    )
                    pi_p0 += (4.0 / self.nkpts) * np.einsum(
                        'Pia,ia,ia->P', l_ia, 1.0 / de, qij[ik].conj(),
                    )
                eps_p0 = -np.sqrt(4.0 * np.pi) / qnorm * pi_p0
                dinv_c = np.dot(self.eps_inv[0], eps_p0)
                schur = eps00 - np.vdot(eps_p0, dinv_c)
                head = 1.0 / schur
                if self.dielectric_wing:
                    wing = -head * dinv_c
                    body = body_inverse + head * np.outer(
                        dinv_c, dinv_c.conj(),
                    )
                else:
                    wing = np.zeros(
                        self.eps_inv[0].shape[0], dtype=np.complex128,
                    )
                    body = body_inverse
            else:
                head = 1.0 / eps00
                wing = np.zeros(self.eps_inv[0].shape[0], dtype=np.complex128)
                body = body_inverse

            heads.append(head)
            wings.append(wing)
            bodies.append(body)

        head = np.mean(heads)
        wing = np.mean(wings, axis=0)
        body = np.mean(bodies, axis=0)
        body = (body + body.conj().T) * 0.5
        return head, wing, body, eps00_values

    def _coulomb_head_value(self):
        """Finite-cell value of the missing, BZ-averaged Coulomb charge mode."""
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
            return float(pbc_tools.madelung(self.cell, self.kpts))
        if model == 'spherical':
            return float(
                2.0 / np.pi
                * (6.0 * np.pi ** 2 / self.cell.vol / self.nkpts) ** (1.0 / 3.0)
            )
        raise ValueError('Unknown Coulomb head model %r.' % self.coulomb_head_model)

    def _coulomb_wing_value(self, head_value=None):
        """Return the one-wing q=0 integration coefficient.

        For the analytic spherical Brillouin-zone cell this is the integral
        of the ``1/q`` wing used by periodic fcdmft GW.  A finite discrete
        charge mode (Ewald or a user number) instead uses the augmented-CDERI
        normalization ``sqrt(v0/Nk)``.
        """
        if not self.coulomb_correction:
            return 0.0
        model = self.coulomb_head_model
        if isinstance(model, str) and model.lower() == 'spherical':
            qcut = (
                6.0 * np.pi ** 2 / self.cell.vol / self.nkpts
            ) ** (1.0 / 3.0)
            return float(
                np.sqrt(self.cell.vol / (4.0 * np.pi ** 3)) * qcut ** 2
            )
        if head_value is None:
            head_value = self.coulomb_head
        return float(np.sqrt(float(head_value) / self.nkpts))

    def build_finite_size(self):
        """Build the Coulomb charge-mode weight and optional dielectric limit."""
        self.build_screening()
        if self.coulomb_correction:
            if rank == 0:
                head_value = self._coulomb_head_value()
                wing_value = self._coulomb_wing_value(head_value)
            else:
                head_value = wing_value = None
            head_value, wing_value = comm.bcast(
                (head_value, wing_value), root=0,
            )
            self.coulomb_head = head_value
            self.coulomb_wing = wing_value
        else:
            self.coulomb_head = 0.0
            self.coulomb_wing = 0.0

        if not self.coulomb_correction:
            head = 1.0
            wing = np.zeros(self.eps_inv[0].shape[0], dtype=np.complex128)
            body = self.eps_inv[0]
            eps00 = []
        elif rank == 0:
            head, wing, body, eps00 = self._compute_q0_dielectric()
        else:
            head = wing = body = eps00 = None
        if self.coulomb_correction:
            head, wing, body, eps00 = comm.bcast(
                (head, wing, body, eps00), root=0,
            )

        self.eps_inv_head = np.real_if_close(head).item()
        self.eps_inv_wing = np.asarray(wing)
        self.eps_inv_body_q0 = np.asarray(body)
        self.eps00 = eps00

        if rank == 0:
            lib.logger.info(
                self, 'Coulomb q=0 charge-mode weight = %.12f Ha',
                self.coulomb_head,
            )
            lib.logger.info(
                self, 'Coulomb q=0 one-wing weight = %.12f',
                self.coulomb_wing,
            )
            lib.logger.info(
                self, 'inverse dielectric q->0 head = %s',
                str(self.eps_inv_head),
            )
            lib.logger.info(
                self, 'inverse dielectric q->0 wing norm = %.12e',
                np.linalg.norm(self.eps_inv_wing),
            )
        return self.coulomb_head, self.eps_inv_head, self.eps_inv_wing

    def _active_pair_integrals(self, k1, k2):
        """Return the combined active-space k pair used by Q=0 full BSE."""
        if int(self.qkpt) != 0:
            raise NotImplementedError(
                'Combined active-pair integrals are only used by Q=0 full BSE.'
            )
        left = np.hstack((
            self._mo_coeff[k1][:, self._occ],
            self._mo_coeff[k1][:, self._vir],
        ))
        right = np.hstack((
            self._mo_coeff[k2][:, self._occ],
            self._mo_coeff[k2][:, self._vir],
        ))
        return _transform_cderi(
            self._cderi, self.kpts, k1, k2, left, right,
        )

    def _active_direct_blocks(self, k1, k2, with_transition=False):
        """Return the direct TDA blocks for two valence transition k points.

        ``L_oo`` uses ``(k1,k2)`` while ``L_vv`` uses
        ``(k1+Q,k2+Q)``.  These two pairs carry the same internal momentum
        transfer and therefore share one dielectric matrix.  At Q=0 both
        blocks retain the former single-CDERI-load path.
        """
        kc1 = int(self._transition_kc[k1])
        kc2 = int(self._transition_kc[k2])
        occ1 = self._mo_coeff[k1][:, self._occ]
        occ2 = self._mo_coeff[k2][:, self._occ]
        vir1 = self._mo_coeff[kc1][:, self._vir]
        vir2 = self._mo_coeff[kc2][:, self._vir]

        if int(self.qkpt) == 0:
            orbital_pairs = [(occ1, occ2), (vir1, vir2)]
            if with_transition:
                orbital_pairs.append((occ1, vir2))
            return _transform_cderi_blocks(
                self._cderi, self.kpts, k1, k2, orbital_pairs,
            )

        loo = _transform_cderi(
            self._cderi, self.kpts, k1, k2, occ1, occ2,
        )
        lvv = _transform_cderi(
            self._cderi, self.kpts, kc1, kc2, vir1, vir2,
        )
        if loo.shape[0] != lvv.shape[0]:
            raise ValueError(
                'Occupied and virtual CDERI dimensions differ for the same '
                'internal momentum transfer.'
            )
        if not with_transition:
            return loo, lvv
        lovq = _transform_cderi(
            self._cderi, self.kpts, k1, kc1, occ1, vir1,
        )
        return loo, lvv, lovq

    def _add_q0_charge_mode(self, wblock, loo, lvv):
        """Add screened q=0 charge-head and charge-body wing terms."""
        if not self.coulomb_correction:
            return wblock

        nocc = len(self._occ)
        nvir = len(self._vir)
        delta_oo = np.eye(nocc)
        delta_vv = np.eye(nvir)
        wblock += (
            self.coulomb_head * self.eps_inv_head
            * np.einsum('ij,ab->iajb', delta_oo, delta_vv)
        )

        if np.any(self.eps_inv_wing):
            charge_to_vv = np.einsum(
                'P,Pab->ab', self.eps_inv_wing.conj(), lvv,
                optimize=True,
            )
            oo_to_charge = np.einsum(
                'Pij,P->ij', loo.conj(), self.eps_inv_wing,
                optimize=True,
            )
            wblock += self.coulomb_wing * (
                np.einsum('ij,ab->iajb', delta_oo, charge_to_vv)
                + np.einsum('ij,ab->iajb', oo_to_charge, delta_vv)
            )

        return wblock

    def _transition_energy_block(self, k):
        """Return ``E_c(k+Q)-E_v(k)`` for one valence transition k point."""
        kc = int(self._transition_kc[k])
        return (
            self._qp_energy[kc, self._vir][None, :]
            - self._qp_energy[k, self._occ][:, None]
        )

    def _kernel_blocks(self, k1, k2, alpha, with_b=False, lpq=None):
        """Return A-kernel and, optionally, B-kernel blocks for one k pair."""
        nocc = len(self._occ)
        iq = int(self._pair_q[k1, k2])
        if k1 == k2 and self.eps_inv_body_q0 is not None:
            eps_inv = self.eps_inv_body_q0
        else:
            eps_inv = self.eps_inv[iq]

        if int(self.qkpt) == 0:
            if lpq is None:
                lpq = self._active_pair_integrals(k1, k2)
            loo = lpq[:, :nocc, :nocc]
            lvv = lpq[:, nocc:, nocc:]
        else:
            if with_b:
                raise NotImplementedError(
                    'Finite-Q antiresonant BSE blocks are not implemented.'
                )
            loo, lvv = self._active_direct_blocks(k1, k2)
        if loo.shape[0] != lvv.shape[0] or loo.shape[0] != eps_inv.shape[0]:
            raise ValueError(
                'CDERI and dielectric auxiliary dimensions differ for q=%d.' % iq
            )

        wblock = np.einsum(
            'Pij,PQ,Qab->iajb', loo.conj(), eps_inv, lvv,
            optimize=True,
        ) / self.nkpts
        if k1 == k2:
            self._add_q0_charge_mode(wblock, loo, lvv)
            # A one-sided q->0 direction can leave small complex phase
            # differences between horizontal and vertical wings.  The static
            # TDA direct kernel is Hermitian; impose that identity on the
            # complete q=0 W block before it enters either solver.
            wmat = wblock.reshape(self._dim_k, self._dim_k)
            wblock = ((wmat + wmat.conj().T) * 0.5).reshape(wblock.shape)

        # Exchange carries the external exciton momentum Q.  The cached
        # transition density is L_ia(k,k+Q); its conjugate provides the
        # reversed L_ai(k+Q,k) orientation used by periodic DF-CIS.
        if alpha != 0.0:
            l1 = self._lovq[k1]
            l2 = self._lovq[k2]
            vblock = np.einsum(
                'Pia,Pjb->iajb', l1.conj(), l2, optimize=True,
            ) / self.nkpts
            ablock = alpha * vblock - wblock
        else:
            ablock = -wblock

        if not with_b:
            return ablock, None

        # Anti-resonant coupling.  At q=0, L_bj = L_jb*.
        if alpha != 0.0:
            l_bj = self._lovq[k2].transpose(0, 2, 1).conj()
            vb = np.einsum(
                'Pia,Pbj->iajb', self._lovq[k1].conj(), l_bj,
                optimize=True,
            ) / self.nkpts
        else:
            vb = 0.0

        lib_cross = lpq[:, :nocc, nocc:]
        laj_cross = lpq[:, nocc:, :nocc]
        wb = np.einsum(
            'Pib,PQ,Qaj->iajb',
            lib_cross.conj(), eps_inv, laj_cross,
            optimize=True,
        ) / self.nkpts
        bblock = alpha * vb - wb
        return ablock, bblock

    def get_ab(self, multi='s'):
        """Construct dense BSE ``A`` and, at Q=0, ``B`` matrices.

        Matrix rows are the active transitions ``v(k) -> c(k+Q)``.  Different
        valence k points remain coupled by the electron-hole kernel.  Nonzero
        Q is currently restricted to TDA.
        """
        self._ensure_prepared()
        self.build_finite_size()

        multi = str(multi)[0].lower()
        if multi not in ('s', 't'):
            raise ValueError("Multiplicity must be 's' or 't'.")
        alpha = 2.0 if multi == 's' else 0.0
        dim = self._dim
        dimk = self._dim_k

        self._build_lovq()

        a_local = np.zeros((dim, dim), dtype=np.complex128)
        b_local = None if self.TDA else np.zeros_like(a_local)
        for k1 in range(rank, self.nkpts, size):
            row = slice(k1 * dimk, (k1 + 1) * dimk)
            for k2 in range(self.nkpts):
                col = slice(k2 * dimk, (k2 + 1) * dimk)
                ablock, bblock = self._kernel_blocks(
                    k1, k2, alpha, with_b=not self.TDA,
                )
                a_local[row, col] = ablock.reshape(dimk, dimk)
                if not self.TDA:
                    b_local[row, col] = bblock.reshape(dimk, dimk)

        if MPI is None:
            amat = a_local
            bmat = b_local
        else:
            amat = np.zeros_like(a_local)
            comm.Allreduce(a_local, amat, op=MPI.SUM)
            if self.TDA:
                bmat = None
            else:
                bmat = np.zeros_like(b_local)
                comm.Allreduce(b_local, bmat, op=MPI.SUM)

        if rank == 0:
            for k in range(self.nkpts):
                diff = self._transition_energy_block(k).reshape(-1)
                sl = slice(k * dimk, (k + 1) * dimk)
                amat[sl, sl] += np.diag(diff)
        amat = comm.bcast(amat if rank == 0 else None, root=0)
        if not self.TDA:
            bmat = comm.bcast(bmat if rank == 0 else None, root=0)

        anorm = max(np.linalg.norm(amat), 1e-16)
        aerr = np.linalg.norm(amat - amat.conj().T) / anorm
        self.hermiticity_error = aerr
        if aerr > self.hermiticity_tol:
            lib.logger.warn(self, 'A-matrix Hermiticity residual = %.3e', aerr)
        amat = (amat + amat.conj().T) * 0.5

        if bmat is not None:
            bnorm = max(np.linalg.norm(bmat), 1e-16)
            berr = np.linalg.norm(bmat - bmat.T) / bnorm
            self.b_symmetry_error = berr
            if berr > self.hermiticity_tol:
                lib.logger.warn(self, 'B-matrix symmetry residual = %.3e', berr)
            bmat = (bmat + bmat.T) * 0.5

        self.A = amat
        self.B = bmat
        return self.A, self.B

    def _solve_dense(self, multi):
        amat, bmat = self.get_ab(multi)
        nroot = min(int(self.nroot), self._dim)
        if self.TDA:
            if nroot == self._dim:
                exci, vec = scipy.linalg.eigh(amat, check_finite=False)
            else:
                exci, vec = scipy.linalg.eigh(
                    amat, subset_by_index=(0, nroot - 1), check_finite=False,
                )
            x = vec.T
            y = np.zeros_like(x)
            return exci, x, y

        result = _full_bse_eigh(amat, bmat, nroot)
        if result is not None:
            return result
        lib.logger.warn(
            self,
            'The full BSE matrix [[A, B], [B*, A*]] is not positive '
            'definite; falling back to the non-Hermitian eigensolver.',
        )
        hmat = np.block([
            [amat, bmat],
            [-bmat.conj(), -amat.conj()],
        ])
        eig, vec = scipy.linalg.eig(hmat, check_finite=False)
        good = np.where((eig.real > 0.0) & (np.abs(eig.imag) < 1e-7))[0]
        if len(good) < nroot:
            raise np.linalg.LinAlgError(
                'Only %d positive real BSE roots were found.' % len(good)
            )
        good = good[np.argsort(eig[good].real)[:nroot]]
        exci = eig[good].real
        x = vec[:self._dim, good].T
        y = vec[self._dim:, good].T
        for root in range(nroot):
            norm = np.vdot(x[root], x[root]) - np.vdot(y[root], y[root])
            if norm.real <= 0:
                raise np.linalg.LinAlgError('Invalid full-BSE eigenvector norm.')
            scale = np.sqrt(norm.real)
            x[root] /= scale
            y[root] /= scale
        x, y = _metric_orthonormalize(exci, x, y)
        return exci, x, y

    def _gather_lovq(self, local):
        """Gather distributed external-Q transition integrals."""
        parts = comm.allgather(local)
        lovq = [None] * self.nkpts
        for part in parts:
            for k, value in part.items():
                lovq[int(k)] = value
        if any(value is None for value in lovq):
            raise RuntimeError('Failed to gather finite-Q transition integrals.')
        if any(value.shape[0] != lovq[0].shape[0] for value in lovq[1:]):
            raise ValueError(
                'Auxiliary dimension changes within the external Q sector.'
            )
        self._lovq = lovq
        return self._lovq

    def _choose_davidson_cache(self):
        """Return ``transition`` or ``factors`` for the iterative direct term."""
        requested = str(self.davidson_cache).lower()
        if requested in ('transition', 'w'):
            return 'transition'
        if requested in ('factors', 'factor'):
            return 'factors'

        # One q=0 AO pair is sufficient for a robust representation estimate.
        # Auxiliary dimensions can differ slightly among q sectors, but auto
        # selection matters only near the crossover; users can override it.
        if rank == 0:
            sample = self._cderi.load(self.kpts[0], self.kpts[0])
            naux = int(np.asarray(sample).shape[0])
            del sample
        else:
            naux = None
        naux = comm.bcast(naux, root=0)
        nocc = len(self._occ)
        nvir = len(self._vir)
        transition_elements = (nocc * nvir) ** 2
        factor_elements = naux * (nocc ** 2 + nvir ** 2)
        chosen = (
            'transition'
            if transition_elements <= factor_elements else 'factors'
        )
        if rank == 0:
            lib.logger.info(
                self,
                'Davidson cache auto-selection: W block %d complex/pair, '
                'DF factors %d complex/pair (sample naux=%d); using %s.',
                transition_elements, factor_elements, naux, chosen,
            )
        return chosen

    def _prepare_davidson_cache(self):
        """Build the selected distributed screened-direct representation."""
        if self._davidson_cache_mode is not None:
            requested = str(self.davidson_cache).lower()
            explicit_mode = {
                'transition': 'transition', 'w': 'transition',
                'factors': 'factors', 'factor': 'factors',
            }.get(requested)
            if requested == 'auto' or self._davidson_cache_mode == explicit_mode:
                return
            self._pair_cache = None
            self._direct_rows = None
            self._direct_k = None
            self._davidson_cache_mode = None
        mode = self._choose_davidson_cache()
        if mode == 'transition':
            self._prepare_transition_cache()
        else:
            self._prepare_pair_cache()

    def _prepare_transition_cache(self):
        """Stream and cache final distributed ``W_(ia,jb)`` output rows.

        Rank ``r`` owns complete transition-space rows for valence k points
        ``r, r+size, ...``.  Each DF factor pair is transformed, screened, and
        contracted once, then immediately discarded.  Thus the factor cache
        and final W matrix never coexist.  The resulting Davidson direct
        action is one local BLAS matrix-vector multiplication.
        """
        if self._direct_rows is not None:
            return
        local_k = np.arange(rank, self.nkpts, size, dtype=np.int64)
        nlocal_rows = len(local_k) * self._dim_k
        local_bytes = nlocal_rows * self._dim * np.dtype(np.complex128).itemsize
        local_mb = local_bytes / 1e6
        if local_mb > 0.9 * self.max_memory:
            raise MemoryError(
                'Local Davidson transition-space W cache needs %.1f MB '
                '(max_memory %.1f MB).' % (local_mb, self.max_memory)
            )

        direct_rows = np.empty(
            (nlocal_rows, self._dim), dtype=np.complex128,
        )
        need_lovq = self._lovq is None
        local_lovq = {}
        for local_index, k1 in enumerate(local_k):
            row = slice(
                local_index * self._dim_k,
                (local_index + 1) * self._dim_k,
            )
            for k2 in range(self.nkpts):
                blocks = self._active_direct_blocks(
                    int(k1), k2,
                    with_transition=(need_lovq and int(k1) == k2),
                )
                loo, lvv = blocks[:2]
                iq = int(self._pair_q[k1, k2])
                eps_inv = (
                    self.eps_inv_body_q0
                    if int(k1) == k2 else self.eps_inv[iq]
                )
                if loo.shape[0] != lvv.shape[0] or loo.shape[0] != eps_inv.shape[0]:
                    raise ValueError(
                        'CDERI and dielectric auxiliary dimensions differ '
                        'for q=%d.' % iq
                    )
                wblock = np.einsum(
                    'Pij,PQ,Qab->iajb',
                    loo.conj(), eps_inv, lvv,
                    optimize=True,
                ) / self.nkpts
                if int(k1) == k2:
                    self._add_q0_charge_mode(wblock, loo, lvv)
                    wmat = wblock.reshape(self._dim_k, self._dim_k)
                    wmat = (wmat + wmat.conj().T) * 0.5
                    if need_lovq:
                        local_lovq[int(k1)] = blocks[2]
                else:
                    wmat = wblock.reshape(self._dim_k, self._dim_k)
                col = slice(k2 * self._dim_k, (k2 + 1) * self._dim_k)
                direct_rows[row, col] = wmat

        if need_lovq:
            self._gather_lovq(local_lovq)
        self._direct_rows = direct_rows
        self._direct_k = local_k
        self._davidson_cache_mode = 'transition'

        if MPI is None:
            total_mb = max_local_mb = local_mb
        else:
            total_mb = comm.allreduce(local_mb, op=MPI.SUM)
            max_local_mb = comm.allreduce(local_mb, op=MPI.MAX)
        lovq_mb = sum(value.nbytes for value in self._lovq) / 1e6
        lib.logger.info(
            self,
            'Distributed Q=%d transition-space W cache: %.1f MB total, '
            '%.1f MB maximum/rank; replicated L_ov cache: %.1f MB/rank.',
            int(self.qkpt), total_mb, max_local_mb, lovq_mb,
        )

    def _prepare_pair_cache(self):
        """Cache direct-kernel pair blocks by distributed output k-point row.

        Rank ``r`` owns only rows ``k1 = r, r+size, ...``.  The previous
        allgather replicated the complete O(Nk^2) cache on every MPI rank and
        exhausted a node for 6x6x6 and larger meshes.  The TDA matvec already
        distributes these same output rows, so no scientific communication is
        lost by retaining only the locally owned cache.

        Only ``L_oo(k,k')`` and ``L_vv(k+Q,k'+Q)`` are retained.  Transition
        blocks ``L_ov(k,k+Q)`` needed by singlet exchange are gathered
        separately.
        """
        if self._pair_cache is not None:
            return
        cache = [[None for _ in range(self.nkpts)] for _ in range(self.nkpts)]
        local_lovq = {}
        local_direct_bytes = 0
        for k1 in range(rank, self.nkpts, size):
            for k2 in range(self.nkpts):
                blocks = self._active_direct_blocks(
                    k1, k2, with_transition=(k1 == k2),
                )
                loo, lvv = blocks[:2]
                cache[k1][k2] = (loo, lvv)
                local_direct_bytes += loo.nbytes + lvv.nbytes
                if k1 == k2:
                    local_lovq[k1] = blocks[2]

        self._gather_lovq(local_lovq)

        local_mb = local_direct_bytes / 1e6
        lovq_mb = sum(value.nbytes for value in self._lovq) / 1e6
        if local_mb > 0.9 * self.max_memory:
            raise MemoryError(
                'Local Davidson direct-pair cache needs %.1f MB '
                '(max_memory %.1f MB).' % (local_mb, self.max_memory)
            )
        if MPI is None:
            total_mb = max_local_mb = local_mb
        else:
            total_mb = comm.allreduce(local_mb, op=MPI.SUM)
            max_local_mb = comm.allreduce(local_mb, op=MPI.MAX)
        lib.logger.info(
            self,
            'Distributed Q=%d direct-pair cache: %.1f MB total, '
            '%.1f MB maximum/rank; replicated L_ov cache: %.1f MB/rank.',
            int(self.qkpt), total_mb, max_local_mb, lovq_mb,
        )
        self._pair_cache = cache
        self._davidson_cache_mode = 'factors'

    def _build_lovq(self):
        """Build ``L_ov(k,k+Q)`` transition integrals on every MPI rank."""
        if self._lovq is not None:
            return self._lovq
        local = {}
        for k in range(rank, self.nkpts, size):
            kc = int(self._transition_kc[k])
            local[k] = _transform_cderi(
                self._cderi, self.kpts, k, kc,
                self._mo_coeff[k][:, self._occ],
                self._mo_coeff[kc][:, self._vir],
            )
        return self._gather_lovq(local)

    def _tda_matvec(self, vector, alpha):
        z = np.asarray(vector).reshape(
            self.nkpts, len(self._occ), len(self._vir),
        )
        y_local = np.zeros_like(z, dtype=np.complex128)

        if alpha != 0.0:
            rho = np.zeros(self._lovq[0].shape[0], dtype=np.complex128)
            for k in range(self.nkpts):
                rho += np.einsum('Pjb,jb->P', self._lovq[k], z[k])
            for k in range(rank, self.nkpts, size):
                y_local[k] += (alpha / self.nkpts) * np.einsum(
                    'Pia,P->ia', self._lovq[k].conj(), rho,
                )

        if self._davidson_cache_mode == 'transition':
            local_product = np.dot(self._direct_rows, z.reshape(-1))
            for local_index, k1 in enumerate(self._direct_k):
                block = slice(
                    local_index * self._dim_k,
                    (local_index + 1) * self._dim_k,
                )
                y_local[k1] -= local_product[block].reshape(
                    len(self._occ), len(self._vir),
                )
        elif self._davidson_cache_mode == 'factors':
            for k1 in range(rank, self.nkpts, size):
                for k2 in range(self.nkpts):
                    loo, lvv = self._pair_cache[k1][k2]
                    iq = int(self._pair_q[k1, k2])
                    if k1 == k2:
                        wblock = np.einsum(
                            'Pij,PQ,Qab->iajb',
                            loo.conj(), self.eps_inv_body_q0, lvv,
                            optimize=True,
                        ) / self.nkpts
                        self._add_q0_charge_mode(wblock, loo, lvv)
                        wmat = wblock.reshape(self._dim_k, self._dim_k)
                        wmat = (wmat + wmat.conj().T) * 0.5
                        y_local[k1] -= np.dot(
                            wmat, z[k2].reshape(-1),
                        ).reshape(len(self._occ), len(self._vir))
                        continue
                    tmp = np.einsum(
                        'Qab,jb->Qaj', lvv, z[k2], optimize=True,
                    )
                    tmp = np.dot(
                        self.eps_inv[iq], tmp.reshape(loo.shape[0], -1),
                    )
                    tmp = tmp.reshape(
                        loo.shape[0], len(self._vir), len(self._occ),
                    )
                    y_local[k1] -= (1.0 / self.nkpts) * np.einsum(
                        'Pij,Paj->ia', loo.conj(), tmp, optimize=True,
                    )
        else:
            raise RuntimeError('Davidson direct cache has not been prepared.')

        if MPI is None:
            y = y_local
        else:
            y = np.zeros_like(y_local)
            comm.Allreduce(y_local, y, op=MPI.SUM)

        for k in range(self.nkpts):
            diff = self._transition_energy_block(k)
            y[k] += diff * z[k]
        return y.reshape(-1)

    def _solve_davidson(self, multi):
        if not self.TDA:
            raise NotImplementedError('Iterative full periodic BSE is not implemented.')
        self.build_finite_size()
        alpha = 2.0 if multi == 's' else 0.0
        self._prepare_davidson_cache()
        self._build_lovq()

        operator = scipy.sparse.linalg.LinearOperator(
            (self._dim, self._dim),
            matvec=lambda x: self._tda_matvec(x, alpha),
            dtype=np.complex128,
        )
        nroot = min(int(self.nroot), self._dim - 1)
        if nroot < 1:
            return self._solve_dense(multi)
        v0 = np.ones(self._dim, dtype=np.complex128)
        eig, vec = scipy.sparse.linalg.eigsh(
            operator, k=nroot, which='SA', tol=self.conv_tol,
            maxiter=self.max_cycle, v0=v0,
        )
        order = np.argsort(eig)
        eig = eig.real[order]
        # Complex operators go through ARPACK's non-Hermitian driver, whose
        # Ritz vectors of degenerate roots are not mutually orthogonal.
        x, y = _metric_orthonormalize(eig, vec[:, order].T, np.zeros((nroot, self._dim), dtype=np.complex128))
        return eig, x, y

    def kernel(self, multi='s', **kwargs):
        """Solve periodic BSE for ``v(k) -> c(k+Q)`` transitions.

        Parameters
        ----------
        multi : str
            ``'s'`` for singlet or ``'t'`` for triplet.
        **kwargs
            Any KBSE option (for example ``nroot=5`` or ``solver='dense'``)
            may be supplied for this call.
        """
        for key, value in kwargs.items():
            if not hasattr(self, key):
                raise TypeError('Unknown KBSE option %r.' % key)
            setattr(self, key, value)
        if int(self.nroot) < 1:
            raise ValueError('nroot must be a positive integer.')

        # Reuse expensive internal-q screening across multiplicities and
        # external-Q sectors whenever its physical inputs have not changed.
        self._check_supported_options()
        self._ensure_prepared()
        self.A = None
        self.B = None

        multi = str(multi)[0].lower()
        if multi not in ('s', 't'):
            raise ValueError("Multiplicity must be 's' or 't'.")
        self.multi = multi

        if rank == 0:
            self.dump_flags()
        cput0 = (time.process_time(), time.perf_counter())

        solver = str(self.solver).lower()
        if solver == 'auto':
            solver = 'dense' if (not self.TDA or self._dim <= self.max_dense) else 'davidson'
        if solver == 'dense':
            exci, x, y = self._solve_dense(multi)
        elif solver in ('davidson', 'eigsh', 'iterative'):
            exci, x, y = self._solve_davidson(multi)
        else:
            raise ValueError('Unknown KBSE solver %r.' % self.solver)

        nroot = len(exci)
        shape = (nroot, self.nkpts, len(self._occ), len(self._vir))
        self.exci = np.asarray(exci)
        self.X_vec = np.asarray(x).reshape(shape)
        self.Y_vec = np.asarray(y).reshape(shape)
        if rank == 0:
            lib.logger.timer(self, 'KBSE', *cput0)
        return self.exci, self.X_vec, self.Y_vec

    def full_diagonalization(self, multi='s'):
        """Solve by dense diagonalization and return all roots."""
        old_solver = self.solver
        old_nroot = self.nroot
        try:
            if not self._prepared:
                self._prepare()
            self.solver = 'dense'
            self.nroot = self._dim
            return self.kernel(multi)
        finally:
            self.solver = old_solver
            self.nroot = old_nroot

    def _active_velocity(self):
        """Velocity matrices of the active transitions, shape (nkpts, 3, nocc, nvir)."""
        if self._velocity_mo is None:
            self._velocity_mo = _get_velocity_mo(
                self.cell,
                self.kpts,
                [c[:, self._occ] for c in self._mo_coeff],
                [c[:, self._vir] for c in self._mo_coeff],
                velocity=self.velocity_operator,
                grid_level=self.q0_grid_level,
                max_memory=self.max_memory,
            )
        return self._velocity_mo

    def get_transition_dipole(self, gauge=None):
        """Per-cell transition moments of the solved roots, shape (nroot, 3).

        The length gauge returns dipoles from ``r = i v / dE_MF`` and the
        velocity gauge matrix elements of ``v``.  Spin-forbidden triplets and
        momentum-forbidden ``qkpt != 0`` roots have zero moments.
        """
        self._ensure_prepared()
        if self.exci is None:
            raise RuntimeError('Run KBSE.kernel before computing transition moments.')
        gauge = self.oscillator_gauge if gauge is None else gauge
        if gauge not in _GAUGES:
            raise ValueError(f'oscillator gauge must be one of {_GAUGES}.')
        if self.multi != 's' or int(self.qkpt) != 0:
            return np.zeros((len(self.exci), 3), dtype=np.complex128)
        op = self._active_velocity()
        if gauge == 'length':
            op = _velocity_to_dipole(op, self._mf_energy[:, self._occ], self._mf_energy[:, self._vir])
        return _get_transition_moments(self.X_vec, self.Y_vec, op)

    def get_oscillator_strength(self, gauge=None):
        """Transition moments and isotropic oscillator strengths per unit cell.

        Returns ``(dipole, oscillator_strength)`` with ``dipole`` of shape
        ``(3, nroot)`` as in the molecular BSE.  The length gauge gives
        ``f = 2/3 w |D|^2`` and the velocity gauge ``f = 2/3 |V|^2 / w``.
        """
        gauge = self.oscillator_gauge if gauge is None else gauge
        moments = self.get_transition_dipole(gauge)
        return moments.T, _get_oscillator_strength(self.exci, moments, gauge)

    def get_absorption_spectrum(self, omega, eta=0.15 / HARTREE2EV, gauge=None, broadening='lorentzian'):
        """Imaginary macroscopic dielectric function, shape ``(nomega, 3)``.

        ``omega`` and ``eta`` are in Hartree and the columns are the x, y, z
        polarizations.  Only solved roots contribute, so the spectrum above
        the highest root is incomplete unless every root was computed.
        """
        gauge = self.oscillator_gauge if gauge is None else gauge
        moments = self.get_transition_dipole(gauge)
        if len(self.exci) < self._dim and np.max(omega) > self.exci[-1]:
            lib.logger.warn(self, 'eps_2 above %.4f eV misses unsolved roots.', self.exci[-1] * HARTREE2EV)
        return _get_absorption_spectrum(omega, self.exci, moments, self.cell.vol, eta, gauge, broadening)

    def analyze(self, threshold=0.1, oscillator=True):
        """Print energies, dominant ``(kv, i, kc, a)`` transitions and oscillator strengths."""
        if self.exci is None:
            raise RuntimeError('Run KBSE.kernel before analyze().')
        log = lib.logger.new_logger(self)
        for root, energy in enumerate(self.exci):
            log.info('-' * 68)
            log.info(
                'excited state %d: %.10f Ha  %.8f eV',
                root + 1, energy, energy * HARTREE2EV,
            )
            amp = np.abs(self.X_vec[root]) ** 2 - np.abs(self.Y_vec[root]) ** 2
            idx = np.argwhere(np.abs(amp) >= threshold)
            if len(idx) == 0:
                flat = np.unravel_index(np.argmax(np.abs(amp)), amp.shape)
                idx = np.asarray([flat])
            for k, i, a in idx:
                kc = int(self._transition_kc[k])
                log.info(
                    '  kv=%d band %d -> kc=%d band %d  weight=% .7f',
                    k, self._occ[i], kc, self._vir[a], amp[k, i, a],
                )

        if not oscillator:
            return self
        if self.multi != 's' or int(self.qkpt) != 0:
            log.info(
                'Optical oscillator strengths vanish for %s.', 'triplets' if self.multi != 's' else 'Q != 0 excitations'
            )
            return self
        dipole, strength = self.get_oscillator_strength()
        eps_inf = None
        if len(self.exci) == self._dim:
            eps_inf = _get_static_dielectric(self.exci, self.get_transition_dipole('length'), self.cell.vol)
        _dump_oscillator_strength(self, self.exci, dipole, strength, self.oscillator_gauge, eps_inf)
        if len(self.exci) < self._dim and len(self.exci) > 1 and self.exci[-1] - self.exci[-2] <= 1e-5:
            lib.logger.warn(
                self,
                'The highest computed roots are degenerate; increase nroot so that the last multiplet is complete.',
            )
        return self


# Molecular fcdmft exposes ``BSE``; keep the same convenient name here.
BSE = KBSE


__all__ = [
    'KBSE', 'BSE', 'get_rho_response_static',
]
