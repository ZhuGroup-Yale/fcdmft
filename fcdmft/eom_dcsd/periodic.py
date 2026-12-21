"""HF+DCGF for a restricted insulating cell with one complete-cell fragment."""
import numpy as np
from mpi4py import MPI
from pyscf.pbc.mpitools.mpi_helper import safeBcastInPlace
from pyscf.lo.iao import reference_mol
from . import embed_utils as bath
from . import fragham, natural_orbital as natural
from .utils import get_k_iao_basis, FT_R_to_k, FT_k_to_R
from .greens import impurity_sigma


def embedded_spectrum(kmf, minao, omega, eta, ip_samples, ea_samples,
                      nocc, nvir, extra_virtual=15, exchange_restored=True):
    """Build the 1-MP2 bath and return the retarded k-resolved density of states."""
    cell, kpts = kmf.cell, kmf.kpts
    nao = cell.nao_nr()
    iao_k, iao_mo = get_k_iao_basis(kmf, minao)
    safeBcastInPlace(MPI.COMM_WORLD, iao_k)
    safeBcastInPlace(MPI.COMM_WORLD, iao_mo)
    super_mf, overlap = bath.get_mf_scell(kmf)
    nocc_super = np.count_nonzero(super_mf.mo_occ)
    iao_r = np.asarray([FT_k_to_R(cell, kpts, iao_k[0]).real])
    iao_mo_r = iao_r[0].T @ overlap @ super_mf.mo_coeff
    nminimal = reference_mol(cell, minao).nao_nr()
    orbitals = bath.cell_bath(kmf, iao_k[0], iao_mo[0], nminimal)

    def project(coeff, threshold):
        return bath.project_to_embed(kmf, coeff, iao_mo_r, iao_r[0], nocc_super, threshold)

    def mean_field(electrons, coeff_k, coeff_r, integrals=False):
        return fragham.projected_rhf(kmf, electrons, coeff_k, iao_k, coeff_r, integrals)

    ao_proj, iao_proj, k_proj, nel = project(orbitals, 0.01)
    initial = mean_field(nel, k_proj, iao_proj)
    args = (kmf, super_mf, initial, ao_proj, iao_k, iao_r, overlap)
    occupied = natural.mixed_density(*args, occupied=True)
    virtual = natural.mixed_density(*args, occupied=False)
    add_occ = add_vir = 10
    for _ in range(10):
        occ = fragham.select_natural_orbitals(*occupied, add_occ, virtual=False)
        vir = fragham.select_natural_orbitals(*virtual, add_vir, virtual=True,
                                             extra_virtual=extra_virtual)
        natural_ao = np.column_stack((occ, vir))
        expanded = np.column_stack((orbitals, iao_r[0].T @ overlap @ natural_ao))
        _, coeff_r, coeff_k, nel = project(expanded, 0.05)
        actual_occ = nel // 2
        actual_vir = coeff_r.shape[-1] - actual_occ
        if (actual_occ, actual_vir) == (nocc, nvir):
            break
        add_occ += nocc - actual_occ
        add_vir += nvir - actual_vir
        if min(add_occ, add_vir) <= 0:
            raise ValueError(f'Requested bath is too small for this cell ({actual_occ}o/{actual_vir}v)')
    else:
        raise RuntimeError('Could not construct the requested embedding size')

    mf = mean_field(nel, coeff_k, coeff_r, integrals=True)
    sigma = impurity_sigma(mf, omega, eta, ip_samples, ea_samples, exchange_restored)
    # With a single complete-cell fragment the first column of cell blocks
    # contains every assigned self-energy element exactly once.
    dos = np.empty((len(kpts), len(omega)))
    energies = np.asarray(kmf.mo_energy)
    for iw, w in enumerate(omega):
        stripe = coeff_r[0] @ (sigma[iw] @ coeff_r[0, :nao].T)
        sigma_k = FT_R_to_k(cell, kpts, stripe, stripe_only=True)
        g0_diag = 1 / (w + 1j * eta - energies)
        g0 = (iao_mo[0] * g0_diag[:, None, :]) @ iao_mo[0].conj().transpose(0, 2, 1)
        gf = np.linalg.inv(np.linalg.inv(g0) - sigma_k)
        dos[:, iw] = -np.trace(gf, axis1=1, axis2=2).imag / np.pi
    return dos
