# Adapted from the Zhu group ibDMFT implementation (GPL-3.0).
import numpy as np
import scipy.linalg
from mpi4py import MPI
from pyscf import ao2mo, gto, scf
from pyscf.pbc.mpitools.mpi_helper import safeBcastInPlace
from .emb_eri_transform import embedding_eri
comm = MPI.COMM_WORLD


def select_natural_orbitals(ao, energies, dm, count, virtual, extra_virtual=0):
    """Select natural orbitals and diagonalize the Fock matrix within them."""
    if extra_virtual:
        # The production selection adds the low-lying canonical weight on each cycle.
        count_extra = min(extra_virtual, len(dm))
        idx = np.arange(count_extra)
        dm[idx, idx] += 1.0 / count_extra
    _, vectors = np.linalg.eigh(dm)
    selected = vectors[:, ::-1][:, :count] if virtual else vectors[:, :count]
    fock = selected.T @ (energies[:, None] * selected)
    _, rotation = np.linalg.eigh(fock)
    result = np.ascontiguousarray(ao @ selected @ rotation)
    safeBcastInPlace(comm, result)
    return result


def projected_rhf(kmf, nelectron, coeff_k, iao_k, coeff_r, integrals):
    """Project the canonical KRHF Fock matrix into orthogonal fragment orbitals."""
    overlap = np.asarray(kmf.get_ovlp())
    # T[k] = <canonical orbital k | fragment orbital>. The Fourier
    # coefficients already contain the normalization of the k-point sum.
    transform = np.asarray(kmf.mo_coeff).conj().transpose(0, 2, 1) @ overlap @ coeff_k[0]

    def project_diagonal(values):
        matrix = sum(t.conj().T @ (v[:, None] * t) for t, v in zip(transform, values))
        if np.max(abs(matrix.imag)) > 1e-4:
            raise ValueError('Expected a real supercell matrix')
        return matrix.real

    fock = project_diagonal(kmf.mo_energy)
    mol = gto.M(verbose=0)
    mol.nelectron = nelectron
    mol.max_memory = kmf.max_memory
    mol.incore_anyway = True
    mf = scf.RHF(mol)
    mf.mo_energy, mf.mo_coeff = scipy.linalg.eigh(fock)
    safeBcastInPlace(comm, mf.mo_coeff)
    mf.mo_occ = mf.get_occ()
    if integrals:
        norb = fock.shape[0]
        eri = embedding_eri(kmf, iao_k, (coeff_r, coeff_r))
        mf._eri = ao2mo.restore(8, eri, norb)
        density = project_diagonal(kmf.mo_occ)
        vj, vk = scf.hf.dot_eri_dm(mf._eri, density, hermi=1)
        hcore = fock - vj + 0.5 * vk
        mf.get_hcore = lambda *args: hcore
        mf.get_ovlp = lambda *args: np.eye(norb)
    return mf
