import sys
import numpy as np
import scipy.sparse.linalg as spla
import scipy.linalg.blas as blas
from pyscf import ao2mo, fci
from pyscf.fci.direct_spin1 import _unpack, contract_2e, absorb_h1e, make_hdiag

class ScaledShiftedFCIHamiltonian(spla.LinearOperator):
    def __init__(self, h1e, eri, norb, nelec, link_index=None, coef=1.0, shift=0.0):
        """Constructs a SciPy LinearOperator out of the FCI Hamiltonian.
        Performs the operation coef * (H - shift) * x.

        Parameters
        ----------
        h1e : np.ndarray
            One-electron integrals in MO basis.
        eri : np.ndarray
            Two-electron integrals in MO basis.
        norb : int
            number of MOs.
        nelec : tuple
            (neleca, nelecb)
        link_index : tuple, optional
            (link_indexa, link_indexb), by default None
        coef : float, optional
            multiplicative coefficient, by default 1.0
        shift : float, optional
            scalar shift, by default 0.0
        """
        self.h2e = absorb_h1e(h1e, eri, norb, nelec, fac=0.5)
        self.norb = norb
        self.nelec = nelec
        self.link_index = _unpack(norb, nelec, link_index)
        na = self.link_index[0].shape[0]
        nb = self.link_index[1].shape[0]
        self.coef = coef
        self.shift = shift
        super().__init__(dtype=np.float64, shape=(na*nb, na*nb))
    def dim(self):
        return self.shape[0]
    def set_coef(self, coef):
        self.coef = coef
    def set_shift(self, shift):
        self.shift = shift
    def shift_traceless(self):
        trace = self.trace()
        self.shift = trace/(self.coef*self.dim())
    def trace(self):
        hdiag = make_hdiag(np.zeros((self.norb, self.norb)), self.h2e, self.norb, self.nelec)
        return self.coef*np.sum(hdiag - self.shift)
    def _matvec(self, x):
        """Returns coef * (H - shift) * x.
        """
        ax = contract_2e(self.h2e, x, self.norb, self.nelec, self.link_index).reshape(-1)
        blas.daxpy(x=x.reshape(-1), y=ax.reshape(-1), a=-1.0*self.shift)
        blas.dscal(self.coef, ax.reshape(-1))
        
        return ax
    def _rmatvec(self, x):
        return self._matvec(x)


class ImaginaryTimeFCIGF(object):
    def __init__(self, myfci, mf, verbose=None):
        self._fci = myfci
        self._scf = mf
        self.max_memory = mf.max_memory

        if verbose:
            self.verbose = verbose
        else:
            self.verbose = self._fci.verbose
        self.stdout = sys.stdout

    def ipfcigf_mo(self, ps, times, qs=None):
        """Imaginary time FCIGF for negative times (IP)

        Parameters
        ----------
        ps : list of int
            orbitals to calculate
        times : list of float, optional
            list of (imaginary) times tau.
            They must all be nonnegative. We calculate
            G(-tau) for tau>0.
        qs : list of int, optional
            by default, qs = ps
        """
        times = np.asarray(times)
        assert np.all(times >= 0), "Times must be nonnegative"
        assert np.allclose(np.sort(times), times), "Times must be sorted"

        if qs is None:
            qs = ps

        mf = self._scf
        myfci = self._fci
        norb = len(mf.mo_energy)
        nelec = mf.mol.nelec
        neleca, nelecb = nelec
        # 1e and 2e integrals in MO basis
        h1e = mf.mo_coeff.T.dot(mf.get_hcore()).dot(mf.mo_coeff)
        try:
            eri = ao2mo.kernel(mf.mol, mf.mo_coeff)
        except:
            eri = ao2mo.kernel(mf._eri, mf.mo_coeff)

        e_fci = myfci.energy(h1e, eri, myfci.ci, norb, nelec)

        e_vector = []
        for q in qs:
            e_vector.append(fci.addons.des_a(myfci.ci, norb, (neleca, nelecb), q).reshape(-1))

        eagf = np.zeros((len(times), len(ps), len(qs)))
        H_ip = ScaledShiftedFCIHamiltonian(h1e, eri, norb, (neleca-1, nelecb))
        traceH = H_ip.trace()
        shift = traceH / H_ip.dim()
        H_ip.set_shift(shift)

        for ip, p in enumerate(ps):
            b_vector = fci.addons.des_a(myfci.ci, norb, (neleca, nelecb), p).reshape(-1)
            x = b_vector
            for it, t in enumerate(times):
                # Step 1. Calculate
                # e^(-|t| (H-E0)) b
                if t == 0.0:
                    x = b_vector
                else:
                    if it > 0:
                        dt = times[it] - times[it-1]
                    else:
                        dt = times[it]
                    H_ip.set_coef(-dt)
                    x = spla.expm_multiply(H_ip, x, traceA=0.) * np.exp(-dt*(-e_fci+shift))
                # Step 2. Calculate <q|x>
                for iq, q in enumerate(qs):
                    eagf[it, ip, iq] = np.dot(e_vector[iq], x)
        return eagf


    def eafcigf_mo(self, ps, times, qs=None):
        """Imaginary time FCIGF for positive times (EA)

        Parameters
        ----------
        ps : list of int
            orbitals to calculate
        times : list of float, optional
            list of (imaginary) times tau.
            They must all be nonnegative.
        qs : list of int, optional
            by default, qs = ps
        """
        times = np.asarray(times)
        assert np.all(times >= 0), "Times must be nonnegative"
        assert np.allclose(np.sort(times), times), "Times must be sorted"

        if qs is None:
            qs = ps

        mf = self._scf
        myfci = self._fci
        norb = len(mf.mo_energy)
        nelec = mf.mol.nelec
        neleca, nelecb = nelec
        # 1e and 2e integrals in MO basis
        h1e = mf.mo_coeff.T.dot(mf.get_hcore()).dot(mf.mo_coeff)
        try:
            eri = ao2mo.kernel(mf.mol, mf.mo_coeff)
        except:
            eri = ao2mo.kernel(mf._eri, mf.mo_coeff)

        e_fci = myfci.energy(h1e, eri, myfci.ci, norb, nelec)

        e_vector = []
        for q in qs:
            e_vector.append(fci.addons.cre_a(myfci.ci, norb, (neleca, nelecb), q).reshape(-1))

        ipgf = np.zeros((len(times), len(ps), len(qs)))
        H_ea = ScaledShiftedFCIHamiltonian(h1e, eri, norb, (neleca+1, nelecb))
        traceH = H_ea.trace()
        shift = traceH / H_ea.dim()
        H_ea.set_shift(shift)

        for ip, p in enumerate(ps):
            b_vector = fci.addons.cre_a(myfci.ci, norb, (neleca, nelecb), p).reshape(-1)
            x = b_vector
            for it, t in enumerate(times):
                # Step 1. Calculate
                # e^(-|t| (H-E0)) b
                if t == 0.0:
                    x = b_vector
                else:
                    if it > 0:
                        dt = times[it] - times[it-1]
                    else:
                        dt = times[it]
                    H_ea.set_coef(-dt)
                    x = spla.expm_multiply(H_ea, x, traceA=0.) * np.exp(-dt*(-e_fci+shift))
                # Step 2. Calculate <q|x>
                for iq, q in enumerate(qs):
                    ipgf[it, ip, iq] = np.dot(e_vector[iq], x)
        return ipgf

if __name__ == '__main__':
    from pyscf import gto, scf, fci


    mol = gto.Mole()
    mol.verbose = 0
    mol.atom = 'H 0 0 0; H 0 0 0.74'
    mol.basis = '6-31g'
    mol.verbose = 5
    mol.build()
    mf = scf.RHF(mol)
    mf.kernel()
    print(mf.mo_energy)
    myfci = fci.FCI(mol, mf.mo_coeff)
    myfci.conv_tol = 1e-14
    myfci.kernel()

    fcigf = ImaginaryTimeFCIGF(myfci, mf)

    ipgf = fcigf.ipfcigf_mo([0,1], times=np.linspace(0., 2., 10))
    print(ipgf)

    eagf = fcigf.eafcigf_mo([1,2], times=np.linspace(0., 2., 10))
    print(eagf)
