import numpy as np
import scipy
import scipy.sparse.linalg as spla

'''
GMRES/GCROT(m,k) for solving Green's function linear equations
'''

if int (scipy.__version__.split('.')[1]) >= 14: # scipy 1.14
    def _gcrotmk(
        A,
        b,
        x0=None,
        tol=1e-05,
        maxiter=1000,
        M=None,
        callback=None,
        m=20,
        k=None,
        CU=None,
        discard_C=False,
        truncate="oldest",
        atol=0,
    ):
        if tol is not None:
            atol = tol

        return spla.gcrotmk(
            A,
            b,
            x0=x0,
            rtol=tol,
            maxiter=maxiter,
            M=M,
            callback=callback,
            m=m,
            k=k,
            CU=CU,
            discard_C=discard_C,
            truncate=truncate,
            atol=atol,
        )
else:
    _gcrotmk = spla.gcrotmk


class GMRES(object):
    def __init__(self, A, b, x0, diag=None, tol=1e-3):
        n = max(b.shape)
        self.A = spla.LinearOperator((n, n), matvec=A, dtype=np.complex128)
        self.b = b.reshape(-1)
        self.x0 = x0.reshape(-1)
        self.tol = tol
        self.niter = 0
        self.CU = None

        if diag is None:
            self.M = None
        else:
            diag = diag.reshape(-1)
            inv_diag = 1.0 / diag
            Mx = lambda x: x * inv_diag
            self.M = spla.LinearOperator((n, n), matvec=Mx, dtype=np.complex128)
        return

    def solve(self):
        callback = None
        self.niter = 0
        def callback(rk):
            #print ("residual =", rk)
            self.niter += 1

        #self.x, self.info = spla.gmres(self.A, self.b, x0=self.x0, M=self.M,
        #                               maxiter=200, callback=callback, restart=40, tol=self.tol)
        self.x, self.info = _gcrotmk(
            self.A, self.b, x0=self.x0, M=self.M, maxiter=200, callback=callback, m=200, tol=self.tol, CU=self.CU)
        self.x = self.x.reshape(-1)
        if self.info > 0:
            print('convergence to tolerance not achieved in', self.info, 'iterations')
        return self.x
