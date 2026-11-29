'''Adapt fcDMFT's Block2 solvers to a finite impurity with a reusable ground state.'''

import os
import tempfile

import numpy as np
from pyscf import lib
from pyscf.lib import logger

from fcdmft.dmft.dmft_solver import comm


class Block2Impurity:
    def __init__(self, aim):
        if aim.nao + aim.bath_e.shape[-1] < 2:
            raise ValueError('Block2 two-site sweeps require at least two orbitals')
        if aim.solver_type == 'dmrg':
            from fcdmft.solver.gfdmrg import dmrg_mo_gf
        else:
            from fcdmft.solver.gfdmrg_sz import dmrg_mo_gf
        self.solve = dmrg_mo_gf
        self.mf = aim._scf.copy()
        self.mf.mol = self.mf.mol.copy()
        self.mf.mol.symmetry = 'c1'
        if aim.solver_type == 'dmrgsz':
            self.mf.mol.nelectron = self.mf.mol.nelec

        # Every rank needs the same work and MPS paths. Keep both alive for
        # spectral grids evaluated after kernel(), and replace them with the bath.
        self._tmp = None
        dirname = None
        if comm.rank == 0:
            root = aim.scratch or (os.getcwd() if comm.size > 1 else None)
            self._tmp = tempfile.TemporaryDirectory(prefix='fcdmft-', dir=root)
            dirname = self._tmp.name
            os.mkdir(os.path.join(dirname, 'work'))
            os.mkdir(os.path.join(dirname, 'gs'))
        dirname = comm.bcast(dirname, root=0)
        self.gs = os.path.join(dirname, 'gs')
        self.options = {'n_threads': lib.num_threads(), 'memory': int(aim.max_memory * 1e6),
                        'verbose': max(0, aim.verbose - logger.NOTE)}
        self.options.update(aim.dmrg_options)
        self.options.update(ao_orbs=range(aim.nao), mo_basis=False, mpi=True,
                            scratch=os.path.join(dirname, 'work'))
        self.rdm, _ = self.solve(self.mf, freqs=[], delta=0., add_rem='', save_dir=self.gs, **self.options)

    def get_gf(self, z):
        # Block2 takes a real frequency grid and one broadening per call, and
        # returns sorted distinct frequencies. Restore the user's grid order.
        nspin = 1 if self.mf.mo_coeff.ndim == 2 else 2
        nao = len(self.options['ao_orbs'])
        gf = np.empty((nspin, nao, nao, len(z)), dtype=complex)
        for eta in np.unique(z.imag):
            indices = np.flatnonzero(z.imag == eta)
            freqs, inverse = np.unique(z.real[indices], return_inverse=True)
            block = self.solve(self.mf, freqs=freqs, delta=eta, load_dir=self.gs, pdm_return=False, **self.options)
            gf[..., indices] = block[..., inverse]
        return gf
