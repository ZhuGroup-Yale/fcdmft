"""Step 4. Run one GW+DMFT cycle and compute the silicon lattice DOS."""

import numpy as np
from pyscf.data.nist import HARTREE2EV

from step3_set_ham import make_dmft


if __name__ == '__main__':
    dmft = make_dmft()
    dmft.load_ham()
    dmft.max_cycle = 1  # This demonstration uses a single DMFT cycle.
    dmft.opt_mu = False
    dmft.gmres_tol = 1e-3
    dmft.chkfile = 'DMFT_chk.h5'
    print('Si GW+DMFT demonstration: one DMFT cycle')
    dmft.kernel()
    omega = np.linspace(2., 13., 111) / HARTREE2EV
    dmft.get_ldos_latt(omega, 0.1 / HARTREE2EV)
