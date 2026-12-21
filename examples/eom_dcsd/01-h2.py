#!/usr/bin/env python
#
# Author: Chaoqun Zhang
#         Tianyu Zhu
#

"""Vertical ionization energy and electron affinity of GW50 H2.

Compare EOM-DCSD and EOM-DCSD-X using the same restricted DCSD
ground state at a bond length of 0.7430 angstrom.
"""

import numpy as np
from pyscf import gto, scf
from fcdmft.eom_dcsd import dcsd, eom_rdcsd
from pyscf.data.nist import HARTREE2EV
from fcdmft import eom_dcsd

mol = gto.M(atom='H 0 0 0; H 0 0 0.7430', basis='aug-cc-pvtz', cart=True)
mf = scf.RHF(mol).set(conv_tol=1e-10).run()
mycc = dcsd.DCSD(mf).set(conv_tol=1e-9).run()
if not (mf.converged and mycc.converged):
    raise RuntimeError('Unconverged H2 ground state')

for name, solver in [('DCSD', eom_rdcsd), ('DCSD-X', eom_dcsd)]:
    ip = solver.EOMIP(mycc)
    ea = solver.EOMEA(mycc)
    e_ip, _ = ip.kernel(nroots=3)
    e_ea, _ = ea.kernel(nroots=6)
    if not (np.all(ip.converged) and np.all(ea.converged)):
        raise RuntimeError(f'Unconverged {name} roots')
    print(f'{name}: IP = {min(e_ip)*HARTREE2EV:.4f}, EA = {-min(e_ea)*HARTREE2EV:.4f} eV')
