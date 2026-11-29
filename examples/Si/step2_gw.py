"""Step 2. Compute GW@PBE and save the lattice self-energy for embedding."""

from fcdmft.gw.pbc.krgw_ac import KRGWAC
from step1_dft import load_pbe


if __name__ == '__main__':
    gw = KRGWAC(load_pbe())
    gw.fc = True
    gw.fullsigma = True
    gw.writefile = 1  # Write ac_coeff.h5 and vxc.h5 for the DMFT driver.
    gw.kernel()
