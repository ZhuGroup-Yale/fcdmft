"""Step 3. Build the full-cell impurity Hamiltonian and GW double counting."""

from fcdmft.dmft.gwdmft import DMFT
from step1_dft import load_pbe


def make_dmft():
    dmft = DMFT(load_pbe())
    dmft.gw_dmft = True
    dmft.minao = {'Si': 'gth-szv'}
    dmft.gw_dc = dmft.gw_fc = True
    dmft.nval, dmft.ncore = 8, 0
    dmft.nbath, dmft.nb_per_e = 4, 4
    dmft.disc_type = 'direct'
    dmft.wl, dmft.wh, dmft.delta = -0.4, 0.4, 0.1  # Hartree
    dmft.solver_type = 'cc'
    return dmft


if __name__ == '__main__':
    make_dmft().set_ham()
