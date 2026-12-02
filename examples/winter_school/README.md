# Quantum embedding workshop

## Before class

Follow the [installation guide](INSTALL.md) and run the readiness check. It should print `Workshop ready`.

## During the exercise

Activate your workshop environment and run `jupyter notebook` from the folder containing this README. Open the notebooks in order. If prompted, select the same kernel you used for the readiness check. Press **Shift+Enter** to run each cell.

| Notebook | What you’ll learn |
|---|---|
| [Anderson impurity model](aim/aim_workshop.ipynb) | Compare restricted HF, FCI, and CCSD for one impurity coupled to nine bath orbitals. Then see how bath discretization affects the Kondo peak and compare CCSD with saved DMRG spectra. |
| [1D and 2D Hubbard models](hubbard/hubbard_chain.ipynb) | Compare impurity solvers, including live DMRG with Block2. See how cluster size, self-consistency, and bath size change the chain’s density of states, then examine antiferromagnetism on a 2×2 plaquette. |
| [Ab initio GW+DMFT: Periodic H Chain](hchain/hchain_workshop.ipynb) | Compare PBE- and HF-based GW+DMFT with periodic EOM-CCSD at $k_z=1/2$, then see how reducing the bond alternation changes the gap. |

For terminal commands, see the lesson READMEs for the [Anderson impurity model](aim/README.md), [Hubbard models](hubbard/README.md), and [periodic H chain](hchain/README.md).
