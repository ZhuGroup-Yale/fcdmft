# 1D and 2D Hubbard models

Open the notebook in JupyterLab and run the cells in order. Parts 1–4 use the half-filled 1D chain to explore impurity solvers, cluster size, self-consistency, and bath size. Part 5 uses UCCSD on a 2D plaquette to show how the local moments and spin-resolved DOS alternate between neighboring sites. [Workshop notebook](hubbard_chain.ipynb) · [Installation guide](../INSTALL.md)

## Run the 1D calculations from the terminal

The companion script groups the 1D calculations into **two command-line parts**. Both run at $U/t=2$ and $6$. In the table, $1+9$ means one impurity site and nine bath orbitals. [Hubbard chain script](hubbard_chain.py)

Activate the workshop environment, then run these commands from the folder containing `aim/`, `hubbard/`, and `hchain/`.

```bash
cd hubbard
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export FCDMFT_SERIAL=1
```

| Command | Cases and output | One-core reference time |
|---|---|---|
| `python hubbard_chain.py --part 1 --nimp 1 --solvers cc fci dmrg` | Compare three solvers on $1+9$ in `hubbard_fig1_1imp_cc_fci_dmrg.png`. | About 6 min |
| `python hubbard_chain.py --part 1` | Compare CCSD and FCI on $1+9$ and $2+8$ in `hubbard_fig1.png`. | About 2 min |
| `python hubbard_chain.py --part 2` | Compare the $1+29$ and $2+28$ CCSD spectra in `hubbard_bath_size_dos.png` and `hubbard_bath_size_sigma.png`. | About 2 min 40 s |

Figures, spectra, and timing tables are written to the current directory. Either command-line part accepts `--nimp 1` or `--nimp 2` to select one cluster size. The default is Part 1 with CCSD and FCI.

## Reading the chain spectra

The script’s first figure follows Fig. 1 of Zhu et al. Each solver converges its own bath using the same direct discretization, which integrates the hybridization spectral density in equal-width energy bins. The published figure used Gauss–Legendre quadrature. FCI is exact for its finite impurity Hamiltonian. Differences between self-consistent curves also include the change in the bath. [Original paper](https://doi.org/10.1103/PhysRevB.100.115154)

- **Top row.** Impurity DOS per site and spin on 57 frequencies from $-7t$ to $+7t$ relative to $\mu=U/2$, with spacing $0.25t$ and broadening $\eta=0.5t$.
- **Bottom row.** Imaginary part of the on-site self-energy $\Sigma_{11}(\mu+i\nu)$ at 14 imaginary frequencies, from $\nu/t=0.2$ to $10$.
- **Self-consistency.** The chain has 100 sites, giving 100 single-site or 50 two-site momenta. The bath window is $\mu\pm7t$ and the DMFT broadening is $0.5t$. The iteration stops when the unnormalized norm of the change in the mixed hybridization falls below $10^{-3}t$. FCI and CCSD use the fcDMFT Green’s-function solver tolerance of $10^{-4}$.

At $U/t=6$, changing the CCSD impurity from one site to two lowers the Fermi-level DOS per site and spin from $t\rho(\mu)=0.1379$ to $0.0262$. With the larger baths the corresponding values are $0.1227$ and $0.0305$. The cluster size makes the larger difference in this example.

Part 4 of the notebook uses the saved large-bath CCSD spectra. Set `run_large_bath = True` in that cell to compute them yourself. [Large-bath DOS](reference/hubbard_bath_size_dos.csv)

## DMRG with Block2 on both cluster sizes

Run `python hubbard_chain.py --part 1 --solvers cc fci dmrg` to include two-site DMRG. Each DMRG case allows up to 10 DMFT cycles. The ground-state schedule is $M=200$ for four sweeps and $M=400$ for up to six more, with an energy tolerance of $10^{-12}t$. The Green’s function uses $M=200$ for up to four sweeps per frequency, with sweep tolerance $10^{-4}$ and inner squared-residual tolerance $10^{-8}$.
