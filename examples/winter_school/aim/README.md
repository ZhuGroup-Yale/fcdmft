# Anderson impurity model

Open the [AIM notebook](aim_workshop.ipynb) in JupyterLab and run the cells in order. We choose a flat band with half-bandwidth $D=1$ and hybridization strength $\Delta_0=0.015D$. At half filling, $\mu=0$ and $\epsilon_d=-U/2$. Every DOS plot shows the per-spin impurity spectrum $D A_d(\omega)$ against $(\omega-\mu)/D$.

| Part | What students compare | Notebook default |
|---|---|---|
| 1. Impurity solvers | Restricted HF, FCI, and CCSD on the same nine-orbital direct bath | Run all three solvers live |
| 2. Analysis of bath discretization error | CCSD at $U/D=0.2$ with 9, 19, 29, and 39 direct bath orbitals | Plot supplied spectra. Set `run_sizes = True` to calculate all four. |
| 3. Kondo peak | CCSD and DMRG on matching 39-orbital logarithmic baths | Run CCSD live and read the supplied DMRG spectra. Set `run_log = False` to use saved CCSD as well. |

## Part 1 · Compare the impurity DOS from FCI and CCSD

Scan $U/D=0.1,\ 0.2,\ 0.4$ with ten electrons in ten orbitals. All solvers use 385 frequencies in $[-0.30D,0.30D]$ with $\eta/D=\min(0.01,0.0002+0.1|\omega|/D)$. The integrated absolute difference between CCSD and FCI is 0.02%, 0.21%, and 1.59% of the FCI spectral weight in this window. The restricted HF spectrum stays fixed because its Hartree shift cancels $\epsilon_d$.

## Part 2 · Analysis of bath discretization error

The hybridization figure compares 9 and 39 bath orbitals with the exact flat band. It uses $\eta=0.05D$ to broaden the discrete bath levels. The impurity DOS uses the same grid and broadening as Part 1. As the bath grows, the positive inner peak moves from $0.023D$ to $0.013D$, $0.009D$, and $0.007D$. Even with 39 orbitals the DOS at zero is only 0.8% of the inner peak height. [Supplied direct-bath spectra](reference/aim_bath_size.csv)

## Part 3 · Resolve the Kondo peak

Within $|\omega|<0.025D$, the direct bath has one orbital and the logarithmic bath with $\Lambda=1.8$ has 27. The figure shows the orbital energies below each hybridization curve.

| $U/D$ | $U/\Delta_0$ | $\Lambda$ (`log_exp`) | Frequencies | CCSD peak width / DMRG peak width |
|---:|---:|---:|---:|---:|
| 0.1 | $6\tfrac23$ | 1.7 | 71 | 1.04 |
| 0.2 | $13\tfrac13$ | 1.8 | 67 | 2.53 |

Each live CCSD calculation uses 40 electrons and the frequency grid of its DMRG reference. At interior bath levels the broadening is $\eta_i=\min[0.04D,(\epsilon_{i+1}-\epsilon_{i-1})/2]$. Gaps wider than $0.02D$ receive three equally spaced interior points. Gaps between $0.005D$ and $0.02D$ receive a midpoint. At added points we interpolate the broadening. CCSD reproduces the DMRG peak height within 2% at both interactions. The table compares full widths at half maximum, interpolated on each side of zero. [Saved CCSD spectra](reference/aim_39bath.csv)

The supplied DMRG spectra come from the full-space calculations in `Kondo.zip` under `Kondo/model/SIAM/full/U*/`. The `*_dmrg_log.dat` files contain the DOS and the `*_dmrg_log_sigmaR.dat` files contain the complex retarded self-energy. [Supplied DMRG data](reference/dmrg_39bath.csv) · [Science supplementary materials, Sec. 2](https://doi.org/10.1126/science.adq7402) · [Zenodo archive](https://doi.org/10.5281/zenodo.18686908)

## Run a part from the terminal

Activate the workshop environment and run these commands from the `aim/` folder. Choose the desired `--part` value. Each part calculates its own spectra and writes a CSV and PNG in the working directory. [Workshop installation](../INSTALL.md)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export FCDMFT_SERIAL=1
python aim_workshop.py --part 1
```

Run `python plot_spectra.py` to redraw completed parts. If Parts 1 and 3 are both present it also plots the real and imaginary parts of the self-energy. The CSV files include the spin-summed impurity occupation and the full retarded self-energy, including the Hartree term.
