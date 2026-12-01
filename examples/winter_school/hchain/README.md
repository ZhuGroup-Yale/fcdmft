# Ab initio GW+DMFT: Periodic H Chain

Open [the workshop notebook](hchain_workshop.ipynb) and run the cells in order. Compare the density of states (DOS), ionization potential (IP), electron affinity (EA), and band gap of a periodic H chain. Parts I and II use alternating 1.0 and 1.5 Å bonds. Part III brings the bonds closer to equal at 1.2 and 1.3 Å.

| Part | Live calculation | Question |
|---|---|---|
| I | PBE → GW@PBE → GW@PBE+DMFT | How much does each step open the gap, and which edges improve? |
| II | HF → GW@HF → GW@HF+DMFT | How can both band edges move appreciably while the gap changes very little? |
| III | PBE → GW@PBE → GW@PBE+DMFT | How much of the gap opens beyond PBE when the bonds are closer to equal? |

All spectra are calculated live. At the end of Part I, compute the periodic EOM-CCSD IP, EA and gap at the zone boundary ($k_z=1/2$). Part II reuses the HF orbitals and EOM-CCSD energies from Part I. Part III can run independently after the first setup cell and uses a supplied EOM-CCSD benchmark for the 1.2/1.3 Å chain. The full notebook took **6 min 57 s** on one CPU thread. [Installation guide](../INSTALL.md)

## Calculation and output

The two-H cell uses GTH-DZVP, GTH-HF-rev, a Γ-centered 1 × 1 × 12 mesh, range-separated density fitting, and `exxdiv=None`. All GW calculations use the full self-energy and `fc=False`. The direct bath allocates 16 orbitals to the two valence IAOs. Together with the eight PAOs this gives 26 orbitals in the CCSD solver.

In each part, `set_ham()` builds the local Hamiltonian in Step 3 and `kernel()` converges the bath in Step 4. The bath window spans −0.5 to +1.0 Ha around each GW midgap, the self-consistency broadening is 0.1 Ha, and the hybridization threshold is 0.001 Ha. For the final DOS, `get_ldos_latt` uses 12 equally spaced MOR training energies from −12 to +12 eV relative to the HF midgap in Parts I and II and the PBE midgap in Part III. All spectra use 121 frequencies at 0.2 eV spacing and 0.4 eV broadening. The DOS averages all twelve k-points.

Each notebook run creates a directory under `notebook-results/` with the Part I and II DOS figures, `dos.csv`, and `gaps.csv`. Part III writes its own figure and tables in the `GW-PBE-weak/` subfolder. At $k_z=1/2$, mean-field edges come from the orbital energies and GW and GW+DMFT edges come from Lorentzian fits to the k-resolved DOS. Tables give IP, EA, their difference, and signed errors relative to EOM-CCSD in eV.

## Run from the terminal

From this folder, run `python hchain_workshop.py --part 1`, `--part 2`, or `--part 3` to select a calculation. Each part writes `dos.png`, `dos.csv`, `gaps.csv`, and `summary.json` under `hchain_part1/`, `hchain_part2/`, or `hchain_part3/`. Run `python hchain_workshop.py` to do all three in order. Part II then reuses the HF and EOM-CCSD results and writes the comparison plot to `hchain_part2/embedding-dos.png`.
