# Ab initio GW+DMFT: Periodic H Chain

Open [the workshop notebook](hchain_workshop.ipynb) and run the cells in order. Compare the density of states (DOS), ionization potential (IP), electron affinity (EA), and minimum band gap of a periodic H chain with alternating 1.0 and 1.5 Å bonds.

| Part | Live calculation | Question |
|---|---|---|
| I | PBE → GW@PBE → GW@PBE+DMFT | How much does each step open the gap, and which edges improve? |
| II | HF → GW@HF → GW@HF+DMFT | How can both band edges move appreciably while the gap changes very little? |

All six spectra are calculated live. At the end of Part I, compute the periodic EOM-CCSD IP, EA and gap at $k_z=+4/9$ and compare them with the GW@PBE+DMFT peaks at the same momentum. Part II reuses the HF orbitals and EOM-CCSD energies from Part I to benchmark GW@HF+DMFT at the same momentum. The full notebook took **2 min 43 s** on one CPU thread. Part II took **33 s**. [Installation guide](../INSTALL.md)

## Calculation and output

The two-H cell uses GTH-DZVP, GTH-HF-rev, a Γ-centered 1 × 1 × 9 mesh, range-separated density fitting, and `exxdiv=None`. Both GW calculations use the full self-energy and `fc=False`. In each embedding, the two valence IAOs couple to 16 direct bath orbitals. Together with the eight PAOs this gives 26 orbitals in the CCSD solver.

In both parts, `set_ham()` builds the local Hamiltonian in Step 3 and `kernel()` converges the bath in Step 4. The bath window spans −0.5 to +1.0 Ha around each GW midgap, the self-consistency broadening is 0.1 Ha, and the hybridization threshold is 0.001 Ha. For the final DOS, `get_ldos_latt` uses 12 equally spaced MOR training energies from −12 to +12 eV relative to the HF midgap. Both branches evaluate 121 frequencies at 0.2 eV spacing and 0.4 eV broadening. The DOS averages all nine k-points. The IP and EA are fitted at $k_z=+4/9$.

Each notebook run creates a directory under `notebook-results/` with three DOS figures, `dos.csv`, and `gaps.csv`. Mean-field edges come from the orbital energies. GW and GW+DMFT edges come from Lorentzian fits to the k-resolved DOS. The table reports absolute IP and EA in eV, their difference, and signed errors relative to EOM-CCSD. The EOM markers in the last plot locate the two band edges.

## Run from the terminal

From this folder, run `python hchain_workshop.py --part 1` for PBE or `python hchain_workshop.py --part 2` for HF. Each part computes its three DOS curves and the EOM-CCSD benchmark at $k_z=+4/9$ and writes `dos.png`, `dos.csv`, `gaps.csv`, and `summary.json` under `hchain_part1/` or `hchain_part2/`. Run `python hchain_workshop.py` to do both in order. Part II then reuses the HF and EOM-CCSD results and writes the comparison plot to `hchain_part2/embedding-dos.png`.
