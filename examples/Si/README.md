# Silicon GW+DMFT in four steps

Use the same working directory for all four commands. You can also run each script by its absolute path from an empty calculation directory.

```bash
python step1_dft.py
python step2_gw.py
python step3_set_ham.py
python step4_dmft.py
```

1. Run PBE on a 4 × 4 × 4 k-mesh. This writes `scf.chk` and `gdf_ints.h5`.
2. Run GW@PBE and save the lattice self-energy.
3. Construct the impurity Hamiltonian in the cell's IAO and PAO basis and compute the local GW double counting.
4. Solve the embedding problem with CCSD and write the lattice DOS to `dmft_dos.h5`. This demonstration uses **one DMFT cycle**. Increase `max_cycle` in step 4 for a self-consistency study.

The older Si scripts and the CAS-CCSD variant use a different set of input files. Use a separate working directory for those calculations.
