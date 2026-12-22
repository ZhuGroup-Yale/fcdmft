# EOM-DCSD and EOM-DCSD-X

## Authors

**Jieru Chen, Chaoqun Zhang, Jiachen Li, and Tianyu Zhu**

This code accompanies *Equation-of-Motion Distinguishable Cluster Theory for Charged
Excitations from Molecules to Solids*. Jieru Chen and Chaoqun Zhang contributed
equally to the paper. Tianyu Zhu is the corresponding author.

The DCSD and EOM-DCSD modules credit Chaoqun Zhang and Tianyu Zhu. The periodic
ibDET modules credit Jiachen Li and Tianyu Zhu.

## H₂ from GW50

The restricted DCSD and EOM solvers live in `fcdmft.eom_dcsd`. From the
repository root, install fcDMFT and the standard PySCF release used here.

```sh
python -m pip install 'pyscf==2.12.1' 'numpy==1.26.4' 'scipy==1.15.3'
python -m pip install -e .
python examples/eom_dcsd/01-h2.py
```

The example calculates one RHF reference and one DCSD ground state for H₂ at
0.7430 Å in Cartesian aug-cc-pVTZ. It solves for three ionization roots and six
attachment roots with each EOM variant. EA is the negative of the lowest
attachment eigenvalue.

| Method | IP (eV) | EA (eV) |
| --- | ---: | ---: |
| EOM-DCSD | 16.3984 | −1.2728 |
| EOM-DCSD-X | 16.3932 | −1.2731 |

## Zinc-blende ZnO

The example builds range-separated density-fitting integrals and solves periodic
KRHF on a Γ-centered 5 × 5 × 5 mesh. Zn uses `cc-pVDZ-PP` with its matching
ECP. O uses `gth-cc-dzvp` with the `gth-hf-rev` pseudopotential. With the auxiliary basis unset, PySCF 2.12.1
generates even-tempered Gaussians for both elements. The IAO reference uses
`cc-pVDZ-PP@2s2p1d` for Zn and `gth-szv` for O.

`fcdmft.ibdet.make_embedding` embeds one primitive cell with static,
dynamical and one-index MP2 natural-orbital baths, selecting 65 occupied and
195 virtual orbitals. The impurity solver uses DCSD amplitudes and their lambda
equations with exchange-restored IP and EA Green’s functions. The final step
assembles the self-energy and evaluates the k-resolved density of states. For
ordinary EOM-DCSD, pass `exchange_restored=False` to `impurity_sigma`.
To use another solver, give it `embedding.mf` and pass its retarded fragment
self-energy to `embedding.get_dos_k(omega, eta, sigma)`.

Install libDMET and mpi4py with an MPI runtime. From the repository root, run
the script in a new directory on shared scratch. The 260-orbital calculation is
a large-memory cluster job. Rank zero builds the integrals and runs KRHF. Each
rank holds the embedding Hamiltonian, DCSD amplitudes and EOM intermediates.
Density-fitting contractions and orbital responses are shared across ranks.

```sh
python -m pip install mpi4py matplotlib 'libdmet @ git+https://github.com/gkclab/libdmet_preview.git@9cb11de173a508135aa90673f555c98172449af7'
example="$PWD/examples/eom_dcsd/02-zno.py"
mkdir zno-run && cd zno-run
mpiexec -n 2 python "$example"
```

The script writes `zno_cderi.h5` and `zno_dos.npz`. The latter contains the energy
grid in eV and the DOS per hartree, indexed by k-point and then frequency. The
archived calculation with the paper’s original bases gave a Γ gap of 3.806325 eV.
The example uses different bases, so its fitted peaks can shift.

The periodic routines are adapted from the Zhu group's ibDMFT implementation.
They use the DCSD/EOM kernels in fcDMFT, libDMET IAO and Fourier routines, and
fcDMFT Green’s-function vectors and iterative linear solver.

### Numerical checks

With upstream PySCF 2.12.1, H₂ reproduced both tabulated IP/EA pairs and
periodic H₂ reproduced the reference DOS on two MPI ranks. With the built-in
bases, a reduced ZnO run (2 × 1 × 1 mesh, 18 occupied and 49 virtual embedding
orbitals, 0.05 hartree broadening) gave Γ DOS values of 8.310 and 10.251 per
hartree at 0.33 and 0.48 hartree, respectively.
For a seven-frequency H₂O/STO-3G impurity check, the maximum absolute
self-energy difference from the production solver was below 0.0005 hartree
with the production response tolerances and below 2 × 10⁻¹⁰ hartree with tight
linear solves.

The DCSD, charged EOM, lambda and density-matrix modules were adapted from
[the PySCF fork used for the paper](https://github.com/Warlocat/pyscf/tree/0b2c9327360e6b3a4c2b7e19aa1c28c03b62a53d/pyscf/cc).
