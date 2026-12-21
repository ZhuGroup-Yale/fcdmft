# EOM-DCSD and EOM-DCSD-X

## H₂ from GW50

From the repository root, install the PySCF revision that supplies the restricted
DCSD ground state and charged EOM equations. Building PySCF from source needs a
C compiler, CMake and BLAS.

```sh
python -m pip install 'pyscf @ git+https://github.com/Warlocat/pyscf.git@0b2c9327360e6b3a4c2b7e19aa1c28c03b62a53d'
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
KRHF on a Γ-centered 5 × 5 × 5 mesh. It embeds one primitive cell with static,
dynamical and one-index MP2 natural-orbital baths, selecting 65 occupied and
195 virtual orbitals. The impurity solver uses DCSD amplitudes and their lambda
equations with exchange-restored IP and EA Green’s functions. The final step
assembles the self-energy and evaluates the k-resolved density of states. For
ordinary EOM-DCSD, pass `exchange_restored=False` to `embedded_spectrum`.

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
archived spectrum at Γ gives peaks at 8.806047 and 12.612372 eV, a gap of
**3.806325 eV** at this mesh and embedding size. To check the fit against the
included production data, run the following from the repository root.

```python
import numpy as np
from fcdmft.eom_dcsd.utils import find_all_peaks

energy, dos = np.loadtxt("examples/eom_dcsd/zno_gamma.csv", delimiter=",", skiprows=1).T
peaks = find_all_peaks(energy, dos)
print(min(peaks[peaks > 11.5]) - max(peaks[peaks < 11.5]))
```

The periodic routines are adapted from the Zhu group's ibDMFT implementation.
They reuse the PySCF DCSD/EOM kernels, libDMET IAO and Fourier routines, and
fcDMFT Green’s-function vectors and iterative linear solver. The four small
basis files contain the Zn or O blocks used by the production run. The O
orbital basis is from [Ye and Berkelbach (2022)](https://doi.org/10.1021/acs.jctc.1c01099).

### Numerical checks

H₂ reproduces both tabulated IP/EA pairs. The periodic implementation was
exercised on a reduced ZnO mesh and on a small periodic H₂ cell with two MPI
ranks. For a seven-frequency H₂O/STO-3G impurity check, the maximum absolute
self-energy difference from the production solver was below 0.0005 hartree
with the production response tolerances and below 2 × 10⁻¹⁰ hartree with tight
linear solves. The 5³ gap quoted above was fitted from the archived spectrum.
