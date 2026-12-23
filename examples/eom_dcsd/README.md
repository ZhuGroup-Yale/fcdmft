# EOM-DCSD and EOM-DCSD-X

## Authors

**Jieru Chen, Chaoqun Zhang, Jiachen Li, and Tianyu Zhu**

This code accompanies *Equation-of-Motion Distinguishable Cluster Theory for Charged
Excitations from Molecules to Solids*. Jieru Chen and Chaoqun Zhang contributed
equally to the paper. Tianyu Zhu is the corresponding author.

The DCSD and EOM-DCSD modules credit Chaoqun Zhang and Tianyu Zhu. The periodic
ibDET modules credit Jiachen Li and Tianyu Zhu.

## Run H₂ on Grace

For the existing Grace checkout, start an interactive compute shell from the
login node. The molecular example takes only a few seconds once the shell opens.

```bash
srun -A zhu -p devel -N 1 -n 1 -c 4 --mem=8G -t 00:15:00 --pty bash
```

Inside that shell, run the following. The dedicated environment uses the
checkout for fcDMFT and the upstream PySCF 2.12.1 wheel. The absolute Python
path and `-I` bypass other Python installations, the current directory,
`PYTHONPATH`, and user site-packages. The two PySCF settings below also
disable local extensions and configuration overrides.

```bash
repo="$HOME/project/fcdmft-public"
venv="$HOME/.venvs/fcdmft-paper"
unset PYSCF_EXT_PATH
export PYSCF_CONFIG_FILE=/dev/null
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$venv/bin/python" -I "$repo/examples/eom_dcsd/01-h2.py"
```

To see exactly what a run will import, use the same interpreter. The check
prints the resolved paths and stops if a different checkout or PySCF is active.

```bash
"$venv/bin/python" -I - "$repo" <<'PYTHON'
from pathlib import Path
import sys
import fcdmft, pyscf
from fcdmft.solver import dcsd

for module in (fcdmft, dcsd, pyscf):
    print(module.__name__, module.__file__)
print("PySCF", pyscf.__version__)
assert Path(dcsd.__file__).resolve().parent == Path(sys.argv[1], "fcdmft/solver/dcsd").resolve()
assert Path(pyscf.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert pyscf.__version__ == "2.12.1"
PYTHON
```

### Set up a fresh environment on another checkout

From the root of the `paper/eom-dcsd` checkout, run the following once with
Python 3.11 on Linux. On Grace, `$HOME/.conda/envs/cz/bin/python` can supply
the base interpreter. Choose an unused environment directory. All installs
below go into that directory. The editable install follows changes in this
checkout, so keep the checkout in place.

```bash
repo="$(pwd -P)"
venv="$HOME/.venvs/fcdmft-paper"
python3.11 -I -m venv "$venv"
"$venv/bin/python" -I -m pip install 'pyscf==2.12.1' 'numpy==1.26.4' 'scipy==1.15.3' 'h5py==3.12.1'
"$venv/bin/python" -I -m pip install -e "$repo"
```

For ZnO, install the periodic dependencies into that same environment.
The Linux x86-64 MPI wheel supplies both mpi4py and the matching
`mpiexec` used in the single-node command below.

```bash
"$venv/bin/python" -I -m pip install 'mpi4py-mpich==3.1.5' 'matplotlib==3.9.4' \
    'libdmet @ git+https://github.com/gkclab/libdmet_preview.git@9cb11de173a508135aa90673f555c98172449af7'
```

### Expected H₂ result

The example calculates one RHF reference and one DCSD ground state for H₂ at
0.7430 Å in Cartesian aug-cc-pVTZ. It solves for three ionization roots and six
attachment roots with each EOM variant. EA is the negative of the lowest
attachment eigenvalue.

| Method | IP (eV) | EA (eV) |
| --- | ---: | ---: |
| EOM-DCSD | 16.3984 | −1.2728 |
| EOM-DCSD-X | 16.3932 | −1.2731 |

## Zinc-blende ZnO

### Run a small ZnO check first

From a Grace compute shell with four CPUs and 20 GiB of memory, paste the
block below. For a new shell use the H₂ allocation command above with
`--mem=20G -t 00:20:00`. The quick example uses one process. It computes
two frequencies on a 2 × 1 × 1 mesh with 18 occupied and 49 virtual embedding
orbitals. It exercises the periodic calculation through the DOS output.

```bash
(
  set -e
  cd "$(mktemp -d "/gpfs/gibbs/scratch/zhu/$USER/zno-quick.XXXXXX")"
  echo "ZnO output: $PWD"
  unset PYSCF_EXT_PATH
  export PYSCF_CONFIG_FILE=/dev/null
  export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  "$HOME/.venvs/fcdmft-paper/bin/python" -I -u "$HOME/project/fcdmft-public/examples/eom_dcsd/02-zno.py" --quick
)
```

The even-tempered Gaussian warning is expected for O and Zn. A successful
quick run prints Γ DOS values near **8.31 and 10.25 states per hartree** and
writes `zno_dos.npz`. Two sampled frequencies are sufficient to check the
DOS values. Fitting a gap requires the full frequency grid.

### Full 5 × 5 × 5 spectrum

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

Run the full 260-orbital example inside a **large-memory compute allocation**.
The measured 20 GiB interactive limit was exhausted during integral
construction. For the full run the PySCF memory setting is 350,000 MB. This is
a working-memory target for PySCF, not a Slurm allocation or a measured peak.
The required full-run memory with the built-in bases has not been benchmarked. Rank zero builds the integrals
and runs KRHF. Each MPI rank holds its own embedding Hamiltonian, DCSD
amplitudes and EOM intermediates. The following launches two ranks on one
allocated node. Use a fresh directory on shared scratch for every run.

```bash
repo="$HOME/project/fcdmft-public"
venv="$HOME/.venvs/fcdmft-paper"
unset PYSCF_EXT_PATH
export PYSCF_CONFIG_FILE=/dev/null
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
scratch="${SCRATCH:-/gpfs/gibbs/scratch/zhu/$USER}"
run=$(mktemp -d "$scratch/zno.XXXXXX") || exit 1
cd "$run" || exit 1
echo "ZnO output: $run"
HYDRA_LAUNCHER=fork "$venv/bin/mpiexec" -n 2 "$venv/bin/python" -I -u "$repo/examples/eom_dcsd/02-zno.py"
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

The DCSD, charged EOM and lambda modules were adapted from
[the PySCF fork used for the paper](https://github.com/Warlocat/pyscf/tree/0b2c9327360e6b3a4c2b7e19aa1c28c03b62a53d/pyscf/cc).
