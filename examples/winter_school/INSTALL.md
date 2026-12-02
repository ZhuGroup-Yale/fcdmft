# Set up quantum embedding exercise environment

## 1. Choose one starting point

The workshop uses Python 3.11 or later. MPI is optional.

### A. Use your Day 1 environment

If PySCF and Block2 already work, activate your environment. Replace `NAME` with your Conda environment name.

```bash
conda activate NAME
```

If Matplotlib, Jupyter Notebook, and ipykernel are already installed, go straight to section 2. If any are missing, run the command below. This installs the `jupyter-notebook` command in the active environment.

```bash
python -m pip install matplotlib notebook ipykernel
```

### B. Install from scratch

Create a Conda environment with Python 3.13, the version used for the fresh-install test.

```bash
conda create -n fcdmft-workshop python=3.13 pip
conda activate fcdmft-workshop
```

Install PySCF, Block2, and the notebook tools using **one** command for your computer.

**Linux, WSL, or Intel Mac**

```bash
python -m pip install "pyscf==2.15.1" "block2==0.5.4" matplotlib notebook ipykernel
```

**M-series Mac** — install PySCF from its GitHub release.

```bash
python -m pip install "pyscf @ https://github.com/pyscf/pyscf/archive/refs/tags/v2.15.1.zip" "block2==0.5.4" matplotlib notebook ipykernel
```

<details>
<summary>Tested minimum package versions</summary>

| Package | Tested minimum |
|---|---:|
| PySCF | 2.9.0 |
| Block2 | 0.5.2 |
| NumPy | 1.26.4 |
| SciPy | 1.13.1 |
| h5py | 3.11.0 |
| Matplotlib | 3.8.4 |
| IPython | 8.30.0 |
| ipykernel | 6.29.5 |
| matplotlib-inline | 0.2.2 |

</details>

## 2. Install the workshop packages

With your environment active, clone fcDMFT and libDMET into a working folder.

```bash
mkdir -p ~/marcus-workshop
cd ~/marcus-workshop
git clone https://github.com/ZhuGroup-Yale/fcdmft.git
git clone https://github.com/gkclab/libdmet_preview.git
```

Install both checkouts into the active environment.

```bash
python -m pip install -e ./fcdmft -e ./libdmet_preview
```

## 3. Open Jupyter Notebook

The exercises are in the Marcus Winter School repository. If you opened a new terminal, reactivate the environment from section 1.

**Already cloned `Winter-School` on Day 1?** Open a terminal in that checkout and run `git pull`.

**First time using the course repository?** Clone it into your working folder:

```bash
cd ~/marcus-workshop
git clone https://github.com/Caltech-Marcus-Center/Winter-School.git
cd Winter-School
```

From the root of `Winter-School`, open the quantum embedding lesson:

```bash
cd 2026/05_quantum_embedding
jupyter notebook
```

## 4. Check the installation

**In Jupyter Notebook**, create a notebook and select **Python 3 (ipykernel)** if prompted. Paste the code below into its first cell and press **Shift+Enter**. It loads the periodic driver and checks that FCI and DMRG with Block2 agree. The first run may take longer while Matplotlib initializes.

```python
import numpy as np
from pyscf import lib
from fcdmft import model
from fcdmft.dmft.fullcell import DMFT

if lib.num_threads() != 1:
    lib.num_threads(1)
values = []
for solver in ("fci", "dmrg"):
    aim = model.AIM(eps_d=-0.5, U=1.0, bath_e=[-0.5, 0.0, 0.5],
                    bath_v=[0.2, 0.2, 0.2], solver_type=solver)
    aim.set(verbose=0, max_memory=400).kernel(nelec=4)
    values.append(aim.get_gf_imp([0.25], delta=0.2)[0, 0, 0, 0])

np.testing.assert_allclose(*values, atol=1e-4, rtol=0)
print("Workshop ready")
```

When the cell prints **Workshop ready**, use the same kernel to open the notebooks in your `Winter-School/2026/05_quantum_embedding` folder. Follow the order in the [Marcus Winter School exercise overview](https://github.com/Caltech-Marcus-Center/Winter-School/tree/main/2026/05_quantum_embedding).
