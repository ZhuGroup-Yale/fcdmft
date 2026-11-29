# Set up quantum embedding exercise environment

## 1. Prerequisites

**Using your Day 1 environment?** For Conda, run `conda activate NAME` with your Day 1 environment name. For a virtual environment, run `source /path/to/env/bin/activate` with your Day 1 environment path.

**Starting fresh?** Run these two commands to create and activate a Python 3.13 environment.

```bash
python3.13 -m venv ~/venvs/fcdmft-workshop
source ~/venvs/fcdmft-workshop/bin/activate
```

The notebooks use Python 3.11 or later and run without MPI. If you already have the packages below, go to step 2.

| Package | Tested minimum |
|---|---:|
| PySCF | 2.9.0 |
| Block2 | 0.5.2 |
| NumPy | 1.26.4 |
| SciPy | 1.13.1 |
| h5py | 3.11.0 |
| Matplotlib | 3.8.4 |
| JupyterLab | 4.4.4 |
| IPython | 8.30.0 |
| ipykernel | 6.29.5 |
| matplotlib-inline | 0.2.2 |

For a fresh Python 3.13 environment, choose one command below. Each installs all the packages in the table. In an existing Day 1 environment, install only the packages you’re missing.

**Standard install**

```bash
python -m pip install "pyscf==2.15.1" "block2==0.5.4" matplotlib jupyterlab ipykernel
```

If PySCF worked on Day 1, keep using it. For a fresh install on an **M-series Mac**, use the command below to install PySCF 2.15.1 from GitHub.

```bash
python -m pip install "pyscf @ https://github.com/pyscf/pyscf/archive/refs/tags/v2.15.1.zip" "block2==0.5.4" matplotlib jupyterlab ipykernel
```

## 2. Clone and install fcDMFT and libDMET

With your Python environment active, create a working folder such as `~/marcus-workshop`. Clone both repositories there and install them with pip.

```bash
mkdir -p ~/marcus-workshop
cd ~/marcus-workshop
git clone https://github.com/ZhuGroup-Yale/fcdmft.git
git clone https://github.com/gkclab/libdmet_preview.git
python -m pip install -e ./fcdmft -e ./libdmet_preview
python -m ipykernel install --sys-prefix --name fcdmft-workshop --display-name "Python (fcDMFT workshop)"
```

## 3. Open JupyterLab and check the installation

**In your terminal**

If you opened a new terminal, activate your environment as in step 1. Run these commands to start JupyterLab.

```bash
cd ~/marcus-workshop
jupyter lab
```

**In JupyterLab**

Create a notebook and select **Python (fcDMFT workshop)** as its kernel. Paste the Python code below into the first cell and press **Shift+Enter**. It loads the periodic driver and checks that FCI and DMRG with Block2 agree for a four-orbital impurity. The first run may take longer while Matplotlib initializes.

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

When the cell prints **Workshop ready**, setup is complete. If Python says it can’t find `fcdmft`, open the **Kernel** menu, choose **Change Kernel**, select **Python (fcDMFT workshop)**, and rerun the cell.

## 4. Open the exercises

Activate your workshop environment. For the course copy, open a terminal in the `Winter-School` folder you cloned on Day 1. If you still need the course materials, run `git clone https://github.com/Caltech-Marcus-Center/Winter-School.git` and then `cd Winter-School`.

Update your copy and start JupyterLab in the quantum embedding lesson folder.

```bash
git pull
cd 2026/05_quantum_embedding
jupyter lab
```

You can also open the exercises directly from the fcDMFT checkout you installed in section 2.

```bash
cd ~/marcus-workshop/fcdmft/examples/winter_school
jupyter lab
```

Open the notebooks in the order listed in the [exercise overview](README.md).
