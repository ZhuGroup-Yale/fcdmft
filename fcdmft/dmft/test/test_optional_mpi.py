"""Exercise the workshop imports in fresh interpreters with unavailable MPI."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class OptionalMPI(unittest.TestCase):
    def test_workshop_imports(self):
        check = '''
from importlib.util import find_spec
import sys
sys.path.insert(1, sys.argv[1])
import numpy as np
from fcdmft.dmft._mpi import MPI, allreduce_inplace, comm
from fcdmft.gw.mol import gw_dc
from fcdmft.gw.pbc import krgw_ac
from fcdmft.solver import ccgf, uccgf

assert MPI is None and comm.size == 1
assert gw_dc.comm is krgw_ac.comm is ccgf.comm is uccgf.comm is comm
if find_spec('libdmet') is not None:
    from fcdmft.dmft import gwdmft
    assert gwdmft.comm is comm
values = np.array([2., 3.])
allreduce_inplace(comm, values)
np.testing.assert_array_equal(comm.gather(values), [[2., 3.]])
'''
        repo = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
            env.setdefault('MPLCONFIGDIR', tmp)
            for key in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'PMIX_SIZE', 'FCDMFT_SERIAL'):
                env.pop(key, None)
            # Python can find a wheel even when its MPI extension cannot load libmpi.
            for error in ('ModuleNotFoundError', 'OSError', 'RuntimeError'):
                with self.subTest(error=error):
                    Path(tmp, 'mpi4py.py').write_text(f'raise {error}("cannot load MPI library")\n')
                    subprocess.run([sys.executable, '-c', check, str(repo)], cwd=tmp, env=env, check=True)
            with self.subTest(force_serial=True):
                Path(tmp, 'mpi4py.py').write_text('raise AssertionError("unexpected MPI initialization")\n')
                subprocess.run([sys.executable, '-c', check, str(repo)], cwd=tmp,
                               env=dict(env, FCDMFT_SERIAL='1'), check=True)
