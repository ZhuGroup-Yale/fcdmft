'''MPI collectives used by the single-process and distributed fcDMFT drivers.'''

import os

MPI = None
if os.environ.get('FCDMFT_SERIAL') != '1':
    try:
        from mpi4py import MPI
    except (ImportError, OSError, RuntimeError):
        # Wheels can raise RuntimeError or OSError when libmpi cannot be loaded.
        pass


if MPI is None:
    # Independent serial writers launched by mpiexec would share scratch files.
    if any(int(os.environ.get(var) or 1) > 1 for var in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'PMIX_SIZE')):
        raise RuntimeError('A multi-process fcDMFT run requires working MPI and FCDMFT_SERIAL unset')

    class _SerialComm:
        rank, size = 0, 1

        def bcast(self, value, root=0):
            return value

        def gather(self, value, root=0):
            return [value]

        def allgather(self, value):
            return [value]

        def Get_rank(self):
            return self.rank

        def Get_size(self):
            return self.size

        def Barrier(self):
            pass

    comm = _SerialComm()
else:
    comm = MPI.COMM_WORLD


def allreduce_inplace(comm, array):
    '''Sum arrays across ranks using PySCF's memory-bounded reduction.'''
    if comm.size > 1:
        from pyscf.pbc.mpitools.mpi_helper import safeAllreduceInPlace
        safeAllreduceInPlace(comm, array)


def block2_communicator(backend):
    '''Use Block2's serial communicator for a single-rank, non-MPI build.'''
    if MPI is not None and hasattr(backend, 'MPICommunicator'):
        return backend.MPICommunicator()
    if comm.size > 1:
        raise ImportError('A multi-rank DMRG calculation requires an MPI-enabled Block2 build')
    return backend.ParallelCommunicator(1, 0, 0)
