"""Step 1. Run periodic PBE for silicon and save the mean field and DF integrals."""

from pathlib import Path

from pyscf import lib
from pyscf.pbc import df, dft, gto

KMESH = (4, 4, 4)
INTEGRALS = 'gdf_ints.h5'
CHECKPOINT = 'scf.chk'


def make_pbe():
    cell = gto.Cell(
        atom='Si 2.03625 2.03625 2.03625; Si 3.39375 3.39375 3.39375',
        a=[[0., 2.715, 2.715], [2.715, 0., 2.715], [2.715, 2.715, 0.]],
        unit='angstrom', basis='gth-dzvp', pseudo='gth-pbe', precision=1e-12,
        max_memory=20000, verbose=5,
    ).build()
    kpts = cell.make_kpts(KMESH)
    kmf = dft.KRKS(cell, kpts, xc='pbe')
    kmf.with_df = df.RSDF(cell, kpts)
    return kmf


def load_pbe():
    for name in (INTEGRALS, CHECKPOINT):
        if not Path(name).is_file():
            raise FileNotFoundError(f'{name} is missing. Run step1_dft.py in this directory first.')
    kmf = make_pbe()
    kmf.__dict__.update(lib.chkfile.load(CHECKPOINT, 'scf'))
    kmf.with_df._cderi = INTEGRALS
    return kmf


if __name__ == '__main__':
    kmf = make_pbe()
    if not Path(INTEGRALS).is_file():
        kmf.with_df._cderi_to_save = INTEGRALS
        kmf.with_df.build(j_only=False)
    kmf.with_df._cderi = INTEGRALS
    kmf.chkfile = CHECKPOINT
    kmf.kernel()
    if not kmf.converged:
        raise RuntimeError('Si PBE did not converge.')
