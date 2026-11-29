"""The public driver accepts both integral arrays and a periodic mean field."""

import numpy as np
import pytest
from pyscf.pbc import gto, scf

from fcdmft.dmft import gwdmft


def test_integral_driver(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    h = np.array([[[-0.3]], [[0.3]]])
    density = np.array([[[2.]], [[0.]]])
    eri = np.zeros((1, 1, 1, 1))
    dmft = gwdmft.DMFT(h, np.zeros_like(h), density, eri, nval=1, ncore=0,
                       nbath=1, nb_per_e=1, disc_type='direct')
    dmft.set(max_cycle=1, gw_dmft=False, verbose=0)
    dmft.kernel(mu0=0.05, wl=-1., wh=1., delta=0.1, opt_mu=False)
    assert dmft._scf.converged


def test_periodic_driver():
    pytest.importorskip('libdmet')
    from fcdmft.dmft.fullcell import DMFT
    cell = gto.Cell(atom='He 0 0 0', basis='sto-3g', a=6*np.eye(3), verbose=0).build()
    kmf = scf.KRHF(cell, cell.make_kpts([1, 1, 1]))
    assert isinstance(gwdmft.DMFT(kmf), DMFT)
    assert gwdmft.DMFT(kmf=kmf).kmf is kmf


def test_ccgf_rectangular_ao_blocks():
    from pyscf import cc, gto as mol_gto, scf as mol_scf
    from fcdmft.solver.ccgf import CCGF

    mol = mol_gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    mf = mol_scf.RHF(mol).run()
    mycc = cc.CCSD(mf).run()
    mycc.solve_lambda()
    gf = CCGF(mycc, tol=1e-9)
    w = np.array([-0.7, 0.1, 0.7])
    for method, index in ((gf.ipccsd_ao, (slice(None), [1])),
                          (gf.eaccsd_ao, ([1], slice(None)))):
        direct = method([0, 1], w, mf.mo_coeff, 0.1)[index]
        projected = method([0, 1], w, mf.mo_coeff, 0.1, [1])
        reduced = method([0, 1], w, mf.mo_coeff, 0.1, qs=[1], MOR=True, omega_mor=w)
        np.testing.assert_allclose(projected, direct, atol=1e-7)
        np.testing.assert_allclose(reduced, direct, atol=1e-7)
