import numpy as np

import fcdmft.gw.minimax.minimax_rpa
import fcdmft.gw.minimax.minimax_exp_gw
import fcdmft.gw.minimax.minimax_minimal

import pytest

tol = 1e-4

@pytest.mark.parametrize("k", [30])
@pytest.mark.parametrize("E_range", np.geomspace(2401.0, 1e5, num=40))
def test_frequency_grids(k, E_range):
    gridpts_orig, coefs_orig = fcdmft.gw.minimax.minimax_rpa.get_frequency_minimax_grid(k, E_range)
    gridpts_new, coefs_new = fcdmft.gw.minimax.minimax_minimal.get_frequency_minimax_grid(k, E_range)
    assert np.allclose(gridpts_orig, gridpts_new, rtol=tol)
    assert np.allclose(coefs_orig, coefs_new, rtol=tol)

@pytest.mark.parametrize("k", [30])
@pytest.mark.parametrize("E_range", np.geomspace(2401.0, 1e5, num=40))
def test_time_grids(k, E_range):
    gridpts_orig, coefs_orig = fcdmft.gw.minimax.minimax_exp_gw.get_time_minimax_grid(k, E_range)
    gridpts_new, coefs_new = fcdmft.gw.minimax.minimax_minimal.get_time_minimax_grid(k, E_range)
    assert np.allclose(gridpts_orig, gridpts_new, rtol=tol)
    assert np.allclose(coefs_orig, coefs_new, rtol=tol)
