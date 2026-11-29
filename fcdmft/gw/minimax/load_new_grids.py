import functools
import importlib.resources
from dataclasses import dataclass

import h5py
import numpy as np

import fcdmft.gw.minimax


@dataclass
class MinimaxGrid:
    """Dataclass for minimax grid data
    """
    n: int
    coefs: np.ndarray
    gridpts: np.ndarray
    interp_pts: np.ndarray
    extrema: np.ndarray
    err: float
    R: float

def load_grid_from_group(h5group):
    """Load a grid from an h5py group."""
    n = h5group['n'][()]
    coefs = h5group['coefs'][()]["hi"]
    gridpts = h5group['gridpts'][()]["hi"]
    interp_pts = h5group['interp_pts'][()]["hi"]
    extrema = h5group['extrema'][()]["hi"]
    err = h5group['err'][()]["hi"]
    R = h5group['R'][()]["hi"]

    # Create a MinimaxGrid instance
    return MinimaxGrid(
        n=n,
        coefs=coefs,
        gridpts=gridpts,
        interp_pts=interp_pts,
        extrema=extrema,
        err=err,
        R=R
    )


@functools.cache
def load_grids_finite(filename):
    """Load finite grids from an hdf5 or jld2 file.

    Parameters
    ----------
    filename : str
        path to the hdf5 or jld2 file containing the grids

    Returns
    -------
    dict
        a dictionary of MinimaxGrid objects, where keys are tuples
        (n, R) representing the number of grid points and the upper
        bound for Emax/Emin
    """
    f = h5py.File(filename, 'r')
    grids = {}
    for grid_name, grid_data in f.items():
        if grid_name.split("_")[0] not in ('time', 'freq'):
            continue
        g = load_grid_from_group(grid_data)
        grids[(g.n, g.R)] = g
    f.close()
    return grids

def search_grids(n, R, grids_finite) -> MinimaxGrid:
    """Find the best grid for a given n and R.

    Parameters
    ----------
    n : int
        number of grid points
    R : float
        upper bound for Emax/Emin
    grids_finite : dict
        dictionary of finite grids, where keys are tuples (n, R)
    grids_inf : dict
        dictionary of infinite grids, where keys are n

    Returns
    -------
    MinimaxGrid
        the best matching grid for the given n and R;
        throws ValueError if no suitable grid is found
    """

    assert R > 0, "R must be positive for finite grids"
    keys_correct_n = [k for k in grids_finite.keys() if k[0] == n]
    if not keys_correct_n:
        raise ValueError(f"No grid found for n={n} in finite grids")
    Rs = [k[1] for k in keys_correct_n]
    # return the grid with the closest R to the requested one
    # which is at least as large as the requested one
    closest_R = min((r for r in Rs if r >= R), default=None)
    if closest_R is None:
        raise ValueError(f"No grid found for n={n} and R={R}")
    return grids_finite[(n, closest_R)]


def get_frequency_minimax_grid(k, E_range, grid_type='even'):
    """Get the frequency minimax grid for a given k and energy range.

    Parameters
    ----------
    k : int
        number of grid points
    E_range : float
        Emax/Emin energy range
    grid_type : str
        type of grid to use, 'even' or 'odd'; defaults to 'even'

    Returns
    -------
    MinimaxGrid or None
        the best matching frequency minimax grid for the given k and energy range.
        Throws ValueError if no suitable grid is found.
    """
    assert grid_type in ('even', 'odd')
    filename = f"freq_{grid_type}_grids_finite_100.h5"
    freq_grids_finite_path = importlib.resources.files(fcdmft.gw.minimax)/filename
    # Load the finite grids from the specified file
    freq_grids_finite = load_grids_finite(freq_grids_finite_path)


    grd = search_grids(k, E_range, freq_grids_finite)
    E_ratio = grd.R / E_range
    def rescale_grid(aw, E_ratio):
        if E_ratio > 1.5:
            E_ratio = E_ratio / 1.5
        else:
            E_ratio = 1.0
        return aw / E_ratio
    return (rescale_grid(grd.gridpts, E_ratio), rescale_grid(grd.coefs, E_ratio) * np.pi)

def get_time_minimax_grid(k, E_range):
    """Get the time minimax grid for a given k and energy range.

    Parameters
    ----------
    k : int
        number of grid points
    E_range : float
        Emax/Emin energy range

    Returns
    -------
    MinimaxGrid or None
        the best matching frequency time grid for the given k and energy range,
        or None if no suitable grid is found.
    """
    time_grids_finite_path = importlib.resources.files(fcdmft.gw.minimax)/"time_grids_finite_100.h5"
    time_grids_finite = load_grids_finite(time_grids_finite_path)


    grd = search_grids(k, E_range, time_grids_finite)
    E_ratio = grd.R / E_range

    def rescale_grid(aw, E_ratio):
        E_ratio = E_ratio / 1.5 if E_ratio > 1.5 else 1.0
        aw = aw * E_ratio
        return aw

    return (rescale_grid(grd.gridpts, E_ratio), rescale_grid(grd.coefs, E_ratio))
