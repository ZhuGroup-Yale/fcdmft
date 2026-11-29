"""Minimax imaginary-time and imaginary-frequency grids."""

from importlib import import_module

__all__ = [
    "F_FREQUENCY",
    "FAMILIES",
    "IA1_BOSONIC_FREQUENCY",
    "IA1_TIME",
    "FiniteTemperatureGridSet",
    "FiniteTemperatureTransforms",
    "GridCertificate",
    "MinimaxConvergenceError",
    "MinimaxQuadrature",
    "bosonic_basis",
    "build_transforms",
    "fermionic_basis",
    "fermionic_target",
    "generate_grid_set",
    "generate_quadrature",
    "ia1_norm",
    "load_grid",
    "odd_time_basis",
    "quadrature_residual",
    "save_grid",
    "time_basis",
    "MinimaxTableUnavailableError",
    "load_tabulated_quadrature",
    "load_tabulated_grid_set",
]


def __getattr__(name):
    """Load the finite-temperature API lazily.

    Existing zero-temperature imports stay as lightweight as they were before
    this feature, and ``python -m fcdmft.gw.minimax.finite_temperature`` does
    not execute two copies of the generation dataclasses.
    """

    if name in __all__:
        table_names = {"MinimaxTableUnavailableError", "load_tabulated_quadrature", "load_tabulated_grid_set"}
        module = import_module(".minimax_tables" if name in table_names else ".finite_temperature", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
