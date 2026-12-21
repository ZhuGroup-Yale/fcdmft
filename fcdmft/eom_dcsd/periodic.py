#!/usr/bin/env python
#
# Author: Jiachen Li (ibDET)
#         Chaoqun Zhang (EOM-DCSD)
#         Tianyu Zhu
#

"""Periodic ibDET spectra with an EOM-DCSD impurity solver.

Build the fragment, evaluate its self-energy, and return the density
of states on the input k-point and frequency grids.
"""

from fcdmft.ibdet import build_embedding
from .greens import impurity_sigma


def embedded_spectrum(kmf, minao, omega, eta, ip_samples, ea_samples,
                      nocc, nvir, extra_virtual=15, exchange_restored=True):
    """Build a one-index MP2 bath and return the k-resolved density of states."""
    embedding = build_embedding(kmf, minao, nocc, nvir, extra_virtual)
    sigma = impurity_sigma(embedding.mf, omega, eta, ip_samples, ea_samples, exchange_restored)
    return embedding.density_of_states(omega, eta, sigma)
