#!/usr/bin/env python
#
# Author: Jiachen Li (ibDET)
#         Chaoqun Zhang (EOM-DCSD)
#         Tianyu Zhu
#

"""Compatibility imports for the periodic EOM-DCSD example.

Expose the ibDET orbital transforms and spectrum peak-fitting routines
under their original import names.
"""

from fcdmft.ibdet.orbitals import (
    coefficients_to_k as FT_half_R_to_k,
    get_k_iao_basis,
    k_to_supercell as FT_k_to_R,
    supercell_to_k as FT_R_to_k,
)
from fcdmft.utils.spectrum import find_all_peaks, fit_qp_peak
