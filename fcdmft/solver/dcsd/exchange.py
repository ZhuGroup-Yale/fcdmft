#!/usr/bin/env python
#
# Author: Chaoqun Zhang
#         Tianyu Zhu
#

"""Exchange-restored IP and EA intermediates for EOM-DCSD-X.

Use the DCSD ground-state amplitudes and restore exchange when building
the ionization and electron-attachment intermediates.
"""

from . import eom_rdcsd


class _VariantIMDS(eom_rdcsd._IMDS):
    is_dcsd = False


class EOMIP(eom_rdcsd.EOMIP):
    def make_imds(self, eris=None):
        imds = _VariantIMDS(self._cc, eris=eris)
        imds.make_ip(self.partition)
        return imds


class EOMEA(eom_rdcsd.EOMEA):
    def make_imds(self, eris=None):
        imds = _VariantIMDS(self._cc, eris=eris)
        imds.make_ea(self.partition)
        return imds
