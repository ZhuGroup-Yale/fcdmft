"""Molecular EOM-DCSD variant: DCSD coefficients with is_dcsd=False.

The ground-state DCSD object is unchanged. Only EOM intermediate construction
uses the alternate boolean branch. Kept separate from the shared PySCF source.
"""
from pyscf.cc import eom_rdcsd


class _VariantIMDS(eom_rdcsd._IMDS):
    def __init__(self, cc, eris=None):
        super().__init__(cc, eris=eris)
        coeffs = (self.p_alpha, self.p_beta, self.p_gamma, self.p_delta)
        if coeffs != (0.5, 0.5, 0.0, 1.0) or self.is_dcsd is not True:
            raise ValueError(f"Expected ordinary DCSD parameters, got {coeffs}, {self.is_dcsd}")
        self.is_dcsd = False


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
