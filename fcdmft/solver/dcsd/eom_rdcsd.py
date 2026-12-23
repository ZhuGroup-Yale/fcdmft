#!/usr/bin/env python
# Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted for fcDMFT to use its packaged DCSD modules.
#
# Author: Qiming Sun <osirpt.sun@gmail.com> (PySCF)
#         Chaoqun Zhang <cq_zhang@outlook.com> (EOM-DCSD)
#         Tianyu Zhu
#

"""Equation-of-motion solvers for restricted DCSD.

Build intermediates and matrix-vector products for ionization and electron
attachment.
"""

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.cc import eom_rccsd
from . import dcsd
from pyscf.cc import rintermediates as imd

einsum = lib.einsum

def Loo_p(t1, t2, eris, beta):
    nocc, nvir = t1.shape
    foo = eris.fock[:nocc,:nocc]
    eris_ovov = np.asarray(eris.ovov)
    Lki  = 2*beta*einsum('kcld,ilcd->ki', eris_ovov, t2)
    Lki -=   beta*einsum('kdlc,ilcd->ki', eris_ovov, t2)
    Lki += 2*einsum('kcld,ic,ld->ki', eris_ovov, t1, t1)
    Lki -=   einsum('kdlc,ic,ld->ki', eris_ovov, t1, t1)
    Lki += foo

    fov = eris.fock[:nocc,nocc:]
    Lki += np.einsum('kc,ic->ki',fov, t1)
    eris_ovoo = np.asarray(eris.ovoo)
    Lki += 2*np.einsum('lcki,lc->ki', eris_ovoo, t1)
    Lki -=   np.einsum('kcli,lc->ki', eris_ovoo, t1)
    return Lki

def Lvv_p(t1, t2, eris, alpha):
    nocc, nvir = t1.shape
    fvv = eris.fock[nocc:,nocc:]
    eris_ovov = np.asarray(eris.ovov)
    Lac  =-2*alpha*einsum('kcld,klad->ac', eris_ovov, t2)
    Lac +=   alpha*einsum('kdlc,klad->ac', eris_ovov, t2)
    Lac -= 2*einsum('kcld,ka,ld->ac', eris_ovov, t1, t1)
    Lac +=   einsum('kdlc,ka,ld->ac', eris_ovov, t1, t1)
    Lac += fvv

    nocc, nvir = t1.shape
    fov = eris.fock[:nocc,nocc:]
    Lac -= np.einsum('kc,ka->ac',fov, t1)
    eris_ovvv = np.asarray(eris.get_ovvv())
    Lac += 2*np.einsum('kdac,kd->ac', eris_ovvv, t1)
    Lac -=   np.einsum('kcad,kd->ac', eris_ovvv, t1)
    return Lac

def Woooo_p(t1, eris):
    eris_ovov = np.asarray(eris.ovov)
    Wklij = einsum('kcld,ic,jd->klij', eris_ovov, t1, t1)
    eris_ovoo = np.asarray(eris.ovoo)
    Wklij += einsum('ldki,jd->klij', eris_ovoo, t1)
    Wklij += einsum('kclj,ic->klij', eris_ovoo, t1)
    Wklij += np.asarray(eris.oooo).transpose(0,2,1,3)
    return Wklij

def Wvvvv_p(t1, eris):
    eris_ovov = np.asarray(eris.ovov)
    Wabcd = einsum('kcld,ka,lb->abcd', eris_ovov, t1, t1)
    Wabcd += np.asarray(imd._get_vvvv(eris)).transpose(0,2,1,3)
    eris_ovvv = np.asarray(eris.get_ovvv())
    Wabcd -= einsum('ldac,lb->abcd', eris_ovvv, t1)
    Wabcd -= einsum('kcbd,ka->abcd', eris_ovvv, t1)
    return Wabcd

def Wovvo_p(t1, t2, eris, delta, is_dcsd):
    Wkaci = imd.W2ovvo(t1, t2, eris)
    eris_ovov = np.asarray(eris.ovov)
    Wkaci += 2*einsum('kcld,ilad->kaci', eris_ovov, t2) * delta
    Wkaci +=  -einsum('kcld,liad->kaci', eris_ovov, t2) * delta
    if not is_dcsd:
        Wkaci +=  -einsum('kdlc,ilad->kaci', eris_ovov, t2) * delta
    Wkaci += np.asarray(eris.ovvo).transpose(0,2,1,3)
    return Wkaci

def Wovov_p(t1, t2, eris, delta, is_dcsd):
    Wkbid = imd.W2ovov(t1, t2, eris)
    eris_ovov = np.asarray(eris.ovov)
    if not is_dcsd:
        Wkbid -= einsum('kcld,ilcb->kbid', eris_ovov, t2) * delta
    Wkbid += np.asarray(eris.oovv).transpose(0,2,1,3)
    return Wkbid

########################################
# EOM-IP-DCSD
########################################

def ipccsd_matvec(eom, vector, imds=None, diag=None):
    # Ref: Nooijen and Snijders, J. Chem. Phys. 102, 1681 (1995) Eqs.(8)-(9)
    if imds is None: imds = eom.make_imds()
    nocc = eom.nocc
    nmo = eom.nmo
    r1, r2 = eom.vector_to_amplitudes(vector, nmo, nocc)

    # 1h-1h block
    Hr1 = -np.einsum('ki,k->i', imds.Loo, r1)
    #1h-2h1p block
    Hr1 += 2*np.einsum('ld,ild->i', imds.Fov, r2)
    Hr1 +=  -np.einsum('kd,kid->i', imds.Fov, r2)
    Hr1 += -2*np.einsum('klid,kld->i', imds.Wooov, r2)
    Hr1 +=    np.einsum('lkid,kld->i', imds.Wooov, r2)

    # 2h1p-1h block
    Hr2 = -np.einsum('kbij,k->ijb', imds.Wovoo, r1)
    # 2h1p-2h1p block
    if eom.partition == 'mp':
        fock = imds.eris.fock
        foo = fock[:nocc,:nocc]
        fvv = fock[nocc:,nocc:]
        Hr2 += einsum('bd,ijd->ijb', fvv, r2)
        Hr2 += -einsum('ki,kjb->ijb', foo, r2)
        Hr2 += -einsum('lj,ilb->ijb', foo, r2)
    elif eom.partition == 'full':
        diag_matrix2 = eom.vector_to_amplitudes(diag, nmo, nocc)[1]
        Hr2 += diag_matrix2 * r2
    else:
        Hr2 += einsum('bd,ijd->ijb', imds.Lvv_p, r2)
        Hr2 += -einsum('ki,kjb->ijb', imds.Loo_p, r2)
        Hr2 += -einsum('lj,ilb->ijb', imds.Loo_p, r2)
        Hr2 +=  einsum('klij,klb->ijb', imds.Woooo_p, r2)
        Hr2 += 2*einsum('lbdj,ild->ijb', imds.Wovvo_p, r2)
        Hr2 +=  -einsum('kbdj,kid->ijb', imds.Wovvo_p, r2)
        Hr2 +=  -einsum('lbjd,ild->ijb', imds.Wovov_p, r2) #typo in Ref
        Hr2 +=  -einsum('kbid,kjd->ijb', imds.Wovov_p, r2)
        tmp = 2*np.einsum('lkdc,kld->c', imds.Woovv, r2)
        tmp += -np.einsum('kldc,kld->c', imds.Woovv, r2)
        Hr2 += -np.einsum('c,ijcb->ijb', tmp, imds.t2) * imds.p_alpha

    vector = eom.amplitudes_to_vector(Hr1, Hr2)
    return vector

def lipccsd_matvec(eom, vector, imds=None, diag=None):
    raise NotImplementedError

def ipccsd_diag(eom, imds=None):
    if imds is None: imds = eom.make_imds()
    t1, t2 = imds.t1, imds.t2
    dtype = np.result_type(t1, t2)
    nocc, nvir = t1.shape
    fock = imds.eris.fock
    foo = fock[:nocc,:nocc]
    fvv = fock[nocc:,nocc:]

    Hr1 = -np.diag(imds.Loo)
    Hr2 = np.zeros((nocc,nocc,nvir), dtype)
    for i in range(nocc):
        for j in range(nocc):
            for b in range(nvir):
                if eom.partition == 'mp':
                    Hr2[i,j,b] += fvv[b,b]
                    Hr2[i,j,b] += -foo[i,i]
                    Hr2[i,j,b] += -foo[j,j]
                else:
                    Hr2[i,j,b] += imds.Lvv_p[b,b]
                    Hr2[i,j,b] += -imds.Loo_p[i,i]
                    Hr2[i,j,b] += -imds.Loo_p[j,j]
                    Hr2[i,j,b] +=  imds.Woooo_p[i,j,i,j]
                    Hr2[i,j,b] +=2*imds.Wovvo_p[j,b,b,j]
                    Hr2[i,j,b] += -imds.Wovvo_p[i,b,b,i]*(i==j)
                    Hr2[i,j,b] += -imds.Wovov_p[j,b,j,b]
                    Hr2[i,j,b] += -imds.Wovov_p[i,b,i,b]
                    Hr2[i,j,b] += -2*np.dot(imds.Woovv[j,i,b,:], t2[i,j,:,b]) * imds.p_alpha
                    Hr2[i,j,b] += np.dot(imds.Woovv[i,j,b,:], t2[i,j,:,b]) * imds.p_alpha

    vector = eom.amplitudes_to_vector(Hr1, Hr2)
    return vector

def ipccsd_star_contract(eom, ipccsd_evals, ipccsd_evecs, lipccsd_evecs, imds=None):
    raise NotImplementedError

class EOMIP(eom_rccsd.EOMIP):
    matvec = ipccsd_matvec
    l_matvec = lipccsd_matvec
    get_diag = ipccsd_diag
    ccsd_star_contract = ipccsd_star_contract

    def make_imds(self, eris=None):
        imds = _IMDS(self._cc, eris=eris)
        imds.make_ip(self.partition)
        return imds

########################################
# EOM-EA-DCSD
########################################

def eaccsd_matvec(eom, vector, imds=None, diag=None):
    # Ref: Nooijen and Bartlett, J. Chem. Phys. 102, 3629 (1995) Eqs.(30)-(31)
    if imds is None: imds = eom.make_imds()
    nocc = eom.nocc
    nmo = eom.nmo
    nvir = nmo - nocc
    r1, r2 = eom.vector_to_amplitudes(vector, nmo, nocc)

    # Eq. (37)
    # 1p-1p block
    Hr1 =  np.einsum('ac,c->a', imds.Lvv, r1)
    # 1p-2p1h block
    Hr1 += np.einsum('ld,lad->a', 2.*imds.Fov, r2)
    Hr1 += np.einsum('ld,lda->a',   -imds.Fov, r2)
    Hr1 += np.einsum('alcd,lcd->a', 2.*imds.Wvovv-imds.Wvovv.transpose(0,1,3,2), r2)
    # Eq. (38)
    # 2p1h-1p block
    Hr2 = np.einsum('abcj,c->jab', imds.Wvvvo, r1)
    # 2p1h-2p1h block
    if eom.partition == 'mp':
        fock = imds.eris.fock
        foo = fock[:nocc,:nocc]
        fvv = fock[nocc:,nocc:]
        Hr2 +=  einsum('ac,jcb->jab', fvv, r2)
        Hr2 +=  einsum('bd,jad->jab', fvv, r2)
        Hr2 += -einsum('lj,lab->jab', foo, r2)
    elif eom.partition == 'full':
        diag_matrix2 = eom.vector_to_amplitudes(diag, nmo, nocc)[1]
        Hr2 += diag_matrix2 * r2
    else:
        Hr2 +=  einsum('ac,jcb->jab', imds.Lvv_p, r2)
        Hr2 +=  einsum('bd,jad->jab', imds.Lvv_p, r2)
        Hr2 += -einsum('lj,lab->jab', imds.Loo_p, r2)
        Hr2 += einsum('lbdj,lad->jab', 2.*imds.Wovvo_p-imds.Wovov_p.transpose(0,1,3,2), r2)
        Hr2 += -einsum('lajc,lcb->jab', imds.Wovov_p, r2)
        Hr2 += -einsum('lbcj,lca->jab', imds.Wovvo_p, r2)
        for a in range(nvir):
            Hr2[:,a,:] += einsum('bcd,jcd->jb', imds.Wvvvv_p[a], r2)
        tmp = np.einsum('klcd,lcd->k', 2.*imds.Woovv-imds.Woovv.transpose(0,1,3,2), r2)
        Hr2 += -np.einsum('k,kjab->jab', tmp, imds.t2) * imds.p_beta

    vector = eom.amplitudes_to_vector(Hr1,Hr2)
    return vector

def leaccsd_matvec(eom, vector, imds=None, diag=None):
    raise NotImplementedError

def eaccsd_diag(eom, imds=None):
    if imds is None: imds = eom.make_imds()
    t1, t2 = imds.t1, imds.t2
    dtype = np.result_type(t1, t2)
    nocc, nvir = t1.shape

    fock = imds.eris.fock
    foo = fock[:nocc,:nocc]
    fvv = fock[nocc:,nocc:]

    Hr1 = np.diag(imds.Lvv)
    Hr2 = np.zeros((nocc,nvir,nvir), dtype)
    for a in range(nvir):
        if eom.partition != 'mp':
            _Wvvvva = np.array(imds.Wvvvv_p[a])
        for b in range(nvir):
            for j in range(nocc):
                if eom.partition == 'mp':
                    Hr2[j,a,b] += fvv[a,a]
                    Hr2[j,a,b] += fvv[b,b]
                    Hr2[j,a,b] += -foo[j,j]
                else:
                    Hr2[j,a,b] += imds.Lvv_p[a,a]
                    Hr2[j,a,b] += imds.Lvv_p[b,b]
                    Hr2[j,a,b] += -imds.Loo_p[j,j]
                    Hr2[j,a,b] += 2*imds.Wovvo_p[j,b,b,j]
                    Hr2[j,a,b] += -imds.Wovov_p[j,b,j,b]
                    Hr2[j,a,b] += -imds.Wovov_p[j,a,j,a]
                    Hr2[j,a,b] += -imds.Wovvo_p[j,b,b,j]*(a==b)
                    Hr2[j,a,b] += _Wvvvva[b,a,b]
                    Hr2[j,a,b] += -2*np.dot(imds.Woovv[:,j,a,b], t2[:,j,a,b]) * imds.p_beta
                    Hr2[j,a,b] += np.dot(imds.Woovv[:,j,b,a], t2[:,j,a,b]) * imds.p_beta

    vector = eom.amplitudes_to_vector(Hr1,Hr2)
    return vector

def eaccsd_star_contract(eom, eaccsd_evals, eaccsd_evecs, leaccsd_evecs, imds=None):
    raise NotImplementedError

class EOMEA(eom_rccsd.EOMEA):
    matvec = eaccsd_matvec
    l_matvec = leaccsd_matvec
    get_diag = eaccsd_diag
    ccsd_star_contract = eaccsd_star_contract

    def make_imds(self, eris=None):
        imds = _IMDS(self._cc, eris=eris)
        imds.make_ea(self.partition)
        return imds

dcsd.DCSD.EOMEA = lib.class_as_method(EOMEA)
dcsd.DCSD.EOMIP = lib.class_as_method(EOMIP)

class _IMDS:
    is_dcsd = True

    def __init__(self, cc, eris=None):
        self.verbose = cc.verbose
        self.stdout = cc.stdout
        self.max_memory = cc.max_memory
        self.t1 = cc.t1
        self.t2 = cc.t2
        if eris is None:
            eris = cc.ao2mo()
        self.eris = eris
        self._made_shared_2e = False
        self.p_alpha = self.p_beta = 0.5
        self.p_delta = 1.0

    def _make_shared_1e(self):
        cput0 = (logger.process_clock(), logger.perf_counter())

        t1, t2, eris = self.t1, self.t2, self.eris
        self.Loo = imd.Loo(t1, t2, eris)
        self.Lvv = imd.Lvv(t1, t2, eris)
        self.Fov = imd.cc_Fov(t1, t2, eris)
        self.Lvv_p = Lvv_p(t1, t2, eris, self.p_alpha)
        self.Loo_p = Loo_p(t1, t2, eris, self.p_beta)

        logger.timer_debug1(self, 'EOM-DCSD shared one-electron '
                            'intermediates', *cput0)
        return self

    def _make_shared_2e(self):
        cput0 = (logger.process_clock(), logger.perf_counter())
        log = logger.Logger(self.stdout, self.verbose)

        t1, t2, eris = self.t1, self.t2, self.eris
        # 2 virtuals
        self.Wovov_p = Wovov_p(t1, t2, eris, self.p_delta, self.is_dcsd)
        self.Wovvo_p = Wovvo_p(t1, t2, eris, self.p_delta, self.is_dcsd)
        self.Woovv = np.asarray(eris.ovov).transpose(0,2,1,3)

        self._made_shared_2e = True
        log.timer_debug1('EOM-DCSD shared two-electron intermediates', *cput0)
        return self

    def make_ip(self, ip_partition=None):
        self._make_shared_1e()
        if not self._made_shared_2e and ip_partition != 'mp':
            self._make_shared_2e()

        cput0 = (logger.process_clock(), logger.perf_counter())
        log = logger.Logger(self.stdout, self.verbose)

        t1, t2, eris = self.t1, self.t2, self.eris

        # 0 or 1 virtuals
        if ip_partition != 'mp':
            self.Woooo_p = Woooo_p(t1, eris)
        self.Wooov = imd.Wooov(t1, t2, eris)
        self.Wovoo = imd.Wovoo(t1, t2, eris)
        log.timer_debug1('EOM-DCSD IP intermediates', *cput0)
        return self

    def make_ea(self, ea_partition=None):
        self._make_shared_1e()
        if not self._made_shared_2e and ea_partition != 'mp':
            self._make_shared_2e()

        cput0 = (logger.process_clock(), logger.perf_counter())
        log = logger.Logger(self.stdout, self.verbose)

        t1, t2, eris = self.t1, self.t2, self.eris

        # 3 or 4 virtuals
        self.Wvovv = imd.Wvovv(t1, t2, eris)
        if ea_partition == 'mp':
            self.Wvvvo = imd.Wvvvo(t1, t2, eris)
        else:
            self.Wvvvv_p = Wvvvv_p(t1, eris)
            self.Wvvvo = imd.Wvvvo(t1, t2, eris)
        log.timer_debug1('EOM-DCSD EA intermediates', *cput0)
        return self
