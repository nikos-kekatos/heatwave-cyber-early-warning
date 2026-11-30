"""Grid model, AC power flow, measurement model and WLS state estimation.

All quantities are per unit on the case base (baseMVA). Branch "loading" is the larger of the two terminal
currents |S|/|V| (pu), compared with a rating in the same unit.
Assumed models are documented in ../HANDOVER.md and in the paper (Section III).
"""
import os
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import logging
logging.disable(logging.WARNING)

import pandapower.networks as pn  # noqa: E402
from pandapower.converter import to_ppc  # noqa: E402
from pandapower.pypower.makeYbus import makeYbus  # noqa: E402
from pandapower.pypower.dSbus_dV import dSbus_dV  # noqa: E402
from pandapower.pypower.dSbr_dV import dSbr_dV  # noqa: E402

# pypower column indices
PD, QD, BUS_TYPE, VM_COL = 2, 3, 1, 7
F_BUS, T_BUS, BR_STATUS = 0, 1, 10
GEN_BUS, PG, VG = 0, 1, 5

CASES = {"case14": pn.case14, "case30": pn.case30, "case118": pn.case118}


class Grid:
    def __init__(self, name, rating_seed=7, u_lo=0.40, u_hi=0.80, n1_level=1.0):
        net = CASES[name]()
        ppc = to_ppc(net, init="flat")
        self.name = name
        self.base = float(ppc["baseMVA"])
        self.bus = ppc["bus"].copy()
        br = ppc["branch"].copy()
        self.branch0 = np.hstack([br, np.zeros((br.shape[0], max(0, 40 - br.shape[1])))])
        self.gen = ppc["gen"].copy()
        self.nb = self.bus.shape[0]
        self.nl = self.branch0.shape[0]
        self.f = self.branch0[:, F_BUS].astype(int)
        self.t = self.branch0[:, T_BUS].astype(int)
        bt = self.bus[:, BUS_TYPE].astype(int)
        self.ref = np.where(bt == 3)[0]
        self.pv = np.where(bt == 2)[0]
        self.pq = np.where(bt == 1)[0]
        self.Pd0 = self.bus[:, PD] / self.base
        self.Qd0 = self.bus[:, QD] / self.base
        self.gbus = self.gen[:, GEN_BUS].astype(int)
        self.Pg0 = self.gen[:, PG] / self.base
        self.Vset = np.ones(self.nb)
        for g in range(len(self.gbus)):
            self.Vset[self.gbus[g]] = self.gen[g, VG]
        self.Cg = sp.csr_matrix((np.ones(len(self.gbus)), (self.gbus, np.arange(len(self.gbus)))),
                                shape=(self.nb, len(self.gbus)))
        self.slack_gen = np.isin(self.gbus, self.ref)
        self.set_outage(None)
        # ratings: base-case current divided by an assumed utilisation u_k ~ U(u_lo, u_hi), with a floor
        V = self.pf(self.Sbus(self.Pd0, self.Qd0, self.Pg0))
        I = self.branch_current(V)
        rng = np.random.default_rng(rating_seed)
        u = rng.uniform(u_lo, u_hi, self.nl)
        R = I / u
        # N-1 term: post-contingency current at base load must not exceed n1_level times the rating
        In1 = np.zeros(self.nl)
        for c in range(self.nl):
            if self.islands(c) > 1:
                continue
            self.set_outage(c)
            try:
                Vc = self.pf(self.Sbus(self.Pd0, self.Qd0, self.Pg0), V)
            except RuntimeError:
                continue
            Ic = self.branch_current(Vc)
            Ic[c] = 0
            In1 = np.maximum(In1, Ic)
        self.set_outage(None)
        self.rating_rule = np.vstack([R, In1 / n1_level]).argmax(0)
        R = np.maximum(R, In1 / n1_level)
        self.rating = np.maximum(R, 0.25 * np.median(R))
        self.Vbase_case = V

    def islands(self, k=None):
        from scipy.sparse.csgraph import connected_components
        keep = np.ones(self.nl, bool)
        if k is not None:
            keep[k] = False
        A = sp.coo_matrix((np.ones(keep.sum()), (self.f[keep], self.t[keep])), shape=(self.nb, self.nb))
        return connected_components(A, directed=False)[0]

    # ---- topology ----
    def set_outage(self, k):
        br = self.branch0.copy()
        if k is not None:
            br[k, BR_STATUS] = 0
        self.branch = br
        Y, Yf, Yt = makeYbus(self.base, self.bus, br)
        self.Ybus, self.Yf, self.Yt = sp.csr_matrix(Y), sp.csr_matrix(Yf), sp.csr_matrix(Yt)
        self.outage = k

    # ---- power flow ----
    def Sbus(self, Pd, Qd, Pg):
        return self.Cg @ Pg - Pd - 1j * Qd

    def pf(self, Sbus, V0=None, tol=1e-8, maxit=30):
        if V0 is None:
            V = self.Vset.astype(complex)
        else:
            V = np.abs(V0) * np.exp(1j * np.angle(V0))
            V[self.pv] = self.Vset[self.pv] * np.exp(1j * np.angle(V0[self.pv]))
            V[self.ref] = self.Vset[self.ref] * np.exp(1j * np.angle(V0[self.ref]))
        pvpq = np.r_[self.pv, self.pq]
        npvpq, npq = len(pvpq), len(self.pq)
        Va, Vm = np.angle(V), np.abs(V)
        for _ in range(maxit):
            mis = V * np.conj(self.Ybus @ V) - Sbus
            F = np.r_[mis[pvpq].real, mis[self.pq].imag]
            if np.max(np.abs(F)) < tol:
                return V
            dVm, dVa = dSbus_dV(self.Ybus, V)
            dVm, dVa = sp.csr_matrix(dVm), sp.csr_matrix(dVa)
            J = sp.vstack([sp.hstack([dVa[pvpq][:, pvpq].real, dVm[pvpq][:, self.pq].real]),
                           sp.hstack([dVa[self.pq][:, pvpq].imag, dVm[self.pq][:, self.pq].imag])]).tocsc()
            dx = spsolve(J, -F)
            Va[pvpq] += dx[:npvpq]
            Vm[self.pq] += dx[npvpq:npvpq + npq]
            V = Vm * np.exp(1j * Va)
        raise RuntimeError("power flow did not converge")

    def branch_current(self, V):
        If = np.abs(self.Yf @ V)
        It = np.abs(self.Yt @ V)
        return np.maximum(If, It)

    # ---- measurements ----
    def h(self, V):
        S = V * np.conj(self.Ybus @ V)
        Sf = V[self.f] * np.conj(self.Yf @ V)
        St = V[self.t] * np.conj(self.Yt @ V)
        return np.r_[np.abs(V), S.real, S.imag, Sf.real, Sf.imag, St.real, St.imag]

    def sigmas(self, sv=0.004, sp_=0.01):
        return np.r_[np.full(self.nb, sv), np.full(2 * self.nb + 4 * self.nl, sp_)]

    def H(self, V):
        dVm, dVa = dSbus_dV(self.Ybus, V)
        dfa, dfm, dta, dtm, _, _ = dSbr_dV(self.branch, self.Yf, self.Yt, V)
        dVm, dVa = sp.csr_matrix(dVm), sp.csr_matrix(dVa)
        dfa, dfm, dta, dtm = (sp.csr_matrix(x) for x in (dfa, dfm, dta, dtm))
        nonref = np.setdiff1d(np.arange(self.nb), self.ref)
        Vm = np.abs(V)
        Vang = sp.hstack([sp.csr_matrix((self.nb, len(nonref))),
                          sp.diags(np.ones(self.nb)).tocsr()])
        rows = [Vang,
                sp.hstack([dVa[:, nonref].real, dVm.real]),
                sp.hstack([dVa[:, nonref].imag, dVm.imag]),
                sp.hstack([dfa[:, nonref].real, dfm.real]),
                sp.hstack([dfa[:, nonref].imag, dfm.imag]),
                sp.hstack([dta[:, nonref].real, dtm.real]),
                sp.hstack([dta[:, nonref].imag, dtm.imag])]
        del Vm
        return sp.vstack(rows).tocsc(), nonref

    def wls(self, z, sig, V0, tol=1e-6, maxit=15):
        """Gauss-Newton WLS state estimation. Returns (V_est, J, dof)."""
        V = V0.copy()
        W = sp.diags(1.0 / sig ** 2)
        for _ in range(maxit):
            r = z - self.h(V)
            Hm, nonref = self.H(V)
            G = (Hm.T @ W @ Hm).tocsc()
            dx = spsolve(G, Hm.T @ (r / sig ** 2))
            Va, Vm = np.angle(V), np.abs(V)
            Va[nonref] += dx[:len(nonref)]
            Vm += dx[len(nonref):]
            V = Vm * np.exp(1j * Va)
            if np.max(np.abs(dx)) < tol:
                break
        r = z - self.h(V)
        J = float(np.sum((r / sig) ** 2))
        dof = len(z) - (2 * self.nb - len(self.ref))
        return V, J, dof
