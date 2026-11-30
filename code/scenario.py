"""One simulated heatwave day on an IEEE test grid, with optional sabotage outage and false-data injection.

Assumed models (all stated in the paper, Section III):
  * time step 5 min, 288 steps per day;
  * ambient temperature T(h) = Tmin + (Tmax - Tmin) * 0.5 * (1 + cos(2*pi*(h - 15)/24)), Tmax ~ U(41, 47) C,
    diurnal range ~ U(10, 14) C;
  * load at bus i: Pd0_i * p(h) * (1 + beta_i * max(0, T - 32)) * (1 + e_i(t)), beta_i = 0.012 * U(0.5, 1.5) per C,
    e_i = per-bus day bias N(0, 0.02) + AR(1) noise (rho 0.98 per step, stationary sd 0.02);
  * dispatch: non-slack generators scaled with total load; the slack bus takes the balance;
  * rating: static rating R_k (rated at 40 C ambient, 75 C conductor, nominal wind);
    ambient-adjusted rating R_k * sqrt(w * (75 - T) / (75 - 40)) (simplified IEEE 738 heat balance, convection only);
    the true rating uses the actual T and a wind factor w(t) = exp(0.1 u(t)), u AR(1) N(0, 1), rho 0.99 per step;
    the monitor uses the forecast temperature and w = 1;
  * temperature forecast: T + b, b ~ N(0, 1.0) C per day; the twin uses the forecast load without noise or bias;
  * measurements: |V| (sd 0.004 pu), P, Q injections at every bus and P, Q flows at both ends of every branch
    (sd 0.01 pu).
"""
import numpy as np
from scipy.sparse.csgraph import connected_components
import scipy.sparse as sp
from scipy.stats import chi2
from scipy.optimize import linprog

from grid import Grid

NSTEP = 288
DT_MIN = 5
HOURS = np.arange(NSTEP) * DT_MIN / 60.0
T_REF, T_COND, T_COMFORT, BETA = 40.0, 75.0, 32.0, 0.012
BR_STATUS_COL = 10
MASK_TARGET = 0.85      # attacker keeps the displayed loading at 85 % of the static rating
SCADA_HIGH = 0.90       # high-loading alarm level (fraction of rating)
VBAND = (0.92, 1.08)    # voltage band on load (PQ) buses


def load_profile(h):
    p = 0.70 + 0.22 * np.exp(-((h - 15.0) / 4.0) ** 2) + 0.10 * np.exp(-((h - 21.0) / 2.0) ** 2)
    return p / p.max()


PROFILE = load_profile(HOURS)


def ar1(rng, n, rho, sd, shape=()):
    x = np.zeros((n,) + shape)
    x[0] = rng.normal(0, sd, shape)
    s = sd * np.sqrt(1 - rho ** 2)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + rng.normal(0, s, shape)
    return x


class Setup:
    """Per-grid fixed data: grid, bus temperature sensitivities, sabotage target line."""

    def __init__(self, name):
        self.g = Grid(name)
        rng = np.random.default_rng(11)
        self.beta = BETA * rng.uniform(0.5, 1.5, self.g.nb)
        self.sigma = self.g.sigmas()
        self.dof = len(self.sigma) - (2 * self.g.nb - len(self.g.ref))
        self.chi2_thr = chi2.ppf(0.99, self.dof)
        self.sabotage = self._pick_sabotage()
        self.ptdf_cache = {}

    def loads(self, T, noise):
        mult = PROFILE[:, None] * (1 + self.beta[None, :] * np.maximum(0, T - T_COMFORT)[:, None]) * (1 + noise)
        return mult

    def dispatch(self, Pd):
        g = self.g
        scale = Pd.sum() / g.Pd0.sum()
        Pg = g.Pg0 * scale
        return Pg

    def _islands(self, k):
        g = self.g
        keep = np.ones(g.nl, bool)
        if k is not None:
            keep[k] = False
        A = sp.coo_matrix((np.ones(keep.sum()), (g.f[keep], g.t[keep])), shape=(g.nb, g.nb))
        return connected_components(A, directed=False)[0]

    def _pick_sabotage(self):
        """N-1 screen at a hot peak (45 C, base profile peak): the outage with the largest post-outage loading."""
        g = self.g
        mult = 1 + self.beta * (45.0 - T_COMFORT)
        Pd, Qd = g.Pd0 * mult, g.Qd0 * mult
        S = g.Sbus(Pd, Qd, self.dispatch(Pd))
        best, bestval = None, -1
        for k in range(g.nl):
            if self._islands(k) > 1:
                continue
            g.set_outage(k)
            try:
                V = g.pf(S, g.Vbase_case)
            except RuntimeError:
                continue
            val = np.max(np.delete(g.branch_current(V) / g.rating, k))
            if val > bestval:
                best, bestval = k, val
        g.set_outage(None)
        self.sabotage_val = bestval
        return best


def ptdf(g):
    """DC power transfer distribution factors for the current topology (slack = reference bus)."""
    br = g.branch
    on = br[:, BR_STATUS_COL] > 0
    x = br[:, 3].copy()
    tap = br[:, 8].copy()
    tap[tap == 0] = 1.0
    b = np.where(on, 1.0 / (x * tap), 0.0)
    nb, nl = g.nb, g.nl
    Cf = sp.coo_matrix((np.ones(nl), (np.arange(nl), g.f)), shape=(nl, nb))
    Ct = sp.coo_matrix((np.ones(nl), (np.arange(nl), g.t)), shape=(nl, nb))
    A = (Cf - Ct).tocsr()
    Bf = sp.diags(b) @ A
    Bbus = (A.T @ Bf).toarray()
    nr = np.setdiff1d(np.arange(nb), g.ref)
    P = np.zeros((nl, nb))
    P[:, nr] = Bf.toarray()[:, nr] @ np.linalg.inv(Bbus[np.ix_(nr, nr)])
    return P


def lra_state(setup, Vt, Pd, Qd, k, target, guard, tau=0.3):
    """Load-redistribution attack (after Yuan et al.): the attacker reports a physically consistent operating point
    whose bus loads differ from the true ones by at most tau * Pd_i, with zero net change, chosen by a DC linear
    programme to reduce the current on branch k while keeping the other branches below `guard` of their rating.
    The reported state is an AC power-flow solution, so the measurement residual is unchanged.
    Returns the reported voltage vector and the fraction lambda of the LP shift that was used."""
    g = setup.g
    key = g.outage
    if key not in setup.ptdf_cache:
        setup.ptdf_cache[key] = ptdf(g)
    P = setup.ptdf_cache[key]
    Sf = Vt[g.f] * np.conj(g.Yf @ Vt)
    F = Sf.real
    lb = Pd > 1e-6
    idx = np.where(lb)[0]
    sgn = np.sign(F[k]) if F[k] != 0 else 1.0
    # injection change = -dPd; objective: minimise sgn * P[k] @ (-dPd)
    c = -sgn * P[k, idx]
    others = np.setdiff1d(np.where(g.branch[:, BR_STATUS_COL] > 0)[0], [k])
    A_ub = np.vstack([-P[others][:, idx], P[others][:, idx]])
    lim = guard * g.rating[others]  # guard = displayed-loading ceiling (fraction of static rating)
    b_ub = np.r_[lim - F[others], lim + F[others]]
    b_ub = np.maximum(b_ub, 0.0)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=np.ones((1, len(idx))), b_eq=[0.0],
                  bounds=[(-tau * Pd[i], tau * Pd[i]) for i in idx], method="highs")
    if not res.success:
        return Vt, 0.0
    dPd = np.zeros(g.nb)
    dPd[idx] = res.x
    ratio = np.where(Pd > 1e-9, Qd / np.maximum(Pd, 1e-9), 0.0)

    def state(lam):
        Pa = Pd + lam * dPd
        return g.pf(g.Sbus(Pa, Pa * ratio, setup.dispatch(Pd)), Vt)

    W1 = state(1.0)
    if g.branch_current(W1)[k] >= target:
        return W1, 1.0
    lo, hi = 0.0, 1.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if g.branch_current(state(mid))[k] > target:
            lo = mid
        else:
            hi = mid
    return state(hi), hi


SCEN_ID = {"benign": 0, "outage": 1, "naive": 2, "stealth": 3, "outage_stealth": 4}


def simulate_day(setup, seed, scenario):
    """scenario in {'benign', 'outage', 'naive', 'stealth', 'outage_stealth'}.
    Returns a dict of 1-D per-step signals."""
    g = setup.g
    rng = np.random.default_rng([seed, 1])
    Tmax = rng.uniform(41.0, 47.0)
    dT = rng.uniform(10.0, 14.0)
    T = Tmax - dT + dT * 0.5 * (1 + np.cos(2 * np.pi * (HOURS - 15.0) / 24.0))
    bias = rng.normal(0, 1.0)
    Tfc = T + bias
    noise = rng.normal(0, 0.02, g.nb)[None, :] + ar1(rng, NSTEP, 0.98, 0.02, (g.nb,))
    wind = np.exp(0.1 * ar1(rng, NSTEP, 0.99, 1.0))
    f_true = np.sqrt(wind * (T_COND - T) / (T_COND - T_REF))
    f_fc = np.sqrt((T_COND - Tfc) / (T_COND - T_REF))
    mult = setup.loads(T, noise)
    mult_fc = setup.loads(Tfc, 0.0)
    rng_a = np.random.default_rng([seed, 2])
    t_attack = int(rng_a.integers(120, 145))          # masking enabled from 10:00-12:00
    t_out = int(rng_a.integers(132, 157))             # sabotage outage at 11:00-13:00
    rng_m = np.random.default_rng([seed, 3, SCEN_ID[scenario]])
    out = scenario in ("outage", "outage_stealth")
    attack = scenario in ("naive", "stealth", "outage_stealth")
    k_sab = setup.sabotage

    # attacker's target: the most loaded branch (true current / static rating) at 15:00 of this day
    def peak_target(outage_on):
        i = 180
        Pd, Qd = g.Pd0 * mult[i], g.Qd0 * mult[i]
        g.set_outage(k_sab if outage_on else None)
        V = g.pf(g.Sbus(Pd, Qd, setup.dispatch(Pd)), g.Vbase_case)
        r = g.branch_current(V) / g.rating
        if outage_on:
            r[k_sab] = -1
        return int(np.argmax(r))

    k_tgt = peak_target(out) if attack else -1

    keys = ["T", "Tfc", "f_true", "f_fc", "true_max", "true_vmin", "true_vmax", "est_static_max", "est_vmin",
            "est_vmax", "Jr", "twin_gap", "twin_gap_all", "twin_static_max", "mask_active", "n_meters",
            "true_tgt", "est_tgt", "lam"]
    res = {k: np.zeros(NSTEP) for k in keys}
    res["T"], res["Tfc"], res["f_true"], res["f_fc"] = T, Tfc, f_true, f_fc
    Vt = g.Vbase_case.copy()
    Vtw = g.Vbase_case.copy()
    Ve = g.Vbase_case.copy()
    pq = g.pq
    for i in range(NSTEP):
        outage_on = out and i >= t_out
        if i == 0 or (out and i == t_out):
            g.set_outage(k_sab if outage_on else None)
        Pd, Qd = g.Pd0 * mult[i], g.Qd0 * mult[i]
        Vt = g.pf(g.Sbus(Pd, Qd, setup.dispatch(Pd)), Vt)
        It = g.branch_current(Vt)
        Pf_, Qf_ = g.Pd0 * mult_fc[i], g.Qd0 * mult_fc[i]
        Vtw = g.pf(g.Sbus(Pf_, Qf_, setup.dispatch(Pf_)), Vtw)
        Itw = g.branch_current(Vtw)
        # measurements, possibly falsified
        Vz = Vt
        # the attacker keeps the displayed loading below 85 % of the ambient-adjusted rating (forecast temperature)
        ceil = MASK_TARGET * min(1.0, f_fc[i])
        mask = attack and i >= t_attack and It[k_tgt] > ceil * g.rating[k_tgt]
        zt = g.h(Vt)
        if mask and scenario == "naive":
            z = zt.copy()
            s = ceil * g.rating[k_tgt] / It[k_tgt]
            nb, nl = g.nb, g.nl
            for blk in range(4):  # Pf, Qf, Pt, Qt blocks
                z[3 * nb + blk * nl + k_tgt] *= s
            a = z - zt
        elif mask:
            Vz, lam = lra_state(setup, Vt, Pd, Qd, k_tgt, ceil * g.rating[k_tgt], ceil)
            res["lam"][i] = lam
            a = g.h(Vz) - zt
        else:
            a = np.zeros_like(zt)
        res["mask_active"][i] = float(mask)
        res["n_meters"][i] = float(np.sum(np.abs(a) > 0.5 * setup.sigma))
        z = zt + a + rng_m.normal(size=len(zt)) * setup.sigma
        Ve, J, dof = g.wls(z, setup.sigma, Ve)
        Ie = g.branch_current(Ve)
        res["true_max"][i] = np.max(It / (g.rating * f_true[i]))
        res["true_vmin"][i] = np.min(np.abs(Vt[pq]))
        res["true_vmax"][i] = np.max(np.abs(Vt[pq]))
        res["est_static_max"][i] = np.max(Ie / g.rating)
        res["est_vmin"][i] = np.min(np.abs(Ve[pq]))
        res["est_vmax"][i] = np.max(np.abs(Ve[pq]))
        res["Jr"][i] = J / setup.chi2_thr
        gap = np.abs(Ie - Itw) / g.rating
        rel = Itw / g.rating >= 0.5
        res["twin_gap"][i] = np.max(gap[rel]) if rel.any() else 0.0
        res["twin_gap_all"][i] = np.max(gap)
        res["twin_static_max"][i] = np.max(Itw / g.rating)
        if attack:
            res["true_tgt"][i] = It[k_tgt] / g.rating[k_tgt]
            res["est_tgt"][i] = Ie[k_tgt] / g.rating[k_tgt]
    g.set_outage(None)
    res["meta"] = np.array([seed, Tmax, dT, bias, t_attack, t_out, k_tgt, k_sab])
    return res
