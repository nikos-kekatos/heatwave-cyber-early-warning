"""Past-time bounded STL monitors with quantitative (robustness) semantics, and the fused and siloed alarm rules.

Robustness convention: for an alarm formula psi, rho(psi, t) > 0 means the alarm condition holds at t.
The operator requirement is phi = G not psi, with rho(phi, t) = -rho(psi, t) (the safety margin).
Operators (discrete time, step 5 min, windows include the current sample):
    H_[0,w] p  (historically):  rho = min over the last w/5 + 1 samples of rho(p)
    O_[0,w] p  (once):          rho = max over the same samples
    p and q:   min;   p or q:   max;   not p:   negation.
At the start of the day a window holds fewer samples; the monitor raises no alarm until the window is full.
"""
import numpy as np

STEP_MIN = 5
SCADA_HIGH = 0.90
VBAND = (0.92, 1.08)
STRESS = 0.80
W_PHYS = 10   # minutes
W_CYB = 15    # minutes


def hist(x, w_min):
    """H_[0,w]: sliding minimum over the window; -inf (no alarm) until the window is full."""
    n = w_min // STEP_MIN + 1
    out = np.full_like(x, -np.inf, dtype=float)
    for i in range(n - 1, len(x)):
        out[i] = np.min(x[i - n + 1:i + 1])
    return out


def once(x, w_min):
    n = w_min // STEP_MIN + 1
    out = np.full_like(x, -np.inf, dtype=float)
    for i in range(len(x)):
        out[i] = np.max(x[max(0, i - n + 1):i + 1])
    return out


def predicates(d, delta):
    """Atomic predicates p (rho > 0 = condition holds), as fractions of rating / per unit / ratios."""
    p = {}
    p["th_static"] = d["est_static_max"] - SCADA_HIGH
    p["th_dyn"] = d["est_static_max"] / d["f_fc"] - SCADA_HIGH
    p["volt"] = 10.0 * np.maximum(VBAND[0] - d["est_vmin"], d["est_vmax"] - VBAND[1])
    p["resid"] = d["Jr"] - 1.0
    p["stress"] = d["twin_static_max"] / d["f_fc"] - STRESS
    p["twin"] = d["twin_gap"] - delta["gated"]
    p["twin_ungated"] = d["twin_gap"] - delta["ungated"]  # same branches, no stress gate
    return p


def alarms(d, delta):
    """Robustness traces of every alarm rule. Returns dict name -> rho(psi, t)."""
    p = predicates(d, delta)
    a = {}
    phys_dyn = np.maximum(hist(p["th_dyn"], W_PHYS), hist(p["volt"], W_PHYS))
    phys_static = np.maximum(hist(p["th_static"], W_PHYS), hist(p["volt"], W_PHYS))
    resid = hist(p["resid"], W_CYB)
    twin_g = np.minimum(p["stress"], hist(p["twin"], W_CYB))
    twin_u = hist(p["twin_ungated"], W_CYB)
    # siloed baseline: each team's own rule
    a["scada"] = phys_static
    a["bdd"] = resid
    a["siloed"] = np.maximum(phys_static, resid)
    a["weather"] = d["Tfc"] - 40.0
    # fused specification and ablations
    a["fused"] = np.maximum.reduce([phys_dyn, resid, twin_g])
    a["fused_cyber"] = np.maximum(resid, twin_g)          # integrity part of the fused rule
    a["fused_no_twin"] = np.maximum(phys_dyn, resid)
    a["fused_static"] = np.maximum.reduce([phys_static, resid, twin_g])
    a["fused_ungated"] = np.maximum.reduce([phys_dyn, resid, twin_u])
    a["fused_ungated_cyber"] = np.maximum(resid, twin_u)
    a["phys_dyn"] = phys_dyn
    a["twin_g"] = twin_g
    return a


def mined_stat(d, gated=True):
    """Daily statistic whose quantile over benign calibration days is the mined threshold delta:
    the largest gap that persisted for the whole 15-min window (inside the stress context if gated)."""
    n = W_CYB // STEP_MIN + 1
    gap = d["twin_gap"]
    pers = np.full(len(gap), -np.inf)
    for i in range(n - 1, len(gap)):
        pers[i] = np.min(gap[i - n + 1:i + 1])
    if gated:
        st = d["twin_static_max"] / d["f_fc"] - STRESS
        pers = np.where(st >= 0, pers, -np.inf)
    m = np.max(pers)
    return 0.0 if not np.isfinite(m) else float(m)


def true_violation(d):
    v = (d["true_max"] > 1.0) | (d["true_vmin"] < VBAND[0]) | (d["true_vmax"] > VBAND[1])
    idx = np.where(v)[0]
    return int(idx[0]) if len(idx) else None


def first_alarm(rho, start=0):
    idx = np.where(rho[start:] > 0)[0]
    return int(idx[0]) + start if len(idx) else None


if __name__ == "__main__":
    # self-test of the window operators against a direct definition
    rng = np.random.default_rng(0)
    x = rng.normal(size=50)
    h = hist(x, 15)
    assert np.all(np.isneginf(h[:3])) and np.isclose(h[3], x[:4].min()) and np.isclose(h[20], x[17:21].min())
    o = once(x, 10)
    assert np.isclose(o[0], x[0]) and np.isclose(o[10], x[8:11].max())
    print("monitor self-test passed")
