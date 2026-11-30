"""Review-4 analyses: integrity-alarm timing vs first violation on masked violation days, violation types,
alarm burden on 118-bus non-violation days, and whether first overloads fall on transformer branches."""
import json, sys
import numpy as np
sys.argv = sys.argv[:1]
import analyse as A
from monitor import alarms, true_violation, first_alarm, VBAND
S = json.load(open("../results/summary.json"))
out = {}
def inverted(d):
    act = d["mask_active"] > 0
    return act.any() and float(np.max((d["true_tgt"] - d["est_tgt"])[act])) < -0.05
for g in A.GRIDS:
    delta = S[g]["delta"]; o = {}
    # 1. timing of integrity alarm on masked days with a violation
    for sc in ("stealth", "outage_stealth"):
        before = after = never = viol_before_onset = th_first = 0; leads = []
        for s in A.EVAL:
            d = A.load(g, sc, s)
            if d is None or (sc == "stealth" and inverted(d)): continue
            on = np.where(d["mask_active"] > 0)[0]
            tv = true_violation(d)
            if not len(on) or tv is None: continue
            t0 = int(on[0]); a = alarms(d, delta)
            if tv < t0: viol_before_onset += 1
            fc = first_alarm(a["fused_cyber"], t0)
            if fc is None: never += 1; continue
            if fc < tv:
                before += 1; leads.append((tv - fc) * A.STEP)
            else: after += 1
            fp = first_alarm(a["phys_dyn"])
            if fp is not None and fp <= fc: th_first += 1
        o[sc] = {"before": before, "at_or_after": after, "never": never, "violation_before_onset": viol_before_onset,
                 "lead_median": float(np.median(leads)) if leads else None, "physical_alarm_already": th_first}
    # 2. violation types on benign days
    th = vo = both = 0
    for s in A.EVAL:
        d = A.load(g, "benign", s)
        tv = true_violation(d)
        if tv is None: continue
        t = bool(d["true_max"][tv] > 1.0); v = bool(d["true_vmin"][tv] < VBAND[0] or d["true_vmax"][tv] > VBAND[1])
        th += t and not v; vo += v and not t; both += t and v
    o["benign_first_violation"] = {"thermal": th, "voltage": vo, "both": both}
    # 3. alarm burden on non-violation benign days (fused): minutes under alarm and episodes
    mins, eps = [], []
    for s in A.EVAL:
        d = A.load(g, "benign", s)
        if true_violation(d) is not None: continue
        r = alarms(d, delta)["fused"] > 0
        if not r.any(): continue
        mins.append(int(r.sum()) * A.STEP)
        eps.append(int(np.sum(np.diff(r.astype(int)) == 1) + int(r[0])))
    o["benign_nonviolation_alarm"] = {"days": len(mins), "minutes_median": float(np.median(mins)) if mins else None,
                                      "minutes_iqr": [float(np.percentile(mins, 25)), float(np.percentile(mins, 75))] if mins else None,
                                      "episodes_median": float(np.median(eps)) if eps else None}
    out[g] = o
json.dump(out, open("../results/review4.json", "w"), indent=1)
print(json.dumps(out, indent=1))
