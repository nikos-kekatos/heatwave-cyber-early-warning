"""Calibrate (mine) the twin-gap threshold on benign calibration days and evaluate all monitors.
Writes results/summary.json and results/RESULTS.md. Usage: python3 analyse.py [rawdir]"""
import glob
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from monitor import alarms, mined_stat, true_violation, first_alarm, SCADA_HIGH, hist, W_PHYS  # noqa: E402

RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "raw")
OUT = os.path.join(HERE, "..", "results")
GRIDS = ["case14", "case30", "case118"]
SCEN = ["benign", "outage", "naive", "stealth", "outage_stealth"]
CAL = range(1000, 1200)
EVAL = range(0, 200)
Q = 0.99
STEP = 5
MON = ["siloed", "scada", "bdd", "fused", "fused_no_twin", "fused_static", "fused_ungated"]
CYB = {"siloed": "bdd", "bdd": "bdd", "fused": "fused_cyber", "fused_ungated": "fused_ungated_cyber",
       "fused_static": "fused_cyber", "fused_no_twin": "bdd"}


def load(g, sc, s):
    p = os.path.join(RAW, g, f"{sc}_{s}.npz")
    if not os.path.exists(p):
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [p, max(0.0, c - h), min(1.0, c + h)]


def boot_median(x, B=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [None, None, None]
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, size=(B, len(x)), replace=True), axis=1)
    return [float(np.median(x)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))]


def evaluate(g):
    out = {"grid": g}
    cal = [load(g, "benign", s) for s in CAL]
    cal = [d for d in cal if d is not None]
    sg = np.array([mined_stat(d, True) for d in cal])
    su = np.array([mined_stat(d, False) for d in cal])
    delta = {"gated": float(np.quantile(sg, Q, method="higher")),
             "ungated": float(np.quantile(su, Q, method="higher"))}
    out["n_cal"] = len(cal)
    out["delta"] = delta
    out["cal_gated_stat_median"] = float(np.median(sg))
    out["cal_ungated_stat_median"] = float(np.median(su))
    meta0 = None
    for sc in SCEN:
        days = [(s, load(g, sc, s)) for s in EVAL]
        days = [(s, d) for s, d in days if d is not None]
        if not days:
            continue
        r = {"n": len(days)}
        viol, lead, det, falsed, nviolfree, cybfalse = {}, {}, {}, {}, 0, {}
        atk_det, atk_delay, n_mask, meters, lam_full = {}, {}, 0, [], []
        rel, within30, never = {}, {}, {}
        first_twin = 0
        masked_rows = []
        tv_list, tmax_list = [], []
        for m in MON:
            viol[m] = 0; lead[m] = []; det[m] = 0; falsed[m] = 0; cybfalse[m] = 0
            atk_det[m] = 0; atk_delay[m] = []; rel[m] = []; within30[m] = 0; never[m] = 0
        nviol = 0
        inverted = []
        for s, d in days:
            act0 = d["mask_active"] > 0
            if act0.any() and float(np.max((d["true_tgt"] - d["est_tgt"])[act0])) < -0.05:
                # the constructed injection raised the estimated target loading instead of hiding it:
                # not a masking day, so it is left out of every count for this scenario
                inverted.append(int(s))
                continue
            a = alarms(d, delta)
            tv = true_violation(d)
            tmax_list.append(float(d["meta"][1]))
            meta0 = d["meta"]
            onset = np.where(d["mask_active"] > 0)[0]
            onset = int(onset[0]) if len(onset) else None
            if onset is not None:
                act = d["mask_active"] > 0
                hid = float(np.max((d["true_tgt"] - d["est_tgt"])[act]))
                mrow = {"hidden_max": hid}
                for m in ("siloed", "fused", "fused_ungated"):
                    mrow[m] = first_alarm(a[CYB[m]], onset) is not None
                masked_rows.append(mrow)
                n_mask += 1
                meters.append(float(np.max(d["n_meters"])))
                if "lam" in d:
                    act = d["mask_active"] > 0
                    lam_full.append(float(np.mean(d["lam"][act] >= 0.999)))
            if tv is not None:
                nviol += 1
                tv_list.append(tv)
            else:
                nviolfree += 1
            ffu = first_alarm(a["fused"])
            if tv is not None and ffu is not None and ffu < tv:
                ft = first_alarm(a["twin_g"])
                fp = first_alarm(a["phys_dyn"])
                if ft is not None and ft == ffu and (fp is None or ft < fp):
                    first_twin += 1
            for m in MON:
                fa = first_alarm(a[m])
                if tv is not None:
                    if fa is not None and fa < tv:
                        det[m] += 1
                        lead[m].append((tv - fa) * STEP)
                    if fa is not None:
                        rel[m].append((fa - tv) * STEP)
                        if fa - tv <= 6:
                            within30[m] += 1
                    else:
                        never[m] += 1
                elif sc == "benign":
                    if fa is not None:
                        falsed[m] += 1
                if m in CYB:
                    fc = first_alarm(a[CYB[m]])
                    if sc == "benign" and fc is not None:
                        cybfalse[m] += 1
                    if sc == "outage" and first_alarm(a[CYB[m]], int(d["meta"][5])) is not None:
                        cybfalse[m] += 1
                    if onset is not None:
                        fco = first_alarm(a[CYB[m]], onset)
                        if fco is not None:
                            atk_det[m] += 1
                            atk_delay[m].append((fco - onset) * STEP)
        bins = [0.0, 0.05, 0.10, 0.20, 10.0]
        r["inverted_days"] = inverted
        r["n"] = len(days) - len(inverted)
        r["masking_bins"] = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            rows = [x for x in masked_rows if lo <= max(x["hidden_max"], 0.0) < hi]
            r["masking_bins"].append({"lo": lo, "hi": hi, "n": len(rows),
                                      **{m: sum(x[m] for x in rows) for m in ("siloed", "fused", "fused_ungated")}})
        r["hidden_max_median"] = float(np.median([x["hidden_max"] for x in masked_rows])) if masked_rows else None
        r["n_violation_days"] = nviol
        r["first_alarm_by_twin_on_warned_days"] = first_twin
        r["warned_days_fused"] = det["fused"]
        r["n_violation_free_days"] = nviolfree
        r["first_violation_step_median"] = float(np.median(tv_list)) if tv_list else None
        r["Tmax_range"] = [float(np.min(tmax_list)), float(np.max(tmax_list))]
        r["n_masked_days"] = n_mask
        r["meters_median"] = float(np.median(meters)) if meters else None
        r["meters_max"] = float(np.max(meters)) if meters else None
        r["lra_full_shift_frac_median"] = float(np.median(lam_full)) if lam_full else None
        for m in MON:
            e = {}
            e["detect_before_violation"] = [det[m], nviol] + wilson(det[m], nviol)
            e["lead_min"] = boot_median(lead[m])
            e["alarm_minus_violation_min"] = boot_median(rel[m])
            e["alarm_by_violation_plus30"] = [within30[m], nviol] + wilson(within30[m], nviol)
            e["never_alarmed"] = [never[m], nviol] + wilson(never[m], nviol)
            if sc == "benign":
                e["false_alarm_days"] = [falsed[m], nviolfree] + wilson(falsed[m], nviolfree)
            if m in CYB:
                if sc in ("benign", "outage"):
                    e["cyber_false_alarm_days"] = [cybfalse[m], len(days)] + wilson(cybfalse[m], len(days))
                if n_mask:
                    e["attack_detected"] = [atk_det[m], n_mask] + wilson(atk_det[m], n_mask)
                    e["attack_delay_min"] = boot_median(atk_delay[m])
            r[m] = e
        out[sc] = r
    out["sabotage_branch"] = int(meta0[7]) if meta0 is not None else None
    return out


def operating_curve(g, levels=np.round(np.arange(0.70, 1.0001, 0.02), 2)):
    """Benign evaluation days: detection-before-violation vs false-alarm-day rate of the physical term
    (H_[0,10] loading above level), static rating vs ambient-adjusted rating, as the alarm level varies."""
    days = [load(g, "benign", s) for s in EVAL]
    days = [d for d in days if d is not None]
    res = {"levels": levels.tolist(), "static": [], "dynamic": []}
    for kind in ("static", "dynamic"):
        for L in levels:
            det = nv = fa = nf = 0
            leads = []
            for d in days:
                x = d["est_static_max"] / (d["f_fc"] if kind == "dynamic" else 1.0) - L
                rho = hist(x, W_PHYS)
                tv = true_violation(d)
                fa_t = first_alarm(rho)
                if tv is None:
                    nf += 1
                    fa += fa_t is not None
                else:
                    nv += 1
                    if fa_t is not None and fa_t < tv:
                        det += 1
                        leads.append((tv - fa_t) * STEP)
            res[kind].append({"level": float(L), "det": det, "nviol": nv, "fa": fa, "nfree": nf,
                              "lead_median": float(np.median(leads)) if leads else None})
    return res


def fmt(e):
    if e is None or e[2] is None:
        return "n/a"
    return f"{e[0]}/{e[1]} = {100*e[2]:.1f}% [{100*e[3]:.1f}, {100*e[4]:.1f}]"


def fmed(e):
    return "n/a" if e[0] is None else f"{e[0]:.0f} [{e[1]:.0f}, {e[2]:.0f}]"


if __name__ == "__main__":
    allres = {}
    lines = ["# Results (generated by code/analyse.py; do not edit by hand)", ""]
    for g in GRIDS:
        if not glob.glob(os.path.join(RAW, g, "*.npz")):
            continue
        r = evaluate(g)
        r["operating_curve"] = operating_curve(g)
        oc = r["operating_curve"]
        d9 = [x for x in oc["dynamic"] if abs(x["level"] - 0.9) < 1e-9][0]
        cand = [x for x in oc["static"] if x["det"] >= d9["det"]]
        st = max(cand, key=lambda x: x["level"]) if cand else None
        r["matched"] = {"dyn_level": 0.9, "dyn_det": d9["det"], "nviol": d9["nviol"], "dyn_fa": d9["fa"],
                        "nfree": d9["nfree"], "dyn_fa_rate": d9["fa"] / d9["nfree"] if d9["nfree"] else None,
                        "static_level": st["level"] if st else None, "static_det": st["det"] if st else None,
                        "static_fa": st["fa"] if st else None,
                        "static_fa_rate": st["fa"] / st["nfree"] if st and st["nfree"] else None}
        allres[g] = r
        lines += [f"## {g}", "", f"calibration days {r['n_cal']}, mined delta gated {r['delta']['gated']:.4f}, "
                  f"ungated {r['delta']['ungated']:.4f}, sabotage branch {r['sabotage_branch']}", ""]
        for sc in SCEN:
            if sc not in r:
                continue
            x = r[sc]
            lines.append(f"### {sc}: n={x['n']}, violation days {x['n_violation_days']}, violation-free "
                         f"{x['n_violation_free_days']}, masked days {x['n_masked_days']}, meters median "
                         f"{x['meters_median']} max {x['meters_max']}, Tmax {x['Tmax_range']}")
            lines.append("")
            if x.get("masking_bins") and x["n_masked_days"]:
                lines.append(f"hidden_max median {x['hidden_max_median']}; integrity detection by hidden amount: " +
                             "; ".join(f"[{b['lo']},{b['hi']}) n={b['n']} siloed={b['siloed']} fused={b['fused']} "
                                       f"ungated={b['fused_ungated']}" for b in x["masking_bins"]))
                lines.append("")
            lines.append("| monitor | detect before violation | lead min | alarm minus violation min | "
                         "alarm by violation+30 min | never alarmed | false-alarm days | "
                         "cyber false-alarm days | attack detected | attack delay min |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            for m in MON:
                e = x[m]
                lines.append(f"| {m} | {fmt(e['detect_before_violation'])} | {fmed(e['lead_min'])} | "
                             f"{fmed(e['alarm_minus_violation_min'])} | {fmt(e['alarm_by_violation_plus30'])} | "
                             f"{fmt(e['never_alarmed'])} | "
                             f"{fmt(e.get('false_alarm_days'))} | {fmt(e.get('cyber_false_alarm_days'))} | "
                             f"{fmt(e.get('attack_detected'))} | "
                             f"{fmed(e['attack_delay_min']) if 'attack_delay_min' in e else 'n/a'} |")
            lines.append("")
        lines.append("Operating curve (benign days, physical term): level, static det/nviol fa/nfree lead, "
                     "dynamic det/nviol fa/nfree lead")
        oc = r["operating_curve"]
        for s_, d_ in zip(oc["static"], oc["dynamic"]):
            lines.append(f"- {s_['level']:.2f}: static {s_['det']}/{s_['nviol']} fa {s_['fa']}/{s_['nfree']} "
                         f"lead {s_['lead_median']}; dynamic {d_['det']}/{d_['nviol']} fa {d_['fa']}/{d_['nfree']} "
                         f"lead {d_['lead_median']}")
        lines.append("")
    json.dump(allres, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    open(os.path.join(OUT, "RESULTS.md"), "w").write("\n".join(lines))
    print("\n".join(lines))
