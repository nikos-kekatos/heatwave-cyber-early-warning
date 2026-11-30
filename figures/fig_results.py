"""Result figures from results/summary.json and the raw day files.
fig_timeline.png: one stealthy-masking day on the 118-bus grid (chosen by a fixed rule, see pick()).
fig_bars.png: siloed vs fused, three measures, three grids, 95 % Wilson intervals.
fig_curve.png: operating curves of the thermal term, static vs ambient-adjusted rating, benign days."""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from monitor import alarms, true_violation, first_alarm  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e"})
BLUE, ORANGE, INK, GREY = "#262626", "#a6a6a6", "#000000", "#8a8a8a"
S = json.load(open(os.path.join(HERE, "..", "results", "summary.json")))
RAW = os.path.join(HERE, "..", "results", "raw")
GR = [g for g in ["case14", "case30", "case118"] if g in S]
LAB = {"case14": "14-bus", "case30": "30-bus", "case118": "118-bus"}
H = np.arange(288) * 5 / 60


def pick(g="case118", sc="stealth"):
    """Rule (fixed before looking at the plots): among seeds 0-49 of the stealthy-masking scenario on the 118-bus
    grid, keep violation days on which the siloed rules never alarm and the twin condition fires; take the one where
    the twin alarm comes earliest relative to the first violation (lowest seed on ties)."""
    best = None
    for s in range(50):
        p = os.path.join(RAW, g, f"{sc}_{s}.npz")
        if not os.path.exists(p):
            continue
        d = dict(np.load(p))
        a = alarms(d, S[g]["delta"])
        tv = true_violation(d)
        if tv is None or first_alarm(a["siloed"]) is not None:
            continue
        ft = first_alarm(a["twin_g"])
        if ft is None:
            continue
        gap = tv - ft
        if best is None or gap > best[0]:
            best = (gap, s, d, a)
    return best


def timeline():
    gap, s, d, a = pick()
    json.dump({"grid": "case118", "scenario": "stealth", "seed": s, "violation_minus_twin_alarm_steps": int(gap), "violation_minus_twin_alarm_min": int(gap) * 5},
              open(os.path.join(HERE, "..", "results", "timeline_pick.json"), "w"))
    tv = true_violation(d)
    on = np.where(d["mask_active"] > 0)[0]
    ff, ft = first_alarm(a["fused"]), first_alarm(a["twin_g"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 3.7), dpi=300, sharex=True,
                                   gridspec_kw={"height_ratios": [1.6, 1]})
    ax1.plot(H, d["true_max"], color=INK, lw=1.1, label="true loading / true rating")
    ax1.plot(H, d["est_static_max"] / d["f_fc"], color="#4d4d4d", lw=1.5, ls=(0, (4, 1.5)), label="estimate / ambient-adjusted rating")
    ax1.plot(H, d["est_static_max"], color=ORANGE, lw=1.6, label="estimate / static rating")
    ax1.axhline(0.9, color=GREY, lw=0.8, ls="--")
    ax1.axhline(1.0, color=GREY, lw=0.8)
    ax1.text(19.9, 0.905, "alarm level 0.9", color="#52514e", fontsize=7.5, ha="right", va="bottom")
    ax1.text(19.9, 1.005, "limit 1.0", color="#52514e", fontsize=7.5, ha="right", va="bottom")
    ax1.set_ylabel("highest branch loading")
    ax1.legend(loc="upper left", frameon=False, fontsize=7.5)
    rf = -a["fused"]
    rf = np.where(np.isfinite(rf), rf, np.nan)
    rs = -a["siloed"]
    rs = np.where(np.isfinite(rs), rs, np.nan)
    ax2.plot(H, rf, color=BLUE, lw=1.6, label="fused requirement (7)")
    ax2.plot(H, rs, color=ORANGE, lw=1.6, label="siloed rules (no alarm this day)")
    ax2.axhline(0, color=GREY, lw=0.8)
    ax2.set_ylabel("robustness")
    ax2.set_xlabel("time of day (h)")
    ax2.legend(loc="lower left", frameon=False, fontsize=7.5)
    marks = [(on[0] if len(on) else None, "masking starts", GREY), (ff, "fused alarm", "#262626"),
             (ft, "twin condition fires", "#262626"), (tv, "first violation", INK)]
    ylo = 0.62
    for i, (t, lab, c) in enumerate(marks):
        if t is None:
            continue
        for ax in (ax1, ax2):
            ax.axvline(H[t], color=c, lw=0.9, ls=":")
        ax1.text(H[t] + 0.08, ylo + 0.045 * i, lab, color=c, fontsize=7.5)
    ax1.set_xlim(8, 20)
    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(HERE, "fig_timeline.png"), dpi=300)
    return s


def bars():
    meas = [("benign", "detect_before_violation", "Heat only:\nwarned before first violation"),
            ("stealth", "attack_detected", "Stealthy masking:\nfalsification detected"),
            ("outage_stealth", "attack_detected", "Sabotage and masking:\nfalsification detected")]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), dpi=300, sharey=True)
    x = np.arange(len(GR))
    for ax, (sc, key, title) in zip(axs, meas):
        for j, (m, c, lab) in enumerate((("siloed", ORANGE, "siloed"), ("fused", BLUE, "fused"))):
            v = [S[g][sc][m][key] for g in GR]
            ok = np.array([e[2] is not None for e in v])
            p = np.array([100 * e[2] if e[2] is not None else 0.0 for e in v])
            lo = np.array([100 * e[3] if e[3] is not None else 0.0 for e in v])
            hi = np.array([100 * e[4] if e[4] is not None else 0.0 for e in v])
            for xi, okk in zip(x, ok):
                if not okk and j == 0:
                    ax.text(xi, 3, "no\nviolation\nday", ha="center", va="bottom", fontsize=7, color="#52514e")
            p, lo, hi = np.where(ok, p, np.nan), np.where(ok, lo, np.nan), np.where(ok, hi, np.nan)
            ax.bar(x + (j - 0.5) * 0.36, p, 0.34, color=("#c8c8c8" if m == "siloed" else "#3a3a3a"), edgecolor="#222222", lw=0.6, label=lab, zorder=2)
            ax.errorbar(x + (j - 0.5) * 0.36, p, yerr=[np.nan_to_num(np.clip(p - lo, 0, None)), np.nan_to_num(np.clip(hi - p, 0, None))], fmt="none", ecolor=INK, lw=0.8,
                        capsize=2, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels([LAB[g] for g in GR])
        ax.set_title(title, fontsize=8.5)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6, zorder=0)
    axs[0].set_ylabel("share of days (%)")
    axs[0].legend(frameon=False, fontsize=8, loc="upper center")
    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(HERE, "fig_bars.png"), dpi=300)


def curve():
    GC = [g for g in GR if S[g]["benign"]["n_violation_days"] > 0]
    fig, axs = plt.subplots(1, len(GC), figsize=(7.0, 2.3), dpi=300, sharey=True)
    for ax, g in zip(np.atleast_1d(axs), GC):
        oc = S[g]["operating_curve"]
        for kind, c, lab in (("static", ORANGE, "static rating"), ("dynamic", BLUE, "ambient-adjusted")):
            fa = [100 * r["fa"] / r["nfree"] for r in oc[kind]]
            de = [100 * r["det"] / r["nviol"] for r in oc[kind]]
            ax.plot(fa, de, color=c, lw=1.6, marker=("s" if kind == "static" else "o"), ms=3, label=lab)
            r9 = [r for r in oc[kind] if abs(r["level"] - 0.9) < 1e-9][0]
            ax.plot([100 * r9["fa"] / r9["nfree"]], [100 * r9["det"] / r9["nviol"]], marker="o", ms=7,
                    mfc="white", mec=c, mew=1.6)
        ax.set_title(LAB[g], fontsize=9)
        ax.set_xlabel("alarm days without violation (%)")
        ax.set_xlim(-2, 102); ax.set_ylim(-2, 102)
        ax.grid(color="#e6e5e0", lw=0.6)
    np.atleast_1d(axs)[0].set_ylabel("violation days warned (%)")
    np.atleast_1d(axs)[0].legend(frameon=False, fontsize=8, loc="lower right")
    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(HERE, "fig_curve.png"), dpi=300)


if __name__ == "__main__":
    bars(); curve()
    if "case118" in S:
        print("timeline seed", timeline())
