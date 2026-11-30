"""Fig. 1: the monitoring chain, siloed rules vs the fused STL specification (grayscale, numbered stages)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse

plt.rcParams.update({"font.family": "Arial", "font.size": 9})
INK, SUB, EC = "#111111", "#4a4a4a", "#333333"
DASH = (0, (4, 2))
W_IN, H_IN, XM, YM = 7.0, 3.0, 104, 46
fig, ax = plt.subplots(figsize=(W_IN, H_IN), dpi=300)
ax.set_xlim(0, XM); ax.set_ylim(0, YM); ax.axis("off")


def box(x, y, w, h, title, sub=None, fc="white", ls="-", lw=0.8, tsize=8, ssize=7.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=EC, lw=lw, ls=ls))
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=tsize, color=INK, weight="bold")
        ax.text(x + w / 2, y + h * 0.29, sub, ha="center", va="center", fontsize=ssize, color=SUB)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, color=INK, weight="bold",
                linespacing=1.25)


def arrow(x0, y0, x1, y1, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=EC, lw=0.8, ls=ls, mutation_scale=8, shrinkA=0, shrinkB=0))


# numbered stage labels
cols = ((1, 21), (27, 47), (53, 79), (85, 103.5))
for i, ((x0, x1), t) in enumerate(zip(cols, ("Measure", "Process", "Monitor", "Alert"))):
    x = (x0 + x1) / 2
    w = 0.8 * len(t) + 3.6
    xs = x - w / 2
    ax.add_patch(Ellipse((xs + 1.4, 43.6), 2.8, 2.8 * XM / YM * H_IN / W_IN, fc=INK, ec="none"))
    ax.text(xs + 1.4, 43.55, str(i + 1), ha="center", va="center", fontsize=8.6, color="white", weight="bold")
    ax.text(xs + 3.6, 43.55, t, ha="left", va="center", fontsize=9.2, color=INK, weight="bold")

# 1 measure, 2 process
h = 9
rows = (30, 16.5, 3)
src = [("SCADA", "every 5 min"), ("Weather forecast", "air temperature"), ("Topology and load", "network model")]
proc = [("State estimator", "estimate, residual"), ("Line rating", "heat-adjusted (2)"), ("Digital twin", "forecast power flow")]
for (t, sub), (t2, sub2), y in zip(src, proc, rows):
    box(1, y, 20, h, t, sub)
    box(27, y, 20, h, t2, sub2)
    arrow(21, y + h / 2, 27, y + h / 2)
arrow(21, 18.5, 27, 9.5)   # forecast also drives the twin

# 3 monitor: siloed rules (dashed) and the fused monitor (shaded, with condition cards)
box(53, 33, 26, 7.5, "Siloed rules", "static limit, bad-data test", ls=DASH)
arrow(47, 34.5, 53, 36.75, ls=DASH)
box(53, 1, 26, 29, "", fc="#ebebeb")
ax.text(66, 27.0, "Fused STL monitor", ha="center", va="center", fontsize=8, color=INK, weight="bold")
cards = ["thermal limit (3)", "voltage band (4)", "residual test (5)", "twin consistency (6)"]
for j, t in enumerate(cards):
    y = 20.6 - j * 4.6
    ax.add_patch(FancyBboxPatch((55.5, y), 21, 3.8, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=EC, lw=0.6))
    ax.text(66, y + 1.9, t, ha="center", va="center", fontsize=6.9, color=INK)
ax.text(66, 3.4, "robustness of (7):\nwarning margin", ha="center", va="center", fontsize=6.8, color=SUB, linespacing=1.2)
for y0, y1 in ((33, 22), (20.5, 15.5), (7.5, 8.5)):
    arrow(47, y0, 53, y1)

# 4 alert
box(85, 33, 18.5, 7.5, "Separate alarms", "to separate teams", ls=DASH)
arrow(79, 36.75, 85, 36.75, ls=DASH)
box(85, 11.5, 18.5, 7.5, "One alarm", "with warning margin")
arrow(79, 15.25, 85, 15.25)
plt.savefig("fig_chain.png", dpi=300, bbox_inches="tight")
print("fig_chain.png")
