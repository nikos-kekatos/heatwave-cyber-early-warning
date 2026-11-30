"""Write the four figures of paper D as TikZ/pgfplots files (grayscale), from the same data as fig_results.py.
Output: fig_chain.tex, fig_curve.tex, fig_bars.tex, fig_timeline.tex (input by the LaTeX build)."""
import json
import os
import numpy as np
import fig_results as FR

HERE = os.path.dirname(os.path.abspath(__file__))
S, GR, LAB, H = FR.S, FR.GR, FR.LAB, FR.H
COLORS = r"""\definecolor{fgdark}{HTML}{262626}\definecolor{fglight}{HTML}{A6A6A6}\definecolor{fgmid}{HTML}{4D4D4D}%
\definecolor{fgshade}{HTML}{EBEBEB}\definecolor{fggrid}{HTML}{E3E3E3}\definecolor{fgsub}{HTML}{4A4A4A}%
"""


def w(name, body):
    with open(os.path.join(HERE, name), "w") as f:
        f.write(body)
    print("wrote", name)


def coords(xs, ys):
    out = []
    for x, y in zip(xs, ys):
        out.append("(%.4g,%s)" % (x, "nan" if (y is None or not np.isfinite(y)) else "%.4g" % y))
    return " ".join(out)


# ---------------- Fig. 1: monitoring chain ----------------
def chain():
    body = COLORS + r"""\centering
\resizebox{0.92\linewidth}{!}{%
\begin{tikzpicture}[x=0.15cm, y=0.15cm, font=\normalfont,
  bx/.style={draw=fgdark, rounded corners=1.5pt, line width=0.5pt, fill=white},
  ar/.style={-{Stealth[length=4pt]}, line width=0.5pt, draw=fgdark},
  ds/.style={dash pattern=on 3pt off 1.5pt},
  ttl/.style={font=\bfseries\small},
  sub/.style={font=\footnotesize, text=fgsub},
  badge/.style={circle, fill=black, text=white, font=\bfseries\footnotesize, inner sep=1.2pt, minimum size=11pt}]
% stage labels
\foreach \x/\n/\t in {10.25/1/Measure, 37/2/Process, 66/3/Monitor, 94.25/4/Alert}{
  \node[badge] (b\n) at (\x-5.2,44) {\n};
  \node[anchor=west, font=\bfseries\small] at ([xshift=1pt]b\n.east) {\t};}
% sources and processing
\foreach \y/\a/\as/\b/\bs in {30/SCADA/every 5 min/State estimator/estimate{,} residual,
                               16.5/Weather forecast/air temperature/Line rating/heat-adjusted (2),
                               3/Topology and load/network model/Digital twin/forecast power flow}{
  \draw[bx] (-0.5,\y) rectangle (21,\y+9);
  \node[ttl] at (10.25,\y+5.9) {\a}; \node[sub] at (10.25,\y+2.7) {\as};
  \draw[bx] (27,\y) rectangle (47,\y+9);
  \node[ttl] at (37,\y+5.9) {\b}; \node[sub] at (37,\y+2.7) {\bs};
  \draw[ar] (21,\y+4.5) -- (27,\y+4.5);}
\draw[ar] (21,18.5) -- (24,18.5) |- (27,9.5);
% siloed path
\draw[bx, ds] (53,33) rectangle (79,40.5);
\node[ttl] at (66,38.3) {Siloed rules}; \node[sub] at (66,35.0) {static limit, bad-data test};
\draw[ar, ds] (47,36.75) -- (53,36.75);
\draw[bx, ds] (83.5,33) rectangle (105,40.5);
\node[ttl] at (94.25,38.3) {Separate alarms}; \node[sub] at (94.25,35.0) {to separate teams};
\draw[ar, ds] (79,36.75) -- (83.5,36.75);
% fused monitor
\draw[bx, fill=fgshade] (53,1) rectangle (79,30);
\node[ttl] at (66,27) {Fused STL monitor};
\foreach \i/\t in {0/thermal limit (3), 1/voltage band (4), 2/residual test (5), 3/twin consistency (6)}{
  \draw[bx, line width=0.4pt] (55.5,20.6-4.6*\i) rectangle (76.5,24.4-4.6*\i);
  \node[font=\footnotesize] at (66,22.5-4.6*\i) {\t};}
\node[sub, align=center] at (66,3.6) {current alarm margin};
\draw[ar] (47,32.5) -- (50,32.5) |- (53,26.5); \draw[ar] (47,21) -- (53,21); \draw[ar] (47,7.5) -- (53,7.5);
\draw[bx] (83.5,11.5) rectangle (105,19);
\node[ttl] at (94.25,16.8) {One alarm}; \node[sub] at (94.25,13.5) {with its margin};
\draw[ar] (79,15.25) -- (83.5,15.25);
\end{tikzpicture}}
"""
    w("fig_chain.tex", body)


# ---------------- Fig. 2: operating curves ----------------
def curve():
    GC = [g for g in GR if S[g]["benign"]["n_violation_days"] > 0]
    axes = []
    for i, g in enumerate(GC):
        oc = S[g]["operating_curve"]
        plots = []
        for kind, style, lab in (("static", "fglight, mark=square*, mark size=1.3pt", "static rating"),
                                 ("dynamic", "fgdark, mark=*, mark size=1.3pt", "ambient-adjusted")):
            fa = [100 * r["fa"] / r["nfree"] for r in oc[kind]]
            de = [100 * r["det"] / r["nviol"] for r in oc[kind]]
            r9 = [r for r in oc[kind] if abs(r["level"] - 0.9) < 1e-9][0]
            plots.append(r"\addplot[%s, line width=1pt] coordinates {%s};" % (style, coords(fa, de)))
            if i == 0:
                plots.append(r"\addlegendentry{%s}" % lab)
            col = style.split(",")[0]
            plots.append(r"\addplot[only marks, mark=o, mark size=3pt, %s, line width=0.9pt, forget plot] coordinates {(%.4g,%.4g)};"
                         % (col, 100 * r9["fa"] / r9["nfree"], 100 * r9["det"] / r9["nviol"]))
        ylab = r"ylabel={violation days warned (\%)}," if i == 0 else "yticklabels={},"
        leg = r"legend style={at={(0.97,0.04)}, anchor=south east, draw=none, fill=white, font=\footnotesize, row sep=-2pt}, legend cell align=left," if i == 0 else ""
        axes.append(r"""\begin{axis}[name=ax%d, %s width=0.5\linewidth, height=4.4cm, xmin=-2, xmax=102, ymin=-2, ymax=102,
  title={%s}, title style={font=\footnotesize, yshift=-4pt}, xlabel={alarm days without violation (\%%)}, %s %s
  grid=both, major grid style={fggrid}, axis line style={fgmid}, tick style={fgmid}, ticklabel style={font=\footnotesize},
  label style={font=\footnotesize}]
%s
\end{axis}""" % (i, ("at={($(ax%d.east)+(0.4cm,0)$)}, anchor=west," % (i - 1)) if i else "", LAB[g], ylab, leg, "\n".join(plots)))
    w("fig_curve.tex", COLORS + "\\centering\n\\begin{tikzpicture}\n" + "\n".join(axes) + "\n\\end{tikzpicture}\n")


# ---------------- Fig. 3: bars with Wilson intervals ----------------
def bars():
    meas = [("benign", "detect_before_violation", "Heat only:\\\\warned before first violation"),
            ("stealth", "attack_detected", "Stealthy masking:\\\\integrity alarm after onset"),
            ("outage_stealth", "attack_detected", "Sabotage and masking:\\\\integrity alarm after onset")]
    axes = []
    for i, (sc, key, title) in enumerate(meas):
        plots = []
        notes = []
        for m, style, lab in (("siloed", "fill=fglight!60, draw=fgdark", "siloed"), ("fused", "fill=fgdark, draw=fgdark", "fused")):
            pts = []
            for xi, g in enumerate(GR):
                e = S[g][sc][m][key]
                if e[2] is None:
                    if m == "siloed":
                        notes.append(xi)
                    continue
                p, lo, hi = 100 * e[2], 100 * e[3], 100 * e[4]
                pts.append("(%d,%.4g) +- (0,0) [%.4g %.4g]" % (xi, p, max(p - lo, 0), max(hi - p, 0)))
            plots.append(r"\addplot[%s, line width=0.4pt, error bars/.cd, y dir=both, y explicit relative=false, error bar style={black, line width=0.5pt}, error mark options={rotate=90, mark size=1.6pt, black}] coordinates {%s};"
                         % (style, " ".join("(%s)" % q.split(") +- ")[0][1:] + " +- (0,0)" for q in pts)) if False else
                         r"\addplot[%s, line width=0.4pt, error bars/.cd, y dir=both, y explicit, error bar style={black, line width=0.5pt}, error mark options={rotate=90, mark size=1.6pt, black}] table[row sep=crcr, x=x, y=y, y error plus=ep, y error minus=em] {%s};"
                         % (style, "x y ep em\\\\ " + " ".join(_row(q) for q in pts)))
            if i == 0:
                plots.append(r"\addlegendentry{%s}" % lab)
        for xi in notes:
            plots.append(r"\node[font=\scriptsize, text=fgsub, align=center, anchor=south] at (axis cs:%d,2) {no\\violation\\day};" % xi)
        ylab = r"ylabel={share of days (\%)}," if i == 0 else "yticklabels={},"
        leg = r"legend style={at={(0.5,0.98)}, anchor=north, draw=none, fill=white, font=\footnotesize, legend columns=2, /tikz/every even column/.append style={column sep=6pt}}, legend image code/.code={\draw[#1] (0cm,-0.08cm) rectangle (0.25cm,0.12cm);}," if i == 0 else ""
        axes.append(r"""\begin{axis}[name=b%d, %s ybar=0pt, bar width=0.3, width=0.37\linewidth, height=4.6cm, ymin=0, ymax=112,
  ytick={0,20,40,60,80,100}, xtick={0,1,2}, xticklabels={14-bus,30-bus,118-bus}, xmin=-0.6, xmax=2.6,
  title={%s}, title style={font=\footnotesize, align=center, yshift=-3pt}, %s %s
  ymajorgrids, major grid style={fggrid}, axis line style={fgmid}, tick style={fgmid}, ticklabel style={font=\footnotesize},
  label style={font=\footnotesize}, axis x line*=bottom, axis y line*=left]
%s
\end{axis}""" % (i, ("at={($(b%d.east)+(0.25cm,0)$)}, anchor=west," % (i - 1)) if i else "", title, ylab, leg, "\n".join(plots)))
    w("fig_bars.tex", COLORS + "\\centering\n\\begin{tikzpicture}\n" + "\n".join(axes) + "\n\\end{tikzpicture}\n")


def _row(q):
    # q = "(x,p) +- (0,0) [em ep]"
    xy = q.split(")")[0][1:]
    x, p = xy.split(",")
    em, ep = q.split("[")[1].rstrip("]").split()
    return "%s %s %s %s\\\\ " % (x, p, ep, em)


# ---------------- Fig. 4: one stealthy-masking day ----------------
def timeline():
    gap, s, d, a = FR.pick()
    tv = FR.true_violation(d)
    on = np.where(d["mask_active"] > 0)[0]
    ff, ft = FR.first_alarm(a["fused"]), FR.first_alarm(a["twin_g"])
    sel = (H >= 8) & (H <= 20)
    hh = H[sel]
    tr = d["true_max"][sel]
    amb = (d["est_static_max"] / d["f_fc"])[sel]
    sta = d["est_static_max"][sel]
    rf = -a["fused"]; rs = -a["siloed"]
    rf = np.where(np.isfinite(rf), rf, np.nan)[sel]; rs = np.where(np.isfinite(rs), rs, np.nan)[sel]
    marks = [(on[0] if len(on) else None, "masking starts", "fglight", "dotted"), (ff, "fused alarm", "fgdark", "dashed"),
             (ft, "twin condition fires", "fgdark", "densely dashdotted"), (tv, "first violation", "black", "densely dotted")]
    vl1, vl2, lbl = [], [], []
    ys = [0.665, 0.71, 0.755, 0.80]
    for (t, lab, col, ls), yy in zip(marks, ys):
        if t is None:
            continue
        x = H[t]
        vl1.append(r"\draw[%s, %s, line width=0.6pt] (axis cs:%.4g,0.55) -- (axis cs:%.4g,1.06);" % (col, ls, x, x))
        vl2.append(r"\draw[%s, %s, line width=0.6pt] (axis cs:%.4g,-0.08) -- (axis cs:%.4g,0.34);" % (col, ls, x, x))
        lbl.append(r"\node[anchor=west, font=\scriptsize, fill=white, inner sep=1pt, text=%s] at (axis cs:%.4g,%.3f) {%s};"
                   % ("fgsub" if col == "fglight" else "black", x + 0.08, yy, lab))
    body = COLORS + r"""\centering
\begin{tikzpicture}
\begin{axis}[name=top, width=\linewidth, height=6.0cm, xmin=8, xmax=20, ymin=0.58, ymax=1.04, xticklabels={},
  ylabel={highest branch loading}, axis line style={fgmid}, tick style={fgmid}, ticklabel style={font=\footnotesize},
  label style={font=\footnotesize}, axis x line*=bottom, axis y line*=left, unbounded coords=jump,
  legend style={at={(0.01,0.99)}, anchor=north west, draw=none, fill=white, font=\footnotesize, row sep=-2pt}, legend cell align=left]
\draw[fglight, line width=0.5pt] (axis cs:8,1.0) -- (axis cs:20,1.0);
\draw[fglight, dashed, line width=0.5pt] (axis cs:8,0.9) -- (axis cs:20,0.9);
\node[anchor=south east, font=\scriptsize, text=fgsub, inner sep=1pt] at (axis cs:19.95,1.0) {limit 1.0};
\node[anchor=south east, font=\scriptsize, text=fgsub, inner sep=1pt] at (axis cs:19.95,0.9) {alarm level 0.9};
%s
\addplot[black, line width=0.7pt] coordinates {%s}; \addlegendentry{true loading / true rating}
\addplot[fgmid, line width=0.9pt, dash pattern=on 3pt off 1.2pt] coordinates {%s}; \addlegendentry{estimate / ambient-adjusted rating}
\addplot[fglight, line width=1pt] coordinates {%s}; \addlegendentry{estimate / static rating}
%s
\end{axis}
\begin{axis}[at={(top.south west)}, anchor=north west, yshift=-0.15cm, width=\linewidth, height=4.0cm, xmin=8, xmax=20,
  ymin=-0.08, ymax=0.34, xlabel={time of day (h)}, ylabel={alarm margin}, axis line style={fgmid}, tick style={fgmid},
  ticklabel style={font=\footnotesize}, label style={font=\footnotesize}, axis x line*=bottom, axis y line*=left,
  unbounded coords=jump, legend style={at={(0.99,0.97)}, anchor=north east, draw=none, fill=white, font=\footnotesize, row sep=-2pt}, legend cell align=left]
\draw[fglight, line width=0.5pt] (axis cs:8,0) -- (axis cs:20,0);
%s
\addplot[fgdark, line width=1pt] coordinates {%s}; \addlegendentry{fused monitor}
\addplot[fglight, line width=1pt] coordinates {%s}; \addlegendentry{siloed rules (no alarm this day)}
\end{axis}
\end{tikzpicture}
""" % ("\n".join(vl1), coords(hh, tr), coords(hh, amb), coords(hh, sta), "\n".join(lbl), "\n".join(vl2),
       coords(hh, rf), coords(hh, rs))
    w("fig_timeline.tex", body)
    return s


if __name__ == "__main__":
    chain(); curve(); bars(); print("timeline seed", timeline())
