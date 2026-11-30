"""Per-scan computing cost of the monitoring chain on one core: state estimation, twin power flow, and the
STL monitor update (incremental, ring buffers of the window length). Run on an otherwise idle machine."""
import json, os, platform, time
import numpy as np
from collections import deque
from scenario import Setup

def monitor_step(buf, x):
    # four predicates with 3- or 4-sample windows: push, then min over the window; max over the conditions
    out = []
    for q, v in zip(buf, x):
        q.append(v)
        out.append(min(q))
    return max(out)

res = {"machine": platform.machine(), "python": platform.python_version()}
for name in ["case14", "case30", "case118"]:
    S = Setup(name); g = S.g; rng = np.random.default_rng(0)
    V = g.Vbase_case; Ve = V.copy(); se, pf = [], []
    for k in range(200):
        z = g.h(V) + rng.normal(size=len(S.sigma)) * S.sigma
        t = time.perf_counter(); Ve, J, _ = g.wls(z, S.sigma, Ve); se.append(time.perf_counter() - t)
        Sb = g.Sbus(g.Pd0 * (1 + 0.001 * k), g.Qd0 * (1 + 0.001 * k), g.Pg0 * (1 + 0.001 * k))
        t = time.perf_counter(); g.pf(Sb, V); pf.append(time.perf_counter() - t)
    buf = [deque(maxlen=3), deque(maxlen=3), deque(maxlen=4), deque(maxlen=4)]
    xs = rng.normal(size=(20000, 4)); t = time.perf_counter()
    for x in xs:
        monitor_step(buf, x)
    mon = (time.perf_counter() - t) / len(xs)
    res[name] = {"se_ms_median": 1e3 * float(np.median(se)), "twin_pf_ms_median": 1e3 * float(np.median(pf)),
                 "monitor_us_per_step": 1e6 * mon}
json.dump(res, open(os.path.join(os.path.dirname(__file__), "..", "results", "timing.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
