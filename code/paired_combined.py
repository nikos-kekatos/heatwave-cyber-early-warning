"""Same-day comparison of the integrity (twin) alarm: outage only vs outage plus masking (same seed)."""
import json, sys
import numpy as np
sys.argv = sys.argv[:1]
import analyse as A
from monitor import alarms, first_alarm
out = {}
for g in A.GRIDS:
    delta = json.load(open("../results/summary.json"))[g]["delta"]
    n = intro = earlier = same = later = both_none = 0
    for s in A.EVAL:
        o, c = A.load(g, "outage", s), A.load(g, "outage_stealth", s)
        if o is None or c is None: continue
        on = np.where(c["mask_active"] > 0)[0]
        if not len(on): continue
        n += 1
        t0 = int(on[0])
        fo = first_alarm(alarms(o, delta)["fused_cyber"], t0)
        fc = first_alarm(alarms(c, delta)["fused_cyber"], t0)
        if fc is None and fo is None: both_none += 1
        elif fo is None: intro += 1
        elif fc is None: later += 1
        elif fc < fo: earlier += 1
        elif fc == fo: same += 1
        else: later += 1
    out[g] = {"days": n, "masking_introduced_alarm": intro, "masking_brought_forward": earlier,
              "same_time": same, "later_or_lost": later, "no_alarm_either": both_none}
json.dump(out, open("../results/paired_combined.json", "w"), indent=1)
print(json.dumps(out, indent=1))
