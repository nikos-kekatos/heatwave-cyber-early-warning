"""Paired lead difference (fused minus siloed) on heat-only violation days where both monitors warned."""
import json, sys
import numpy as np
sys.argv = sys.argv[:1]
import analyse as A
from monitor import alarms, true_violation, first_alarm
out = {}
for g in A.GRIDS:
    S = json.load(open("../results/summary.json"))[g]
    delta = S["delta"]
    both, fu_only, si_only, diffs = 0, 0, 0, []
    for s in A.EVAL:
        d = A.load(g, "benign", s)
        if d is None: continue
        tv = true_violation(d)
        if tv is None: continue
        a = alarms(d, delta)
        ff, fs = first_alarm(a["fused"]), first_alarm(a["siloed"])
        wf = ff is not None and ff < tv; ws = fs is not None and fs < tv
        if wf and ws:
            both += 1; diffs.append((fs - ff) * A.STEP)
        elif wf: fu_only += 1
        elif ws: si_only += 1
    out[g] = {"both": both, "fused_only": fu_only, "siloed_only": si_only,
              "paired_extra_lead_min": A.boot_median(diffs) if diffs else None,
              "fused_earlier": int(sum(x > 0 for x in diffs)), "equal": int(sum(x == 0 for x in diffs)),
              "siloed_earlier": int(sum(x < 0 for x in diffs))}
json.dump(out, open("../results/paired_lead.json", "w"), indent=1)
print(json.dumps(out, indent=1))
