"""Static facts about the three grids used in the paper (sizes, measurement counts, sabotage branch, rating rule)."""
import json, os, numpy as np
from scenario import Setup
out = {}
for name in ["case14", "case30", "case118"]:
    S = Setup(name); g = S.g
    m = len(S.sigma); n = 2 * g.nb - len(g.ref)
    k = S.sabotage
    out[name] = {"buses": g.nb, "branches": g.nl, "load_buses": int((g.Pd0 > 1e-6).sum()), "generators": len(g.gbus),
                 "measurements": m, "states": n, "dof": S.dof, "chi2_thr": float(S.chi2_thr),
                 "sabotage_branch_index": int(k), "sabotage_from_bus_1based": int(g.f[k]) + 1,
                 "sabotage_to_bus_1based": int(g.t[k]) + 1, "post_outage_max_at_45C": float(S.sabotage_val),
                 "n_ratings_set_by_n1_rule": int((g.rating_rule == 1).sum()),
                 "base_load_MW": float(g.Pd0.sum() * g.base)}
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "facts.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
