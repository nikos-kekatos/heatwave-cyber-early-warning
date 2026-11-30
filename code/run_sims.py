"""Run all simulated days. Resumable: existing outputs are skipped. Usage: python3 run_sims.py --jobs 4"""
import argparse, os, sys, time, traceback
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get("RAW_DIR", os.path.join(HERE, "..", "results", "raw"))
GRIDS = ["case14", "case30", "case118"]
SCEN = ["benign", "outage", "naive", "stealth", "outage_stealth"]
EVAL_SEEDS = range(0, 200)
CAL_SEEDS = range(1000, 1200)
_setups = {}


def tasks():
    out = []
    for g in GRIDS:
        for s in CAL_SEEDS:
            out.append((g, "benign", s))
        for sc in SCEN:
            for s in EVAL_SEEDS:
                out.append((g, sc, s))
    return out


def path(g, sc, s):
    return os.path.join(RAW, g, f"{sc}_{s}.npz")


def work(t):
    g, sc, s = t
    p = path(g, sc, s)
    if os.path.exists(p):
        return t, "skip", 0.0
    try:
        from scenario import Setup, simulate_day
        if g not in _setups:
            _setups[g] = Setup(g)
        t0 = time.time()
        r = simulate_day(_setups[g], s, sc)
        r["sabotage_val"] = np.array([_setups[g].sabotage_val])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, **r)
        os.replace(tmp, p)
        return t, "ok", time.time() - t0
    except Exception:
        return t, "ERR " + traceback.format_exc().splitlines()[-1], 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    T = [t for t in tasks() if not os.path.exists(path(*t))]
    log = open(os.path.join(HERE, "..", "results", "pipeline_sims.log"), "a")
    log.write(f"start {time.ctime()} todo={len(T)}\n"); log.flush()
    n = 0
    with Pool(min(4, a.jobs)) as pool:
        for t, st, dt in pool.imap_unordered(work, T, chunksize=4):
            n += 1
            if st != "ok" or n % 100 == 0:
                log.write(f"{n}/{len(T)} {t} {st} {dt:.1f}s {time.ctime()}\n"); log.flush()
    log.write(f"FINISHED {time.ctime()}\n"); log.close()
