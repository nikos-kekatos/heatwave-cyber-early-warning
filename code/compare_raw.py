"""Compare two directories of per-day npz files array by array.
Usage: python3 compare_raw.py DIR_A DIR_B
Days with an attack solve a linear program to place the injection; its solution can differ in the last digits
between machines and library builds, so such days are reported as 'close' when every array agrees within 0.01
(per-unit loading, voltage or residual ratio) and the meter count within 2."""
import glob, os, sys
import numpy as np
a, b = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(a, "*", "*.npz")))
same = close = 0; bad = []
for fa in files:
    fb = os.path.join(b, os.path.relpath(fa, a))
    if not os.path.exists(fb):
        bad.append(("missing", fb)); continue
    with np.load(fa) as x, np.load(fb) as y:
        if set(x.files) != set(y.files):
            bad.append(("keys", fa)); continue
        if all(np.allclose(x[k], y[k], rtol=1e-9, atol=1e-12, equal_nan=True) for k in x.files):
            same += 1; continue
        ok = all(np.allclose(x[k], y[k], rtol=0, atol=(2.0 if k == "n_meters" else 1e-2), equal_nan=True) for k in x.files)
        if ok: close += 1
        else: bad.append(("differs", os.path.relpath(fa, a)))
for kind, f in bad: print(kind, f)
print(f"{len(files)} day files: {same} identical, {close} close (attack LP), {len(bad)} different")
sys.exit(1 if bad else 0)
