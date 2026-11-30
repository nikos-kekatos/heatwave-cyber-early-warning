"""Checks: own power flow against pandapower, Jacobian against finite differences, WLS residual ~ chi2."""
import time, numpy as np, pandapower as pp
from grid import Grid, CASES
for name in CASES:
    g = Grid(name)
    net = CASES[name](); pp.runpp(net, calculate_voltage_angles=True, init="flat")
    V = g.Vbase_case
    vm_err = np.max(np.abs(np.abs(V) - net.res_bus.vm_pu.values))
    # Jacobian check
    Hm, nonref = g.H(V)
    x0 = np.r_[np.angle(V)[nonref], np.abs(V)]
    def hx(x):
        Va = np.angle(V).copy(); Va[nonref] = x[:len(nonref)]; Vm = x[len(nonref):]
        return g.h(Vm*np.exp(1j*Va))
    rng = np.random.default_rng(0); d = rng.normal(size=len(x0))*1e-6
    fd = (hx(x0+d)-hx(x0-d))/2
    jerr = np.max(np.abs(fd - Hm@d))/np.max(np.abs(fd))
    sig = g.sigmas(); Js=[]; t=time.time()
    for s in range(40):
        z = g.h(V) + rng.normal(size=len(sig))*sig
        Ve, J, dof = g.wls(z, sig, V)
        Js.append(J)
    dt=(time.time()-t)/40
    t=time.time(); [g.pf(g.Sbus(g.Pd0*1.1, g.Qd0*1.1, g.Pg0*1.1), V) for _ in range(20)]; dtp=(time.time()-t)/20
    print(f"{name}: nb={g.nb} nl={g.nl} vm_err_vs_pandapower={vm_err:.2e} jac_rel_err={jerr:.1e} meanJ={np.mean(Js):.1f} dof={dof} se_s={dt:.4f} pf_s={dtp:.4f} PQ vm range={np.abs(V)[g.pq].min():.3f}-{np.abs(V)[g.pq].max():.3f}")
