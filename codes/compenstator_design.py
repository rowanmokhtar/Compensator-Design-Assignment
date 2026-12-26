import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

def mul(*p):
    r = np.array([1.0])
    for q in p: r = np.polymul(r, q)
    return r

# Plants without the gain k: (numerator, denominator)
P = {"a": ([1], [1, 2, 1, 0]),
     "b": ([1], mul([1, 1], [1, 1, 1])),
     "c": ([1, 4, 8], [1, 4, 0, 0])}

def loop(plant, k, comps=()):
    n, d = P[plant]
    n = k * np.array(n, float); d = np.array(d, float)
    for z, p in comps:
        n = mul(n, [1, z]); d = mul(d, [1, p])
    return n, d

LEAD_A, LAG_A, LAG_C = (0.6, 10), (0.01, 0.00075), (0.02, 0.01)
LAG_LL = (0.01, 0.001)
LEAD_B = (1.2, 30)

designs = {
 "a_original (k=0.38)":      loop("a", 0.38),
 "a_lead (k=10)":           loop("a", 10, [LEAD_A]),
 "a_lag (k=0.38)":           loop("a", 0.38, [LAG_A]),
 "a_leadlag (k=10)":        loop("a", 10, [LEAD_A, LAG_LL]),
 "b_original (k=1)":        loop("b", 1),
 "b_two_lead (k=3000)":      loop("b", 3000, [LEAD_B, LEAD_B]),
 "c_original (k=4)":        loop("c", 4),
 "c_lag (k=4)":             loop("c", 4, [LAG_C]),
}

def metrics(n, d, T=60):
    cl = np.polyadd(d, n); poles = np.roots(cl)
    t = np.linspace(0, T, int(T*200)+1)
    _, y = signal.step((n, cl), T=t)
    final = n[-1]/cl[-1]
    os_ = max(0, (y.max()-final)/final*100)
    out = np.where(abs(y-final) > 0.02*final)[0]
    ts = t[out[-1]+1] if len(out) and out[-1] < len(t)-1 else (0 if not len(out) else np.inf)
    return t, y, os_, ts, final, poles

def error_constant(n, d):
    m = 0
    while abs(d[-1-m]) < 1e-12: m += 1   # system type
    return m, n[-1]/d[-1-m]

def root_locus(n, d, k0, title, fname):
    """Locus of 1 + K*n/(k0*d) = 0; squares mark K = k0 (the design gain)."""
    base = n/k0
    ks = np.concatenate([[0], np.logspace(-4, 4, 3000)])
    R = np.array([np.roots(np.polyadd(d, K*base)) for K in ks])
    plt.figure(figsize=(6, 4.2))
    plt.plot(R.real.ravel(), R.imag.ravel(), ".", ms=1.2)
    pl = np.roots(d); zr = np.roots(n)
    plt.plot(pl.real, pl.imag, "kx", ms=8, label="open-loop poles")
    if len(zr): plt.plot(zr.real, zr.imag, "ko", mfc="none", ms=8, label="zeros")
    c = np.roots(np.polyadd(d, n))
    plt.plot(c.real, c.imag, "rs", ms=5, label=f"closed-loop poles, k={k0}")
    plt.axvline(-1, ls="--", c="g", lw=.8, label="Re(s) = -1")
    x = np.linspace(-6, 0, 2); zeta = 0.456
    for s in (1, -1):
        plt.plot(x, s*(-x)*np.sqrt(1-zeta**2)/zeta, ":", c="gray", lw=.8)
    plt.xlim(-6, 1.5); plt.ylim(-5, 5); plt.grid(alpha=.3)
    plt.xlabel("Real"); plt.ylabel("Imag"); plt.title(title); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(fname, dpi=160); plt.close()

def step_plot(names, title, fname, T=20):
    plt.figure(figsize=(6.5, 3.6))
    for nm in names:
        t, y, *_ = metrics(*designs[nm])
        plt.plot(t[t <= T], y[t <= T], label=nm)
    plt.axhline(1, c="k", lw=.6); plt.grid(alpha=.3); plt.legend(fontsize=8)
    plt.xlabel("Time (s)"); plt.ylabel("Output"); plt.title(title)
    plt.tight_layout(); plt.savefig(fname, dpi=160); plt.close()

if __name__ == "__main__":
    gains = dict(zip(designs, [0.38, 10, 0.38, 10, 1, 3000, 4, 4]))
    for i, (nm, (n, d)) in enumerate(designs.items()):
        _, _, os_, ts, final, poles = metrics(n, d, T=150)
        typ, K = error_constant(n, d)
        print(f"{nm:22s} OS={os_:5.1f}%  Ts={ts:6.2f}s  final={final:.3f}  type={typ}  K={K:.3f}")
        print("   poles:", np.round(poles, 4))
        root_locus(n, d, gains[nm], nm, f"rl{i}.png")
    step_plot(["a_original (k=0.38)", "a_lead (k=10)", "a_lag (k=0.38)", "a_leadlag (k=10)"], "Plant (a) step responses", "step_a.png", 30)
    step_plot(["b_original (k=1)", "b_two_lead (k=3000)"], "Plant (b) step responses", "step_b.png")
    step_plot(["c_original (k=4)", "c_lag (k=4)"], "Plant (c) step responses", "step_c.png")