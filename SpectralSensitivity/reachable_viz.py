"""Pictures of the reachable diagonal set  D = { diag(H Sxx H^H) : Sxx >= 0 }.

Figure 1 (two controls): the region of (d1, d2) reachable with unit drive power,
tr Sxx <= 1.  Its boundary in direction w is the top eigenvector of
H^H diag(w) H (support function = lambda_max).  A target direction is a ray from
the origin; where the ray leaves the region is the most response per unit drive.

Figure 2 (three controls): ternary map of target *shape*, in ratio-to-buzz
coordinates r_i = d_i / d_buzz,i (buzz = Sxx = I sits at the centre).  Colour is
the minimum drive power needed, relative to the buzz drive, for a target whose
ratios average 1.  Grey = no Sxx >= 0 reaches that shape (outside the cone).

Run from this folder:  python3 reachable_viz.py
"""
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import os
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11})

exec(open("rescale.py").read().split("def coh")[0])    # f, H (F,3,3) of the report's 3x3 model


# ---------------------------------------------------------------- min drive power
def min_power(H, d, starts=6, seed=0):
    """min tr Sxx s.t. diag(H Sxx H^H) = d, Sxx = L L^H.  Returns (cost, L) or (nan, None)."""
    M, N = H.shape
    rng = np.random.default_rng(seed)
    unpack = lambda v: (v[:N*N] + 1j*v[N*N:]).reshape(N, N)
    obj = lambda v: (v @ v, 2*v)

    def cons(v):
        R = H @ unpack(v)
        return (np.sum(np.abs(R)**2, 1) - d) / d

    def cjac(v):
        R = H @ unpack(v)
        J = np.empty((M, 2*N*N))
        for i in range(M):
            G = np.outer(H[i].conj(), R[i]) * 2 / d[i]
            J[i] = np.concatenate([G.real.ravel(), G.imag.ravel()])
        return J

    best = (np.nan, None)
    B = np.linalg.pinv(H) @ np.diag(np.sqrt(d))          # N x M
    lam, U = np.linalg.eigh(B @ B.conj().T)               # square root of B B^H, N x N
    L0 = U @ np.diag(np.sqrt(np.clip(lam, 0, None)))
    for s in range(starts):
        L = L0 if s == 0 else L0 + rng.standard_normal((N, N)) * np.abs(L0).mean() \
            + 1j*rng.standard_normal((N, N)) * np.abs(L0).mean()
        v0 = np.concatenate([L.real.ravel(), L.imag.ravel()])
        r = minimize(obj, v0, jac=True, method="SLSQP",
                     constraints=[{"type": "eq", "fun": cons, "jac": cjac}],
                     options={"maxiter": 500, "ftol": 1e-12})
        if np.max(np.abs(cons(r.x))) < 1e-5 and not (r.fun >= best[0]):
            best = (r.fun, unpack(r.x))
    return best


def dual_bound(H, d, tries=4000, seed=1):
    """Lower bound on min_power: max over w of w.d / lambda_max(H^H diag(w) H)."""
    rng = np.random.default_rng(seed)
    best = 0.0
    for _ in range(tries):
        w = rng.standard_normal(len(d))
        lam = np.linalg.eigvalsh(H.conj().T @ np.diag(w) @ H)[-1]
        if lam > 0:
            best = max(best, w @ d / lam)
    return best


# ---------------------------------------------------------------- figure 1: two controls
def unit_power_region(H, n=721):
    pts = []
    for th in np.linspace(0, 2*np.pi, n):
        w = np.array([np.cos(th), np.sin(th)])
        lam, U = np.linalg.eigh(H.conj().T @ np.diag(w) @ H)
        if lam[-1] > 1e-12:
            pts.append(np.abs(H @ U[:, -1])**2)
    return np.array(pts)


cases2 = [
    ("Well conditioned (cond 1.9)", np.array([[1, 0.3*np.exp(2j*np.pi/180)], [0.3, 1]])),
    ("Ill conditioned (cond 99, Section 3)", np.array([[1, 0.98*np.exp(2j*np.pi/180)], [1, 1]])),
    ("One drive, two controls", np.array([[1.0], [0.6j]])),
]
for idx, (title, Hc) in enumerate(cases2):
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    from scipy.spatial import ConvexHull
    P = np.vstack([[0, 0], unit_power_region(Hc)])
    if Hc.shape[1] > 1:
        P = P[ConvexHull(P).vertices]; P = np.vstack([P, P[:1]])
    ax.fill(P[:, 0], P[:, 1], color="#9ecae1", alpha=.8, lw=0, label="reachable with unit drive power")
    ax.plot(P[:, 0], P[:, 1], color="#08519c", lw=1.2)
    lim = 1.15*max(P.max(), 1)
    ax.plot([0, lim], [0, lim], "k--", lw=.8)                # equal-level target ray
    t = 1/min_power(Hc, np.array([1., 1.]))[0] if Hc.shape[1] > 1 else np.nan
    if np.isfinite(t):
        ax.plot(t, t, "o", color="#d94801")
        ax.annotate(f"equal levels:\n{t:.3g} per unit drive\n({1/t:.3g} drive per unit level)", (t, t),
                    xytext=(.42, .06), textcoords="axes fraction", fontsize=9,
                    arrowprops=dict(arrowstyle="-", lw=.5))
    else:
        ax.annotate("equal levels: unreachable\nat any drive power", (.55*lim, .55*lim),
                    xytext=(.05, .85), textcoords="axes fraction", fontsize=9)
    b = np.real(np.diag(Hc @ Hc.conj().T)) / Hc.shape[1]
    ax.plot(*b, "s", color="k", ms=5)
    ax.annotate("buzz", b, xytext=(6, 2), textcoords="offset points", fontsize=9)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
    ax.set_xlabel("$S_{yy}(1,1)$"); ax.set_ylabel("$S_{yy}(2,2)$"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(f"reachable_2ctrl_{'abc'[idx]}.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------- figure 2: three controls
ratio = np.array([5., .5, 1.667])               # the Section 6 rescale, target / buzz

def ternary_xy(p):                               # p (...,3) on the simplex
    return np.stack([p[..., 1] + .5*p[..., 2], np.sqrt(3)/2*p[..., 2]], -1)

def shape_map(Hc, n=60):
    db = np.real(np.diag(Hc @ Hc.conj().T)); cb = Hc.shape[1]          # buzz: Sxx = I
    P, C = [], []
    for i in range(n+1):
        for j in range(n+1-i):
            p = np.array([i, j, n-i-j], float)/n
            p = np.clip(p, .01, None); p /= p.sum()
            c, _ = min_power(Hc, 3*p*db, starts=2)
            P.append(p); C.append(10*np.log10(c/cb) if np.isfinite(c) else np.nan)
    return np.array(P), np.array(C)

k310, k34 = np.argmin(abs(f-310)), np.argmin(abs(f-34))
cases3 = [("310 Hz, 3 drives (cond %.0f)" % np.linalg.cond(H[k310]), H[k310]),
          ("34 Hz, 3 drives (cond %.0f)" % np.linalg.cond(H[k34]), H[k34]),
          ("310 Hz, drives 1-2 only (3 controls, 2 drives)", H[k310][:, :2])]

# checks against the report: Section 6 says the cheapest diagonal-only drive is 8.3x (310 Hz)
# and 185,000x (34 Hz) the buzz drive
for name, Hc in cases3[:2]:
    db = np.real(np.diag(Hc @ Hc.conj().T))
    c, _ = min_power(Hc, ratio*db, starts=8)
    lb = dual_bound(Hc, ratio*db)
    print(f"{name}: min drive for Section 6 target = {c/3:,.1f} x buzz  (dual lower bound {lb/3:,.1f})")
# check the two-drive case against the Section 12 analytic triangle rule on sqrt(d)
Ht = np.array([[1, 0], [0, 1], [1, 1]], complex)
for d in ([1, 1, 1], [1, .1, .1], [1, .3, .5]):
    d = np.array(d, float); s = np.sqrt(d)
    ok = (s[0]-s[1])**2 <= d[2] <= (s[0]+s[1])**2
    print(f"Section 12 H, d={d}: analytic reachable={ok}, solver cost={min_power(Ht, d)[0]}")

cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("#bdbdbd")
def reachable_edge(Hc, nray=96, nbis=14):
    """Edge of the reachable shape set (convex), by bisection along rays from the buzz shape."""
    db = np.real(np.diag(Hc @ Hc.conj().T)); c0 = np.ones(3)/3
    e1 = np.array([1, -1, 0])/np.sqrt(2); e2 = np.array([1, 1, -2])/np.sqrt(6)
    edge = []
    for th in np.linspace(0, 2*np.pi, nray, endpoint=False):
        u = np.cos(th)*e1 + np.sin(th)*e2
        tmax = min((c0[i] - .01)/-u[i] for i in range(3) if u[i] < 0)
        ok = lambda t: np.isfinite(min_power(Hc, 3*(c0 + t*u)*db, starts=3)[0])
        if ok(tmax):
            edge.append(c0 + tmax*u); continue
        lo, hi = 0.0, tmax
        for _ in range(nbis):
            mid = (lo + hi)/2
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        edge.append(c0 + lo*u)
    return ternary_xy(np.array(edge))

for idx, (title, Hc) in enumerate(cases3):
    fig, ax = plt.subplots(figsize=(4.8, 4.9))
    cache = f"reachable_cache_{title.split()[0]}_{Hc.shape[1]}.npz"
    if os.path.exists(cache):
        z = np.load(cache); P, C = z["P"], z["C"]
    else:
        P, C = shape_map(Hc); np.savez(cache, P=P, C=C)
    xy = ternary_xy(P)
    good = np.isfinite(C)
    if not good.all():                     # fill unreachable nodes with nearest value, then clip to the edge
        from scipy.interpolate import NearestNDInterpolator
        C = np.where(good, C, NearestNDInterpolator(xy[good], C[good])(xy))
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
    ax.add_patch(plt.Polygon([[0, 0], [1, 0], [.5, np.sqrt(3)/2]], color="#bdbdbd", zorder=0))
    tc = ax.tripcolor(tri, C, cmap=cmap, vmin=-5, vmax=60, shading="gouraud")
    levels = [3, 10, 20, 40] if np.linalg.cond(Hc) < 1000 else [20, 40]
    cs = ax.tricontour(tri, C, levels=levels, colors="w", linewidths=.7)
    if not good.all():
        ecache = cache.replace(".npz", "_edge.npy")
        E = np.load(ecache) if os.path.exists(ecache) else reachable_edge(Hc)
        np.save(ecache, E)
        clip = plt.Polygon(E, closed=True, transform=ax.transData, fill=False)
        ax.add_patch(plt.Polygon(E, closed=True, fill=False, ec="k", lw=.8))
        tc.set_clip_path(clip)
        for col in (cs.collections if hasattr(cs, "collections") else [cs]):
            col.set_clip_path(clip)
    ax.clabel(cs, fmt="%d dB", fontsize=7)
    ax.plot(*ternary_xy(np.ones(3)/3), "ks", ms=5); ax.annotate("buzz", ternary_xy(np.ones(3)/3),
            xytext=(5, 3), textcoords="offset points", fontsize=9)
    pt = ternary_xy(ratio/ratio.sum())
    ax.plot(*pt, "o", color="#d94801", ms=6); ax.annotate("Section 6\ntarget", pt, xytext=(5, -18),
            textcoords="offset points", fontsize=9, color="#d94801")
    for v, lab in zip([[0, 0], [1, 0], [.5, np.sqrt(3)/2]], ["control 1", "control 2", "control 3"]):
        ax.annotate(lab, v, ha="center", va="top" if v[1] == 0 else "bottom",
                    xytext=(0, -4 if v[1] == 0 else 4), textcoords="offset points", fontsize=9)
    ax.set_title(title, fontsize=10); ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-.08, 1.08); ax.set_ylim(-.1, .95)
    cb = fig.colorbar(tc, ax=ax, orientation="horizontal", fraction=.05, pad=.03, extend="max", aspect=30)
    cb.set_label("min drive power re buzz, dB")
    fig.savefig(f"reachable_3ctrl_{'abc'[idx]}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
Hc = cases3[2][1]; db = np.real(np.diag(Hc @ Hc.conj().T))
c, _ = min_power(Hc, ratio*db, starts=8)
print(f"2-drive case, Section 6 target: min drive = {c/2:.2f} x buzz" if np.isfinite(c) else "2-drive case: Section 6 target unreachable")
print("wrote reachable_2ctrl_[abc].png, reachable_3ctrl_[abc].png")
