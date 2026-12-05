"""Would optimal_diagonal reach the floor of Figure 4?  (6 controls, 3 drives, flat target.)

optimal_diagonal minimizes ||diag(H X H^H) - d||^2 + reg ||X||_F^2 over X >= 0 with a drive
coherence cap (default 0.95), refining only lines whose buzz solution misses by > 1 dB.  For a
flat target the absolute and linear relative measures have the same minimizer, so its converged
answer (cap off, reg ~ 0) is the linear-relative optimum computed here.  cvxpy is not installed,
so the law itself is not run.
"""
import os, sys
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.abspath("../control_laws/law_set/random"))
from achievable_response import achievable_diagonal
exec(open("tall.py").read().split("def report")[0])

H = plant(6, 3, 3); M, N = 6, 3
Sb = H @ H.conj().transpose(0, 2, 1); db = np.real(np.einsum("fii->fi", Sb))
d = np.exp(np.log(db).mean(1))[:, None]*np.ones(M)
floor = np.load("tall_viz_cache.npz")["floor"]
Hp = np.linalg.pinv(H, rcond=1e-3); T = np.sqrt(d/db); St = T[:, :, None]*Sb*T[:, None, :]
Xb = Hp @ St @ Hp.conj().transpose(0, 2, 1)
if os.path.exists("optdiag_starts.npz"):
    z = np.load("optdiag_starts.npz"); XL, XdB = z["XL"], z["XdB"]
else:
    XL = fit_diag(H, d, Xb, iters=6000)
    XdB = achievable_diagonal(H, d, n_restarts=2, seed=0, return_drives=True)["drive_cpsd"]
    np.savez("optdiag_starts.npz", XL=XL, XdB=XdB)

def sqrtm_psd(X):
    l, V = np.linalg.eigh((X + X.conj().T)/2); return V*np.sqrt(np.clip(l, 0, None))

def linrel_solve(Hk, dk, starts):
    best = None
    res = lambda v: (np.sum(np.abs(Hk @ (v[:N*N] + 1j*v[N*N:]).reshape(N, N))**2, 1) - dk)/dk
    for X0 in starts:
        L0 = sqrtm_psd(X0); v0 = np.concatenate([L0.real.ravel(), L0.imag.ravel()])
        r = least_squares(res, v0, method="trf", max_nfev=4000, xtol=1e-14, ftol=1e-14)
        c = np.sum(r.fun**2)
        if best is None or c < best[0]:
            L = (r.x[:N*N] + 1j*r.x[N*N:]).reshape(N, N); best = (c, L @ L.conj().T)
    return best[1]

Xo = np.array([linrel_solve(H[k], d[k], [XL[k], XdB[k], Xb[k]]) for k in range(len(f))])
e = 10*np.log10(np.maximum(dres(H, Xo), 1e-300)/d); wl = np.abs(e).max(1)
eb = 10*np.log10(dres(H, Xb)/d); wb = np.abs(eb).max(1)
wod = np.where(wb < 1.0, wb, wl)                     # lines within 1 dB keep the buzz solution
dg = np.sqrt(np.real(np.einsum("fii->fi", Xo))); coh = np.abs(Xo)/np.maximum(dg[:, :, None]*dg[:, None, :], 1e-300)
iu = np.triu_indices(N, 1); mc = coh[:, iu[0], iu[1]].max(1)
gap = wod - floor
print(f"floor (minimax dB):                  median {np.median(floor):.2f}  95th {np.percentile(floor,95):.2f}  max {floor.max():.1f}")
print(f"linear-relative optimum (cap off):   median {np.median(wl):.2f}  95th {np.percentile(wl,95):.2f}  max {wl.max():.1f}")
print(f"optimal_diagonal emulation:          median {np.median(wod):.2f}  95th {np.percentile(wod,95):.2f}  max {wod.max():.1f}")
print(f"gap to floor: median {np.median(gap):.2f}, 95th {np.percentile(gap,95):.2f}, max {gap.max():.1f} dB at {f[gap.argmax()]:.0f} Hz; within 0.5 dB on {np.mean(gap<0.5):.0%} of lines")
print(f"worst overshoot {np.maximum(e,0).max():.1f} dB, worst undershoot {e.min():.1f} dB")
print(f"max drive coherence: median {np.median(mc):.2f}; lines above the 0.95 cap: {np.mean(mc>0.95):.0%}")
for fr in [12, 36, 120, 208, 640, 900, 1800]:
    k = np.argmin(abs(f-fr))
    print(f"{f[k]:5.0f} Hz  floor {floor[k]:.2f}  opt-diag {wod[k]:.2f}  pinv-buzz {wb[k]:.2f}  max coh {mc[k]:.2f}  per channel {np.round(e[k],1)}")
np.savez("optdiag_cache.npz", wod=wod, wl=wl, mc=mc)
