"""Drive-limited, weighted least-squares rescale of buzz diagonals.

Problem at each line:  min_X  sum_i w_i ((a_i(X) - d_i)/d_i)^2   s.t.  X >= 0,  tr X <= P
with a_i(X) = H[i,:] X H[i,:]^H.  Buzz drive is X_b = I (power 3); caps P are multiples of that.

A ("partial buzz rescale"): keeps the buzz coherence and phase exactly.  Target diagonals
   d_b^(1-beta) d_t^beta  reached by K_beta = H^-1 T^beta H, then a uniform gain c; search beta in [0,1].
B ("free"): any Hermitian PSD drive.  Convex; solved by accelerated projected gradient, warm started
   from A (so B is never worse than A).
"""
import os, numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rescale.py')).read().split("ratio =")[0])
ratio = np.array([.5,.5,.5])/np.array([.1,1,.3])
nf = len(f); I3 = np.eye(3)
Sb = H@H.conj().transpose(0,2,1); db = np.real(np.einsum('fii->fi', Sb)); dt = ratio*db
w = np.ones(3)                                             # equal relative weights
def diag_resp(X): return np.real(np.einsum('fiq,fqr,fir->fi', H, X, H.conj()))
def obj(a): return (w*((a-dt)/dt)**2).sum(1)
def db_err(a): return np.abs(10*np.log10(np.maximum(a,1e-300)/dt))

# ---------- A: partial buzz rescale + uniform gain, under the cap ----------
betas = np.linspace(0,1,101)
KK = []; dbeta = []
for b in betas:
    Tb = np.diag(ratio**(b/2)); K = np.linalg.solve(H, Tb@H); KK.append(K@K.conj().transpose(0,2,1))
    dbeta.append(db*ratio**b)
def solve_A(P):
    best = np.full(nf, np.inf); X = np.zeros((nf,3,3), complex)
    for Xk, dk in zip(KK, dbeta):
        pw = np.real(np.einsum('fii->f', Xk)); u = dk/dt
        c2 = (w*u).sum(1)/(w*u*u).sum(1)                   # LS-optimal uniform gain
        c2 = np.minimum(c2, P/pw)                          # drive cap
        J = (w*(c2[:,None]*u-1)**2).sum(1)
        m = J < best; best[m] = J[m]; X[m] = c2[m,None,None]*Xk[m]
    return X

# ---------- B: projected gradient onto {X >= 0, tr X <= P} ----------
def proj_capped(lam, P):
    lam = np.maximum(lam, 0); over = lam.sum(1) > P
    if over.any():                                         # project onto simplex sum = P
        v = lam[over]; u = -np.sort(-v, 1); cs = np.cumsum(u, 1) - P[over,None] if np.ndim(P) else np.cumsum(u,1)-P
        k = np.arange(1,4); rho = ((u - cs/k) > 0).sum(1); theta = cs[np.arange(len(v)), rho-1]/rho
        lam[over] = np.maximum(v - theta[:,None], 0)
    return lam
def project(X, P):
    X = (X + X.conj().transpose(0,2,1))/2; lam, V = np.linalg.eigh(X)
    lam = proj_capped(lam, P); return np.einsum('fij,fj,fkj->fik', V, lam, V.conj())
R = np.einsum('fiq,fir->fiqr', H.conj(), H)                # d a_i / dX = conj(r_i)^T r_i
def solve_B(P, X0, iters=4000, W=None):
    """Projected gradient for sum_i W_i ((a_i - d_i)/d_i)^2; W per line (nf,3), default w."""
    W = np.broadcast_to(w, (nf,3)) if W is None else W
    Lip = 2*(W*np.linalg.norm(H,axis=2)**4/dt**2).sum(1)
    J = lambda X: (W*((diag_resp(X)-dt)/dt)**2).sum(1)
    X = X0.copy(); Y = X.copy(); t = 1.0; best = X.copy(); fb = J(X)
    Pv = np.full(nf, float(P))
    for _ in range(iters):
        a = diag_resp(Y); g = np.einsum('fi,fiqr->fqr', 2*W*(a-dt)/dt**2, R)
        Xn = project(Y - g/Lip[:,None,None], Pv)
        tn = (1+np.sqrt(1+4*t*t))/2; Y = Xn + ((t-1)/tn)*(Xn-X); X, t = Xn, tn
        fx = J(X); m = fx < fb; best[m] = X[m]; fb[m] = fx[m]
    return best

def solve_C(P, X0, passes=6, iters=1500):
    """dB-balanced variant: iteratively reweighted so the objective approximates
    sum_i w_i (ln a_i - ln d_i)^2  (weights w_i d_i^2 / a_i^2, refreshed each pass)."""
    X = X0.copy(); bestE = np.full(nf, np.inf); best = X.copy()
    for _ in range(passes):
        a = np.maximum(diag_resp(X), 1e-6*dt)
        W = w*np.minimum((dt/a)**2, 1e4)
        X = solve_B(P, X, iters, W)
        e = db_err(diag_resp(X)).max(1); m = e < bestE; best[m] = X[m]; bestE[m] = e[m]
    return best

def coh_mean(X):
    d = np.sqrt(np.maximum(np.real(np.einsum('fii->fi',X)),1e-300)); c = (np.abs(X)/(d[:,:,None]*d[:,None,:]))**2
    return c[:,[0,0,1],[1,2,2]].mean(1)
P_exact = np.real(np.einsum('fii->f', KK[-1]))             # power of exact buzz-coherence rescale
show = [np.argmin(abs(f-x)) for x in [34,80,120,310,640,900,1150,1800]]
results = {}
c_u = np.sqrt(ratio.max()*ratio.min())                      # best uniform gain for max|dB|
print(f"Uniform scaling of the buzz alone: gain {c_u:.2f} (power {c_u:.2f}x buzz), max|dB| "
      f"{np.abs(10*np.log10(c_u/ratio)).max():.2f} at every line")
print("\ncap (x buzz) | max|dB| median / 95th / worst:   A buzz-coherence  |  B linear LS  |  C dB-balanced | exact lines B, C | C median drive coh")
for cap in [1, 3, 10, 30, 100, 1000]:
    P = 3.0*cap
    XA = solve_A(P); XB = solve_B(P, XA); XC = solve_C(P, XB)
    e = [db_err(diag_resp(X)).max(1) for X in (XA, XB, XC)]
    results[cap] = (XA, XB, XC, e)
    fmt = lambda x: f"{np.median(x):5.2f} {np.percentile(x,95):5.2f} {x.max():5.1f}"
    print(f"{cap:12d} | {fmt(e[0])} | {fmt(e[1])} | {fmt(e[2])} | {np.mean(e[1]<0.1):4.0%} {np.mean(e[2]<0.1):4.0%} | {np.median(coh_mean(XC)):.2f}")
for cap in [3, 10, 100]:
    XA, XB, XC, e = results[cap]; aC = diag_resp(XC)
    print(f"\ncap {cap}x buzz:  line | max|dB| A  B  C | C per-channel dB | C power (x buzz) | C drive coh")
    for k in show:
        ch = 10*np.log10(aC[k]/dt[k])
        print(f"  {f[k]:5.0f} | {e[0][k]:5.2f} {e[1][k]:5.2f} {e[2][k]:5.2f} | {ch[0]:+6.2f} {ch[1]:+6.2f} {ch[2]:+6.2f} | {np.real(np.trace(XC[k]))/3:7.2f} | {coh_mean(XC[k:k+1])[0]:.2f}")
