import numpy as np
rng = np.random.default_rng(0)
def cplx(*s): return rng.standard_normal(s) + 1j*rng.standard_normal(s)
def hpd(n):
    A = cplx(n, n); return A @ A.conj().T + n*np.eye(n)

eps = 1e-7
worst = {}
for (M, N) in [(3, 3), (4, 3)]:
    H = cplx(M, N); Sxx = hpd(N); Syy_spec = hpd(M)
    # ---- forward: Syy = H Sxx H^H ----
    g = H @ Sxx                      # g[i,q] = (H Sxx)_{iq}
    fwd = lambda H_: np.real(np.diag(H_ @ Sxx @ H_.conj().T))
    # ---- inverse: Sxx = G Syy G^H, G = pinv(H) ----
    inv = lambda H_: np.real(np.diag(np.linalg.pinv(H_) @ Syy_spec @ np.linalg.pinv(H_).conj().T))
    G = np.linalg.pinv(H); Sx = G @ Syy_spec @ G.conj().T
    errs = {'fwd_re':0,'fwd_im':0,'fwd_mag':0,'fwd_ph':0,'inv_mag':0,'inv_ph':0}
    for p in range(M):
        for q in range(N):
            Hp = H.copy(); Hp[p,q] += eps;              d_re = (fwd(Hp)-fwd(H))/eps
            Hp = H.copy(); Hp[p,q] += 1j*eps;           d_im = (fwd(Hp)-fwd(H))/eps
            Hp = H.copy(); Hp[p,q] *= (1+eps);          d_lm = (fwd(Hp)-fwd(H))/eps   # r d/dr
            Hp = H.copy(); Hp[p,q] *= np.exp(1j*eps);   d_ph = (fwd(Hp)-fwd(H))/eps
            e = np.zeros(M); e[p] = 1
            errs['fwd_re']  = max(errs['fwd_re'],  np.abs(d_re - e*2*np.real(g[p,q])).max())
            errs['fwd_im']  = max(errs['fwd_im'],  np.abs(d_im - e*2*np.imag(g[p,q])).max())
            errs['fwd_mag'] = max(errs['fwd_mag'], np.abs(d_lm - e*2*np.real(H[p,q]*np.conj(g[p,q]))).max())
            errs['fwd_ph']  = max(errs['fwd_ph'],  np.abs(d_ph - e*(-2)*np.imag(H[p,q]*np.conj(g[p,q]))).max())
            if M == N:
                Hp = H.copy(); Hp[p,q] *= (1+eps);        i_lm = (inv(Hp)-inv(H))/eps
                Hp = H.copy(); Hp[p,q] *= np.exp(1j*eps); i_ph = (inv(Hp)-inv(H))/eps
                c = G[:,p] * Sx[q,:]                         # c_j = G_jp Sxx_qj
                errs['inv_mag'] = max(errs['inv_mag'], np.abs(i_lm - (-2)*np.real(c*H[p,q])).max())
                errs['inv_ph']  = max(errs['inv_ph'],  np.abs(i_ph - 2*np.imag(c*H[p,q])).max())
    # sum rules
    rel = 2*np.real(H*np.conj(g))            # r dSyy_ii/dr, row i
    print(f"M={M},N={N} max |FD - formula|:", {k: f"{v:.1e}" for k,v in errs.items()})
    print("  row-sum of r*dSyy_ii/d|H_iq| / Syy_ii =", np.round(rel.sum(1)/fwd(H), 6), "(expect 2)")
