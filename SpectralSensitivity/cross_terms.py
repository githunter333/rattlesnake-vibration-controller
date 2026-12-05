import numpy as np
rng = np.random.default_rng(1)
fn   = np.array([35., 120., 310., 640., 1150., 1800.]); zeta = np.array([.01,.04,.10,.01,.04,.10])
Phi  = rng.uniform(-1, 1, (3, 6))
f = np.arange(4, 4097, 2.0); w = 2*np.pi*f; wn = 2*np.pi*fn
H = np.einsum('ir,qr,fr->fiq', Phi, Phi, 1/(wn**2 - w[:,None]**2 + 2j*zeta*wn*w[:,None])) * (2*np.pi*100)**2
s = np.ones(3)

def stats(Hf):
    S = Hf @ np.diag(s) @ Hf.conj().T
    d = np.real(np.diag(S)); return S, d
def coh_ph(Hf, i, k):
    S, d = stats(Hf); return abs(S[i,k])**2/(d[i]*d[k]), np.angle(S[i,k])

def analytic(Hf, i, k):
    """Return dict of derivative arrays over q for perturbations in row i and row k."""
    S, d = stats(Hf); C = S[i,k]; g2 = abs(C)**2/(d[i]*d[k])
    a = s*Hf[i]*np.conj(Hf[k])            # contribution of drive q to Syy(i,k)
    rho = a/C                              # complex share, sums to 1
    Ri, Rk = 2*s*abs(Hf[i])**2/d[i], 2*s*abs(Hf[k])**2/d[k]
    return dict(
      g_mag_i = g2*(2*rho.real - Ri), g_ph_i = g2*(-2*rho.imag), t_mag_i = rho.imag, t_ph_i = rho.real,
      g_mag_k = g2*(2*rho.real - Rk), g_ph_k = g2*( 2*rho.imag), t_mag_k = rho.imag, t_ph_k = -rho.real,
      g2=g2)

# ---- finite-difference check at several lines/pairs ----
eps = 1e-7; err = 0
for fr in [34, 120, 640, 900, 1150]:
    Hk = H[np.argmin(abs(f-fr))]
    for (i,k) in [(0,1),(0,2),(1,2)]:
        A = analytic(Hk, i, k); g0, t0 = coh_ph(Hk, i, k)
        for row, tag in [(i,'i'),(k,'k')]:
            for q in range(3):
                Hp = Hk.copy(); Hp[row,q] *= 1+eps; g1,t1 = coh_ph(Hp,i,k)
                err = max(err, abs((g1-g0)/eps - A['g_mag_'+tag][q]), abs(np.angle(np.exp(1j*(t1-t0)))/eps - A['t_mag_'+tag][q]))
                Hp = Hk.copy(); Hp[row,q] *= np.exp(1j*eps); g1,t1 = coh_ph(Hp,i,k)
                err = max(err, abs((g1-g0)/eps - A['g_ph_'+tag][q]), abs(np.angle(np.exp(1j*(t1-t0)))/eps - A['t_ph_'+tag][q]))
print(f"max |FD - formula| over coherence and phase derivatives: {err:.1e}\n")

print("Per pair: coherence g2, then max over the 6 relevant H entries of")
print("  |dg2/dln|H||, |dg2/dphi|, |dtheta/dln|H|| (rad per unit), |dtheta/dphi| (deg per deg)")
for fr in [34, 80, 120, 310, 640, 900, 1150, 1800]:
    kk = np.argmin(abs(f-fr)); Hk = H[kk]; cells=[]
    for (i,k) in [(0,1),(0,2),(1,2)]:
        A = analytic(Hk,i,k); m = lambda key: max(abs(A[key+'_i']).max(), abs(A[key+'_k']).max())
        cells.append(f"{A['g2']:.2f} | {m('g_mag'):.2f} | {m('g_ph'):.2f} | {m('t_mag'):.2f} | {m('t_ph'):.2f}")
    print(f"{f[kk]:5.0f} | " + " | ".join(cells))

# band-wide: phase amplification vs coherence
amp=[]; coh=[]
for kk in range(len(f)):
    for (i,k) in [(0,1),(0,2),(1,2)]:
        A = analytic(H[kk],i,k); coh.append(A['g2']); amp.append(max(abs(A['t_ph_i']).max(), abs(A['t_ph_k']).max()))
amp=np.array(amp); coh=np.array(coh)
for lo,hi in [(0.9,1.01),(0.5,0.9),(0.2,0.5),(0.05,0.2),(0,0.05)]:
    sel=(coh>=lo)&(coh<hi)
    if sel.any(): print(f"g2 in [{lo:.2f},{min(hi,1):.2f}): n={sel.sum():5d}  median max|dtheta/dphi|={np.median(amp[sel]):6.2f}  95th pct={np.percentile(amp[sel],95):7.2f}")
print("check bound |dtheta/dphi| <= 1/sqrt(g2)?", bool(np.all(amp <= 1/np.sqrt(coh)+1e-9)))
