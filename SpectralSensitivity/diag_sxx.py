import numpy as np
rng = np.random.default_rng(1)
# 3x3 strongly coupled modal model: 6 modes, 20-2000 Hz, damping 1/4/10 %
fn   = np.array([35., 120., 310., 640., 1150., 1800.])
zeta = np.array([.01, .04, .10, .01, .04, .10])
Phi  = rng.uniform(-1, 1, (3, 6))               # full, dense mode shapes -> strong coupling
f = np.arange(4, 4097, 2.0); w = 2*np.pi*f; wn = 2*np.pi*fn
H = np.einsum('ir,qr,fr->fiq', Phi, Phi,
              1/(wn**2 - w[:,None]**2 + 2j*zeta*wn*w[:,None])) * (2*np.pi*100)**2
s = np.array([1.0, 1.0, 1.0])                   # independent drives, Sxx = diag(s)

Syy = np.einsum('fiq,q->fi', np.abs(H)**2, s)   # diagonal of H diag(s) H^H
R = 2*s*np.abs(H)**2 / Syy[:,:,None]            # relative magnitude sensitivity, R[f,i,q]

# check: phase has zero effect, magnitude matches formula
def syy_diag(Hf): return np.real(np.diag(Hf @ np.diag(s) @ Hf.conj().T))
k = np.argmin(abs(f-640)); Hk = H[k]; eps = 1e-6
ph_err = mag_err = 0
for i in range(3):
    for q in range(3):
        Hp = Hk.copy(); Hp[i,q] *= np.exp(1j*0.5)          # 0.5 rad = 29 deg, not small
        ph_err = max(ph_err, abs(syy_diag(Hp)-syy_diag(Hk)).max())
        Hp = Hk.copy(); Hp[i,q] *= 1+eps
        fd = (syy_diag(Hp)-syy_diag(Hk))/eps/syy_diag(Hk)
        mag_err = max(mag_err, abs(fd[i]-R[k,i,q]))
print(f"max change in Syy diag from a 29 deg phase error: {ph_err:.1e}")
print(f"max |FD - formula| relative magnitude sensitivity: {mag_err:.1e}\n")

print("Relative sensitivity R(i,q) = dln Syy(i,i) / dln|H(i,q)|  (row sums = 2)")
for fr in [35, 80, 120, 310, 640, 900, 1150, 1800]:
    k = np.argmin(abs(f-fr))
    rows = "  ".join("[" + " ".join(f"{x:4.2f}" for x in R[k,i]) + "]" for i in range(3))
    print(f"{f[k]:6.0f} Hz  {rows}")
print("\nFraction of lines where one H(i,q) carries >90% of Syy(i,i) (R>1.8):",
      [f"{np.mean(R[:,i,:].max(1)>1.8):.0%}" for i in range(3)])
print("Fraction of lines where the most sensitive H(i,q) has R<1.2 (well shared):",
      [f"{np.mean(R[:,i,:].max(1)<1.2):.0%}" for i in range(3)])
