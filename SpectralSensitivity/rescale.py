import numpy as np
rng = np.random.default_rng(1)
fn=np.array([35.,120.,310.,640.,1150.,1800.]); zeta=np.array([.01,.04,.10,.01,.04,.10]); Phi=rng.uniform(-1,1,(3,6))
f=np.arange(4,4097,2.0); w=2*np.pi*f; wn=2*np.pi*fn
H=np.einsum('ir,qr,fr->fiq',Phi,Phi,1/(wn**2-w[:,None]**2+2j*zeta*wn*w[:,None]))*(2*np.pi*100)**2

def coh(S):
    d=np.sqrt(np.real(np.diag(S))); return np.abs(S/np.outer(d,d))**2
ratio = np.array([.5,.5,.5])/np.array([.1,1,.3])        # the example: target / buzz
T = np.diag(np.sqrt(ratio))
print("PSD scale factors:", ratio.round(3), " amplitude factors t:", np.sqrt(ratio).round(3), "\n")
print(" line | cond(H) | buzz drive pwr | new drive pwr (x buzz) | drive coh 12/13/23 | Syy coh kept? | indep. drives feasible? (s)")
for fr in [34,80,120,310,640,900,1150,1800]:
    k=np.argmin(abs(f-fr)); Hk=H[k]; Sb=Hk@Hk.conj().T          # buzz: Sxx = I
    K=np.linalg.solve(Hk, T@Hk)                                  # K = H^-1 T H
    Sxx=K@K.conj().T; St=Hk@Sxx@Hk.conj().T
    ok=np.allclose(coh(St),coh(Sb)) and np.allclose(np.real(np.diag(St)), ratio*np.real(np.diag(Sb)))
    A=np.abs(Hk)**2; s=np.linalg.solve(A, ratio*np.real(np.diag(Sb)))   # independent-drive alternative
    c=coh(Sxx); feas = "yes" if (s>=0).all() else "no "
    print(f"{f[k]:5.0f} | {np.linalg.cond(Hk):7.1f} | {3:14.0f} | {np.trace(Sxx).real/3:22.2f} | {c[0,1]:.2f} {c[0,2]:.2f} {c[1,2]:.2f}     | {str(ok):13s} | {feas} {np.round(s,2)}")
# whole band
r=[];cd=[];fe=[]
for k in range(len(f)):
    Hk=H[k]; K=np.linalg.solve(Hk,T@Hk); Sxx=K@K.conj().T
    r.append(np.trace(Sxx).real/3); cd.append(np.linalg.cond(Hk))
    Sb=Hk@Hk.conj().T; fe.append((np.linalg.solve(np.abs(Hk)**2, ratio*np.real(np.diag(Sb)))>=0).all())
r=np.array(r); cd=np.array(cd)
print(f"\nband: drive power ratio median {np.median(r):.2f}, 95th pct {np.percentile(r,95):.2f}, max {r.max():.1f} (at cond {cd[r.argmax()]:.0f})")
print(f"bounds: min t^2={ratio.min():.2f}, max t^2={ratio.max():.2f}; independent drives feasible on {np.mean(fe):.0%} of lines")
print("corr(log ratio, log cond):", np.corrcoef(np.log(r),np.log(cd))[0,1].round(2))
