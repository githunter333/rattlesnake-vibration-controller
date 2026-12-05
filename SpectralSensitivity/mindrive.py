import numpy as np
from scipy.optimize import minimize
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'rescale.py')).read().split("def coh")[0])  # reuse the 3x3 model
def coh(S):
    d=np.sqrt(np.real(np.diag(S))); return np.abs(S/np.outer(d,d))**2
ratio=np.array([.5,.5,.5])/np.array([.1,1,.3]); T=np.diag(np.sqrt(ratio))
def L_of(x): return (x[:9]+1j*x[9:]).reshape(3,3)
def min_drive(Hk, d):
    sc=d.mean(); dn=d/sc; best=None
    cons={'type':'eq','fun':lambda x: np.real(np.diag(Hk@L_of(x)@L_of(x).conj().T@Hk.conj().T))/dn-1}
    for trial in range(12):
        x0=rng.standard_normal(18)*0.1
        r=minimize(lambda x: np.sum(x**2), x0, constraints=[cons], method='SLSQP', options={'maxiter':2000,'ftol':1e-14})
        if r.success and np.abs(cons['fun'](r.x)).max()<1e-6 and (best is None or r.fun<best.fun): best=r
    L=L_of(best.x); return sc*(L@L.conj().T)
print(" line | buzz-coherence drive pwr | min drive pwr (diag only) | Syy coh 12/13/23: buzz -> min-power | drive rank (eig>1e-6 max)")
for fr in [34,80,120,310,640,900,1150,1800]:
    k=np.argmin(abs(f-fr)); Hk=H[k]; Sb=Hk@Hk.conj().T; d=ratio*np.real(np.diag(Sb))
    K=np.linalg.solve(Hk,T@Hk); p1=np.trace(K@K.conj().T).real
    Sx=min_drive(Hk,d); p2=np.trace(Sx).real; St=Hk@Sx@Hk.conj().T
    cb, cm = coh(Sb), coh(St); ev=np.linalg.eigvalsh(Sx); rk=(ev>1e-6*ev.max()).sum()
    print(f"{f[k]:5.0f} | {p1/3:24.2f} | {p2/3:25.2f} | {cb[0,1]:.2f} {cb[0,2]:.2f} {cb[1,2]:.2f} -> {cm[0,1]:.2f} {cm[0,2]:.2f} {cm[1,2]:.2f} | {rk}")
