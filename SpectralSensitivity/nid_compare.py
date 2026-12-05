import numpy as np, importlib.util, os, warnings; warnings.filterwarnings('ignore')
exec(open('rescale.py').read().split("ratio =")[0])          # 3x3 model H[f], coh()
p='/Users/nhunterjr/Code/python/rattlesnake-vibration-controller/control_laws/independent_drive_control.py'
sp=importlib.util.spec_from_file_location('idc',p); idc=importlib.util.module_from_spec(sp); sp.loader.exec_module(idc)
ratio=np.array([.5,.5,.5])/np.array([.1,1,.3]); T=np.diag(np.sqrt(ratio))
Sb=H@H.conj().transpose(0,2,1); dt=ratio*np.real(np.einsum('fii->fi',Sb))
spec=np.zeros_like(Sb); spec[:,[0,1,2],[0,1,2]]=dt                        # diagonal-only spec
def run(rc):
    X,dg=idc.independent_drive_solve(spec,H,rcond=rc,max_drive_coherence=1.0,startup_test_level_cap_db=1e6,
                                     return_diagnostics=True,apply_ceiling=False); return X,dg
X,dg=run(1e-12)                                                           # no truncation: compare with exact algebra
# reproduce NID from Section 6 algebra: K = H^-1 S_c H applied to buzz drive diag(s)
def pw(X): return np.real(np.einsum('fii->f',X))/3
def dcoh(X): c=np.array([coh(x) for x in X]); return c[:,[0,0,1],[1,2,2]].mean(1)
Kbuzz=np.linalg.solve(H, T@H); Xbuzz=Kbuzz@Kbuzz.conj().transpose(0,2,1)
S=dg  # diagnostics
print("lines exact with independent drives:", S['n_exact'], "/", S['n_in_band'], "  median drives zeroed by nnls:", np.median(S['drives_zeroed']))
print("\n line | cond(H) | unit-buzz rescale: pwr, mean drive coh | NID: pwr, mean drive coh | NID achieved diag err (dB, max) | NID Syy coh 12/13/23")
for fr in [34,80,120,310,640,900,1150,1800]:
    k=np.argmin(abs(f-fr)); St=H[k]@X[k]@H[k].conj().T
    err=np.abs(10*np.log10(np.real(np.diag(St))/dt[k])).max(); c=coh(St)
    print(f"{f[k]:5.0f} | {np.linalg.cond(H[k]):7.0f} | {pw(Xbuzz)[k]:12.1f}  {dcoh(Xbuzz)[k]:5.2f}            | {pw(X)[k]:8.1f}  {dcoh(X)[k]:5.2f}      | {err:8.1e} | {c[0,1]:.2f} {c[0,2]:.2f} {c[1,2]:.2f}")
r=pw(X)/pw(Xbuzz)
print(f"\nband: NID power / unit-buzz-rescale power: median {np.median(r):.2f}, 5th pct {np.percentile(r,5):.2f}, 95th {np.percentile(r,95):.2f}")
print(f"band: mean drive coherence median: unit-buzz {np.median(dcoh(Xbuzz)):.2f}, NID {np.median(dcoh(X)):.2f}")
X2,_=run(-0.05)
St2=H@X2@H.conj().transpose(0,2,1); e2=np.abs(10*np.log10(np.real(np.einsum('fii->fi',St2))/dt))
print(f"with default rcond=-0.05: median max diag err {np.median(e2.max(1)):.2f} dB, worst {e2.max():.1f} dB; median power {np.median(pw(X2)):.1f} vs untruncated {np.median(pw(X)):.1f}")
