import numpy as np, importlib.util, warnings; warnings.filterwarnings('ignore')
exec(open('rescale.py').read().split("ratio =")[0])
p='/Users/nhunterjr/Code/python/rattlesnake-vibration-controller/control_laws/independent_drive_control.py'
sp=importlib.util.spec_from_file_location('idc',p); idc=importlib.util.module_from_spec(sp); sp.loader.exec_module(idc)
ratio=np.array([.5,.5,.5])/np.array([.1,1,.3])
Sb=H@H.conj().transpose(0,2,1); dt=ratio*np.real(np.einsum('fii->fi',Sb))
spec=np.zeros_like(Sb); spec[:,[0,1,2],[0,1,2]]=dt
nid=lambda Hm: idc.independent_drive_solve(spec,Hm,rcond=1e-12,startup_test_level_cap_db=1e6,apply_ceiling=False)
X=nid(H); rng2=np.random.default_rng(5)
Phi=np.exp(1j*rng2.uniform(-np.pi,np.pi,(len(f),3)))     # response-channel phase errors, per line
Xr=nid(Phi[:,:,None]*H)
print(f"row phase error:   max |X' - X| / max|X| = {np.abs(Xr-X).max()/np.abs(X).max():.1e}")

# Proper test: drive solved from an ERRONEOUS FRF estimate, applied to the TRUE plant H.
def true_err_db(Xe):
    Y=np.real(np.einsum('fii->fi',H@Xe@H.conj().transpose(0,2,1))); return np.abs(10*np.log10(Y/dt))
print(f"\nrow phase error (any size): max diag error on true plant {true_err_db(Xr).max():.1e} dB")
for deg in [1,5]:
    Pc=np.exp(1j*np.deg2rad(deg)*rng2.choice([-1,1],(len(f),3)))
    e=true_err_db(nid(H*Pc[:,None,:]))
    print(f"drive-column phase error +/-{deg} deg: diag error median {np.median(e.max(1)):.3f} dB, 95th {np.percentile(e.max(1),95):.2f} dB, max {e.max():.1f} dB")
for g in [0.05]:
    Gc=1+g*rng2.choice([-1,1],(len(f),3))
    e=true_err_db(nid(H*Gc[:,None,:]))
    print(f"drive-column gain error +/-{g:.0%}: diag error median {np.median(e.max(1)):.3f} dB, 95th {np.percentile(e.max(1),95):.2f} dB, max {e.max():.1f} dB")
