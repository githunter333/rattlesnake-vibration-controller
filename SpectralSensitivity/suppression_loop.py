"""Section 14: does closed-loop correction remove the drive-path residual? 5 deg rms column phase error."""
import numpy as np
exec(open('suppression_columns.py').read().split('rng = np.random.default_rng(11)')[0])
rng = np.random.default_rng(5)

def loop(H, St, Pinv, Hest, mode, iters=40, a=0.5):
    G = np.linalg.inv(Hest); Sref = St.copy(); out = []
    eta0 = (Pinv @ H @ H.conj().T @ Pinv.conj().T)[0, 0].real
    for _ in range(iters):
        Sxx = G @ Sref @ G.conj().T; Syy = H @ Sxx @ H.conj().T
        out.append(np.sqrt(max((Pinv @ Syy @ Pinv.conj().T)[0, 0].real, 0) / eta0))
        if mode == 'full':      # correct the whole response matrix
            Sref = Sref + a * (St - Syy)
            w_, V_ = np.linalg.eigh((Sref + Sref.conj().T) / 2)      # keep Sref PSD (realizable drive)
            Sref = V_ @ np.diag(np.clip(w_, 0, None)) @ V_.conj().T
        else:                   # correct the diagonal levels only (scale rows/cols of Sref)
            g = (np.real(np.diag(St)) / np.real(np.diag(Syy))) ** (a / 2)
            Sref = np.diag(g) @ Sref @ np.diag(g)
    return np.array(out)

res = {'full': [], 'diag': []}
for sd in range(40):
    H, St, Pinv = setup(sd)
    for _ in range(25):
        E = np.ones((3, 1)) * np.exp(1j * np.radians(5) * rng.normal(size=(1, 3)))
        for m in res: res[m].append(loop(H, St, Pinv, H * E, m))
for m, v in res.items():
    v = np.array(v); med = np.median(v, axis=0)
    print(m, "median residual dB at iterations 1,5,10,20,40:", np.round(20*np.log10(np.maximum(med[[0,4,9,19,39]],1e-12)), 1))
