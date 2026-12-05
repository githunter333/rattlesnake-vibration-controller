"""Section 14 follow-up: drive-path (column) errors versus other FRF error types, over many mode-shape draws."""
import numpy as np

def setup(seed):
    rng = np.random.default_rng(seed)
    fn = np.array([100.0, 230.0, 410.0]); zeta = np.array([0.01, 0.02, 0.03])
    Phi = rng.uniform(-1, 1, (3, 3))
    def frf(f, keep=(0, 1, 2)):
        w, wn = 2 * np.pi * f, 2 * np.pi * fn
        h = [1 / (wn[r] ** 2 - w ** 2 + 2j * zeta[r] * wn[r] * w) if r in keep else 0 for r in range(3)]
        return Phi @ np.diag(h) @ Phi.T
    H = frf(fn[0]); Hn = frf(fn[0], keep=(1, 2))
    return H, Hn @ Hn.conj().T, np.linalg.inv(Phi)

def residual(H, St, Pinv, Hest):
    G = np.linalg.inv(Hest); Sxx = G @ St @ G.conj().T
    eta = (Pinv @ H @ Sxx @ H.conj().T @ Pinv.conj().T)[0, 0].real
    eta0 = (Pinv @ H @ H.conj().T @ Pinv.conj().T)[0, 0].real
    return np.sqrt(max(eta, 0) / eta0)

rng = np.random.default_rng(11)
seeds = range(40); trials = 200
def run(kind, s):
    out = []
    for sd in seeds:
        H, St, Pinv = setup(sd)
        for _ in range(trials):
            if kind == 'col_phase': E = np.ones((3, 1)) * np.exp(1j * np.radians(s) * rng.normal(size=(1, 3)))
            elif kind == 'col_gain': E = np.ones((3, 1)) * 10 ** (s * rng.normal(size=(1, 3)) / 20)
            elif kind == 'entry_phase': E = np.exp(1j * np.radians(s) * rng.normal(size=(3, 3)))
            elif kind == 'row_phase': E = np.exp(1j * np.radians(s) * rng.normal(size=(3, 1))) * np.ones((1, 3))
            out.append(residual(H, St, Pinv, H * E))
    return np.array(out)

print("kind        | sigma | median residual | median dB | 90th pct dB | median residual / sigma")
for kind, sig, unit in [('col_phase', (1, 2, 5, 10, 20), 'deg'), ('col_gain', (0.25, 0.5, 1, 2), 'dB'),
                        ('entry_phase', (1, 5, 10), 'deg'), ('row_phase', (5,), 'deg')]:
    for s in sig:
        r = run(kind, s)
        srad = np.radians(s) if unit == 'deg' else s * np.log(10) / 20
        print(f"{kind:11s} | {s:4g}{unit:3s} | {np.median(r):15.4f} | {20*np.log10(np.median(r)):9.1f} | {20*np.log10(np.percentile(r,90)):11.1f} | {np.median(r)/srad:6.2f}")
