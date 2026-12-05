"""Section 14: why suppressing a mode stalls near -20 dB.

3 x 3 colocated modal model with 3 modes (square mode-shape matrix, so modal
coordinates eta = Phi^-1 Y are exact). At the mode-1 resonance the target is the
buzz response (unit independent drives) with mode 1 removed. The drive is computed
from an FRF estimate with errors and applied to the true plant. The residual is the
mode-1 modal amplitude relative to the unsuppressed (buzz) value.
"""
import numpy as np

rng = np.random.default_rng(7)
fn = np.array([100.0, 230.0, 410.0])
zeta = np.array([0.01, 0.02, 0.03])
Phi = rng.uniform(-1, 1, (3, 3))
Pinv = np.linalg.inv(Phi)


def frf(f, fn_=fn, keep=(0, 1, 2)):
    w, wn = 2 * np.pi * f, 2 * np.pi * fn_
    h = np.array([1 / (wn[r] ** 2 - w ** 2 + 2j * zeta[r] * wn[r] * w) if r in keep else 0 for r in range(3)])
    return Phi @ np.diag(h) @ Phi.T * (2 * np.pi * 100) ** 2


f0 = fn[0]
H = frf(f0)
H_no1 = frf(f0, keep=(1, 2))
S_target = H_no1 @ H_no1.conj().T            # buzz response without mode 1
eta_buzz = (Pinv @ H @ H.conj().T @ Pinv.conj().T)[0, 0].real


def residual(H_est):
    G = np.linalg.inv(H_est)
    Sxx = G @ S_target @ G.conj().T
    Syy = H @ Sxx @ H.conj().T
    eta = (Pinv @ Syy @ Pinv.conj().T)[0, 0].real
    return np.sqrt(eta / eta_buzz)           # amplitude ratio


def db(r):
    return 20 * np.log10(r)


print(f"cond(H) at {f0:.0f} Hz = {np.linalg.cond(H):.0f}; exact FRF residual = {residual(H):.1e}")
N = 2000
print("\nIndependent phase errors on every FRF entry (rms sigma):")
print(" sigma | median residual | median dB | residual / sigma(rad) | 90th pct dB")
for s in (0.5, 1, 2, 5, 10):
    r = np.array([residual(H * np.exp(1j * np.radians(s) * rng.normal(size=(3, 3)))) for _ in range(N)])
    print(f" {s:4.1f}deg | {np.median(r):14.3f} | {db(np.median(r)):8.1f} | {np.median(r) / np.radians(s):19.2f} | {db(np.percentile(r, 90)):6.1f}")

print("\nIndependent magnitude errors on every entry (rms, dB):")
for s in (0.1, 0.25, 0.5, 1.0):
    r = np.array([residual(H * 10 ** (s * rng.normal(size=(3, 3)) / 20)) for _ in range(N)])
    print(f" {s:4.2f} dB | median residual {np.median(r):.3f} ({db(np.median(r)):.1f} dB), residual / (sigma ln10/20) = {np.median(r) / (s * np.log(10) / 20):.2f}")

print("\nDrive-path (column) phase errors only, 5 deg rms:", end=" ")
r = np.array([residual(H @ np.diag(np.exp(1j * np.radians(5) * rng.normal(size=3)))) for _ in range(N)])
print(f"median {db(np.median(r)):.1f} dB")
print("Response-channel (row) phase errors only, 5 deg rms:", end=" ")
r = np.array([residual(np.diag(np.exp(1j * np.radians(5) * rng.normal(size=3))) @ H) for _ in range(N)])
print(f"median {db(np.median(r)):.1f} dB")
print("Common phase error 5 deg, all entries:", f"{residual(H * np.exp(1j * np.radians(5))):.1e}")
print("Common gain error +1 dB, all entries: ", f"{residual(H * 10 ** (1 / 20)):.1e}")

print("\nResonance-frequency error in the FRF model (mode 1 shifted by df):")
print("  df (Hz) | phase error at f0 (deg) | df/(zeta fn) (deg) | residual | dB")
for df in (0.02, 0.05, 0.1, 0.2, 0.5):
    He = frf(f0, fn_=fn + np.array([df, 0, 0]))
    h_true = 1 / ((2 * np.pi * fn[0]) ** 2 - (2 * np.pi * f0) ** 2 + 2j * zeta[0] * (2 * np.pi) ** 2 * fn[0] * f0)
    wn = 2 * np.pi * (fn[0] + df); w = 2 * np.pi * f0
    h_est = 1 / (wn ** 2 - w ** 2 + 2j * zeta[0] * wn * w)
    dphi = np.degrees(np.angle(h_est / h_true))
    r = residual(He)
    print(f"  {df:6.2f} | {dphi:22.1f} | {np.degrees(df / (zeta[0] * fn[0])):18.1f} | {r:8.3f} | {db(r):5.1f}")
