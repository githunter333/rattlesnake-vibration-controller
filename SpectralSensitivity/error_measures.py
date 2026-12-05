"""Compare error measures for fitting diagonal PSDs (Section 13, point 5).

1. Cost of a single channel at achieved/target ratio r under each measure.
2. One drive, two controls, H = [1; 1] (both responses equal), targets 20 dB apart:
   which channel each measure sacrifices.
"""
import numpy as np
from scipy.optimize import minimize_scalar

print("ratio r   dB      linear rel (r-1)^2   dB-type (ln r)^2   over/under ratio (linear)")
for db in [-10, -3, -1, 1, 3, 10]:
    r = 10**(db/10)
    print(f"{r:7.3f} {db:+5.0f}   {(r-1)**2:12.3f}        {np.log(r)**2:10.3f}")
for db in [1, 3, 10]:
    r_over, r_under = 10**(db/10), 10**(-db/10)
    print(f"  +/-{db} dB: linear relative penalizes over-test {(r_over-1)**2/(r_under-1)**2:.1f} x more than under-test")

d = np.array([1.0, 0.01])              # targets 20 dB apart; a single drive s gives a = (s, s)
fits = {
    "absolute linear  sum (a-d)^2":     lambda s: np.sum((s - d)**2),
    "linear relative  sum ((a-d)/d)^2": lambda s: np.sum(((s - d)/d)**2),
    "dB               sum (ln a/d)^2":  lambda s: np.sum(np.log(s/d)**2),
    "minimax dB       max |ln a/d|":    lambda s: np.max(np.abs(np.log(s/d))),
}
print("\nOne drive, two controls, targets 1 and 0.01 (20 dB apart):")
for name, f in fits.items():
    r = minimize_scalar(lambda ls: f(10**ls), bounds=(-4, 1), method="bounded", options={"xatol": 1e-10})
    s = 10**r.x
    err = 10*np.log10(s/d)
    print(f"  {name:34s} drive {s:.4f}: channel 1 {err[0]:+6.1f} dB, channel 2 {err[1]:+6.1f} dB")
