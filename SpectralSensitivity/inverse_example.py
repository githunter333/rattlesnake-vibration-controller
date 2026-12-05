"""Section 3 worked example: inverse sensitivities and sum rules for a 2x2 plant.

Ill-conditioned H (cond 99) versus well-conditioned H (cond 1.9), target Syy = I.
Prints relative log-magnitude and phase sensitivities of Sxx(j,j), their sums
(-2 and 0), and exact versus first-order effects of phase and magnitude errors.
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def drive(H, S):
    G = np.linalg.inv(H)
    return G @ S @ G.conj().T


def analyze(H, S, label):
    G = np.linalg.inv(H)
    X = drive(H, S)
    print(f"\n== {label}: cond={np.linalg.cond(H):.1f}, singular values={np.linalg.svd(H)[1]}")
    print("Sxx diagonal:", X.diagonal().real)
    j = 0
    c = np.array([[G[j, p] * X[q, j] for q in range(2)] for p in range(2)])
    lm = -2 * np.real(c * H) / X[j, j].real
    ph = 2 * np.imag(c * H) / X[j, j].real
    print("relative log-magnitude sensitivity of Sxx(1,1):\n", lm, " sum =", round(lm.sum(), 6))
    print("relative phase sensitivity per rad:\n", ph, " sum =", round(ph.sum(), 6))
    for deg in (0.1, 1.0):
        for p, q in ((0, 0), (0, 1)):
            He = H.copy()
            He[p, q] *= np.exp(1j * np.radians(deg))
            exact = 10 * np.log10(drive(He, S)[j, j].real / X[j, j].real)
            first = 10 * np.log10(max(1 + ph[p, q] * np.radians(deg), 1e-12))
            print(f"  {deg}deg on H{p+1}{q+1}: exact {exact:+.2f} dB, first-order {first:+.2f} dB")
    for p, q in ((0, 0), (0, 1)):
        He = H.copy()
        He[p, q] *= 1.01
        print(f"  +1% on H{p+1}{q+1}: {drive(He, S)[j, j].real / X[j, j].real - 1:+.3f}")
    print(f"  +1% on all: {drive(1.01 * H, S)[j, j].real / X[j, j].real - 1:+.4f}")
    print(f"  1deg on all: {drive(H * np.exp(1j * np.radians(1)), S)[j, j].real / X[j, j].real - 1:+.2e}")


S = np.eye(2)
analyze(np.array([[1, 0.98 * np.exp(1j * np.radians(2))], [1, 1]]), S, "ill-conditioned")
analyze(np.array([[1, 0.3 * np.exp(1j * np.radians(2))], [0.3, 1]]), S, "well-conditioned")
