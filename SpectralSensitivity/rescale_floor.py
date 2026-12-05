"""Section 6: drive power floor for the buzz rescale, sum(t_i^2), and how conditioning adds to it.

Scale factors for buzz diagonals (0.1, 1, 0.3) -> (0.5, 0.5, 0.5), unit buzz drive.
K = H^-1 T H, drive power = tr(K K^H) / N.
"""
import numpy as np

rng = np.random.default_rng(3)
t = np.sqrt(np.array([5, 0.5, 0.5 / 0.3]))
T = np.diag(t)
print("floor per drive", (t ** 2).sum() / 3)


def cost(H):
    K = np.linalg.solve(H, T @ H)
    return np.trace(K @ K.conj().T).real / 3, np.linalg.svd(K)[1]


def unitary():
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    return Q


Hd = np.diag(np.sqrt([0.1, 1, 0.3]))
print("diagonal H", round(np.linalg.cond(Hd), 2), cost(Hd))
print("unitary H", cost(unitary()))
for c in (3, 10, 30, 100):
    H = unitary() @ np.diag([1, np.sqrt(1 / c), 1 / c]) @ unitary().conj().T
    print("cond", round(np.linalg.cond(H)), cost(H))
