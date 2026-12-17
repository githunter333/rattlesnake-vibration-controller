"""
cva_sim.py
==========
Simulated test records with known answers.

A six-mass chain (ground - m1 - m2 - ... - m6), random force on mass 1,
acceleration responses at all six masses. The spring between masses 4 and 5
can be made softer in tension than in compression, and that softness can be
made to grow along the record.

These records exist so an estimator can be scored against the truth: the
modal frequencies and shapes of the compression state, the tension state,
and the blend of the two that a time-averaged fit should report.

    rec = simulate_chain(duration=10.0, softness=0.10)
    rec.time, rec.inputd, rec.datout, rec.fs
    rec.f_comp, rec.f_tens          # the two linear states, Hz
    rec.effective(t)                # blended reference at time t
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Union

import numpy as np
from scipy.linalg import eigh, expm

N_DOF = 6
JOINT = (3, 4)          # zero-based masses either side of the joint (4 and 5)


def chain_matrices(softness: float = 0.0, f_scale: float = 415.0):
    """Stiffness matrix of the chain with the joint softened by `softness`.

    f_scale sets the spring rate through k = (2 pi f_scale)^2 for unit
    masses; 415 Hz puts the six modes between 100 and 806 Hz.
    """
    k0 = (2 * np.pi * f_scale) ** 2
    ks = np.full(N_DOF, k0)             # ks[i] joins mass i-1 (or ground) to i
    ks[JOINT[1]] *= (1.0 - softness)
    K = np.zeros((N_DOF, N_DOF))
    for i in range(N_DOF):
        K[i, i] += ks[i]
        if i > 0:
            K[i - 1, i - 1] += ks[i]
            K[i, i - 1] -= ks[i]
            K[i - 1, i] -= ks[i]
    return K


def modes_of(K: np.ndarray):
    """Undamped natural frequencies (Hz) and mode shapes for unit masses."""
    w2, V = eigh(K)
    return np.sqrt(w2) / (2 * np.pi), V


@dataclass
class SimRecord:
    time:    np.ndarray
    inputd:  np.ndarray         # (N, 1) force on mass 1
    datout:  np.ndarray         # (N, 6) accelerations
    fs:      float
    tension: np.ndarray         # (N,) bool, joint in tension at each sample
    softness_of_t: Callable[[float], float] = field(repr=False, default=None)
    f_comp:  np.ndarray = None  # compression-state frequencies, Hz
    zeta:    np.ndarray = None  # compression-state damping ratios

    def state_modes(self, t: float, tension: bool):
        """Frequencies and shapes of one linear state at time t."""
        s = self.softness_of_t(t) if tension else 0.0
        return modes_of(chain_matrices(s))

    def effective(self, t: float):
        """Reference for a time-averaged fit: the chain with the joint at the
        mean of its two stiffnesses. An approximation, good to a fraction of
        the tension/compression split."""
        return modes_of(chain_matrices(0.5 * self.softness_of_t(t)))

    @property
    def f_tens(self):
        return self.state_modes(self.time[-1], True)[0]


def simulate_chain(duration: float = 10.0, fs: float = 2500.0,
                   softness: Union[float, Callable[[float], float]] = 0.0,
                   noise: float = 0.0, zeta_ref: float = 0.01,
                   f_ref: float = 300.0, substeps: int = 20,
                   seed: int = 0, n_levels: int = 26,
                   force=None) -> SimRecord:
    """
    Simulate the chain under a random force held constant over each sample.

    softness : fraction by which the joint is softer in tension. A number,
               or a function of time in seconds for a joint that changes
               along the record (evaluated on n_levels stepped values).
    noise    : measurement noise added to each response, as a fraction of
               that channel's rms.
    zeta_ref, f_ref : stiffness-proportional damping giving zeta_ref at
               f_ref Hz, so damping rises in proportion to frequency.

    force    : the force to apply, one value per sample (held over the
               sample), in place of the random force from `seed`. The
               duration is then its length.

    Each sample is advanced in `substeps` exact linear steps, with the joint
    state re-read at every substep.
    """
    soft_fn = softness if callable(softness) else (lambda t, s=softness: s)
    if force is not None:
        force = np.asarray(force, float).ravel()
        duration = len(force) / fs
    N = int(round(duration * fs))
    h = 1.0 / fs / substeps
    beta = 2.0 * zeta_ref / (2 * np.pi * f_ref)
    b = np.zeros(N_DOF)
    b[0] = 1.0

    def discrete(soft):
        K = chain_matrices(soft)
        A = np.zeros((2 * N_DOF + 1, 2 * N_DOF + 1))
        A[:N_DOF, N_DOF:2 * N_DOF] = np.eye(N_DOF)
        A[N_DOF:2 * N_DOF, :N_DOF] = -K
        A[N_DOF:2 * N_DOF, N_DOF:2 * N_DOF] = -beta * K
        A[N_DOF:2 * N_DOF, -1] = b
        E = expm(A * h)                       # exact step for held input
        return E[:2 * N_DOF, :2 * N_DOF], E[:2 * N_DOF, -1], K

    t_all = np.arange(N) / fs
    soft_all = np.array([soft_fn(t) for t in t_all])
    lo, hi = float(soft_all.min()), float(soft_all.max())
    levels = np.array([lo]) if hi == lo else np.linspace(lo, hi, n_levels)
    level_of = np.abs(soft_all[:, None] - levels[None, :]).argmin(axis=1)
    comp = discrete(0.0)
    tens = [discrete(s) for s in levels]

    rng = np.random.default_rng(seed)
    u = rng.standard_normal(N) if force is None else force.copy()
    x = np.zeros(2 * N_DOF)
    acc = np.zeros((N, N_DOF))
    tension = np.zeros(N, dtype=bool)
    ja, jb = JOINT
    for i in range(N):
        Ad_t, Bd_t, K_t = tens[level_of[i]]
        in_t = x[jb] - x[ja] > 0
        tension[i] = in_t
        K = K_t if in_t else comp[2]
        acc[i] = b * u[i] - K @ x[:N_DOF] - beta * (K @ x[N_DOF:])
        for _ in range(substeps):
            if x[jb] - x[ja] > 0:
                x = Ad_t @ x + Bd_t * u[i]
            else:
                x = comp[0] @ x + comp[1] * u[i]

    if noise:
        acc = acc + noise * acc.std(axis=0) * rng.standard_normal(acc.shape)

    f_comp, _ = modes_of(chain_matrices(0.0))
    return SimRecord(time=t_all, inputd=u[:, None], datout=acc, fs=fs,
                     tension=tension, softness_of_t=soft_fn,
                     f_comp=f_comp, zeta=zeta_ref * f_comp / f_ref)


# ---------------------------------------------------------------------------
# A Duffing oscillator under a measured random force
# ---------------------------------------------------------------------------
@dataclass
class DuffingRecord:
    time:    np.ndarray
    inputd:  np.ndarray         # (N, 1) the force, as measured
    datout:  np.ndarray         # (N, 1) displacement, as measured
    fs:      float
    accel:   np.ndarray         # (N, 1) acceleration, as measured
    lyap:    float              # true conditional Lyapunov exponent, 1/s
    params:  dict = field(default_factory=dict)


def duffing_force(duration: float, fs: float, sigma: float,
                  band: float = None, gamma: float = 0.0,
                  omega: float = 1.0, seed: int = 0) -> np.ndarray:
    """Random force of rms `sigma` (low-passed below `band` Hz when given,
    otherwise white at the sample rate), plus gamma cos(omega t)."""
    from scipy.signal import butter, sosfiltfilt
    N = int(round(duration * fs))
    w = np.random.default_rng(seed).standard_normal(N)
    if band:
        w = sosfiltfilt(butter(4, band, fs=fs, output='sos'), w)
        w /= w.std()
    return sigma * w + gamma * np.cos(omega * np.arange(N) / fs)


def simulate_duffing(duration: float = 2000.0, fs: float = 20.0,
                     alpha: float = -1.0, beta: float = 1.0,
                     delta: float = 0.1, sigma: float = 1.0,
                     band: float = 1.0, gamma: float = 0.0,
                     omega: float = 1.0, x0=(0.1, 0.0), noise: float = 0.0,
                     force=None, seed: int = 0, noise_seed: int = None,
                     substeps: int = 4, skip: float = 0.1) -> DuffingRecord:
    """
    x'' + delta x' + alpha x + beta x^3 = u(t), with u a measured random force.

    alpha = -1, beta = 1 is the double well; alpha = 1, beta = 1 a hardening
    spring. The force is `force` if given, else duffing_force(...) with
    `seed`. It is interpolated linearly between samples and each sample is
    advanced in `substeps` Runge-Kutta steps.

    lyap is the true conditional Lyapunov exponent: the growth rate of a
    small difference in the initial state under the same force, from the
    variational equation along the whole run (less the first `skip` of it).

    noise adds measurement noise, as a fraction of each signal's rms, to
    the recorded force, displacement and acceleration (seeded by
    noise_seed, default seed + 1). The first `skip` of the run is dropped
    from the record.

    The same force with a slightly different x0 is a repeated run of a test
    with the same drive signal (see cva_chaos.replica_consistency).
    """
    import math
    u = (np.asarray(force, float).ravel() if force is not None else
         duffing_force(duration, fs, sigma, band, gamma, omega, seed))
    N = len(u)
    h = 1.0 / fs / substeps
    x, v = float(x0[0]), float(x0[1])
    a, b = 1.0, 0.0                       # tangent vector
    n0 = int(skip * N)
    log_sum = 0.0
    xs = np.empty(N)
    acc = np.empty(N)

    def f(x, v, p, q, F):
        k = alpha + 3.0 * beta * x * x
        return v, F - delta * v - alpha * x - beta * x ** 3, q, -k * p - delta * q

    for i in range(N):
        xs[i] = x
        acc[i] = u[i] - delta * v - alpha * x - beta * x ** 3
        if i == N - 1:
            break
        u0, du = u[i], (u[i + 1] - u[i]) / substeps
        for s in range(substeps):
            F0, Fm, F1 = u0 + du * s, u0 + du * (s + 0.5), u0 + du * (s + 1)
            k1 = f(x, v, a, b, F0)
            k2 = f(x + h / 2 * k1[0], v + h / 2 * k1[1],
                   a + h / 2 * k1[2], b + h / 2 * k1[3], Fm)
            k3 = f(x + h / 2 * k2[0], v + h / 2 * k2[1],
                   a + h / 2 * k2[2], b + h / 2 * k2[3], Fm)
            k4 = f(x + h * k3[0], v + h * k3[1],
                   a + h * k3[2], b + h * k3[3], F1)
            x += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            v += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            a += h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
            b += h / 6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        n = math.hypot(a, b)
        if i >= n0:
            log_sum += math.log(n)
        a, b = a / n, b / n
    lyap = log_sum / ((N - 1 - n0) / fs)

    u_m, x_m, a_m = u[n0:].copy(), xs[n0:], acc[n0:]
    if noise:
        rng = np.random.default_rng(seed + 1 if noise_seed is None
                                    else noise_seed)
        u_m = u_m + noise * u_m.std() * rng.standard_normal(len(u_m))
        x_m = x_m + noise * x_m.std() * rng.standard_normal(len(x_m))
        a_m = a_m + noise * a_m.std() * rng.standard_normal(len(a_m))
    t = np.arange(len(u_m)) / fs
    return DuffingRecord(time=t, inputd=u_m[:, None], datout=x_m[:, None],
                         fs=fs, accel=a_m[:, None], lyap=float(lyap),
                         params=dict(alpha=alpha, beta=beta, delta=delta,
                                     sigma=sigma, band=band, gamma=gamma,
                                     omega=omega, noise=noise))


# ---------------------------------------------------------------------------
# A four-mass chain with two drives and a hardening joint (MIMO, nonlinear)
# ---------------------------------------------------------------------------
@dataclass
class MimoChain:
    """x'' M + C x' + K x + beta (x[jb] - x[ja])^3 at the joint = B u.

    Four unit masses in a line, fixed to ground at both ends by springs
    of the same stiffness. Force on mass 1 and mass 4 (two drives),
    accelerations at all four masses (four controls): more controls than
    drives, as on most multi-shaker tests. The spring between masses 2
    and 3 hardens: beta = 0 is the linear chain.

    f_top   : the highest mode, Hz (the four modes are spread 3.1 : 1)
    zeta    : damping ratio, the same at the lowest and highest mode
              (Rayleigh damping, a little less in between)
    """
    fs: float = 64.0
    f_top: float = 12.0
    zeta: float = 0.03
    beta: float = 0.0
    drives: tuple = (0, 3)
    joint: tuple = (1, 2)
    substeps: int = 8

    def matrices(self):
        n = 4
        k = (2 * np.pi * self.f_top / (2 * np.sin(4 * np.pi / 10))) ** 2
        K = k * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
        w = np.sqrt(np.linalg.eigvalsh(K))
        w1, w4 = w[0], w[-1]
        b = 2 * self.zeta / (w1 + w4)
        a = b * w1 * w4
        C = a * np.eye(n) + b * K
        B = np.zeros((n, len(self.drives)))
        for j, d in enumerate(self.drives):
            B[d, j] = 1.0
        return K, C, B

    def modes(self):
        K, _, _ = self.matrices()
        return np.sqrt(np.linalg.eigvalsh(K)) / (2 * np.pi)

    def run(self, u, noise: float = 0.0, seed: int = 0):
        """Accelerations (N, 4) for drives u (N, 2), starting at rest.
        Each sample is advanced in `substeps` exact linear steps with the
        drive interpolated linearly and the joint force held over each
        substep. noise adds measurement noise to the accelerations, as a
        fraction of each channel's rms."""
        u = np.asarray(u, float).reshape(len(u), -1)
        N, n = len(u), 4
        K, C, B = self.matrices()
        A = np.zeros((2 * n, 2 * n))
        A[:n, n:] = np.eye(n)
        A[n:, :n] = -K
        A[n:, n:] = -C
        h = 1.0 / self.fs / self.substeps
        # exact step for a force held over the substep
        Aa = np.zeros((2 * n + n, 2 * n + n))
        Aa[:2 * n, :2 * n] = A
        Aa[n:2 * n, 2 * n:] = np.eye(n)
        E = expm(Aa * h)
        Ad, Bd = E[:2 * n, :2 * n], E[:2 * n, 2 * n:]
        ja, jb = self.joint
        s = np.zeros(2 * n)
        acc = np.empty((N, n))
        un = np.vstack([u, u[-1:]])
        fr = np.arange(self.substeps + 1)[:-1] / self.substeps
        for i in range(N):
            d = s[jb] - s[ja]
            fj = self.beta * d ** 3
            fnl = np.zeros(n)
            fnl[ja], fnl[jb] = fj, -fj
            acc[i] = B @ u[i] - K @ s[:n] - C @ s[n:] + fnl
            for r in fr:
                F = B @ (un[i] + r * (un[i + 1] - un[i]))
                d = s[jb] - s[ja]
                fj = self.beta * d ** 3
                F[ja] += fj
                F[jb] -= fj
                s = Ad @ s + Bd @ F
        if noise:
            rng = np.random.default_rng(seed)
            acc = acc + noise * acc.std(0) * rng.standard_normal(acc.shape)
        return acc

    def joint_share(self, u):
        """rms of the joint's cubic force over rms of its linear spring
        force, for drives u: how nonlinear the run is."""
        b0 = self.beta
        K, _, _ = self.matrices()
        k = -K[0, 1]
        # displacement from the linear run is close enough for a measure
        self.beta = 0.0
        x = self._disp(u)
        self.beta = b0
        d = x[:, self.joint[1]] - x[:, self.joint[0]]
        return float(np.std(b0 * d ** 3) / np.std(k * d))

    def _disp(self, u):
        u = np.asarray(u, float).reshape(len(u), -1)
        K, C, B = self.matrices()
        n = 4
        A = np.zeros((2 * n, 2 * n))
        A[:n, n:] = np.eye(n)
        A[n:, :n] = -K
        A[n:, n:] = -C
        Aa = np.zeros((3 * n, 3 * n))
        Aa[:2 * n, :2 * n] = A
        Aa[n:2 * n, 2 * n:] = np.eye(n)
        E = expm(Aa / self.fs)
        s = np.zeros(2 * n)
        out = np.empty((len(u), n))
        for i in range(len(u)):
            out[i] = s[:n]
            s = E[:2 * n, :2 * n] @ s + E[:2 * n, 2 * n:] @ (B @ u[i])
        return out
