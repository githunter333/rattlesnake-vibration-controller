"""
transient_plate.py
==================
A time-domain softening plate for transient (shock) control studies on
Brandon Zwink's RC plate, cut to any set of controls.

Rattlesnake's state-space hardware re-sets each softening mode's frequency
after every 0.5 s read. A shock is over well inside one read, so on that
hardware the plant would be linear during every shot (at whatever the last
read left). On a real joint-dominated structure the modes move during the
event itself, and on Brandon's system they move in jumps. This plant keeps
the hardware's rule and states but updates it every `block` samples:

    ms  <-  ms + smoothing (mean of q^2 over the block - ms)
    w    =  w0 (1 - fraction Q(r^2 / (1 + r^2))),   r^2 = ms / ref^2

with q the mode's displacement state. Q is the identity (smooth) or, with
`steps` = n, floor(n x) / n: each mode's frequency then sits on one of n
discrete values and jumps between them as its level crosses thresholds,
the discontinuous, level-dependent FRF changes of Brandon's system. Between
updates each mode is integrated exactly (zero-order hold), and the states
carry over a jump, so a mode ringing down at one frequency continues at the
new one. Every shot starts at rest and unsoftened.

    plant = TransientPlate.from_npz(path, controls=idx, fs=16384, steps=4)
    y, w_hist = plant.run(u)        # u (12, N) lbf -> y (n_ctrl, N) g
"""
from __future__ import annotations

import numpy as np


class TransientPlate:
    def __init__(self, A, B, C, D, fs, soft=None, block: int = 128,
                 smoothing: float = 0.25, steps: int = 0):
        self.A, self.B, self.C, self.D = (np.asarray(x, float) for x in (A, B, C, D))
        n = self.A.shape[0]
        self.q = np.arange(0, n, 2)              # displacement states
        self.v = self.q + 1                       # velocity states
        if np.any(self.B[self.q] != 0):
            raise ValueError('expected forces on the velocity states only')
        self.fs = float(fs)
        self.w0 = np.sqrt(-self.A[self.v, self.q])
        self.zeta = -self.A[self.v, self.v] / (2 * self.w0)
        self.soft = soft                          # dict: idx (mode numbers), ref, fraction
        self.block = int(block)
        self.smoothing = float(smoothing)
        self.steps = int(steps)

    @classmethod
    def from_npz(cls, path, controls, fs: float = 16384.0, drive_rows: int = 12, **kw):
        d = dict(np.load(path))
        rows = drive_rows + np.asarray(controls)
        soft = None
        if 'softening_fraction' in d:
            q = np.ravel(d['softening_displacement_states']).astype(int)
            soft = dict(idx=q // 2,
                        ref=np.ravel(d['softening_reference_rms']).astype(float),
                        fraction=float(np.ravel(d['softening_fraction'])[0]))
        return cls(d['A'], d['B'], d['C'][rows], d['D'][rows], fs, soft, **kw)

    # -- exact zero-order-hold step of every mode at frequencies w ----------
    def _zoh(self, w):
        z, T = self.zeta, 1.0 / self.fs
        wd = w * np.sqrt(1 - z ** 2)
        e = np.exp(-z * w * T)
        c, s = np.cos(wd * T), np.sin(wd * T)
        a11 = e * (c + z * w / wd * s)
        a12 = e * s / wd
        a21 = -e * w ** 2 / wd * s
        a22 = e * (c - z * w / wd * s)
        # ZOH input on the velocity state: Bd = A^-1 (Ad - I) [0, 1]^T
        b1 = (1 - a11) / w ** 2
        b2 = a12
        return a11, a12, a21, a22, b1, b2

    def frequencies(self, r2):
        """Mode frequencies (rad/s) for the squared level ratios r2 of the
        softening modes."""
        w = self.w0.copy()
        if self.soft is None:
            return w
        x = r2 / (1 + r2)
        if self.steps:
            x = np.floor(x * self.steps) / self.steps
        w[self.soft['idx']] = self.w0[self.soft['idx']] * (1 - self.soft['fraction'] * x)
        return w

    def frf(self, f, w=None):
        """FRF (n_f, n_out, n_in) at mode frequencies w (default: at rest)."""
        w = self.w0 if w is None else w
        s = 2j * np.pi * np.asarray(f, float)[:, None]
        ratio = w / self.w0
        bv = self.B[self.v]                                    # (modes, in)
        den = s ** 2 + 2 * self.zeta * w * s + w ** 2          # (f, modes)
        Cq = self.C[:, self.q] * ratio ** 2
        Cv = self.C[:, self.v] * ratio
        G = (Cq[None] + Cv[None] * s[:, None, :]) / den[:, None, :]   # (f, out, modes)
        return G @ bv + self.D

    def run(self, u, return_states: bool = False):
        """Response (n_out, N) to the drive u (n_in, N), from rest. Returns
        (y, mode frequencies at each block (n_blocks, n_modes) in Hz)."""
        u = np.atleast_2d(np.asarray(u, float))
        N = u.shape[1]
        F = self.B[self.v] @ u                                  # modal forces (modes, N)
        nm = len(self.q)
        q = np.zeros(nm)
        v = np.zeros(nm)
        Q = np.empty((nm, N))
        V = np.empty((nm, N))
        ms = np.zeros(nm)
        w = self.w0.copy()
        y = np.empty((self.C.shape[0], N))
        hist = []
        for b0 in range(0, N, self.block):
            b1_ = min(b0 + self.block, N)
            a11, a12, a21, a22, g1, g2 = self._zoh(w)
            for n in range(b0, b1_):
                Q[:, n] = q
                V[:, n] = v
                fn = F[:, n]
                q, v = a11 * q + a12 * v + g1 * fn, a21 * q + a22 * v + g2 * fn
            ratio = w / self.w0
            y[:, b0:b1_] = ((self.C[:, self.q] * ratio ** 2) @ Q[:, b0:b1_]
                            + (self.C[:, self.v] * ratio) @ V[:, b0:b1_])
            hist.append(w.copy())
            if self.soft is not None:
                blk = np.mean(Q[:, b0:b1_] ** 2, axis=1)
                ms = ms + self.smoothing * (blk - ms)
                i = self.soft['idx']
                r2 = ms[i] / self.soft['ref'] ** 2
                w = self.frequencies(r2)
        y += self.D @ u
        hist = np.array(hist) / (2 * np.pi)
        if return_states:
            return y, hist, Q
        return y, hist


class CubicModalPlate(TransientPlate):
    """The plate with a smooth, instantaneous nonlinearity on chosen modes
    (the form of examples/sixdrive12resp/code/build_nonlinear_frf_system.py,
    bounded so it cannot escape), integrated sample by sample:

        q'' + 2 z w q' + w^2 q (1 - fraction r^2 / (1 + r^2)) + c2 q' |q'| = f,
        r = q / q_t

    a bounded cubic softening (w^2 q - (w^2 fraction / q_t^2) q^3 at small
    q, stiffness never below (1 - fraction) w^2) and quadratic damping. It
    makes harmonics and amplitude-dependent frequency and decay, with no
    jumps. q_t and c2 are set per mode by calibrate(): at the mode's peak
    displacement in a calibration run, the stiffness drop is `fraction`/2
    and the added damping ratio (describing function, 4 c2 A / (3 pi)) is
    zeta_add.

        plant = CubicModalPlate.from_npz(path, controls=idx, fs=16384)
        plant.calibrate(u_0dB, modes=in_band)
        y, _ = plant.run(u)
    """

    def __init__(self, *a, fraction: float = 0.16, zeta_add: float = 0.01,
                 oversample: int = 2, **kw):
        kw.pop('steps', None)
        super().__init__(*a, **kw)
        self.soft = None
        self.fraction = float(fraction)
        self.zeta_add = float(zeta_add)
        self.oversample = int(oversample)
        nm = len(self.q)
        self.qt = np.full(nm, np.inf)
        self.c2 = np.zeros(nm)
        # acceleration output per unit modal force (C_q = -w^2 x shape)
        self.phi_acc = self.C[:, self.q] / (-self.w0 ** 2)

    def calibrate(self, u, modes):
        """Set q_t and c2 of `modes` (indices) from their peak displacement
        under u, run linear."""
        _, _, Q = TransientPlate.run(self, u, return_states=True)
        A = np.max(np.abs(Q), axis=1)
        self.qt = np.full(len(self.q), np.inf)
        self.c2 = np.zeros(len(self.q))
        # r^2 / (1 + r^2) = 1/2 at the peak: q_t = A
        self.qt[modes] = A[modes]
        self.c2[modes] = 3 * np.pi * self.zeta_add / (4 * A[modes])
        return A

    def run(self, u, return_states: bool = False):
        u = np.atleast_2d(np.asarray(u, float))
        N = u.shape[1]
        os_ = self.oversample
        T = 1.0 / (self.fs * os_)
        z, w = self.zeta, self.w0
        wd = w * np.sqrt(1 - z ** 2)
        e = np.exp(-z * w * T)
        c, s = np.cos(wd * T), np.sin(wd * T)
        a11, a12 = e * (c + z * w / wd * s), e * s / wd
        a21, a22 = -e * w ** 2 / wd * s, e * (c - z * w / wd * s)
        g1, g2 = (1 - a11) / w ** 2, a12
        F = self.B[self.v] @ u
        nm = len(self.q)
        q = np.zeros(nm)
        v = np.zeros(nm)
        Q = np.empty((nm, N))
        V = np.empty((nm, N))
        FN = np.empty((nm, N))
        k = w ** 2 * self.fraction
        inv_qt2 = 1 / self.qt ** 2
        c2 = self.c2
        for n in range(N):
            fn = F[:, n]
            Q[:, n] = q
            V[:, n] = v
            for _ in range(os_):
                r2 = q * q * inv_qt2
                fnl = k * q * r2 / (1 + r2) - c2 * v * np.abs(v)
                ft = fn + fnl
                q, v = a11 * q + a12 * v + g1 * ft, a21 * q + a22 * v + g2 * ft
            r2 = Q[:, n] ** 2 * inv_qt2
            FN[:, n] = k * Q[:, n] * r2 / (1 + r2) - c2 * V[:, n] * np.abs(V[:, n])
        y = self.C[:, self.q] @ Q + self.C[:, self.v] @ V + self.D @ u + self.phi_acc @ FN
        if return_states:
            return y, None, Q
        return y, None
