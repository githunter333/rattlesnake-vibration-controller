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
