"""
spectral_plate.py
=================
A fast frequency-domain stand-in for Rattlesnake's softening state-space
hardware (state_space_virtual_hardware.py), for closed-loop studies of
random control on large plants such as Brandon Zwink's RC plate.

The hardware integrates a modal state space whose softening modes drop in
frequency with their running RMS modal displacement,

    w = w0 (1 - fraction r^2 / (1 + r^2)),   r = rms / reference_rms,

and is piecewise linear in time (no harmonics). At a steady random drive the
frequencies settle where the drive's own response sets them, so the steady
response CPSD is H(w) Suu H(w)^H with w the fixed point of that rule. This
class finds that fixed point from the drive CPSD directly, which takes a
fraction of a second for thousands of lines instead of integrating the
model in real time. Response noise (if the plant has it) is added as white
ASD; finite averaging can be imitated with `averages`.

    plate = SpectralPlate.from_npz(path, controls=idx, f=lines)
    Syy, H, w = plate.respond(Suu)        # Suu physical, (n_f, 12, 12)
"""
from __future__ import annotations

import numpy as np


class SpectralPlate:
    def __init__(self, A, B, C, D, f, soft=None, noise_rms=None):
        self.A, self.B, self.C, self.D = (np.asarray(x, float) for x in (A, B, C, D))
        self.f = np.asarray(f, float)
        self.df = float(np.median(np.diff(self.f)))
        n = self.A.shape[0]
        # 2 x 2 modal blocks: (i, i + 1) for i even
        off = self.A.copy()
        for i in range(0, n, 2):
            off[i:i + 2, i:i + 2] = 0
        if np.any(off != 0):
            raise ValueError('A is not block diagonal in 2 x 2 modal blocks')
        self.soft = soft
        self.noise_rms = noise_rms
        self.w = None if soft is None else soft['omega0'].copy()
        self.ms = None                    # running modal mean squares (reads)

    @classmethod
    def from_npz(cls, path, controls, f, drive_rows: int = 12):
        d = dict(np.load(path))
        rows = drive_rows + np.asarray(controls)
        soft = None
        if 'softening_fraction' in d:
            q = np.ravel(d['softening_displacement_states']).astype(int)
            v = np.ravel(d['softening_velocity_states']).astype(int)
            w0 = np.sqrt(-d['A'][v, q])
            soft = dict(q=q, v=v, omega0=w0, zeta=-d['A'][v, v] / (2 * w0),
                        ref=np.ravel(d['softening_reference_rms']).astype(float),
                        fraction=float(np.ravel(d['softening_fraction'])[0]))
        noise = (float(np.ravel(d['response_noise_rms'])[0])
                 if 'response_noise_rms' in d else None)
        return cls(d['A'], d['B'], d['C'][rows], d['D'][rows], f, soft, noise)

    # -- the model at given softening-mode frequencies -----------------------
    def _matrices(self, w):
        A, C = self.A.copy(), self.C.copy()
        if self.soft is not None and w is not None:
            s = self.soft
            ratio = w / s['omega0']
            A[s['v'], s['q']] = -w ** 2
            A[s['v'], s['v']] = -2 * s['zeta'] * w
            C[:, s['q']] *= ratio ** 2
            C[:, s['v']] *= ratio
        return A, C

    def states(self, w=None):
        """State FRF X (n_f, n_states, n_in) = (sI - A)^-1 B, block by block."""
        A, _ = self._matrices(w)
        s = 2j * np.pi * self.f[:, None]
        a11, a12 = np.diag(A)[0::2], A[0::2, 1::2].diagonal()
        a21, a22 = A[1::2, 0::2].diagonal(), np.diag(A)[1::2]
        det = (s - a11) * (s - a22) - a12 * a21
        B1, B2 = self.B[0::2], self.B[1::2]
        X = np.empty((len(self.f), self.A.shape[0], self.B.shape[1]), complex)
        X[:, 0::2] = ((s - a22)[:, :, None] * B1 + a12[None, :, None] * B2) / det[:, :, None]
        X[:, 1::2] = (a21[None, :, None] * B1 + (s - a11)[:, :, None] * B2) / det[:, :, None]
        return X

    def frf(self, w=None):
        """Control FRF (n_f, n_out, n_in) at softening frequencies w (rad/s;
        default: the current ones)."""
        w = self.w if w is None else w
        _, C = self._matrices(w)
        return np.einsum('os,fsi->foi', C, self.states(w)) + self.D

    def settle(self, Suu, iters: int = 60, tol: float = 1e-7):
        """The softening frequencies a steady drive CPSD Suu settles to."""
        if self.soft is None:
            return None
        s = self.soft
        w = s['omega0'].copy()
        for _ in range(iters):
            X = self.states(w)[:, s['q']]
            ms = np.einsum('fqi,fij,fqj->q', X, Suu, X.conj()).real * self.df
            r2 = ms / s['ref'] ** 2
            wn = s['omega0'] * (1 - s['fraction'] * r2 / (1 + r2))
            if np.max(np.abs(wn - w) / w) < tol:
                w = wn
                break
            w = 0.5 * (w + wn)            # damped: the map can overshoot
        return w

    def respond(self, Suu, averages: int = 0, seed=None):
        """Steady response to the physical drive CPSD Suu (n_f, n_in, n_in).
        Returns (Syy (n_f, n_out, n_out), the FRF there, softening w).
        averages > 0 scatters each response ASD as a Welch estimate with
        that many averages would (chi-square, 2 x averages dof)."""
        self.w = self.settle(Suu)
        H = self.frf(self.w)
        Syy = np.einsum('foi,fij,fpj->fop', H, Suu, H.conj())
        n_out = Syy.shape[1]
        if self.noise_rms:
            band = self.f[-1] - self.f[0] + self.df
            Syy[:, range(n_out), range(n_out)] += self.noise_rms ** 2 / band
        if averages:
            rng = np.random.default_rng(seed)
            g = rng.chisquare(2 * averages, size=Syy.shape[:2]) / (2 * averages)
            Syy = Syy * np.sqrt(g[:, :, None] * g[:, None, :])
        return Syy, H, self.w

    # -- read by read, as the hardware --------------------------------------
    def _modal_ms(self, Suu, w):
        s = self.soft
        X = self.states(w)[:, s['q']]
        return np.einsum('fqi,fij,fqj->q', X, Suu, X.conj()).real * self.df

    def reset_reads(self):
        """Back to the unsoftened plant (the hardware's start)."""
        if self.soft is not None:
            self.w = self.soft['omega0'].copy()
        self.ms = None

    def run_reads(self, Suu, n_reads: int, smoothing: float = 0.25,
                  averages: int = 0, seed=None):
        """Drive the plant with Suu for n_reads reads, softening as
        Rattlesnake's state-space hardware does after each read: the
        running modal mean square moves by `smoothing` towards the read's
        own, and the mode frequencies jump to the value it sets. Within a
        read the response is taken as steady at that read's frequencies
        (the modes ring down in tens of ms; a read is 0.5 s).

        Returns (Syy averaged over the reads, FRF averaged over the reads,
        per-read mode frequencies (n_reads, n_soft) or None, Syy of the
        first and second half of the reads, for a settling check)."""
        n_out = self.C.shape[0]
        Ys, Hs, ws = [], [], []
        for _ in range(n_reads):
            w = self.w if self.soft is not None else None
            H = self.frf(w)
            Y = np.einsum('foi,fij,fpj->fop', H, Suu, H.conj())
            Ys.append(Y)
            Hs.append(H)
            if self.soft is not None:
                ws.append(w.copy())
                block = self._modal_ms(Suu, w)
                self.ms = block if self.ms is None else self.ms + smoothing * (block - self.ms)
                r2 = self.ms / self.soft['ref'] ** 2
                self.w = self.soft['omega0'] * (1 - self.soft['fraction'] * r2 / (1 + r2))
        h = n_reads // 2
        Y = np.mean(Ys, 0)
        halves = (np.mean(Ys[:h], 0), np.mean(Ys[h:], 0)) if h else (Y, Y)
        if self.noise_rms:
            band = self.f[-1] - self.f[0] + self.df
            Y[:, range(n_out), range(n_out)] += self.noise_rms ** 2 / band
        if averages:
            rng = np.random.default_rng(seed)
            g = rng.chisquare(2 * averages, size=Y.shape[:2]) / (2 * averages)
            Y = Y * np.sqrt(g[:, :, None] * g[:, None, :])
        return Y, np.mean(Hs, 0), (np.array(ws) if ws else None), halves
