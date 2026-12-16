"""
cva_modalfrf.py
===============
Option 3, mode by mode: a network that predicts how each mode's frequency
moves with the level of the test, so random control of a large plant can
solve the drive on the FRF expected at the next level, with the fast
linear solve (cva_fastsolve).

1. Modes from the identification FRF (ModalFrf). Peaks of the leading
   singular values of H (a complex mode indicator, so close modes are
   separated) give each mode's frequency and, from the half-power width,
   its damping. With those fixed, each mode's matrix M_r
   (n_out x n_in) is a linear least-squares fit of

       H(s) ~ sum_r M_r g_r(s) + E + F s^2,   g_r(s) = s^2 / (s^2 + 2 z_r w_r s + w_r^2)

   (accelerance; E and F take the modes outside the band).
2. The FRF at other mode frequencies w' (ModalFrf.frf): the measured
   identification FRF plus, for each mode, M_r (g_r(w') - g_r(w)). Only the
   modes move; everything the fit misses stays as measured.
3. At each level run, each mode's frequency is measured from the FRF
   measured there (ModalFrf.fit_shifts: each cluster of close modes is
   first moved together, so they cannot swap, then each mode alone).
4. Each mode's modal response power for a drive CPSD Suu:
   p_r = sum_f |w_r^2 / (s^2 + 2 z w s + w^2)|^2 b_r^H Suu b_r df, with b_r
   the mode's drive vector (the leading right singular vector of M_r,
   scaled by its singular value). It is the modal coordinate's power up to
   a constant per mode.
5. ShiftNet: log(w'/w) = g(log10 p_r + o_r). One small MLP g is shared by
   every mode; o_r is a learned offset per mode, so a mode's own sensitivity
   to level is one number while the shape of the curve (how the shift grows
   and saturates) is learned from all modes together. Trained by Adam on
   every (mode, level) measured so far.

   mf = ModalFrf(H_sysid, f)
   w_lv = mf.fit_shifts(H_measured)             # after each level
   net.add(mf.modal_power(Suu_applied, w_lv), w_lv / mf.w)
   H_next = mf.frf(mf.w * net.ratio(mf.modal_power(Suu_next, w_lv)),
                   base=H_measured, w_base=w_lv)
"""
from __future__ import annotations

import numpy as np


def _peaks(x, min_sep: int, prominence_db: float):
    from scipy.signal import find_peaks
    lx = 10 * np.log10(np.maximum(x, 1e-300))
    p, _ = find_peaks(lx, distance=max(min_sep, 1), prominence=prominence_db)
    return p


def vector_fit_poles(H, f, n_pairs: int = 30, iters: int = 6, n_entries: int = 64,
                     f_lo=None, f_hi=None):
    """Poles common to every entry of H (n_f, n_out, n_in), by vector
    fitting (Gustavsen and Semlyen; the fast QR form): the FRF entries are
    fitted by sum_n r_n / (s - a_n) + d + e s with the a_n shared, the
    poles relocated each iteration as the zeros of the weight function.
    Uses the n_entries strongest entries. Returns the poles with positive
    imaginary part (complex, rad/s), sorted by frequency."""
    f = np.asarray(f, float)
    s = 2j * np.pi * f
    Hf = np.asarray(H).reshape(len(f), -1)
    nrm = np.sum(np.abs(Hf) ** 2, axis=0)
    cols = np.argsort(nrm)[::-1][:n_entries]
    Hf = Hf[:, cols] / np.sqrt(nrm[cols])[None, :]
    lo = f[f > 0].min() if f_lo is None else f_lo
    hi = f.max() if f_hi is None else f_hi
    wk = 2 * np.pi * np.linspace(lo, hi, n_pairs)
    a = -0.01 * wk + 1j * wk                         # starting poles
    N = 2 * n_pairs

    def basis(a):
        P = np.empty((len(s), N), complex)
        P[:, 0::2] = 1 / (s[:, None] - a) + 1 / (s[:, None] - a.conj())
        P[:, 1::2] = 1j / (s[:, None] - a) - 1j / (s[:, None] - a.conj())
        return P

    for _ in range(iters):
        Phi = basis(a)
        rows = []
        rhs = []
        for k in range(Hf.shape[1]):
            h = Hf[:, k]
            A = np.column_stack([Phi, np.ones(len(s)), s, -h[:, None] * Phi])
            Ar = np.vstack([A.real, A.imag])
            br = np.concatenate([h.real, h.imag])
            Q, R = np.linalg.qr(Ar)
            m = N + 2
            rows.append(R[m:, m:])
            rhs.append(Q[:, m:].T @ br)
        ct, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
        # zeros of sigma(s) = 1 + sum ct_n phi_n: eig(A - b c^T), real form
        Am = np.zeros((N, N))
        bm = np.zeros(N)
        for i, ai in enumerate(a):
            Am[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[ai.real, ai.imag], [-ai.imag, ai.real]]
            bm[2 * i] = 2
        z = np.linalg.eigvals(Am - np.outer(bm, ct))
        z = np.where(z.real > 0, -z.real + 1j * z.imag, z)        # keep stable
        z = z[z.imag > 0]
        if len(z) < n_pairs:                       # real zeros: pad and go on
            extra = np.sort(np.abs(np.linalg.eigvals(Am - np.outer(bm, ct)).real))
            pad = -extra[:n_pairs - len(z)] * 0.01 + 1j * extra[:n_pairs - len(z)]
            z = np.concatenate([z, pad])
        a = np.sort_complex(z[:n_pairs])
    return a[np.argsort(a.imag)]


class ModalFrf:
    """Modes of an FRF H (n_f, n_out, n_in) on lines f (Hz)."""

    def __init__(self, H, f, prominence_db: float = 3.0, min_sep_hz: float = 3.0,
                 f_lo=None, f_hi=None, n_indicators: int = 4, method: str = 'vf',
                 n_pairs: int = 30, max_zeta: float = 0.08):
        self.H0 = np.asarray(H)
        self.f = np.asarray(f, float)
        self.s = 2j * np.pi * self.f
        df = float(np.median(np.diff(self.f)))
        lo = self.f[0] if f_lo is None else f_lo
        hi = self.f[-1] if f_hi is None else f_hi
        if method == 'vf':
            poles = vector_fit_poles(self.H0, self.f, n_pairs=n_pairs, f_lo=lo, f_hi=hi)
            wn = np.abs(poles)
            zz = -poles.real / wn
            inb = (wn / 2 / np.pi > lo) & (wn / 2 / np.pi < hi) & (zz > 0)
            # structural modes: damping near the lightest found; the rest are
            # the fit's own poles (out-of-band and noise), kept fixed
            zq = np.percentile(zz[inb], 25) if inb.any() else 0
            ok = inb & (zz < min(max_zeta, 2.5 * zq))
            self.w, self.z = wn[ok], zz[ok]
            self.w_fix, self.z_fix = wn[~ok], zz[~ok]
            self._fit_matrices()
            return
        # complex mode indicator: peaks of each of the leading singular
        # values, so modes closer than their bandwidth are still seen
        sv = np.linalg.svd(self.H0, compute_uv=False) ** 2
        lo = self.f[0] if f_lo is None else f_lo
        hi = self.f[-1] if f_hi is None else f_hi
        cand = []
        for k in range(min(n_indicators, sv.shape[1])):
            ind = sv[:, k]
            for p in _peaks(ind, int(round(min_sep_hz / df)), prominence_db):
                if not (lo < self.f[p] < hi) or ind[p] < sv[p, 0] * 1e-4:
                    continue
                if 0 < p < len(ind) - 1:
                    y0, y1, y2 = np.log(ind[p - 1:p + 2])
                    d = y0 - 2 * y1 + y2
                    off = 0.5 * (y0 - y2) / d if d < 0 else 0.0
                else:
                    off = 0.0
                f0 = self.f[p] + off * df
                half = ind[p] / 2
                a = p
                while a > 0 and ind[a] > half:
                    a -= 1
                b = p
                while b < len(ind) - 1 and ind[b] > half:
                    b += 1
                bw = max(self.f[b] - self.f[a], df)
                cand.append((f0, float(np.clip(bw / (2 * f0), 1e-3, 0.2)), k))
        cand.sort()
        fr, zr = [], []
        for f0, z0, k in cand:
            if fr and abs(f0 - fr[-1]) < min_sep_hz:
                continue                     # the same mode on another indicator
            fr.append(f0)
            zr.append(z0)
        self.w = 2 * np.pi * np.array(fr)
        self.z = np.array(zr)
        self._fit_matrices()

    def g(self, w=None):
        """g_r(s) for every line and mode: (n_f, n_modes)."""
        w = self.w if w is None else np.asarray(w)
        s = self.s[:, None]
        return s ** 2 / (s ** 2 + 2 * self.z * w * s + w ** 2)

    def _fit_matrices(self):
        n_f, n_out, n_in = self.H0.shape
        wf = getattr(self, 'w_fix', np.zeros(0))
        zf = getattr(self, 'z_fix', np.zeros(0))
        sc = self.s[:, None]
        Gf = sc ** 2 / (sc ** 2 + 2 * zf * wf * sc + wf ** 2)
        G = np.column_stack([self.g(), Gf, np.ones(n_f), self.s ** 2])
        X, *_ = np.linalg.lstsq(G, self.H0.reshape(n_f, -1), rcond=None)
        nm = len(self.w)
        self.M = X[:nm].reshape(nm, n_out, n_in)
        fit = G @ X
        self.fit_error = (np.linalg.norm(fit - self.H0.reshape(n_f, -1))
                          / np.linalg.norm(self.H0))
        # drive vector of each mode: leading right singular vector x sigma
        U, sv, Vh = np.linalg.svd(self.M)
        self.b = np.conj(Vh[:, 0, :]) * sv[:, :1]

    def frf(self, w_new, base=None, w_base=None):
        """An FRF with the modes moved to w_new (rad/s): by default the
        identification FRF; with base (an FRF measured with the modes at
        w_base), that FRF with only the change from w_base to w_new added,
        so what the modal fit misses at that level stays as measured."""
        if base is None:
            base, w_base = self.H0, self.w
        dG = self.g(w_new) - self.g(w_base)
        return base + np.einsum('fr,roi->foi', dG, self.M)

    def _err(self, w, sel, H_meas):
        Hm = self.H0[sel] + np.einsum('fr,roi->foi', self.g(w)[sel] - self.g()[sel], self.M)
        return np.sum(np.abs(Hm - H_meas[sel]) ** 2)

    def _search(self, w, modes, grid, H_meas, base_w):
        """Move `modes` together by one ratio from `grid` (applied to
        base_w), the others held; best ratio by a parabola through the
        best three. Returns the new w."""
        fm = self.w[modes] / 2 / np.pi
        sel = (self.f > fm.min() * (grid.min() - 0.05)) & (self.f < fm.max() * (grid.max() + 0.05))
        e = np.empty(len(grid))
        for i, k in enumerate(grid):
            wt = w.copy()
            wt[modes] = base_w[modes] * k
            e[i] = self._err(wt, sel, H_meas)
        j = int(np.argmin(e))
        k = grid[j]
        if 0 < j < len(grid) - 1:
            d = e[j - 1] - 2 * e[j] + e[j + 1]
            if d > 0:
                k = grid[j] + 0.5 * (e[j - 1] - e[j + 1]) / d * (grid[1] - grid[0])
        w = w.copy()
        w[modes] = base_w[modes] * k
        return w

    def fit_shifts(self, H_meas, span: float = 0.25, n: int = 101,
                   sweeps: int = 3, fine: float = 0.04, w_start=None,
                   cluster: float = 0.15):
        """Each mode's frequency in a measured FRF. First each cluster of
        modes (within `cluster` of each other, relative) is moved together
        by one ratio over +/- span, so close modes cannot swap places; then
        each mode is refined alone over +/- fine around that, in a few
        sweeps. Returns w (rad/s)."""
        w = self.w.copy() if w_start is None else np.asarray(w_start, float).copy()
        order = np.argsort(self.w)
        groups, cur = [], [order[0]] if len(order) else []
        for a, b in zip(order[:-1], order[1:]):
            if self.w[b] / self.w[a] - 1 < cluster:
                cur.append(b)
            else:
                groups.append(cur)
                cur = [b]
        if cur:
            groups.append(cur)
        coarse = np.linspace(1 - span, 1 + span, n)
        for g in groups:
            w = self._search(w, np.array(g), coarse, H_meas, self.w)
        fine_g = np.linspace(1 - fine, 1 + fine, 41)
        for _ in range(sweeps):
            for r in range(len(w)):
                w = self._search(w, np.array([r]), fine_g, H_meas, w)
        return w

    def modal_power(self, Suu, w=None):
        """Each mode's modal response power for the drive CPSD Suu
        (n_f, n_in, n_in), with the modes at w."""
        w = self.w if w is None else np.asarray(w)
        s = self.s[:, None]
        h = w ** 2 / (s ** 2 + 2 * self.z * w * s + w ** 2)
        df = float(np.median(np.diff(self.f)))
        q = np.einsum('ri,fij,rj->fr', self.b.conj(), Suu, self.b).real
        return np.sum(np.abs(h) ** 2 * q, axis=0) * df


class ShiftNet:
    """log(w'/w) = g(log10 p + o_r): a shared MLP g of the mode's log modal
    power, with a learned offset o_r per mode. Numpy, full-batch Adam."""

    def __init__(self, n_modes: int, hidden: int = 16, seed: int = 0):
        self.n = n_modes
        self.h = hidden
        self.seed = seed
        self.X, self.R, self.Y = [], [], []
        self.P = None

    def add(self, power, ratio, keep=None):
        keep = np.ones(self.n, bool) if keep is None else np.asarray(keep, bool)
        idx = np.flatnonzero(keep)
        self.X.append(np.log10(np.maximum(power[idx], 1e-300)))
        self.R.append(idx)
        self.Y.append(np.log(ratio[idx]))
        self.fit()

    def _f(self, P, x, r, keep=False):
        W1, b1, W2, b2, W3, b3, o = P
        z = ((x + o[r]) - self.mu)[:, None] / self.sd
        a1 = np.tanh(z @ W1 + b1)
        a2 = np.tanh(a1 @ W2 + b2)
        y = (a2 @ W3 + b3)[:, 0] * self.ysd
        return (y, z, a1, a2) if keep else y

    def fit(self, epochs: int = 4000, lr: float = 0.01, decay: float = 1e-4):
        x = np.concatenate(self.X)
        r = np.concatenate(self.R)
        y = np.concatenate(self.Y)
        self.mu, self.sd = x.mean(), x.std() + 0.5
        self.ysd = max(np.abs(y).max(), 1e-3)
        rng = np.random.default_rng(self.seed)
        h = self.h
        P = [rng.normal(0, 1, (1, h)), np.zeros(h),
             rng.normal(0, 1 / np.sqrt(h), (h, h)), np.zeros(h),
             rng.normal(0, 1 / np.sqrt(h), (h, 1)), np.zeros(1),
             np.zeros(self.n)]
        m = [np.zeros_like(p) for p in P]
        v = [np.zeros_like(p) for p in P]
        for t in range(1, epochs + 1):
            yp, z, a1, a2 = self._f(P, x, r, True)
            g = 2 * (yp - y) / len(y) * self.ysd
            W1, b1, W2, b2, W3, b3, o = P
            gW3 = a2.T @ g[:, None]
            gb3 = np.array([g.sum()])
            d2 = (g[:, None] @ W3.T) * (1 - a2 ** 2)
            gW2, gb2 = a1.T @ d2, d2.sum(0)
            d1 = (d2 @ W2.T) * (1 - a1 ** 2)
            gW1, gb1 = z.T @ d1, d1.sum(0)
            gz = (d1 @ W1.T)[:, 0] / self.sd
            go = np.bincount(r, weights=gz, minlength=self.n)
            grads = [gW1, gb1, gW2, gb2, gW3, gb3, go]
            for i in range(len(P)):
                gr = grads[i] + (decay * P[i] if i < 6 else 0)
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr ** 2
                P[i] = P[i] - lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        self.P = P
        return self

    def ratio(self, power):
        """Predicted w'/w for every mode at modal powers `power`."""
        if self.P is None:
            return np.ones(self.n)
        x = np.log10(np.maximum(power, 1e-300))
        return np.exp(self._f(self.P, x, np.arange(self.n)))
