"""
cva_transient.py
================
Option 4: a fast plant model for MIMO transient (shock) waveform control of
large systems, and an offline drive solve through it.

The earlier network models (cva_nn.NarxModel) run a 12 x 24 network sample
by sample, out of reach at 16384 Hz. ScheduledModalModel instead is

    y(u) = irfft(H0 U) + sum_m phi_m [acc_m(u; w_m(t)) - acc_m(u; w_m)]

the identification FRF applied by FFT to the whole record, plus the ~10
in-band modes of that FRF run as two-state oscillators whose frequencies a
small network sets, block by block, from each mode's own running level.
Only the oscillators run in time, so the cost does not grow with the
number of drives and controls (0.1 s per 1 s record at 12 x 24).

A fully parallel version (each mode's response computed by FFT on a grid
of frequencies and blended in time by the network's shift) was tried
first and dropped: when a mode's frequency jumps mid-ringdown the blend
loses the phase the true oscillator keeps, and even given the plant's true
frequency history it left 40-80 % waveform error, against 3-6 % for the
oscillators.

Drive solve: with the block frequencies held the model is linear in u, and
both it and its adjoint cost one FFT pass and one oscillator pass, so the
drive for a target r is a regularised least-squares problem solved by CGLS
(solve_drive). Offline, the frequencies come from the network (re-run on
the new drive a few times). After a shot, identify() finds the frequency
history the plant actually went through, and solve_drive(r - y, wblk=...)
gives the drive correction through that time-varying model.

    m = ScheduledModalModel(H0, fs, N, band=(20, 4000))
    m.train([(u1, y1), (u2, y2), ...])      # burst shots at a few levels
    u = m.solve_drive(r)                    # offline, no plant run
    y = plant(u)
    u = u + 0.25 * m.solve_drive(r - y, wblk=m.identify(u, y))

The FRF baselines are frf_drive (regularised inverse, line by line) and
twr_update (time waveform replication). srs gives shock response spectra.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter, csd, welch

from cva_modalfrf import ModalFrf, vector_fit_poles


# --------------------------------------------------------------------------
# FRF tools
# --------------------------------------------------------------------------
def h1_frf(u, y, fs: float, nperseg: int):
    """H1 FRF (n_f, n_out, n_in) on rfftfreq(nperseg) from records u
    (n_in, N), y (n_out, N), Hann windows, 50 % overlap."""
    n_in, n_out = u.shape[0], y.shape[0]
    kw = dict(fs=fs, nperseg=nperseg, noverlap=nperseg // 2, window='hann')
    Guu = np.empty((nperseg // 2 + 1, n_in, n_in), complex)
    Gyu = np.empty((nperseg // 2 + 1, n_out, n_in), complex)
    for j in range(n_in):
        for i in range(n_in):
            _, Guu[:, i, j] = csd(u[i], u[j], **kw)
        for o in range(n_out):
            _, Gyu[:, o, j] = csd(u[j], y[o], **kw)
    # csd(x, y) = E[conj(X) Y]: Gyu[o, j] = E[conj(U_j) Y_o]
    Guu = np.conj(Guu)               # Guu[i, j] = E[U_i conj(U_j)]
    H = np.zeros_like(Gyu)
    ok = np.abs(np.einsum('fii->f', Guu)) > 0
    H[ok] = np.linalg.solve(np.swapaxes(Guu[ok], 1, 2),
                            np.swapaxes(Gyu[ok], 1, 2)).swapaxes(1, 2)
    return H


def frf_on_signal_grid(H, n):
    """An FRF (n_f, out, in) on another line spacing, re-sampled to the
    rfft lines of an n-sample signal through its impulse response (the
    same way Rattlesnake's pseudoinverse law does)."""
    h = np.fft.irfft(H, axis=0)
    m = h.shape[0]
    if m >= n:
        h = h[:n]
    else:
        h = np.concatenate([h, np.zeros((n - m,) + h.shape[1:])], axis=0)
    return np.fft.rfft(h, axis=0)


def _pinv_lines(H, reg: float = 1e-3, weights=None):
    """Regularised inverse G (n_f, n_in, n_out) per line:
    (H^H W H + eps I)^-1 H^H W, eps = reg * ||sqrt(W) H||^2 / n_in."""
    n_f, n_out, n_in = H.shape
    w = np.ones(n_out) if weights is None else np.asarray(weights, float)
    Hw = H * w[None, :, None]
    HH = np.conj(np.swapaxes(H, 1, 2))
    eps = reg * np.sum(np.abs(H) ** 2 * w[None, :, None], axis=(1, 2)) / n_in
    eps = np.maximum(eps, 1e-300)
    M = HH @ Hw + eps[:, None, None] * np.eye(n_in)
    return np.linalg.solve(M, HH * w[None, None, :])


def frf_drive(H, r, band_mask, reg: float = 1e-3, weights=None):
    """Drive (n_in, N) for target r (n_out, N) by the regularised FRF
    inverse, line by line (H on rfftfreq(N), circular)."""
    N = r.shape[1]
    G = _pinv_lines(H, reg, weights)
    R = np.fft.rfft(r, axis=1)
    U = np.einsum('fio,of->if', G, R) * band_mask[None]
    return np.fft.irfft(U, N, axis=1)


def twr_update(H, u, r, y, band_mask, gain: float = 0.5, reg: float = 1e-3,
               weights=None, drive_mask=None):
    """One time waveform replication step: u + gain H^+ (r - y)."""
    du = frf_drive(H, r - y, band_mask, reg, weights)
    if drive_mask is not None:
        du = du * drive_mask[None]
    return u + gain * du


def srs(y, fs: float, fn, q: float = 10.0):
    """Maximax absolute-acceleration shock response spectrum of each row
    of y at natural frequencies fn (Hz), damping 1 / (2 q); Smallwood's
    ramp-invariant filter. Returns (n_rows, len(fn))."""
    y = np.atleast_2d(y)
    z = 1 / (2 * q)
    out = np.empty((y.shape[0], len(fn)))
    T = 1 / fs
    for j, f0 in enumerate(fn):
        w = 2 * np.pi * f0
        wd = w * np.sqrt(1 - z ** 2)
        E = np.exp(-z * w * T)
        K = wd * T
        C, S = E * np.cos(K), E * np.sin(K)
        Sp = S / K
        b = [1 - Sp, 2 * (Sp - C), E ** 2 - Sp]
        a = [1, -2 * C, E ** 2]
        out[:, j] = np.max(np.abs(lfilter(b, a, y, axis=1)), axis=1)
    return out


def nrms(y, r):
    """Normalised rms error of every control together, ||y - r|| / ||r||."""
    return float(np.linalg.norm(y - r) / np.linalg.norm(r))


def channel_nrms(y, r):
    return np.linalg.norm(y - r, axis=1) / np.linalg.norm(r, axis=1)


def modes_from_frf(H, f, n_pairs: int = 30, f_range=None, zeta_min: float = 1e-3,
                   zeta_span: float = 2.0, min_peak: float = 0.02):
    """Structural modes of a measured FRF, as a cva_modalfrf.ModalFrf.

    Vector fitting (cva_modalfrf.vector_fit_poles) also places poles on the
    estimate's own ripple: on an H1 FRF of a lightly damped plant these
    come out with almost no damping, which defeats ModalFrf's own choice
    (damping within 2.5 x the lower quartile). Here a pole is a mode if its
    damping is above zeta_min and within a factor zeta_span of the median
    of those, and its peak contribution ||M_r|| / (2 zeta_r) is at least
    min_peak of the largest; the rest stay in the fit as fixed terms."""
    f = np.asarray(f, float)
    poles = vector_fit_poles(H, f, n_pairs=n_pairs)
    wn, zz = np.abs(poles), -poles.real / np.abs(poles)
    lo, hi = (f[0], f[-1]) if f_range is None else f_range
    inb = (wn / 2 / np.pi > lo) & (wn / 2 / np.pi < hi) & (zz > zeta_min)
    zm = np.median(zz[inb])
    ok = inb & (zz < zm * zeta_span) & (zz > zm / zeta_span)
    mf = ModalFrf.__new__(ModalFrf)
    mf.H0, mf.f, mf.s = np.asarray(H), f, 2j * np.pi * f
    for _ in range(2):
        mf.w, mf.z = wn[ok], zz[ok]
        mf.w_fix, mf.z_fix = wn[~ok], zz[~ok]
        mf._fit_matrices()
        peak = np.linalg.norm(mf.M, axis=(1, 2)) / (2 * mf.z)
        weak = peak < min_peak * peak.max()
        if not weak.any():
            break
        ok[np.where(ok)[0][weak]] = False
    return mf


# --------------------------------------------------------------------------
# the model: FFT linear part + network-scheduled modal oscillators
# --------------------------------------------------------------------------
class ScheduledModalModel:
    """y(u) = irfft(H0 U) + sum_m phi_m [acc_m(x_m; w_m(t)) - acc_m(x_m; w_m)]

    H0 the identification FRF (FFT, whole record at once); m the modes of
    H0 (modes_from_frf), each a real rank-one phi_m b_m^T after the FRF's
    common delay is taken out; x_m = b_m^T u the modal force; acc_m the
    mode's response (s^2 / (s^2 + 2 z w s + w^2)) run as a two-state
    oscillator, exactly discretised (zero-order hold) per block of `block`
    samples at the block's frequency w_m(1 - s_m). The shifts s_m come from
    the network: s = s_max sigmoid(MLP(x)), x the log running mean squares
    of the mode's own modal displacement (time constants `taus`) at the end
    of the last block, plus a learned offset per mode (one MLP for every
    mode). The model runs its own modes, so a mode that has softened
    responds as softened and its level is the softened one, as on the
    plant. Only the ~10 oscillators run sample by sample; the cost does not
    depend on the number of drives and controls.
    """

    def __init__(self, H0, fs: float, N: int, band=(20.0, 4000.0),
                 s_max: float = 0.2, ds: float = 0.005, block: int = 64,
                 taus=(0.01, 0.03, 0.1), hidden: int = 8, n_pairs: int = 30,
                 modes_f=None, seed: int = 0):
        self.fs, self.N = float(fs), int(N)
        self.f = np.fft.rfftfreq(self.N, 1 / self.fs)
        if H0.shape[0] != len(self.f):
            raise ValueError('H0 must be on rfftfreq(N, 1/fs)')
        self.H0 = np.asarray(H0)
        self.band = (self.f >= band[0]) & (self.f <= band[1])
        self.n_out, self.n_in = H0.shape[1:]
        t0 = time.time()
        mf = modes_from_frf(self.H0[self.band], self.f[self.band], n_pairs=n_pairs,
                            f_range=modes_f)
        self.modal = mf
        self.w, self.z = mf.w, mf.z
        # common delay of the FRF (sampling, zero-order hold): the phase that
        # makes each mode's matrix most nearly real, fitted as -w tau
        th = np.array([np.angle(np.sum(Mi ** 2)) / 2 for Mi in mf.M])
        self.delay = float(np.median(-th / self.w))
        Mr = (mf.M * np.exp(1j * self.w * self.delay)[:, None, None]).real
        Um, sv, Vh = np.linalg.svd(Mr)
        self.phi = Um[:, :, 0] * sv[:, :1]                  # (modes, out)
        self.bvec = Vh[:, 0, :]                             # (modes, in)
        self.rank1 = sv[:, 0] ** 2 / np.sum(sv ** 2, axis=1)
        # the oscillators' own zero-order hold adds half a sample
        self.extra_delay = self.delay - 0.5 / self.fs
        self.s_max, self.ds = float(s_max), float(ds)
        self.grid = np.arange(0.0, s_max + 1e-12, ds)
        self.block = int(block)
        self.n_blk = -(-self.N // self.block)
        self.taus = tuple(taus)
        self.hidden = int(hidden)
        self.theta = self._init_params(np.random.default_rng(seed))
        self.feat_mu = np.zeros(len(self.w))
        self.feat_sd = 1.0
        self._normed = False
        self.train_info = {}
        self.setup_seconds = time.time() - t0

    # -- network ---------------------------------------------------------------
    def _shapes(self):
        nin, h, nm = len(self.taus) + 1, self.hidden, len(self.w)
        if h == 0:                  # one logistic unit: the hardware law's shape
            return [('W3', (nin, 1)), ('b3', (1,)), ('off', (nm,))]
        return [('W1', (nin, h)), ('b1', (h,)), ('W2', (h, h)), ('b2', (h,)),
                ('W3', (h, 1)), ('b3', (1,)), ('off', (nm,))]

    def _unpack(self, th):
        out, i = {}, 0
        for k, sh in self._shapes():
            n = int(np.prod(sh))
            out[k] = th[i:i + n].reshape(sh)
            i += n
        return out

    def _init_params(self, rng):
        parts = []
        for k, sh in self._shapes():
            if k.startswith('W'):
                parts.append(rng.standard_normal(sh).ravel() / np.sqrt(sh[0]))
            elif k == 'b3':
                parts.append(np.array([-3.0]))   # start with small shifts
            else:
                parts.append(np.zeros(int(np.prod(sh))))
        return np.concatenate(parts)

    def _inputs(self, feats, p):
        """feats (..., modes, n_tau) -> MLP inputs (..., modes, n_tau + 1)."""
        X = (feats - self.feat_mu[:, None]) / self.feat_sd + p['off'][:, None]
        fl = np.broadcast_to(np.log10(self.w / 2 / np.pi / 1000)[:, None],
                             X.shape[:-1] + (1,))
        return np.concatenate([X, fl], -1)

    def _mlp(self, th, X):
        """X (n, nin) -> s (n,), and a backward closure (grads, dX)."""
        p = self._unpack(th)
        if self.hidden == 0:
            o = (X @ p['W3'])[:, 0] + p['b3'][0]
            sig = 1 / (1 + np.exp(-o))

            def back0(gs):
                go = gs * self.s_max * sig * (1 - sig)
                return ({'W3': X.T @ go[:, None], 'b3': np.array([go.sum()])},
                        go[:, None] * p['W3'][:, 0][None])
            return self.s_max * sig, back0
        a1 = np.tanh(X @ p['W1'] + p['b1'])
        a2 = np.tanh(a1 @ p['W2'] + p['b2'])
        o = (a2 @ p['W3'])[:, 0] + p['b3'][0]
        sig = 1 / (1 + np.exp(-o))

        def back(gs):
            go = gs * self.s_max * sig * (1 - sig)
            g = {'W3': a2.T @ go[:, None], 'b3': np.array([go.sum()])}
            gz2 = (go[:, None] * p['W3'][:, 0][None]) * (1 - a2 ** 2)
            g['W2'] = a1.T @ gz2
            g['b2'] = gz2.sum(0)
            gz1 = (gz2 @ p['W2'].T) * (1 - a1 ** 2)
            g['W1'] = X.T @ gz1
            g['b1'] = gz1.sum(0)
            return g, gz1 @ p['W1'].T
        return self.s_max * sig, back

    def shifts_of(self, feats, th=None):
        """Network shifts for features (..., modes, n_tau)."""
        th = self.theta if th is None else th
        X = self._inputs(feats, self._unpack(th))
        s, _ = self._mlp(th, X.reshape(-1, X.shape[-1]))
        return s.reshape(X.shape[:-1])

    # -- linear part and modal force --------------------------------------------
    def linear(self, u):
        U = np.fft.rfft(u, axis=1) * self.band[None]
        return np.fft.irfft(np.einsum('foi,if->of', self.H0, U), self.N, axis=1)

    def _linear_adj(self, e):
        E = np.fft.rfft(e, axis=1)
        return np.fft.irfft(np.einsum('foi,of->if', np.conj(self.H0), E) * self.band[None],
                            self.N, axis=1)

    def modal_force(self, u):
        U = np.fft.rfft(u, axis=1) * self.band[None]
        U = U * np.exp(-2j * np.pi * self.f * self.extra_delay)[None]
        return np.fft.irfft(U, self.N, axis=1).T @ self.bvec.T          # (N, modes)

    def _modal_force_adj(self, xb):
        """Adjoint of modal_force: xb (N, modes) -> (n_in, N)."""
        V = np.fft.rfft((xb @ self.bvec).T, axis=1)
        V = V * np.exp(2j * np.pi * self.f * self.extra_delay)[None] * self.band[None]
        return np.fft.irfft(V, self.N, axis=1)

    # -- the oscillators ----------------------------------------------------------
    def _zoh(self, w):
        z, T = self.z, 1.0 / self.fs
        wd = w * np.sqrt(1 - z ** 2)
        e = np.exp(-z * w * T)
        c, s = np.cos(wd * T), np.sin(wd * T)
        a11 = e * (c + z * w / wd * s)
        a12 = e * s / wd
        a21 = -e * w ** 2 / wd * s
        a22 = e * (c - z * w / wd * s)
        return a11, a12, a21, a22, (1 - a11) / w ** 2, a12

    def run_modes(self, x, wblk):
        """Oscillator responses acc (N, modes) and displacements q (N,
        modes) to modal forces x (N, modes), block frequencies wblk
        (n_blk, modes) rad/s; also works batched: x (N, ..., modes)."""
        q = np.zeros(x.shape[1:])
        v = np.zeros(x.shape[1:])
        acc = np.empty(x.shape)
        Q = np.empty(x.shape)
        for b in range(self.n_blk):
            w = wblk[b]
            a11, a12, a21, a22, g1, g2 = self._zoh(w)
            c1, c2 = -w ** 2, -2 * self.z * w
            for n in range(b * self.block, min((b + 1) * self.block, self.N)):
                xn = x[n]
                Q[n] = q
                acc[n] = xn + c1 * q + c2 * v
                q, v = a11 * q + a12 * v + g1 * xn, a21 * q + a22 * v + g2 * xn
        return acc, Q

    def run_modes_adj(self, g, wblk):
        """Adjoint of x -> acc of run_modes: g (N, modes) -> xbar (N, modes)."""
        lq = np.zeros(g.shape[1:])
        lv = np.zeros(g.shape[1:])
        xb = np.empty(g.shape)
        for b in range(self.n_blk - 1, -1, -1):
            w = wblk[b]
            a11, a12, a21, a22, g1, g2 = self._zoh(w)
            c1, c2 = -w ** 2, -2 * self.z * w
            for n in range(min((b + 1) * self.block, self.N) - 1, b * self.block - 1, -1):
                gn = g[n]
                xb[n] = gn + g1 * lq + g2 * lv
                lq, lv = c1 * gn + a11 * lq + a21 * lv, c2 * gn + a12 * lq + a22 * lv
        return xb

    def _ms_alpha(self):
        return 1 - np.exp(-self.block / (np.array(self.taus) * self.fs))

    def features_of(self, Q):
        """Teacher-forced features per block from displacements Q (N,
        modes): log10 running mean squares at the end of the previous block,
        (n_blk, modes, n_tau)."""
        nm = Q.shape[1]
        al = self._ms_alpha()
        ms = np.zeros((nm, len(al)))
        out = np.empty((self.n_blk, nm, len(al)))
        for b in range(self.n_blk):
            out[b] = np.log10(ms + 1e-30)
            blk = np.mean(Q[b * self.block:(b + 1) * self.block] ** 2, axis=0)
            ms = ms + al[None] * (blk[:, None] - ms)
        return out

    def run_closed(self, x, th=None):
        """The model's own run: each block's frequencies from the network on
        its own running levels. Returns acc (N, modes), shifts (n_blk, modes)."""
        th = self.theta if th is None else th
        nm = x.shape[1]
        al = self._ms_alpha()
        ms = np.zeros((nm, len(al)))
        q = np.zeros(nm)
        v = np.zeros(nm)
        acc = np.empty(x.shape)
        S = np.empty((self.n_blk, nm))
        for b in range(self.n_blk):
            s = self.shifts_of(np.log10(ms + 1e-30)[None], th)[0]
            S[b] = s
            w = self.w * (1 - s)
            a11, a12, a21, a22, g1, g2 = self._zoh(w)
            c1, c2 = -w ** 2, -2 * self.z * w
            n0, n1 = b * self.block, min((b + 1) * self.block, self.N)
            sq = np.zeros(nm)
            for n in range(n0, n1):
                xn = x[n]
                sq += q * q
                acc[n] = xn + c1 * q + c2 * v
                q, v = a11 * q + a12 * v + g1 * xn, a21 * q + a22 * v + g2 * xn
            ms = ms + al[None] * ((sq / (n1 - n0))[:, None] - ms)
        return acc, S

    def predict(self, u, return_shifts: bool = False):
        x = self.modal_force(u)
        acc, S = self.run_closed(x)
        acc0, _ = self.run_modes(x, np.broadcast_to(self.w, (self.n_blk, len(self.w))))
        y = self.linear(u) + self.phi.T @ (acc - acc0).T
        return (y, S) if return_shifts else y

    # -- training ------------------------------------------------------------------
    def teacher_shifts(self, u, y, sweeps: int = 2, look: int = 2):
        """Each block's best shift of every mode for one measured shot,
        block by block in time: all grid shifts are run through the block
        from the state the earlier choices left, and the shifts chosen by
        coordinate search on the residual over the block and the `look`
        blocks after it (the candidate held there too), so a shift that
        fits one block but spoils the ringing after it is not taken. Only
        the block's own choice is kept. Returns shifts (n_blk,
        modes), the teacher-forced displacements Q (N, modes), each mode's
        energy per block (n_blk, modes) and the residual left as a fraction
        of the linear model's."""
        wch = 1 / np.maximum(np.sqrt(np.mean(y ** 2, axis=1)), 1e-12)
        x = self.modal_force(u)
        nm = len(self.w)
        W0 = np.broadcast_to(self.w, (self.n_blk, nm))
        acc0, _ = self.run_modes(x, W0)
        res = (y - self.linear(u)) * wch[:, None]                      # (out, N)
        tgt = res + (self.phi * wch[None]).T @ acc0.T                  # what the modes must give
        P = self.phi * wch[None]                                       # (modes, out)
        PP = P @ P.T
        K = len(self.grid)
        wk = self.w[None] * (1 - self.grid[:, None])                   # (K, modes)
        coef = self._zoh(wk)
        c1, c2 = -wk ** 2, -2 * self.z * wk
        q = np.zeros(nm)
        v = np.zeros(nm)
        kk = np.zeros(nm, int)
        S = np.zeros((self.n_blk, nm))
        Q = np.empty((self.N, nm))
        Esum = np.zeros((self.n_blk, nm))
        acc_sel = np.empty((self.N, nm))
        idx = np.arange(nm)
        for b in range(self.n_blk):
            n0, n1 = b * self.block, min((b + 1) * self.block, self.N)
            n2 = min((b + 1 + look) * self.block, self.N)
            L = n2 - n0
            qk = np.broadcast_to(q, (K, nm)).copy()
            vk = np.broadcast_to(v, (K, nm)).copy()
            A = np.empty((L, K, nm))
            Qk = np.empty((L, K, nm))
            a11, a12, a21, a22, g1, g2 = coef
            for j, n in enumerate(range(n0, n2)):
                xn = x[n][None]
                Qk[j] = qk
                A[j] = xn + c1 * qk + c2 * vk
                qk, vk = a11 * qk + a12 * vk + g1 * xn, a21 * qk + a22 * vk + g2 * xn
                if n == n1 - 1:
                    qe, ve = qk.copy(), vk.copy()          # state at the block's end
            T = tgt[:, n0:n2]                                          # (out, L)
            PT = P @ T                                                 # (modes, L)
            # cost(k_m) = sum_t |T - sum_m P_m A_m|^2, coordinate search
            for _ in range(sweeps):
                for m in range(nm):
                    others = A[:, kk, idx]                             # (L, modes)
                    others[:, m] = 0
                    cross = others @ PP[:, m]                          # (L,)
                    Am = A[:, :, m]                                    # (L, K)
                    cost = (PP[m, m] * np.sum(Am ** 2, 0)
                            - 2 * (PT[m] @ Am) + 2 * (cross @ Am))
                    kk[m] = int(np.argmin(cost))
            S[b] = self.grid[kk]
            acc_sel[n0:n1] = A[:n1 - n0, kk, idx]
            Q[n0:n1] = Qk[:n1 - n0, kk, idx]
            q, v = qe[kk, idx], ve[kk, idx]
            Esum[b] = np.diag(PP) * np.sum(acc0[n0:n1] ** 2, 0)
        left = np.sum((tgt - P.T @ acc_sel.T) ** 2) / np.sum(res ** 2)
        return S, Q, Esum, float(left)

    def train(self, records, iters: int = 500, l2: float = 1e-4, verbose: bool = True):
        """Fit the network to shots [(u, y), ...] (u (n_in, N), y (n_out, N)).

        A mode lowered by several half-power widths no longer overlaps its
        old self, so the fit error as a function of a mode's shift has many
        local minima. So: (1) each shot's shift history is found block by
        block (teacher_shifts), every control weighted by 1 / its rms;
        (2) the network is fitted, by L-BFGS, to map each mode's running
        levels (from that history) to its shift, each block weighted by
        the mode's energy there."""
        t0 = time.time()
        teach, lefts = [], []
        for u, y in records:
            S, Q, E, left = self.teacher_shifts(u, y)
            teach.append((S, self.features_of(Q), E / max(E.max(), 1e-300)))
            lefts.append(left)
        if not self._normed:
            allf = np.concatenate([F for _, F, _ in teach], 0)
            ok = allf > -29
            top = np.array([np.percentile(allf[:, m][ok[:, m]], 90) for m in range(allf.shape[1])])
            self.feat_mu = top
            self.feat_sd = float(np.std((allf - top[None, :, None])[ok]))
            self._normed = True
        wsum = sum(E.sum() for _, _, E in teach)

        def fun(th):
            L, G = 0.0, np.zeros_like(th)
            p = self._unpack(th)
            for S, F, E in teach:
                X = self._inputs(F, p)
                nt = F.shape[-1]
                s, back = self._mlp(th, X.reshape(-1, X.shape[-1]))
                d = s.reshape(S.shape) - S
                L += np.sum(E * d ** 2) / wsum / self.s_max ** 2
                g, gX = back((2 * E * d / wsum / self.s_max ** 2).ravel())
                g['off'] = gX[:, :nt].reshape(S.shape + (nt,)).sum((0, 2))
                G += np.concatenate([g[k].ravel() for k, _ in self._shapes()])
            return L + l2 * np.sum(th ** 2), G + 2 * l2 * th

        r = minimize(fun, self.theta, jac=True, method='L-BFGS-B',
                     options=dict(maxiter=iters))
        self.theta = r.x
        fits = [nrms(self.predict(u), y) / max(nrms(self.linear(u), y), 1e-12)
                for u, y in records]
        self.train_info = dict(teacher_left=lefts, shift_fit=float(r.fun), nit=r.nit,
                               closed_loop_vs_linear=fits, seconds=time.time() - t0)
        if verbose:
            print(f'  network trained on {len(records)} shots in {time.time() - t0:.1f} s: '
                  f'teacher leaves {np.mean(lefts):.3f} of the linear residual energy; '
                  f'closed-loop error / linear error per shot '
                  + ' '.join(f'{x:.2f}' for x in fits))
        return self

    # -- the drive solve ---------------------------------------------------------------
    def operator(self, wblk):
        """Forward and adjoint of u -> y with the block frequencies held."""
        W0 = np.broadcast_to(self.w, (self.n_blk, len(self.w)))

        def fwd(u):
            x = self.modal_force(u)
            a, _ = self.run_modes(np.stack([x, x], 1), np.stack([wblk, W0], 1))
            return self.linear(u) + self.phi.T @ (a[:, 0] - a[:, 1]).T

        def adj(e):
            g = (self.phi @ e).T                                        # (N, modes)
            xb = self.run_modes_adj(np.stack([g, -g], 1), np.stack([wblk, W0], 1))
            return self._linear_adj(e) + self._modal_force_adj(xb[:, 0] + xb[:, 1])
        return fwd, adj

    def identify(self, u, y):
        """Block frequencies (n_blk, modes) rad/s the plant went through
        on a measured shot (teacher_shifts)."""
        S, _, _, left = self.teacher_shifts(u, y)
        self.identify_left = left
        return self.w[None] * (1 - S)

    def solve_drive(self, r, u0=None, outer: int = 3, inner: int = 30,
                    reg: float = 1e-4, drive_mask=None, weights=None,
                    wblk=None, precondition: bool = True, verbose: bool = True):
        """Drive u (n_in, N) whose model response best fits r (n_out, N):
        min ||W (r - y(u))||^2 + reg' ||u||^2 by CGLS, the network's block
        frequencies held; they are re-run on the new drive `outer` times.
        The drive is preconditioned line by line by 1 / the rms FRF gain,
        and reg applies relative to that (reg x n_out).
        drive_mask (N,) limits where the drive may be non-zero. With wblk
        (n_blk, modes) the block frequencies are held there instead (one
        pass): the model is then the time-varying linear plant identified
        on a shot, and r can be the error of that shot, to solve a drive
        correction."""
        t0 = time.time()
        w = np.ones(self.n_out) if weights is None else np.asarray(weights, float)
        dm = np.ones(self.N) if drive_mask is None else np.asarray(drive_mask, float)
        # right preconditioner: each line scaled by 1 / its rms FRF gain, so
        # lines where the plant is weak (below the first mode) converge as
        # fast as the resonances, and the regularisation is relative per
        # line, as in frf_drive
        g2 = np.mean(np.abs(self.H0) ** 2, axis=(1, 2))
        pc = np.zeros(len(self.f))
        pc[self.band] = 1 / np.sqrt(np.maximum(g2[self.band], 1e-300))
        if not precondition:          # plain CGLS, regularised on the peak gain
            pc[self.band] = 1 / np.sqrt(g2[self.band].max())
        Pm = lambda x: np.fft.irfft(np.fft.rfft(x, axis=1) * pc[None], self.N, axis=1)
        lam = reg * self.n_out
        u = np.zeros((self.n_in, self.N)) if u0 is None else np.array(u0, float)
        hist = []
        for it in range(1 if wblk is not None else outer):
            if wblk is None:
                _, S = self.run_closed(self.modal_force(u))
                fwd0, adj0 = self.operator(self.w[None] * (1 - S))
            else:
                S = 1 - wblk / self.w[None]
                fwd0, adj0 = self.operator(wblk)
            fwd = lambda x: w[:, None] * fwd0(Pm(x) * dm[None])
            adj = lambda e: Pm(adj0(w[:, None] * e) * dm[None])
            # start: v with P v = u (u is in band)
            U = np.fft.rfft(u, axis=1)
            x = np.fft.irfft(np.where(pc > 0, U / np.where(pc > 0, pc, 1), 0), self.N, axis=1)
            rr = w[:, None] * r - fwd(x)
            sres = adj(rr) - lam * x
            p = sres.copy()
            gam = np.sum(sres ** 2)
            for _ in range(inner):
                q = fwd(p)
                al = gam / (np.sum(q ** 2) + lam * np.sum(p ** 2))
                x = x + al * p
                rr = rr - al * q
                sres = adj(rr) - lam * x
                gn = np.sum(sres ** 2)
                p = sres + gn / gam * p
                gam = gn
            u = Pm(x) * dm[None]
            hist.append(nrms(fwd0(u), r))
            if verbose:
                print(f'  offline pass {it + 1}: model error {hist[-1]:.4f}, '
                      f'largest shift {100 * S.max():.1f} %  ({time.time() - t0:.1f} s)')
        self.solve_info = dict(seconds=time.time() - t0, history=hist)
        return u
