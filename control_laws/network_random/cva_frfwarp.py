"""
cva_frfwarp.py
==============
Option 3 of the scaling plan: a network that corrects the FRF for level,
band by band, so random control of a large plant can keep the fast linear
drive solve (cva_fastsolve) instead of solving through a time-domain
network.

A softening (or hardening) structure mostly moves its modes as the level
rises; the shapes and damping change much less. So the FRF at a level is
modelled as the identification FRF with its frequency axis stretched in
each band:

    H_level(f) ~ H_sysid(f / kappa_b)      f in band b

kappa_b < 1 is softening. At every level the test has run, kappa_b is
estimated from the FRF measured there (estimate_warp: a 1-D search per
band over all drive-control pairs at once). A small network then learns
log kappa as a function of

    - the band's response power relative to identification (log10), and
    - the band's centre frequency (log10),

pooled over all bands and levels, so bands with little data borrow from
the others. Before the test steps to a new level, the network predicts
kappa for every band from the response power the specification asks for
there, the FRF is warped (warp_frf), and the drive is solved on it. Data at
the new level then refines the network.

    bands = octave_bands(f, per_octave=12, min_lines=8)
    k = estimate_warp(H_sysid, H_meas, f, bands)
    net = WarpNet().fit(features, log_kappa)
    H_pred = warp_frf(H_sysid, f, bands, kappa)

The network is tiny (2 inputs, 2 x 16 tanh units) and trains in a second
or two; numpy only, no torch.
"""
from __future__ import annotations

import numpy as np


def octave_bands(f, per_octave: int = 12, min_lines: int = 8, f_lo=None,
                 f_hi=None):
    """Fractional-octave bands over the lines f, merged upward until each
    holds at least min_lines lines. Returns a list of index arrays."""
    f = np.asarray(f, float)
    lo = f[f > 0].min() if f_lo is None else f_lo
    hi = f.max() if f_hi is None else f_hi
    edges = lo * 2 ** (np.arange(0, np.log2(hi / lo) * per_octave + 2) / per_octave)
    bands, cur = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        cur.extend(np.flatnonzero((f >= a) & (f < b)).tolist())
        if len(cur) >= min_lines:
            bands.append(np.array(cur))
            cur = []
    if cur:
        if bands:
            bands[-1] = np.concatenate([bands[-1], cur])
        else:
            bands.append(np.array(cur))
    return bands


def _interp_c(f_new, f, H):
    """Complex linear interpolation along axis 0 of H (n_f, ...)."""
    shp = H.shape[1:]
    Hr = H.reshape(len(f), -1)
    out = np.empty((len(f_new), Hr.shape[1]), complex)
    for j in range(Hr.shape[1]):
        out[:, j] = (np.interp(f_new, f, Hr[:, j].real)
                     + 1j * np.interp(f_new, f, Hr[:, j].imag))
    return out.reshape((len(f_new),) + shp)


def warp_frf(H, f, bands, kappa):
    """H (n_f, n_out, n_in) with each band's frequency axis stretched by
    kappa_b: H_w(f) = H(f / kappa_b) for f in band b."""
    Hw = H.copy()
    for b, k in zip(bands, kappa):
        if k != 1.0:
            Hw[b] = _interp_c(f[b] / k, f, H)
    return Hw


def estimate_warp(H_ref, H_meas, f, bands, span: float = 0.25, n: int = 201,
                  weights=None):
    """Per band, the kappa that best maps H_ref onto H_meas:
    min over kappa of sum |H_meas(f) - H_ref(f / kappa)|^2 over the band's
    lines and all drive-control pairs (weights: per line, e.g. coherence).
    Searched on a grid of n values in [1 - span, 1 + span], then refined
    by a parabola through the best three. Returns (kappa, fit) with fit the
    relative residual of the best kappa (1 = no better than zero)."""
    grid = np.linspace(1 - span, 1 + span, n)
    kap = np.ones(len(bands))
    fit = np.ones(len(bands))
    for i, b in enumerate(bands):
        Hm = H_meas[b]
        wl = 1.0 if weights is None else np.asarray(weights)[b][:, None, None]
        den = np.sum(wl * np.abs(Hm) ** 2)
        if den <= 0:
            continue
        # the stretched reference at every grid value, all at once
        fq = (f[b][None, :] / grid[:, None]).ravel()
        Hg = _interp_c(fq, f, H_ref).reshape((n, len(b)) + Hm.shape[1:])
        e = np.sum(wl * np.abs(Hg - Hm[None]) ** 2, axis=(1, 2, 3))
        j = int(np.argmin(e))
        k = grid[j]
        if 0 < j < n - 1:
            y0, y1, y2 = e[j - 1], e[j], e[j + 1]
            d = y0 - 2 * y1 + y2
            if d > 0:
                k = grid[j] + 0.5 * (y0 - y2) / d * (grid[1] - grid[0])
        kap[i] = k
        fit[i] = e[j] / den
    return kap, fit


def band_power(asd, bands):
    """Sum of every control's ASD over each band: (n_bands,)."""
    asd = np.asarray(asd, float)
    return np.array([asd[b].sum() for b in bands])


class WarpNet:
    """A small MLP: (log10 power ratio, log10 band centre) -> log kappa.
    Trained by full-batch Adam with weight decay; inputs and output are
    standardised. Its output is forced to 0 at zero power ratio (the
    identification level) by subtracting the prediction there, so the
    network only describes the change with level."""

    def __init__(self, hidden: int = 16, seed: int = 0):
        self.hidden = hidden
        self.seed = seed
        self.W = None

    def _init(self, n_in):
        rng = np.random.default_rng(self.seed)
        h = self.hidden
        self.W = [rng.normal(0, 1 / np.sqrt(n_in), (n_in, h)), np.zeros(h),
                  rng.normal(0, 1 / np.sqrt(h), (h, h)), np.zeros(h),
                  rng.normal(0, 1 / np.sqrt(h), (h, 1)), np.zeros(1)]

    def _fwd(self, X, keep=False):
        W1, b1, W2, b2, W3, b3 = self.W
        z1 = np.tanh(X @ W1 + b1)
        z2 = np.tanh(z1 @ W2 + b2)
        y = (z2 @ W3 + b3)[:, 0]
        return (y, z1, z2) if keep else y

    def _raw(self, X):
        Xs = (X - self.mu) / self.sd
        X0 = Xs.copy()
        X0[:, 0] = (0 - self.mu[0]) / self.sd[0]
        return (self._fwd(Xs) - self._fwd(X0)) * self.ysd

    def fit(self, X, y, epochs: int = 3000, lr: float = 0.01,
            decay: float = 1e-4, sample_weight=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.ysd = y.std() + 1e-6
        Xs = (X - self.mu) / self.sd
        X0 = Xs.copy()
        X0[:, 0] = (0 - self.mu[0]) / self.sd[0]
        ys = y / self.ysd
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        sw = sw / sw.sum()
        self._init(X.shape[1])
        m = [np.zeros_like(p) for p in self.W]
        v = [np.zeros_like(p) for p in self.W]
        b1_, b2_ = 0.9, 0.999
        for t in range(1, epochs + 1):
            ya, a1, a2 = self._fwd(Xs, True)
            yb, c1, c2 = self._fwd(X0, True)
            err = (ya - yb) - ys
            g = 2 * sw * err
            grads = self._back(Xs, a1, a2, g)
            gb = self._back(X0, c1, c2, -g)
            for i, p in enumerate(self.W):
                gr = grads[i] + gb[i] + decay * p
                m[i] = b1_ * m[i] + (1 - b1_) * gr
                v[i] = b2_ * v[i] + (1 - b2_) * gr ** 2
                p -= lr * (m[i] / (1 - b1_ ** t)) / (np.sqrt(v[i] / (1 - b2_ ** t)) + 1e-8)
        return self

    def _back(self, X, z1, z2, g):
        W1, b1, W2, b2, W3, b3 = self.W
        gW3 = z2.T @ g[:, None]
        gb3 = np.array([g.sum()])
        d2 = (g[:, None] @ W3.T) * (1 - z2 ** 2)
        gW2 = z1.T @ d2
        gb2 = d2.sum(0)
        d1 = (d2 @ W2.T) * (1 - z1 ** 2)
        gW1 = X.T @ d1
        gb1 = d1.sum(0)
        return [gW1, gb1, gW2, gb2, gW3, gb3]

    def predict(self, X):
        return self._raw(np.asarray(X, float))


def features(power_ratio, f_centre):
    """Network inputs: log10 of the band's response power over its power
    at identification, and log10 of the band's centre frequency."""
    return np.column_stack([np.log10(np.maximum(power_ratio, 1e-12)),
                            np.log10(f_centre)])


class LevelFrf:
    """Keeps the identification FRF, the warps measured at each level, and
    the network; gives the FRF predicted at a new response level.

        lf = LevelFrf(H_sysid, f, asd_sysid)
        lf.add(H_measured, asd_measured)          # after each level settles
        H_next = lf.predict(asd_target)            # before stepping up
    """

    def __init__(self, H_sysid, f, asd_sysid, per_octave: int = 12,
                 min_lines: int = 8, min_fit: float = 0.5):
        self.H0 = np.asarray(H_sysid)
        self.f = np.asarray(f, float)
        self.bands = octave_bands(self.f, per_octave, min_lines)
        self.fc = np.array([np.sqrt(self.f[b].min() * max(self.f[b].max(), 1e-9))
                            if self.f[b].min() > 0 else self.f[b].mean()
                            for b in self.bands])
        self.p0 = np.maximum(band_power(asd_sysid, self.bands), 1e-300)
        self.min_fit = min_fit
        self.X, self.y, self.wt = [], [], []
        self.net = None

    def add(self, H_meas, asd_meas):
        """A level's measured FRF and response ASDs (any units, the same as
        identification). Returns the measured kappa per band."""
        k, fit = estimate_warp(self.H0, H_meas, self.f, self.bands)
        ok = fit < self.min_fit
        pr = band_power(asd_meas, self.bands) / self.p0
        self.X.append(features(pr[ok], self.fc[ok]))
        self.y.append(np.log(k[ok]))
        self.wt.append(1 - fit[ok])
        self.net = WarpNet().fit(np.vstack(self.X), np.concatenate(self.y),
                                 sample_weight=np.concatenate(self.wt))
        return k

    def kappa(self, asd_target):
        if self.net is None:
            return np.ones(len(self.bands))
        pr = band_power(asd_target, self.bands) / self.p0
        return np.exp(self.net.predict(features(pr, self.fc)))

    def predict(self, asd_target):
        """The FRF expected when the controls respond at asd_target."""
        return warp_frf(self.H0, self.f, self.bands, self.kappa(asd_target))
