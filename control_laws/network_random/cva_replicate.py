"""
cva_replicate.py
================
Can a neural network model trained on random-excitation records reproduce
the response to a new random input?

The model is cva_nn.NarxModel, trained on records at several excitation
levels and then run in free-run (simulation) mode on a new input: it is
started from the first few measured samples and from then on sees only the
measured input and its own past predictions, as a simulation would. That is
the honest test. One-step-ahead prediction always looks excellent, because
the model is handed the measured response at every step, and it hides drift.

    m = fit_levels([(u1, y1), (u2, y2), (u3, y3)], fs, lags=8, hidden=128)
    p = free_run_record(m, u_new, y_new)
    c = compare(y_new, p, fs, skip=m.reach)
    c.nrmse, c.psd_db, ...

What to expect (see run_nn_replicate.py for the study):

  * linear system: the waveform is reproduced almost exactly at any level
    the model has seen and in between, since the model only has to learn the
    impulse response;
  * weakly or strongly nonlinear, not chaotic: the waveform is reproduced
    well inside the trained range of levels; above the highest trained level
    the error grows quickly;
  * chaotic (conditional Lyapunov exponent > 0, see cva_chaos): no model can
    follow the waveform for more than a few Lyapunov times, the true system
    itself cannot when started from a slightly different state, so the
    target is the statistics: PSD, rms, peaks and kurtosis.

PyTorch is needed for the network (hidden > 0), not for the linear model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis

from cva_nn import NarxModel, _delays


# ---------------------------------------------------------------------------
# training on several records
# ---------------------------------------------------------------------------
def join_records(records: Sequence, guard: int):
    """Stack records (u, y) end to end for training.

    Returns u, y and a weight per sample that is zero for the first `guard`
    samples of every record, so no regression row (or tuning run) that
    reaches back across a join between two records is counted.
    """
    us, ys, ws = [], [], []
    for u, y in records:
        y = np.asarray(y, float)
        y = y.reshape(len(y), -1)
        u = np.asarray(u, float).reshape(len(y), -1)
        w = np.ones(len(y))
        w[:guard] = 0.0
        us.append(u)
        ys.append(y)
        ws.append(w)
    return np.vstack(us), np.vstack(ys), np.concatenate(ws)


def fit_levels(records: Sequence, fs: float, lags: int = 8,
               hidden: int = 128, steps: int = 10, delays=None,
               **fit_kw) -> NarxModel:
    """A NarxModel trained on several records at once, for example the same
    system at three excitation levels.

    records : list of (u, y), input (N,) or (N, n_in) and responses
              (N, n_out). The records may differ in length.
    steps   : the network is trained one step ahead and then tuned over
              this many steps run on its own predictions (NarxModel.tune).
    Other keywords go to NarxModel.fit (epochs, tune_epochs, seed, ...).
    The rows at the joins between records are given zero weight.
    """
    reach = _delays(lags, delays)[-1]
    u, y, w = join_records(records, guard=reach + max(int(steps), 1))
    return NarxModel.fit(u, y, fs, lags=lags, hidden=hidden, delays=delays,
                         steps=steps if hidden > 0 else 1, weight=w,
                         **fit_kw)


def free_run_record(model: NarxModel, u, y):
    """Simulate the whole record: start from the first `model.reach`
    measured samples, then run on the measured input and the model's own
    predictions to the end. Returns (N, n_out); the first `reach` samples
    are the measured ones the run was started from."""
    y = np.asarray(y, float)
    y = y.reshape(len(y), -1)
    M = model.reach
    out = y.copy()
    out[M:] = model.free_run(u, y, [M], len(y) - M)[0]
    return out


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
@dataclass
class Comparison:
    """Predicted against actual, per channel."""
    nrmse:     np.ndarray     # rms error over rms actual (0 exact, ~1.4 unrelated)
    fit:       np.ndarray     # 100 (1 - nrmse), percent
    corr:      np.ndarray     # correlation coefficient
    rms_ratio: np.ndarray     # rms predicted over rms actual
    peak_ratio: np.ndarray    # largest |predicted| over largest |actual|
    kurt_act:  np.ndarray     # kurtosis (3 for a Gaussian)
    kurt_pred: np.ndarray
    psd_db:    np.ndarray     # mean |PSD ratio| in dB over the band with content
    f:         np.ndarray     # PSD frequencies, Hz
    psd_act:   np.ndarray     # (n_f, n_out)
    psd_pred:  np.ndarray

    def row(self, ch: int = None) -> str:
        """One line of the table: channel ch, or the mean over channels."""
        def g(v):
            return float(np.mean(v) if ch is None else v[ch])
        return (f"{g(self.nrmse) * 100:7.1f}% {g(self.corr):6.3f} "
                f"{g(self.rms_ratio):6.3f} {g(self.peak_ratio):6.2f} "
                f"{g(self.kurt_act):5.2f}/{g(self.kurt_pred):5.2f} "
                f"{g(self.psd_db):6.2f}")

    HEADER = ("  nrmse    corr  rms p/a  peak  kurt a/p  PSD dB")


def compare(actual, pred, fs: float, skip: int = 0, nperseg: int = None,
            floor_db: float = 30.0) -> Comparison:
    """Score a free-run prediction against the actual response.

    skip     : samples at the start left out (the start-up of the run).
    floor_db : the PSD error is averaged over the frequencies where the
               actual PSD is within this many dB of its peak, so the empty
               band above the excitation does not count.
    """
    a = np.asarray(actual, float)
    p = np.asarray(pred, float)
    a = a.reshape(len(a), -1)[skip:]
    p = p.reshape(len(p), -1)[skip:]
    e = p - a
    nrmse = np.sqrt((e ** 2).mean(0)) / a.std(0)
    corr = np.array([np.corrcoef(a[:, k], p[:, k])[0, 1]
                     for k in range(a.shape[1])])
    nper = nperseg or min(len(a) // 8, 4096)
    nper = max(int(2 ** np.floor(np.log2(max(nper, 16)))), 16)
    f, Sa = welch(a, fs, nperseg=nper, axis=0)
    _, Sp = welch(p, fs, nperseg=nper, axis=0)
    psd_db = np.empty(a.shape[1])
    for k in range(a.shape[1]):
        band = Sa[:, k] > Sa[:, k].max() * 10 ** (-floor_db / 10)
        band[0] = False
        r = 10 * np.log10((Sp[band, k] + 1e-300) / (Sa[band, k] + 1e-300))
        psd_db[k] = np.mean(np.abs(r))
    return Comparison(nrmse=nrmse, fit=100 * (1 - nrmse), corr=corr,
                      rms_ratio=p.std(0) / a.std(0),
                      peak_ratio=np.abs(p).max(0) / np.abs(a).max(0),
                      kurt_act=kurtosis(a, axis=0, fisher=False),
                      kurt_pred=kurtosis(p, axis=0, fisher=False),
                      psd_db=psd_db, f=f, psd_act=Sa, psd_pred=Sp)


def error_growth(actual, pred, fs: float, skip: int = 0,
                 window: float = None):
    """Running rms error over running rms actual, in windows of `window`
    seconds (default a fiftieth of the record). Shows whether the error
    stays level (a stable, accurate model), grows steadily (drift), or
    jumps to about 1.4 and stays there (the waveform is lost, as it must
    be for a chaotic system). Returns window centres (s) and the ratio."""
    a = np.asarray(actual, float)
    p = np.asarray(pred, float)
    a = a.reshape(len(a), -1)[skip:]
    p = p.reshape(len(p), -1)[skip:]
    n = max(int(round((window or len(a) / fs / 50) * fs)), 2)
    k = len(a) // n
    e2 = ((p - a)[:k * n] ** 2).reshape(k, n, -1).mean((1, 2))
    a2 = (a[:k * n] ** 2).reshape(k, n, -1).mean((1, 2))
    t = (skip + (np.arange(k) + 0.5) * n) / fs
    return t, np.sqrt(e2 / (a2 + 1e-300))
