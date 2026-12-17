"""
cva_nn.py
=========
A neural network fitted to one record, and the local modes read from it.

The network predicts the next response sample from the last `lags` response
samples and the input over the same span and one sample ahead:

    y(t+1) = A x(t) + net(x(t)),   x = [y(t), ..., y(t-lags+1), u(t+1), ..., u(t-lags+1)]

The first term is an ordinary linear model fitted by least squares; the
network adds what a linear model cannot give. With the network switched off
(hidden = 0) this is the single linear model, the baseline.

    m = NarxModel.fit(u, y, fs)                    # train
    err = m.free_run_error(u, y, horizons)         # prediction many steps ahead
    modes = m.local_modes(u, y, at)                # poles and shapes at samples

Local modes. At any point of the record the fitted map can be linearised:
its slope with respect to the past responses is a local linear model. Put in
companion form, that model has eigenvalues (local poles: frequency and
damping) and eigenvectors (local mode shapes at the response channels).
They change from point to point where the system is nonlinear, and are the
same everywhere for the linear baseline.

PyTorch is needed only here; nothing else in the package imports this
module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


def _torch():
    """PyTorch, kept to one thread. Its thread pool deadlocks in a process
    that has already run the sweep's parallel workers, and a network this
    small gains nothing from more threads.

    scikit-learn is loaded first on purpose. PyTorch and scikit-learn each
    bring a copy of the OpenMP threading library, and the process aborts in
    scikit-learn's clustering if PyTorch's copy was loaded first."""
    try:
        import sklearn.cluster  # noqa: F401
    except ImportError:
        pass
    import torch
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    return torch


def _scale_free_class():
    """The module that wraps a network so it works on the shape of its
    input and scales the result by the input's size (see NarxModel.fit,
    scale_free). Built on first use, since PyTorch is loaded late."""
    if '_ScaleFree' not in globals():
        torch = _torch()

        class _ScaleFree(torch.nn.Module):
            def __init__(self, core, floor, level_input=True):
                super().__init__()
                self.core = core
                self.floor = float(floor)
                self.level_input = bool(level_input)

            def forward(self, x):
                s = torch.sqrt((x ** 2).mean(-1, keepdim=True)
                               + self.floor ** 2)
                if not self.level_input:
                    return s * self.core(x / s)
                return s * self.core(torch.cat([x / s, torch.log(s)], -1))

        _ScaleFree.__module__ = __name__
        _ScaleFree.__qualname__ = '_ScaleFree'
        globals()['_ScaleFree'] = _ScaleFree
    return globals()['_ScaleFree']


def __getattr__(name):
    # lets a saved scale-free model be loaded in a new process
    if name == '_ScaleFree':
        return _scale_free_class()
    raise AttributeError(name)


def _inputs(u, n: int):
    """The input as (n, n_in). None, or an array with no columns, is a
    model with no input: the response alone, as in a free decay."""
    if u is None:
        return np.zeros((n, 0))
    u = np.asarray(u, float)
    if u.size == 0:
        return np.zeros((n, 0))
    return u.reshape(n, -1)


def _level_weight(y, weight, span: int = 0):
    """A weight for each sample of the record, or None for equal weights.

    'level' : one over the local rms level (the responses scaled to unit
              rms, squared, averaged over the channels and over `span`
              samples; span 0 is a fortieth of the record). The error then
              counts as a share of the level at that time, so the quiet
              tail of a decay weighs as much as its loud start. A floor of
              2% of the highest level keeps a tail of pure noise from
              taking over.
    an array: used as given, one value per sample.

    The weights are scaled to a mean square of one."""
    if weight is None:
        return None
    y = np.asarray(y, float)
    if isinstance(weight, str):
        if weight != 'level':
            raise ValueError(f"weight must be None, 'level' or an array, "
                             f"not {weight!r}")
        span = int(span) or max(16, len(y) // 40)
        z2 = ((y / (y.std(0) + 1e-300)) ** 2).mean(1)
        c = np.concatenate([[0.0], np.cumsum(z2)])
        i = np.arange(len(y))
        a, b = np.clip(i - span // 2, 0, None), np.clip(i + span // 2 + 1,
                                                        None, len(y))
        e = np.sqrt((c[b] - c[a]) / (b - a))
        w = 1.0 / (e + 0.02 * e.max() + 1e-300)
    else:
        w = np.asarray(weight, float).ravel()
        if len(w) != len(y):
            raise ValueError('one weight per sample is needed')
    return w / np.sqrt(np.mean(w ** 2))


def _held_out(n: int, holdout: str = 'end', blocks: int = 20):
    """Which of n rows are kept back to choose the network by.

    'end'    : the last tenth. Right for a stationary record.
    'spread' : the last tenth of each of `blocks` equal stretches. For a
               transient, whose end is the quiet tail and not a fair sample
               of the record."""
    val = np.zeros(n, bool)
    if holdout == 'spread' and n >= 20 * blocks:
        edges = np.linspace(0, n, blocks + 1).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            val[b - max(1, (b - a) // 10):b] = True
    else:
        val[n - max(1, n // 10):] = True
    return val


def _delays(lags: int, delays=None):
    """The samples back from the target that the model sees: 1 .. lags, or
    the given list (sorted, each at least 1)."""
    if delays is None or len(delays) == 0:
        return tuple(range(1, int(lags) + 1))
    d = tuple(sorted({int(v) for v in delays}))
    if d[0] < 1:
        raise ValueError('a delay is a number of samples back, 1 or more')
    return d


def regressors(u, y, lags: int, delays=None):
    """Regression arrays for one-step prediction.

    Row k predicts sample t+1 = k + lags from
    [y(t), y(t-1), ..., y(t-lags+1), u(t+1), u(t), ..., u(t-lags+1)].
    Returns X (n, n_out*lags + n_in*(lags+1)), Y (n, n_out) and the sample
    index of each target.

    delays, if given, replaces the adjacent samples by the samples that
    many back from the target (1 is the last sample): the responses at
    those delays, and the input now and at those delays. The first target
    is then sample max(delays), and `lags` is not used."""
    y = np.asarray(y, float)
    u = _inputs(u, len(y))
    N = len(y)
    d = _delays(lags, delays)
    tgt = np.arange(d[-1], N)
    cols = [y[tgt - k] for k in d]
    cols += [u[tgt]] + [u[tgt - k] for k in d]
    return np.hstack(cols), y[tgt], tgt


@dataclass
class NarxModel:
    fs: float
    lags: int
    n_out: int
    n_in: int
    x_mean: np.ndarray
    x_std: np.ndarray
    y_std: np.ndarray
    A: np.ndarray                 # (n_out, n_x) linear part, scaled units
    b: np.ndarray                 # (n_out,)
    net: object = None            # torch module or None
    history: list = None          # validation error by epoch
    holdout: str = 'end'          # rows kept back to choose the network by
    delays: tuple = None          # samples back the model sees; None = 1..lags
    weight: object = None         # None, 'level' or per-sample (see fit)
    weight_span: int = 0
    scale_free: float = 0.0       # 0, or the floor of the scale (see fit)

    @property
    def taps(self):
        """The delays the model sees, in samples back from the target."""
        return _delays(self.lags, self.delays)

    @property
    def reach(self):
        """How far back the model sees: the history a prediction needs."""
        return self.taps[-1]

    # ------------------------------------------------------------------
    # fitting
    # ------------------------------------------------------------------
    @classmethod
    def fit(cls, u, y, fs: float, lags: int = 8, hidden: int = 128,
            layers: int = 3, epochs: int = 120, lr: float = 2e-3,
            batch: int = 1024, seed: int = 0, verbose: bool = False,
            steps: int = 1, tune_epochs: int = 30, holdout: str = 'end',
            delays=None, weight=None, weight_span: int = 0,
            scale_free: float = 0.0, level_input: bool = True):
        """
        u, y    : training input (N,) or (N, n_in) and responses (N, n_out).
        lags    : response samples the model sees. The local linear model
                  then has lags * n_out eigenvalues.
        hidden  : width of the network; 0 gives the single linear model.

        steps   : 1 trains on one-step prediction only. More than 1 follows
                  that with `tune`, which minimises the error over that many
                  steps run on the model's own predictions.
        holdout : which samples are kept back to choose the network by:
                  'end' (the last tenth) or 'spread' (short stretches all
                  along the record, for a transient). See _held_out.

        delays  : samples back from the target that the model sees, in
                  place of the adjacent 1 .. lags; for example
                  (1, 2, 3, 13, 25). `lags` is then their number. A few
                  adjacent delays and a few far ones let the model reach a
                  slow mode without the many coefficients that adjacent
                  lags over the same span would give the linear part.

        weight  : None counts every sample's error alike, so a decay is
                  fitted mostly where it is loud. 'level' counts each error
                  as a share of the local rms level (over `weight_span`
                  samples), for the linear part, the network and the
                  tuning; an array gives a weight per sample. See
                  _level_weight.

        scale_free : 0 gives the plain network. A positive number makes the
                  network work on the shape of what it sees: the scaled
                  regressors are divided by their rms size s, the network
                  is given that shape and log s, and its output is
                  multiplied by s. The same relative accuracy is then
                  asked at every level, where the plain network is exact
                  only where the record is loud. The number is the floor
                  of s, in rms units of the record (0.02 is a fair
                  value), below which the input is treated as noise.
                  On the records tried it did better without
                  weight='level' than with it.

        level_input : with scale_free, whether the network is also told
                  the size (log s). Without it the network behaves the
                  same at every level by construction, which is exact for
                  a joint that is only softer one way than the other and
                  wrong for a gap or a cubic spring.

        u may be None for a model with no input (a free decay).
        """
        delays = None if delays is None else _delays(lags, delays)
        if delays is not None:
            lags = len(delays)
        X, Y, tgt = regressors(u, y, lags, delays)
        w_all = _level_weight(y, weight, weight_span)
        w = None if w_all is None else w_all[tgt][:, None]
        y = np.asarray(y, float)
        n_out = y.shape[1]
        n_in = _inputs(u, len(y)).shape[1]
        xm, xs = X.mean(0), X.std(0) + 1e-300
        ys = Y.std(0) + 1e-300
        Xs, Ys = (X - xm) / xs, Y / ys
        # linear part by least squares
        G = np.hstack([Xs, np.ones((len(Xs), 1))])
        coef = (np.linalg.lstsq(G, Ys, rcond=None)[0] if w is None
                else np.linalg.lstsq(G * w, Ys * w, rcond=None)[0])
        m = cls(fs=fs, lags=lags, n_out=n_out, n_in=n_in, x_mean=xm,
                x_std=xs, y_std=ys, A=coef[:-1].T.copy(), b=coef[-1].copy(),
                history=[], holdout=holdout, delays=delays,
                weight=weight, weight_span=int(weight_span),
                scale_free=float(scale_free))
        if hidden <= 0:
            return m

        torch = _torch()
        from torch import nn
        torch.manual_seed(seed)
        torch.set_default_dtype(torch.float64)
        mods, width = [], Xs.shape[1] + (1 if scale_free and level_input
                                         else 0)
        for _ in range(layers):
            mods += [nn.Linear(width, hidden), nn.Tanh()]
            width = hidden
        last = nn.Linear(width, n_out)
        nn.init.zeros_(last.weight)             # start as the linear model
        nn.init.zeros_(last.bias)
        net = nn.Sequential(*mods, last)
        if scale_free:
            net = _scale_free_class()(net, scale_free, level_input)
        m.net = net

        # the network learns what the linear part leaves, in units of that
        # remainder, so a small nonlinear part is not lost in the scaling
        R = Ys - (Xs @ m.A.T + m.b)
        m._r_std = (R if w is None else R * w).std(0) + 1e-300
        n = len(Xs)
        held = _held_out(n, holdout)            # kept back for validation
        vi = torch.from_numpy(np.flatnonzero(held))
        Xt = torch.from_numpy(Xs)
        Rt = torch.from_numpy(R / m._r_std)
        Wt = torch.from_numpy(np.ones((len(Xs), 1)) if w is None else w)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best, best_state = np.inf, None
        idx_all = np.flatnonzero(~held)
        rng = np.random.default_rng(seed)
        for ep in range(epochs):
            net.train()
            rng.shuffle(idx_all)
            for i in range(0, len(idx_all), batch):
                j = torch.from_numpy(np.sort(idx_all[i:i + batch]))
                loss = (((net(Xt[j]) - Rt[j]) * Wt[j]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                v = float((((net(Xt[vi]) - Rt[vi]) * Wt[vi]) ** 2).mean())
            m.history.append(v)
            if v < best:
                best = v
                best_state = {k: t.clone() for k, t in
                              net.state_dict().items()}
            if verbose and (ep % 10 == 0 or ep == epochs - 1):
                print(f'    epoch {ep:3d}: remainder left {v:.4f} '
                      f'(1 = the linear model)')
        net.load_state_dict(best_state)
        net.eval()
        if steps > 1:
            m.tune(u, y, steps, epochs=tune_epochs, batch=batch, seed=seed,
                   verbose=verbose)
        return m

    def tune(self, u, y, steps: int, epochs: int = 30, lr: float = 3e-4,
             batch: int = 1024, seed: int = 0, clip: float = 1.0,
             cap: float = 0.0, retry: float = 30.0,
             verbose: bool = False):
        """Continue training the network to minimise the error over `steps`
        samples run on the model's own predictions, each run started from
        the measured record. The linear part is left as fitted.

        Keep `steps` small (2 to 10). The error is each channel's error as
        a share of its rms response, averaged over the steps of the run.
        Over long runs a system that is chaotic
        cannot be followed sample for sample by any model, and the
        gradients grow with the length of the run.

        cap, if set, limits how much one sample of one run can count, in
        rms responses (it did not help on the records tried). If no epoch
        improves on the starting network the tuning is repeated once with
        the step size divided by `retry`.

        The network kept is the one with the lowest error over `steps` on
        the held-out part of the record (see _held_out), the starting
        network included, so
        the result is never worse than the start by that measure.
        Returns that error before and after."""
        if self.net is None:
            raise ValueError('the single linear model has nothing to tune')
        torch = _torch()
        D, M, net = self.taps, self.reach, self.net
        y = np.asarray(y, float)
        yt = torch.from_numpy(y)
        ut = torch.from_numpy(_inputs(u, len(y)))
        # error as a share of each channel's response, the measure the free
        # run is judged by. (Scaling by the one-step remainder instead put
        # nearly all the weight on the channels the linear part fits best.)
        scale = torch.from_numpy(self.y_std)
        w_all = _level_weight(y, self.weight, self.weight_span)
        wt = None if w_all is None else torch.from_numpy(w_all)[:, None]
        tgt = np.arange(M, len(y) - steps + 1)
        held = _held_out(len(tgt), self.holdout)
        val = torch.from_numpy(tgt[held])
        # a training run must not reach into a held-out stretch
        near = held.copy()
        vpos = np.flatnonzero(held)
        for s in range(1, steps + 1):
            near[np.maximum(vpos - s, 0)] = True
        idx_all = tgt[~near].copy()

        def run_loss(t0, k):
            hist = [yt[t0 - 1 - i] for i in range(M)]
            tot = 0.0
            for s in range(k):
                x = torch.cat([hist[d - 1] for d in D] + [ut[t0 + s]]
                              + [ut[t0 + s - d] for d in D], dim=1)
                pred = self._forward_t(x)
                e2 = ((pred - yt[t0 + s]) / scale) ** 2
                if wt is not None:
                    e2 = e2 * wt[t0 + s] ** 2
                if cap:
                    e2 = torch.clamp(e2, max=cap * cap)
                tot = tot + e2.mean()
                hist = [pred] + hist[:-1]
            return tot / k

        def validate():
            net.eval()
            with torch.no_grad():
                tot = sum(float(run_loss(val[i:i + 8192], steps))
                          * len(val[i:i + 8192])
                          for i in range(0, len(val), 8192)) / len(val)
            return tot if np.isfinite(tot) else np.inf

        start = best = validate()
        best_state = {k: t.clone() for k, t in net.state_dict().items()}
        # the run is lengthened in stages, each started from the best network
        # so far and with the step size raised gradually. Going straight to
        # the full run at the full step size can knock a model that is close
        # to unstable into one that blows up, and it does not come back.
        stages = [k for k in (2, 3, 5, 7) if k < steps] + [steps]
        per = max(1, epochs // len(stages))
        rng = np.random.default_rng(seed)
        n_batch = int(np.ceil(len(idx_all) / batch))
        ep = 0
        for si, k in enumerate(stages):
            n_ep = per if si < len(stages) - 1 else epochs - per * si
            n_ep = max(n_ep, 1)
            net.load_state_dict(best_state)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            total, done = n_ep * n_batch, 0
            for _ in range(n_ep):
                net.train()
                rng.shuffle(idx_all)
                for i in range(0, len(idx_all), batch):
                    # warm up over the first epoch, then a cosine decay
                    w = min(1.0, (done + 1) / n_batch)
                    c = 0.5 * (1 + np.cos(np.pi * done / total))
                    for g in opt.param_groups:
                        g['lr'] = lr * w * c
                    loss = run_loss(torch.from_numpy(
                        np.sort(idx_all[i:i + batch])), k)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
                    opt.step()
                    done += 1
                v = validate()
                if v < best:
                    best = v
                    best_state = {n: t.clone() for n, t in
                                  net.state_dict().items()}
                if verbose:
                    print(f'    tune epoch {ep:3d}, runs of {k}: error over '
                          f'{steps} steps {v:.3e} (start {start:.3e})',
                          flush=True)
                ep += 1
        net.load_state_dict(best_state)
        net.eval()
        if best >= start and retry > 1:
            # nothing gained: a model near instability needs far smaller
            # steps (cubic ss at 5x level gains only at about 1e-5)
            if verbose:
                print(f'    no gain at step size {lr:.0e}; trying '
                      f'{lr / retry:.0e}', flush=True)
            return self.tune(u, y, steps, epochs=epochs, lr=lr / retry,
                             batch=batch, seed=seed, clip=clip, cap=cap,
                             retry=0.0, verbose=verbose)
        return start, best

    # ------------------------------------------------------------------
    # prediction
    # ------------------------------------------------------------------
    def _forward_t(self, x):
        """Physical-unit regressors (tensor) -> next response (tensor)."""
        torch = _torch()
        xs = (x - torch.from_numpy(self.x_mean)) / torch.from_numpy(self.x_std)
        out = xs @ torch.from_numpy(self.A).T + torch.from_numpy(self.b)
        if self.net is not None:
            out = out + self.net(xs) * torch.from_numpy(self._r_std)
        return out * torch.from_numpy(self.y_std)

    def predict(self, X):
        """Next response for rows of regressors (numpy)."""
        Xs = (np.asarray(X, float) - self.x_mean) / self.x_std
        out = Xs @ self.A.T + self.b
        if self.net is not None:
            torch = _torch()
            with torch.no_grad():
                out = out + (self.net(torch.from_numpy(Xs)).numpy()
                             * self._r_std)
        return out * self.y_std

    def one_step_error(self, u, y):
        """rms one-step error over rms response, per channel."""
        X, Y, _ = regressors(u, y, self.lags, self.delays)
        return np.sqrt(np.mean((self.predict(X) - Y) ** 2, axis=0)) / Y.std(0)

    def free_run(self, u, y, starts: Sequence[int], steps: int):
        """Run `steps` samples ahead from each start on the model's own
        predictions, driven by the measured input. Returns
        (n_starts, steps, n_out) predictions for samples start..start+steps-1.
        """
        D, M = self.taps, self.reach
        y = np.asarray(y, float)
        u2 = _inputs(u, len(y))
        starts = np.asarray(starts)
        hist = [y[starts - 1 - k] for k in range(M)]
        out = np.empty((len(starts), steps, self.n_out))
        for s in range(steps):
            x = np.hstack([hist[d - 1] for d in D] + [u2[starts + s]]
                          + [u2[starts + s - d] for d in D])
            pred = self.predict(x)
            pred = np.clip(pred, -1e6 * self.y_std, 1e6 * self.y_std)
            out[:, s] = pred
            hist = [pred] + hist[:-1]
        return out

    def free_run_error(self, u, y, horizons: Sequence[int],
                       every: Optional[int] = None):
        """rms error over rms response (all channels) after each horizon,
        averaged over start points spaced `every` samples apart. 1 means
        the prediction is no better than predicting zero."""
        y = np.asarray(y, float)
        H = int(max(horizons))
        every = every or max(H // 2, 1)
        starts = np.arange(self.reach, len(y) - H, every)
        P = self.free_run(u, y, starts, H)
        scale = y.std(0)
        err = []
        for h in horizons:
            e = (P[:, h - 1] - y[starts + h - 1]) / scale
            err.append(float(np.sqrt(np.mean(e ** 2))))
        return np.array(err), len(starts)

    # ------------------------------------------------------------------
    # local linear models
    # ------------------------------------------------------------------
    def local_slopes(self, u, y, at: Sequence[int]):
        """Slope of the next response with respect to the past responses at
        the given target samples: (n, n_out, n_out*lags), physical units."""
        L, n_out = self.lags, self.n_out
        y = np.asarray(y, float)
        u2 = _inputs(u, len(y))
        at = np.asarray(at)
        D = self.taps
        X = np.hstack([y[at - d] for d in D] + [u2[at]]
                      + [u2[at - d] for d in D])
        ny = n_out * L
        scale = self.y_std[:, None] / self.x_std[None, :ny]
        if self.net is None:
            J = np.broadcast_to(self.A[:, :ny] * scale,
                                (len(at), n_out, ny)).copy()
            return J
        torch = _torch()
        from torch.func import jacrev, vmap
        Xs = torch.from_numpy((X - self.x_mean) / self.x_std)
        jac = vmap(jacrev(lambda x: self.net(x)))
        Jn = np.concatenate([jac(Xs[i:i + 4096]).detach().numpy()[:, :, :ny]
                             for i in range(0, len(Xs), 4096)])
        Js = self.A[None, :, :ny] + Jn * self._r_std[None, :, None]
        return Js * scale[None]

    def averaged_slopes(self, u, y, at: Sequence[int], average: int,
                        step: int = 4):
        """local_slopes averaged over `average` samples centred on each
        target sample (every `step`-th sample is used). A slope at one
        instant is the system's stiffness at that point of the vibration
        cycle; the average over a window is what a model fitted to that
        window sees."""
        at = np.asarray(at)
        lo, hi = self.reach + 1, len(y) - 1
        grid = np.arange(lo, hi + 1, step)
        J = self.local_slopes(u, y, grid)
        c = np.concatenate([np.zeros((1,) + J.shape[1:]), np.cumsum(J, 0)])
        a = np.clip(np.searchsorted(grid, at - average // 2), 0, len(grid) - 1)
        b = np.clip(np.searchsorted(grid, at + average // 2), a + 1,
                    len(grid))
        return (c[b] - c[a]) / (b - a)[:, None, None]

    def secant_slopes(self, u, y, at: Sequence[int], span: int):
        """The linear model that best reproduces the network over `span`
        samples centred on each target sample: a least squares fit to the
        network's own predictions there. Same layout as local_slopes.

        This is not the average of the slopes. Averaged slopes weigh every
        instant of the cycle alike; a least squares fit weighs each by the
        size of the motion, as a linear model fitted to the measured window
        does, and it is this model whose pole is the frequency the response
        is seen to oscillate at. For a cubic spring the averaged slopes
        overstate the shift in frequency with amplitude about twofold."""
        y = np.asarray(y, float)
        X, _, tgt = regressors(u, y, self.lags, self.delays)
        Xs = (X - self.x_mean) / self.x_std
        P = self.predict(X) / self.y_std
        ny = self.n_out * self.lags
        scale = self.y_std[:, None] / self.x_std[None, :ny]
        G = np.hstack([Xs, np.ones((len(Xs), 1))])
        out = np.empty((len(at), self.n_out, ny))
        for i, c in enumerate(np.asarray(at)):
            a = np.searchsorted(tgt, c - span // 2)
            b = max(np.searchsorted(tgt, c + span // 2), a + 1)
            coef = np.linalg.lstsq(G[a:b], P[a:b], rcond=None)[0]
            out[i] = coef[:ny].T * scale
        return out

    def full_slopes(self, J):
        """Slopes laid out over every sample back to `reach`, zero at the
        delays the model does not see: (..., n_out, n_out*reach). With
        adjacent lags this is J unchanged."""
        n_out, D = self.n_out, self.taps
        J = np.asarray(J)[..., :n_out * len(D)]
        if D == tuple(range(1, len(D) + 1)):
            return J
        out = np.zeros(J.shape[:-1] + (n_out * D[-1],))
        for i, d in enumerate(D):
            out[..., (d - 1) * n_out:d * n_out] = \
                J[..., i * n_out:(i + 1) * n_out]
        return out

    def local_modes(self, u, y, at: Sequence[int], f_max: float = None,
                    zeta_max: float = 0.2, average: int = 0,
                    method: str = 'tangent'):
        """Local poles and mode shapes at the given target samples.

        average : 0 linearises at each sample alone. A number of samples
                  averages the slopes over that span first
                  (averaged_slopes), which is the fair comparison with a
                  model fitted to a window of that length.
        method  : 'tangent' reads the slopes of the network (averaged over
                  `average`). 'secant' fits a linear model to the network's
                  predictions over `average` samples (secant_slopes); its
                  poles are the frequencies the response oscillates at, and
                  are the ones to set beside a linear fit to a window or a
                  measured frequency.

        The local linear model y(t+1) = sum_k A_k y(t-k) is put in companion
        form; each eigenvalue lam with eigenvector [phi lam^(L-1), ..., phi]
        is a local pole with shape phi at the response channels.

        Returns a list (one per sample) of dicts: freq (Hz), zeta, pole,
        shape (n_modes, n_out) complex, unit length, largest component
        real; oscillatory poles only, one of each conjugate pair."""
        L, n_out = self.reach, self.n_out
        f_max = f_max or self.fs / 2
        if method == 'secant':
            if average <= 2 * L * n_out:
                raise ValueError('the secant model needs `average`, a span '
                                 'of samples well above the coefficients')
            J = self.secant_slopes(u, y, at, average)
        elif method != 'tangent':
            raise ValueError(f"method must be 'tangent' or 'secant', "
                             f"not {method!r}")
        else:
            J = (self.averaged_slopes(u, y, at, average) if average > 1
                 else self.local_slopes(u, y, at))
        # spaced delays: the companion form covers every sample back to the
        # furthest, so it has more poles than the model has coefficients
        J = self.full_slopes(J)
        ny = n_out * L
        shift = np.zeros((ny, ny))
        shift[n_out:, :ny - n_out] = np.eye(ny - n_out)
        out = []
        for Jt in J:
            Ac = shift.copy()
            Ac[:n_out] = Jt
            lam, V = np.linalg.eig(Ac)
            keep = (np.imag(lam) > 0.01 * np.abs(lam)) & (np.abs(lam) > 0)
            lam, V = lam[keep], V[:, keep]
            s = np.log(lam) * self.fs
            freq = np.abs(s) / (2 * np.pi)
            zeta = -np.real(s) / (np.abs(s) + 1e-300)
            good = ((freq > 0.5) & (freq < f_max) & (zeta < zeta_max)
                    & (np.abs(lam) <= 1.0005))
            order = np.argsort(freq[good])
            phi = V[ny - n_out:, good].T[order]       # bottom block = phi
            if len(phi):
                k = np.argmax(np.abs(phi), axis=1)
                ph = phi[np.arange(len(phi)), k]
                phi = phi * (np.conj(ph) / np.abs(ph))[:, None]
                phi = phi / np.linalg.norm(phi, axis=1, keepdims=True)
            out.append(dict(freq=freq[good][order], zeta=zeta[good][order],
                            pole=lam[good][order], shape=phi))
        return out


def track(modes, ref_freq, tol: float = 0.03):
    """Follow reference frequencies through a list of local_modes results.
    Returns freq, zeta (n, n_ref) and shape (n, n_ref, n_out), NaN where no
    local pole lies within tol of the reference."""
    ref = np.asarray(ref_freq, float)
    n = len(modes)
    n_out = next((m['shape'].shape[1] for m in modes if len(m['freq'])), 1)
    F = np.full((n, len(ref)), np.nan)
    Z = np.full_like(F, np.nan)
    S = np.full((n, len(ref), n_out), np.nan + 0j)
    for i, m in enumerate(modes):
        if len(m['freq']) == 0:
            continue
        for j, r in enumerate(ref):
            d = np.abs(m['freq'] - r)
            k = int(np.argmin(d))
            if d[k] < tol * r:
                F[i, j], Z[i, j], S[i, j] = (m['freq'][k], m['zeta'][k],
                                             m['shape'][k])
    return F, Z, S
