"""
cva_inverse.py
==============
The inverse problem: given a target response waveform, find the input that
produces it. This is drive-file estimation, as in time waveform replication
(TWR) on a shaker table, with a nonlinear model in place of the FRF.

Three tools, meant to be used together:

  narx_frf(lin_model, f)             the FRF of a linear NARX model fitted
                                     to the training records (parametric,
                                     so lightly damped modes are resolved)
  estimate_frf(records, fs)          the FRF matrix H(f) by H1, for when
                                     the records are long enough
  frf_drive(H, f, fs, target)        the linear inverse: U = H+ Y, with
                                     Tikhonov regularisation so the drive
                                     does not blow up at antiresonances
  solve_drive(model, target, ...)    the nonlinear inverse: the drive is
                                     adjusted by gradient descent until the
                                     network's free run matches the target
  twr_iterate(system, H, f, target)  classic TWR on a system you can run:
                                     drive, measure, correct with the
                                     inverse FRF, repeat

The usual workflow is solve_drive on the trained network (offline, no test
time), started from frf_drive; then apply that drive to the real system and,
if needed, finish with one or two twr_iterate passes started from it.

    lin = fit_levels(train_records, fs, lags=8, hidden=0)   # cva_replicate
    H = lambda f: narx_frf(lin, f)
    u0 = frf_drive(H, None, fs, target)
    sol = solve_drive(net, target, u_init=u0, u_limit=peak_trained)
    y = run_true_system(sol.u)                    # the check
    hist = twr_iterate(run_true_system, H, None, fs, target, u0=sol.u)

How the solver works. The network is a NARX model: each response sample
comes from the past responses and the input. The record is cut into
overlapping windows. Each window is started from the target's own history
(if the drive is right, the response is the target, so that history is
what the true response would be) and run on the network's own predictions
for `window` samples. The error over all windows is reduced by Adam on the
drive. Short windows keep the gradients bounded, as in multiple shooting;
the overlap means every drive sample is judged by the response it causes
for at least half a window.

The drive is kept inside the band the model was trained over (Fourier
coefficients outside it are held at zero), its size is penalised lightly
(`reg`, which also stops it blowing up where the system barely responds),
and it can be limited to a peak `u_limit`, so the network is not asked to
predict at levels it has never seen.

Limits
  * linear system: exact up to the regularisation, except where the FRF
    is near zero (antiresonances): those frequencies cost a large force
    for little response, so the regularisation gives up a little there.
  * more outputs than inputs: a least-squares fit, unless the target came
    from the system itself.
  * nonlinear, not chaotic: works inside the trained range of levels.
  * chaotic: the waveform cannot be held for long by any drive; match the
    PSD and statistics instead.

PyTorch is needed for solve_drive, not for the FRF tools.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.signal import csd, welch

from cva_nn import _inputs, _torch


# ---------------------------------------------------------------------------
# the linear inverse (FRF), as TWR uses it
# ---------------------------------------------------------------------------
@dataclass
class Frf:
    f: np.ndarray        # (n_f,) Hz
    H: np.ndarray        # (n_f, n_out, n_in) complex
    coh: np.ndarray      # (n_f, n_out) ordinary coherence with input 0


def estimate_frf(records: Sequence, fs: float, nperseg: int = None) -> Frf:
    """H1 estimate of the FRF matrix from records (u, y), the spectra
    averaged over all records. u (N,) or (N, n_in), y (N, n_out)."""
    recs = []
    for u, y in records:
        y = np.asarray(y, float)
        y = y.reshape(len(y), -1)
        recs.append((_inputs(u, len(y)), y))
    n_in, n_out = recs[0][0].shape[1], recs[0][1].shape[1]
    nper = nperseg or min(min(len(y) for _, y in recs) // 8, 4096)
    nper = int(2 ** np.floor(np.log2(max(nper, 16))))
    Guu = Gyu = Gyy = 0.0
    for u, y in recs:
        f, _ = welch(u[:, 0], fs, nperseg=nper)
        uu = np.empty((len(f), n_in, n_in), complex)
        yu = np.empty((len(f), n_out, n_in), complex)
        for i in range(n_in):
            for j in range(n_in):
                uu[:, i, j] = csd(u[:, i], u[:, j], fs, nperseg=nper)[1]
            for k in range(n_out):
                yu[:, k, i] = csd(u[:, i], y[:, k], fs, nperseg=nper)[1]
        Guu = Guu + uu
        Gyu = Gyu + yu
        Gyy = Gyy + welch(y, fs, nperseg=nper, axis=0)[1]
    H = Gyu @ np.linalg.pinv(Guu)
    coh = (np.abs(Gyu[:, :, 0]) ** 2
           / (Guu[:, 0, 0].real[:, None] * Gyy + 1e-300))
    return Frf(f=f, H=H, coh=coh)


def narx_frf(model, f):
    """The FRF of the LINEAR part of a NarxModel (a model fitted with
    hidden=0 is all linear part), at frequencies f (Hz):
        H(z) = (I - sum_d Ay_d z^-d)^-1 (Bu_0 + sum_d Bu_d z^-d).
    A parametric FRF has no frequency resolution limit, which matters for
    lightly damped modes: an H1 estimate from a few seconds of data cannot
    resolve a 0.3%-damped mode, and TWR corrections through it diverge.
    Returns (n_f, n_out, n_in) complex."""
    D, no, ni = model.taps, model.n_out, model.n_in
    C = model.A * model.y_std[:, None] / model.x_std[None, :]
    z = np.exp(-2j * np.pi * np.asarray(f, float) / model.fs)
    nd = len(D)
    Ay = [C[:, k * no:(k + 1) * no] for k in range(nd)]
    o = nd * no
    B0 = C[:, o:o + ni]
    Bu = [C[:, o + ni + k * ni:o + ni + (k + 1) * ni] for k in range(nd)]
    H = np.empty((len(z), no, ni), complex)
    eye = np.eye(no)
    for j, zj in enumerate(z):
        P = eye - sum(Ay[k] * zj ** D[k] for k in range(nd))
        Q = B0 + sum(Bu[k] * zj ** D[k] for k in range(nd))
        H[j] = np.linalg.solve(P, Q)
    return H


def _H_on_grid(H, f, n: int, fs: float):
    """The FRF on the rfft grid of an n-sample record: H(fgrid) if H is a
    function, else H interpolated from the frequencies f."""
    fg = np.fft.rfftfreq(n, 1.0 / fs)
    if callable(H):
        return fg, H(fg)
    Hg = np.empty((len(fg),) + H.shape[1:], complex)
    for k in range(H.shape[1]):
        for i in range(H.shape[2]):
            Hg[:, k, i] = (np.interp(fg, f, H[:, k, i].real)
                           + 1j * np.interp(fg, f, H[:, k, i].imag))
    return fg, Hg


def frf_drive(H, f, fs: float, target, reg: float = 1e-3,
              band=None, weights=None, pad: int = 2):
    """The drive that the linear model H says gives `target`:
    U(f) = (H* W H + eps I)^-1 H* W Y(f), per frequency.

    H, f  : the FRF (n_f, n_out, n_in) at frequencies f, interpolated to
            the record's frequencies; or a function of frequency giving
            it, such as lambda f: narx_frf(lin_model, f) (f is then not
            used).
    reg   : eps as a fraction of the mean of |H|^2 over the band. It keeps
            the drive finite where H is nearly zero (antiresonances) and
            outside the band the FRF was measured over.
    band  : (f_lo, f_hi) Hz; the drive is zero outside it. Default: all.
    weights : (n_out,) weight per response channel (default 1 / rms of
            each target channel, so every channel counts alike).
    pad   : the record is padded with zeros to pad times its length before
            the FFT, so the inverse is not circular (the response of a
            lightly damped system rings past the end of the record).
    Returns the drive, (N, n_in)."""
    y = np.asarray(target, float)
    y = y.reshape(len(y), -1)
    N = len(y)
    n = int(pad * N)
    y = np.vstack([y, np.zeros((n - N, y.shape[1]))])
    fg, Hg = _H_on_grid(H if callable(H) else np.asarray(H),
                        None if f is None else np.asarray(f), n, fs)
    w = (1.0 / (y[:N].std(0) + 1e-300) if weights is None
         else np.asarray(weights, float))
    Y = np.fft.rfft(y, axis=0) * w
    Hw = Hg * w[None, :, None]
    inb = np.ones(len(fg), bool) if band is None else \
        (fg >= band[0]) & (fg <= band[1])
    eps = reg * np.mean(np.sum(np.abs(Hw[inb]) ** 2, axis=1))
    n_in = Hg.shape[2]
    U = np.zeros((len(fg), n_in), complex)
    for j in np.flatnonzero(inb):
        Hj = Hw[j]
        U[j] = np.linalg.solve(Hj.conj().T @ Hj + eps * np.eye(n_in),
                               Hj.conj().T @ Y[j])
    return np.fft.irfft(U, n=n, axis=0)[:N]


def input_band(records: Sequence, fs: float, floor_db: float = 40.0):
    """The band the training inputs cover: (f_lo, f_hi) where the summed
    input PSD is within floor_db of its peak."""
    S = 0.0
    for u, _ in records:
        u = np.asarray(u, float)
        u = u.reshape(len(u), -1)
        nper = int(2 ** np.floor(np.log2(max(min(len(u) // 8, 4096), 16))))
        f, P = welch(u, fs, nperseg=nper, axis=0)
        S = S + P.sum(1)
    ok = np.flatnonzero(S > S.max() * 10 ** (-floor_db / 10))
    return float(f[ok[0]]), float(f[ok[-1]])


# ---------------------------------------------------------------------------
# the nonlinear inverse, through the network
# ---------------------------------------------------------------------------
@dataclass
class DriveSolution:
    u: np.ndarray                 # (N, n_in) the drive
    pred: np.ndarray              # (N, n_out) network free run on it
    history: list = field(default_factory=list)   # loss per iteration
    seconds: float = 0.0


class _Stepper:
    """The model's one-step map on tensors, with its constants cached."""

    def __init__(self, model):
        torch = _torch()
        T = lambda a: torch.as_tensor(np.asarray(a, float))  # noqa: E731
        self.xm, self.xs = T(model.x_mean), T(model.x_std)
        self.A, self.b = T(model.A).T, T(model.b)
        self.ys = T(model.y_std)
        self.rs = T(getattr(model, '_r_std', np.ones(model.n_out)))
        self.net = model.net
        self.D = model.taps

    def __call__(self, x):
        xs = (x - self.xm) / self.xs
        out = xs @ self.A + self.b
        if self.net is not None:
            out = out + self.net(xs) * self.rs
        return out * self.ys


def _windows(N: int, M: int, window: int, overlap: float):
    hop = max(1, int(round(window * (1 - overlap))))
    starts = list(range(M, max(N - window, M) + 1, hop))
    if starts[-1] + window < N:
        starts.append(N - window)
    return np.array(starts)


def solve_drive(model, target, u_init=None, band=None, fs: float = None,
                u_limit: float = None, reg: float = 1e-4,
                window: int = 200, overlap: float = 0.5,
                iters: int = 300, lr: float = 0.02, u_scale: float = None,
                weights=None, refine: int = 0, lr_refine: float = None,
                precondition=None, pre_reg: float = 1e-3,
                optimizer: str = 'adam', time_weights=None,
                verbose: bool = False,
                log_every: int = 50) -> DriveSolution:
    """Find the drive u that makes the model's free run follow `target`.

    model   : cva_nn.NarxModel (network or linear).
    target  : (N, n_out) the response wanted, in the units of the model.
    u_init  : (N, n_in) starting drive (frf_drive is a good one); zeros
              by default.
    band    : (f_lo, f_hi) Hz to keep the drive in (needs fs). Default:
              no band limit.
    u_limit : peak limit of the drive (a force limit). Applied as a smooth
              saturation, u_limit * tanh(u / u_limit). Set it to the
              largest input the model was trained on to keep it in range.
    reg     : weight of the drive's mean square (in units of u_scale) in
              the loss. Keeps the drive small where the response barely
              depends on it.
    window, overlap : the shooting windows, in samples (see module doc).
              A window should span a few decay times of the system.
    precondition : an FRF, as a function of frequency (see narx_frf),
              to precondition the search: the unknown becomes a
              correction in response units, mapped to the drive through
              the regularised FRF inverse (pre_reg as frf_drive's reg).
              Each step is then a TWR correction steered by the network's
              exact gradient. Much faster on lightly damped or strongly
              nonlinear systems, where the plain drive search crawls.
    optimizer : 'adam' (iters steps of size lr) or 'lbfgs' (quasi-Newton
              with a line search; iters is then its iteration count, and
              lr is not used). L-BFGS copes far better with the poor
              conditioning of a lightly damped or hardening system.
    refine  : iterations of a last stage over the whole record as one
              run (default none). The windows let a drive match the target
              from the target's own history; a hardening system can have
              more than one response to the same drive (the jump), and the
              whole-record stage makes sure the run from rest lands on the
              target's. lr_refine is its step size (default lr / 2).
    u_scale : the drive's typical size (default: rms of u_init, else 1).
    weights : (n_out,) weight per channel, default 1/rms of the target.
              With more channels than drives the target may not be
              reachable, and the drive is then a weighted best fit: raise
              the weight of the channels that matter most.
    time_weights : (N,) weight per sample of the error (squared error is
              multiplied by it), for example 1 over the main pulse of a
              transient and less over the ringing that follows. Default:
              every sample alike.
    """
    torch = _torch()
    y = np.asarray(target, float)
    y = y.reshape(len(y), -1)
    N, M, D = len(y), model.reach, model.taps
    n_in = model.n_in
    u0 = (np.zeros((N, n_in)) if u_init is None
          else _inputs(u_init, N).copy())
    if u_limit is not None:
        # start inside the limit, so the saturation can be inverted
        u0 = np.clip(u0, -0.98 * u_limit, 0.98 * u_limit)
    scale = float(u_scale or (u0.std() if u0.std() > 0 else 1.0))
    v0 = (np.arctanh(u0 / u_limit) * u_limit if u_limit is not None
          else u0) / scale

    mask = None
    if band is not None:
        if fs is None:
            raise ValueError('band needs fs')
        fg = np.fft.rfftfreq(N, 1.0 / fs)
        mask = torch.as_tensor(((fg >= band[0]) & (fg <= band[1]))
                               .astype(float))[:, None]
    yt = torch.as_tensor(y)
    w_np = (1.0 / (y.std(0) + 1e-300) if weights is None
            else np.asarray(weights, float))
    w = torch.as_tensor(w_np)
    tw = (torch.ones(N) if time_weights is None else
          torch.as_tensor(np.asarray(time_weights, float).ravel()))
    G = None
    if precondition is not None:
        # the drive is u_init plus the FRF inverse of a correction z given
        # in response units (z = 1 is one rms of the target): the steps are
        # then those of TWR, and the network supplies the exact gradient
        if fs is None:
            raise ValueError('precondition needs fs')
        n2 = 2 * N
        fg2, Hg = _H_on_grid(precondition, None, n2, fs)
        Hw = Hg * w_np[None, :, None]
        inb = (np.ones(len(fg2), bool) if band is None else
               (fg2 >= band[0]) & (fg2 <= band[1]))
        eps = pre_reg * np.mean(np.sum(np.abs(Hw[inb]) ** 2, axis=1))
        Gn = np.zeros((len(fg2), n_in, model.n_out), complex)
        for j in np.flatnonzero(inb):
            Hj = Hw[j]
            Gn[j] = np.linalg.solve(Hj.conj().T @ Hj + eps * np.eye(n_in),
                                    Hj.conj().T)
        G = torch.as_tensor(Gn)
        v0t = torch.as_tensor(v0)
        v = torch.zeros((N, model.n_out), requires_grad=True)
    else:
        v = torch.tensor(v0, requires_grad=True)
    step = _Stepper(model)
    if model.net is not None:
        model.net.eval()
        for p in model.net.parameters():
            p.requires_grad_(False)

    def drive(vv):
        if G is not None:
            Z = torch.fft.rfft(torch.cat([vv, torch.zeros_like(vv)]), dim=0)
            du = torch.fft.irfft((G @ Z.to(G.dtype)[:, :, None])[:, :, 0],
                                 n=2 * N, dim=0)[:N]
            vv = v0t + du / scale
        if mask is not None:
            vv = torch.fft.irfft(torch.fft.rfft(vv, dim=0) * mask, n=N,
                                 dim=0)
        u = vv * scale
        if u_limit is not None:
            u = u_limit * torch.tanh(u / u_limit)
        return u

    def make_loss(win):
        S = torch.as_tensor(_windows(N, M, win, overlap))
        hist0 = [yt[S - 1 - k] for k in range(M)]      # target history

        def loss_fn(u):
            hist = list(hist0)
            tot = 0.0
            for s in range(win):
                t = S + s
                x = torch.cat([hist[d - 1] for d in D] + [u[t]]
                              + [u[t - d] for d in D], dim=1)
                pred = step(x)
                tot = tot + ((((pred - yt[t]) * w) ** 2).mean(1)
                             * tw[t]).mean()
                hist = [pred] + hist[:-1]
            err = tot / win
            return err, err + reg * (u / scale).pow(2).mean()
        return loss_fn

    plan = [(int(min(window, N - M)), iters, lr)]
    if refine:
        plan.append((N - M, int(refine), lr_refine or lr / 2))
    hist = []
    t0 = time.time()
    best_v = v.detach().clone()
    for win, n_it, lr_s in plan:
        loss_fn = make_loss(win)
        with torch.no_grad():
            v.copy_(best_v)
        best = [np.inf]
        state = dict(best_v=best_v)

        def record(err):
            e = float(err.detach())
            hist.append(e)
            if e < best[0]:
                best[0] = e
                state['best_v'] = v.detach().clone()
            it = len(hist) - 1
            if verbose and it % log_every == 0:
                what = ('whole record' if win == N - M
                        else f'windows of {win}')
                print(f'    iter {it:4d}: error over {what} '
                      f'{np.sqrt(e):.4f} (rms, share of target)',
                      flush=True)

        if optimizer == 'lbfgs':
            opt = torch.optim.LBFGS([v], lr=1.0, max_iter=n_it,
                                    max_eval=int(n_it * 1.25),
                                    history_size=30,
                                    line_search_fn='strong_wolfe')

            def closure():
                opt.zero_grad()
                err, loss = loss_fn(drive(v))
                loss.backward()
                record(err)
                return loss
            opt.step(closure)
        else:
            opt = torch.optim.Adam([v], lr=lr_s)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_it)
            for it in range(n_it):
                err, loss = loss_fn(drive(v))
                opt.zero_grad()
                loss.backward()
                if not torch.isfinite(v.grad).all():
                    break
                opt.step()
                sched.step()
                record(err)
        best_v = state['best_v']
    with torch.no_grad():
        u = drive(best_v).numpy()
    if model.net is not None:
        for p in model.net.parameters():
            p.requires_grad_(True)
    from cva_replicate import free_run_record
    pred = free_run_record(model, u, y)
    return DriveSolution(u=u, pred=pred, history=hist,
                         seconds=time.time() - t0)


def sequential_drive(model, target, u_limit: float = None,
                     reg: float = 1e-6, newton: int = 4, weights=None,
                     band=None, fs: float = None):
    """A quick nonlinear inverse, sample by sample: with the target's own
    past as the response history, choose u(t) so that the model's one-step
    prediction equals the target at t (least squares over the channels,
    by Gauss-Newton). This works where the input reaches the response in
    the same sample, as a force reaches an acceleration, and it is a good
    start for solve_drive on a nonlinear system, where the linear (FRF)
    inverse can be far off.

    It inverts the model one step at a time, so where the system's inverse
    is unstable or barely damped (a double integrator from acceleration
    back to force at very low frequency), the drive can wander; `band`
    (with fs) removes what falls outside the trained band afterwards.
    Returns (N, n_in)."""
    y = np.asarray(target, float)
    y = y.reshape(len(y), -1)
    N, M, D = len(y), model.reach, model.taps
    n_in = model.n_in
    w = (1.0 / (y.std(0) + 1e-300) if weights is None
         else np.asarray(weights, float))
    u = np.zeros((N, n_in))
    o = len(D) * model.n_out          # where u(t) sits in the regressors
    h = 1e-4 * (u_limit or 1.0)
    for t in range(M, N):
        x = np.hstack([y[t - d] for d in D] + [u[t]] + [u[t - d] for d in D])
        ut = u[t - 1].copy()
        for _ in range(newton):
            X = np.repeat(x[None, :], n_in + 1, axis=0)
            X[:, o:o + n_in] = ut
            for i in range(n_in):
                X[i + 1, o + i] += h
            P = model.predict(X)
            r = (P[0] - y[t]) * w
            J = ((P[1:] - P[0]) / h * w).T        # (n_out, n_in)
            du = np.linalg.solve(J.T @ J + reg * np.eye(n_in), -J.T @ r)
            ut = ut + du
            if u_limit is not None:
                ut = np.clip(ut, -u_limit, u_limit)
            if np.abs(du).max() < 1e-9 * (u_limit or 1.0):
                break
        u[t] = ut
    if band is not None:
        fg = np.fft.rfftfreq(N, 1.0 / fs)
        keep = (fg >= band[0]) & (fg <= band[1])
        u = np.fft.irfft(np.fft.rfft(u, axis=0) * keep[:, None], n=N, axis=0)
    return u


# ---------------------------------------------------------------------------
# classic TWR on a system that can be run
# ---------------------------------------------------------------------------
@dataclass
class TwrHistory:
    drives: list                 # drive at each iteration
    responses: list              # measured response at each iteration
    nrmse: np.ndarray            # (n_iter, n_out) error after each run


def twr_iterate(system: Callable, H, f, fs: float, target, u0=None,
                iters: int = 5, gain: float = 0.7, reg: float = 1e-3,
                band=None, skip: int = 0, u_limit: float = None,
                verbose: bool = False) -> TwrHistory:
    """Time waveform replication by drive correction:
        u_{k+1} = u_k + gain * H^+ (target - y_k)
    where y_k = system(u_k) is a run of the real (or simulated) system.

    u0 is the first drive (default: frf_drive of the target). Each entry
    of the history is one run of the system. nrmse counts samples after
    `skip`."""
    y = np.asarray(target, float)
    y = y.reshape(len(y), -1)
    u = (frf_drive(H, f, fs, y, reg=reg, band=band) if u0 is None
         else _inputs(u0, len(y)).copy())
    drives, resp, errs = [], [], []
    for k in range(iters + 1):
        r = np.asarray(system(u), float).reshape(len(y), -1)
        e = y - r
        nr = np.sqrt((e[skip:] ** 2).mean(0)) / y[skip:].std(0)
        drives.append(u.copy())
        resp.append(r)
        errs.append(nr)
        if verbose:
            print(f'    TWR run {k}: nrmse {nr.mean():.2%}', flush=True)
        if k == iters:
            break
        u = u + gain * frf_drive(H, f, fs, e, reg=reg, band=band,
                                 weights=1.0 / (y.std(0) + 1e-300))
        if u_limit is not None:
            u = np.clip(u, -u_limit, u_limit)
    return TwrHistory(drives=drives, responses=resp, nrmse=np.array(errs))


def network_iterate(system: Callable, model, target, u0, runs: int = 2,
                    skip: int = 0, verbose: bool = False,
                    **solve_kw) -> TwrHistory:
    """Drive iteration on the real system with the network as the
    correction: after each run, the error is added to the target the
    network is asked for, and the drive is solved again through the
    network, started from the last drive (`runs` corrections):
        target_{k+1} = target_k + (target - y_k),
        u_{k+1} = solve_drive(model, target_{k+1}, u_init=u_k)
    This removes what the network gets wrong about the system, where a
    linear FRF correction can diverge on a strongly nonlinear system.
    solve_kw go to solve_drive."""
    y = np.asarray(target, float)
    y = y.reshape(len(y), -1)
    u = _inputs(u0, len(y)).copy()
    goal = y.copy()
    drives, resp, errs = [], [], []
    for k in range(runs + 1):
        r = np.asarray(system(u), float).reshape(len(y), -1)
        e = y - r
        nr = np.sqrt((e[skip:] ** 2).mean(0)) / y[skip:].std(0)
        drives.append(u.copy())
        resp.append(r)
        errs.append(nr)
        if verbose:
            print(f'    network-corrected run {k}: nrmse {nr.mean():.2%}',
                  flush=True)
        if k == runs:
            break
        goal = goal + e
        u = solve_drive(model, goal, u_init=u, **solve_kw).u
    return TwrHistory(drives=drives, responses=resp, nrmse=np.array(errs))
