"""
cva_ramp.py
===========
Two practical problems of multi-shaker control with a nonlinear model:

1. The level ramp. A test starts at -12 dB and steps to 0 dB in 3 dB steps.
   The system identification is run at low level, so the higher levels are
   not in the training data. The model is therefore updated as the test
   ramps: the data of each level is added and the network fine-tuned
   before the next step.

     update_network(model, records)   fine-tune the network on the data so
                                      far; the linear part (the FRF from
                                      system identification) is kept, so
                                      the model is a hybrid: FRF plus a
                                      network that learns only what the
                                      FRF misses

   Warning before a step: the network's own error on the last run (its
   free run on the drive against the measurement). It grows by a steady
   factor per 3 dB, so the trend says how far off the next step will be. (Several networks trained alike were tried as
   a warning too; they all start from the FRF and extrapolate the same
   way, so they agreed even where all were wrong.)

2. More controls than drives. Most targets are then out of reach, and the
   drive is a weighted best fit.

     reachable_waveform(H, fs, y, w)  the part of a target waveform the
                                      drives can produce (linear model),
                                      so the shortfall is seen before the
                                      test
     cpsd_drive(Hf, Syy)              random: the drive CPSD by the
                                      pseudo-inverse of the full target
                                      CPSD (ASDs, phases and coherences)
     asd_drive(Hf, asd, weights)      random: the drive CPSD that best fits
                                      the control ASDs alone, the cross
                                      terms left free, channels weighted
     realize(Suu, fs, N)              a random drive with that CPSD
     bestfit_iterate(system, model, target, ...)
                                      transient: best fit through the
                                      network (cva_inverse.solve_drive with
                                      channel and time weights), corrected
                                      after each run by what the model
                                      got wrong, not by the tracking
                                      error (which holds the unreachable
                                      part and would push the drive up
                                      forever)

PyTorch is needed for the network tools, not for the frequency-domain ones.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from cva_nn import _torch, regressors


# ---------------------------------------------------------------------------
# 1. the level ramp: hybrid model updated as the level rises
# ---------------------------------------------------------------------------
def update_network(model, records: Sequence, epochs: int = 30,
                   lr: float = 1e-3, steps: int = 5, tune_epochs: int = 10,
                   batch: int = 1024, seed: int = 0,
                   verbose: bool = False):
    """Fine-tune the network of a NarxModel on `records` (list of (u, y)),
    in place, keeping its linear part and scaling as fitted at system
    identification.

    The linear part is the FRF of the low-level identification. Keeping it
    fixed makes the model a hybrid: the network learns only the remainder,
    and where it has nothing to say the model falls back on the FRF. The
    network's output scale is reset to the size of the remainder on the
    new data (with the last layer rescaled so the network is unchanged by
    that), since the remainder grows with level on a nonlinear system.

    The network is trained one step ahead for `epochs`, then tuned over
    `steps` samples run on its own predictions (NarxModel.tune). The
    records should include the identification data, so what was learned
    at low level is not forgotten. Returns the model."""
    from cva_replicate import join_records
    torch = _torch()
    if model.net is None:
        raise ValueError('the linear model has no network to update')
    u, y, w = join_records(records, guard=model.reach + max(int(steps), 1))
    X, Y, tgt = regressors(u, y, model.lags, model.delays)
    Xs = (X - model.x_mean) / model.x_std
    R = Y / model.y_std - (Xs @ model.A.T + model.b)
    keep = w[tgt] > 0
    r_new = R[keep].std(0) + 1e-300
    last = [m for m in model.net.modules()
            if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        g = torch.as_tensor(model._r_std / r_new)
        last.weight.mul_(g[:, None])
        last.bias.mul_(g)
    model._r_std = r_new

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(keep)
    n_val = max(1, len(idx) // 10)
    val, idx = idx[-n_val:], idx[:-n_val]
    Xt = torch.from_numpy(Xs)
    Rt = torch.from_numpy(R / r_new)
    vi = torch.from_numpy(val)
    net = model.net
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 1))
    net.eval()
    with torch.no_grad():
        best = float(((net(Xt[vi]) - Rt[vi]) ** 2).mean())
    best_state = {k: t.clone() for k, t in net.state_dict().items()}
    for ep in range(epochs):
        net.train()
        rng.shuffle(idx)
        for i in range(0, len(idx), batch):
            j = torch.from_numpy(np.sort(idx[i:i + batch]))
            loss = ((net(Xt[j]) - Rt[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(Xt[vi]) - Rt[vi]) ** 2).mean())
        if v < best:
            best = v
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f'    update epoch {ep:3d}: remainder left {v:.4f}')
    net.load_state_dict(best_state)
    net.eval()
    if steps > 1 and tune_epochs:
        old = model.weight
        model.weight = w
        model.tune(u, y, steps, epochs=tune_epochs, batch=batch, seed=seed,
                   verbose=verbose)
        model.weight = old
    return model


# ---------------------------------------------------------------------------
# 2. more controls than drives: what can be reached, and the best fit
# ---------------------------------------------------------------------------
def reachable_waveform(H, fs: float, target, weights=None, reg: float = 1e-3,
                       band=None):
    """The part of a target waveform that the drives can produce, by the
    linear model H (a function of frequency, as cva_inverse.narx_frf):
    H U with U the weighted least-squares drive (cva_inverse.frf_drive).
    target - reachable is the shortfall to expect before the test is run.
    Returns (reachable (N, n_out), drive (N, n_in))."""
    from cva_inverse import frf_drive
    y = np.asarray(target, float)
    y = y.reshape(len(y), -1)
    u = frf_drive(H, None, fs, y, reg=reg, band=band, weights=weights)
    N, n = len(y), 2 * len(y)
    fg = np.fft.rfftfreq(n, 1.0 / fs)
    Hg = H(fg)
    U = np.fft.rfft(np.vstack([u, np.zeros_like(u)]), axis=0)
    Yr = np.einsum('fij,fj->fi', Hg, U)
    return np.fft.irfft(Yr, n=n, axis=0)[:N], u


def _pinv_w(Hj, w, eps):
    """Weighted, regularised pseudo-inverse of one FRF matrix."""
    Hw = Hj * w[:, None]
    n_in = Hj.shape[1]
    return np.linalg.solve(Hw.conj().T @ Hw + eps * np.eye(n_in),
                           Hw.conj().T) * w[None, :]


def cpsd_drive(Hf, Syy, weights=None, reg: float = 1e-6):
    """Drive CPSD from the full target CPSD by the pseudo-inverse, as a
    square controller does: Suu = G Syy G^H, G = (H^H W H + eps)^-1 H^H W.

    Hf  : (n_f, n_out, n_in) FRF; Syy : (n_f, n_out, n_out) target CPSD.
    With more controls than drives this fits the whole matrix, cross terms
    included, in the least-squares sense, so a target that asks for
    phases and coherences the drives cannot give also misses its ASDs.
    Returns Suu (n_f, n_in, n_in)."""
    n_f, n_out, n_in = Hf.shape
    w = np.ones(n_out) if weights is None else np.asarray(weights, float)
    Suu = np.zeros((n_f, n_in, n_in), complex)
    for j in range(n_f):
        Hj = Hf[j]
        eps = reg * np.sum(np.abs(Hj * w[:, None]) ** 2) / n_in
        if eps == 0:
            continue
        G = _pinv_w(Hj, w, eps)
        Suu[j] = G @ Syy[j] @ G.conj().T
    return Suu


def response_cpsd(Hf, Suu):
    """Syy = H Suu H^H per frequency."""
    return np.einsum('fij,fjk,flk->fil', Hf, Suu, Hf.conj())


def asd_drive(Hf, asd, weights=None, iters: int = 60, floor: float = 1e-12,
              start=None):
    """The drive CPSD whose response ASDs best fit the target ASDs, with
    the cross terms (phases and coherences between the controls) left
    free: per frequency, minimise
        sum_k w_k^2 (log10 Syy_kk - log10 asd_k)^2,  Syy = H Suu H^H,
    over Suu = L L^H (so it is a valid CPSD). The error is in dB, as ASD
    tolerances are, and w gives each control its priority.

    Hf  : (n_f, n_out, n_in); asd : (n_f, n_out) target ASDs (zero where
    there is no target: those lines are skipped).
    start : (n_f, n_in, n_in) starting Suu (default: the pseudo-inverse of
    the ASDs as an uncorrelated CPSD).
    Returns Suu (n_f, n_in, n_in)."""
    from scipy.optimize import least_squares
    n_f, n_out, n_in = Hf.shape
    w = np.ones(n_out) if weights is None else np.asarray(weights, float)
    if start is None:
        Syy = np.zeros((n_f, n_out, n_out), complex)
        Syy[:, range(n_out), range(n_out)] = asd
        start = cpsd_drive(Hf, Syy)
    Suu = np.zeros((n_f, n_in, n_in), complex)
    tril = np.tril_indices(n_in)
    off = tril[0] != tril[1]

    def unpack(p):
        L = np.zeros((n_in, n_in), complex)
        L[tril] = p[:len(tril[0])]
        L[tril[0][off], tril[1][off]] += 1j * p[len(tril[0]):]
        return L

    for j in range(n_f):
        a = asd[j]
        if not np.any(a > 0):
            continue
        Hj = Hf[j]
        S0 = start[j]
        S0 = 0.5 * (S0 + S0.conj().T)
        ev, V = np.linalg.eigh(S0)
        L0 = np.linalg.cholesky(V @ np.diag(np.maximum(ev, 0) + 1e-9
                                            * max(ev.max(), floor))
                                @ V.conj().T)
        scale = np.sqrt(np.abs(L0).max() + 1e-300)
        p0 = np.concatenate([L0[tril].real, L0[tril][off].imag]) / scale
        on = a > 0
        la = np.log10(a[on])

        def resid(p):
            L = unpack(p) * scale
            s = np.einsum('ij,jk,ik->i', Hj, L @ L.conj().T,
                          Hj.conj()).real
            return w[on] * (np.log10(np.maximum(s[on], floor)) - la)

        r = least_squares(resid, p0, max_nfev=iters * len(p0))
        L = unpack(r.x) * scale
        Suu[j] = L @ L.conj().T
    return Suu


def realize(Suu, fs: float, N: int, seed: int = 0):
    """A random drive (N, n_in) with the one-sided CPSD Suu given on the
    rfft grid of N samples (n_f = N // 2 + 1), random phases."""
    n_f, n_in, _ = Suu.shape
    if n_f != N // 2 + 1:
        raise ValueError('Suu must be on the rfft grid of N samples')
    rng = np.random.default_rng(seed)
    Z = (rng.standard_normal((n_f, n_in))
         + 1j * rng.standard_normal((n_f, n_in))) / np.sqrt(2)
    X = np.zeros((n_f, n_in), complex)
    for j in range(n_f):
        S = 0.5 * (Suu[j] + Suu[j].conj().T)
        ev, V = np.linalg.eigh(S)
        X[j] = V @ (np.sqrt(np.maximum(ev, 0)) * Z[j])
    # one-sided PSD S -> |X|^2 = S fs N / 2
    X *= np.sqrt(fs * N / 2.0)
    X[0] = 0.0
    return np.fft.irfft(X, n=N, axis=0)


def asd_errors(asd_got, asd_target, band_mask=None):
    """dB error of each control's ASD, per line and as rms over the band:
    returns (db (n_f, n_out), rms_db (n_out,))."""
    a = np.asarray(asd_got, float)
    t = np.asarray(asd_target, float)
    m = (t > 0).all(1) if band_mask is None else band_mask
    db = np.full(a.shape, np.nan)
    db[m] = 10 * np.log10(np.maximum(a[m], 1e-300) / t[m])
    return db, np.sqrt(np.nanmean(db[m] ** 2, axis=0))


def bestfit_iterate(system: Callable, model, target, u0, runs: int = 1,
                    weights=None, time_weights=None, verbose: bool = False,
                    **solve_kw):
    """Transient best fit with fewer drives than controls, through the
    network, corrected on the real system.

    Each run k gives the measured response y_k and the model's free run
    p_k on the same drive. The next drive is the model's weighted best fit
    to target - (y_k - p_k): the target less what the model got wrong.
    Correcting by the tracking error instead (target - y_k, as TWR and
    cva_inverse.network_iterate do) feeds back the unreachable part of
    the target, which no drive can remove, so the drive grows run after
    run. solve_kw go to cva_inverse.solve_drive. Returns a TwrHistory
    (nrmse is weighted by time_weights)."""
    from cva_inverse import TwrHistory, solve_drive
    from cva_replicate import free_run_record
    y = np.asarray(target, float)
    y = y.reshape(len(y), -1)
    tw = (np.ones(len(y)) if time_weights is None
          else np.asarray(time_weights, float).ravel())
    u = np.asarray(u0, float).reshape(len(y), -1).copy()
    drives, resp, errs = [], [], []
    for k in range(runs + 1):
        r = np.asarray(system(u), float).reshape(len(y), -1)
        e = (y - r) * np.sqrt(tw)[:, None]
        nr = np.sqrt((e ** 2).sum(0) / ((y ** 2) * tw[:, None]).sum(0))
        drives.append(u.copy())
        resp.append(r)
        errs.append(nr)
        if verbose:
            print(f'    best-fit run {k}: weighted nrmse '
                  f'{np.round(100 * nr, 1)} %', flush=True)
        if k == runs:
            break
        p = free_run_record(model, u, y)
        goal = y - (r - p)
        u = solve_drive(model, goal, u_init=u, weights=weights,
                        time_weights=time_weights, **solve_kw).u
    return TwrHistory(drives=drives, responses=resp, nrmse=np.array(errs))


# ---------------------------------------------------------------------------
# random control through the network: the drive CPSD for target ASDs
# ---------------------------------------------------------------------------
def buzz_cpsd(Syy_buzz, asd):
    """A full target CPSD from target ASDs and a buzz test, as Rattlesnake's
    buzz control does: the ASDs of the specification, the coherence and
    phase between controls that the system shows under flat uncorrelated
    random (the buzz CPSD, (n_f, n_out, n_out), on the same lines)."""
    d = np.sqrt(np.maximum(np.real(np.einsum('fii->fi', Syy_buzz)), 1e-300))
    C = Syy_buzz / (d[:, :, None] * d[:, None, :])      # coherence, phase
    s = np.sqrt(np.asarray(asd, float))
    return C * (s[:, :, None] * s[:, None, :])


def interp_cpsd(S, f_from, f_to):
    """A CPSD (n_f, n, n) on new lines, entry by entry (an average of two
    CPSD matrices is a CPSD, so the result stays one); zero outside."""
    out = np.zeros((len(f_to),) + S.shape[1:], complex)
    for i in range(S.shape[1]):
        for j in range(S.shape[2]):
            out[:, i, j] = (np.interp(f_to, f_from, S[:, i, j].real,
                                      left=0, right=0)
                            + 1j * np.interp(f_to, f_from, S[:, i, j].imag,
                                             left=0, right=0))
    return out


class _FrameModel:
    """Batched free runs of a NarxModel from rest over short frames, with
    the drive made from a CPSD: the network's view of a random test."""

    def __init__(self, model, fs: float, seg: int, settle: int):
        from cva_inverse import _Stepper
        torch = _torch()
        self.torch = torch
        self.step = _Stepper(model)
        self.D, self.M = model.taps, model.reach
        self.n_out, self.n_in = model.n_out, model.n_in
        self.fs, self.seg, self.settle = fs, seg, settle
        self.T = seg + settle
        self.f = np.fft.rfftfreq(self.T, 1.0 / fs)          # drive lines
        self.fw = np.fft.rfftfreq(seg, 1.0 / fs)            # ASD lines
        w = np.hanning(seg)
        self.win = torch.as_tensor(w)
        self.wscale = 2.0 / (fs * (w ** 2).sum())
        if model.net is not None:
            model.net.eval()
            for p in model.net.parameters():
                p.requires_grad_(False)

    def drives(self, L, Z):
        """Frames of drive (B, T, n_in) from L (n_f, n_in, n_in) complex
        and Z (B, n_f, n_in) complex normal."""
        torch = self.torch
        X = torch.einsum('fij,bfj->bfi', L, Z) * np.sqrt(self.fs * self.T
                                                         / 2.0)
        X = X.clone()
        X[:, 0] = 0
        return torch.fft.irfft(X, n=self.T, dim=1)

    def asd(self, u):
        """Predicted response ASDs (n_fw, n_out), averaged over frames."""
        torch = self.torch
        B = u.shape[0]
        M, D = self.M, self.D
        up = torch.cat([torch.zeros(B, M, self.n_in), u], dim=1)
        hist = [torch.zeros(B, self.n_out) for _ in range(M)]
        ys = []
        for t in range(M, M + self.T):
            x = torch.cat([hist[d - 1] for d in D] + [up[:, t]]
                          + [up[:, t - d] for d in D], dim=1)
            y = self.step(x)
            ys.append(y)
            hist = [y] + hist[:-1]
        Y = torch.stack(ys[self.settle:], dim=1)            # (B, seg, n_out)
        F = torch.fft.rfft(Y * self.win[None, :, None], dim=1)
        return (F.abs() ** 2).mean(0) * self.wscale


def network_asd_drive(model, fs: float, asd_fn, Suu0, f0, weights=None,
                      seg: int = 256, settle: int = 192, frames: int = 64,
                      iters: int = 200, lr: float = 0.03, seed: int = 0,
                      u_rms_limit: float = None, limit_weight: float = 10.0,
                      verbose: bool = False, log_every: int = 25):
    """Random control through the network: the drive CPSD whose response
    ASDs, as the network predicts them, best fit the target ASDs, with the
    cross terms (phase and coherence between controls) left free.

    The drive CPSD is Suu = L L^H on the lines of a frame of seg + settle
    samples. Each iteration draws `frames` random frames of drive from it,
    runs the network on them from rest, takes the ASD of the last `seg`
    samples of each response (Hann window) and reduces
        mean over lines of  sum_k w_k^2 (log10 Pyy_kk - log10 asd_k)^2
    by Adam on L. Fresh random frames each iteration keep it from fitting
    one realization.

    model  : NarxModel (the hybrid: FRF plus network)
    asd_fn : function of frequency (Hz) giving the target ASDs (n, n_out);
             zero where there is no target (those lines do not count)
    Suu0, f0 : the starting drive CPSD (n_f0, n_in, n_in) on lines f0;
             the drive is kept to the lines where it is not zero
    u_rms_limit : rms drive (each drive) the network was trained up to.
             Above it the loss is raised by limit_weight * (excess share)^2,
             so the network cannot buy a better predicted fit with drives
             it has never seen (it will, and the real system then misses
             by far more).
    Returns (Suu on lines f, f, history of the loss)."""
    torch = _torch()
    fm = _FrameModel(model, fs, seg, settle)
    S0 = interp_cpsd(np.asarray(Suu0), np.asarray(f0), fm.f)
    n_f, n_in = len(fm.f), model.n_in
    L0 = np.zeros((n_f, n_in, n_in), complex)
    tr = max(np.real(np.trace(S0, axis1=1, axis2=2)).max(), 1e-300)
    for j in range(n_f):
        S = 0.5 * (S0[j] + S0[j].conj().T)
        ev, V = np.linalg.eigh(S)
        S = V @ np.diag(np.maximum(ev, 0) + 1e-6 * tr) @ V.conj().T
        L0[j] = np.linalg.cholesky(S)
    scale = np.sqrt(tr)
    tril = np.tril_indices(n_in)
    Lr = torch.tensor(L0.real / scale, requires_grad=True)
    Li = torch.tensor(L0.imag / scale, requires_grad=True)
    mask = torch.zeros(n_in, n_in, dtype=torch.float64)
    mask[tril] = 1.0
    T = np.asarray(asd_fn(fm.fw), float)
    on = torch.as_tensor(T > 0)
    lt = torch.as_tensor(np.log10(np.where(T > 0, T, 1.0)))
    w = torch.as_tensor(np.ones(T.shape[1]) if weights is None
                        else np.asarray(weights, float))
    rng = torch.Generator().manual_seed(seed)

    # the drive stays on the lines where the start has any: no drive is
    # grown outside the test band
    act = torch.as_tensor((np.real(np.trace(S0, axis1=1, axis2=2))
                           > 1e-9 * tr).astype(float))[:, None, None]

    def L_of(lr_, li_):
        return torch.complex(lr_ * mask * act, li_ * mask * act) * scale

    def loss_of(P):
        e = (torch.log10(P.clamp_min(1e-300)) - lt) * w
        return (e[on] ** 2).mean()

    opt = torch.optim.Adam([Lr, Li], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(iters, 1))
    hist, best, best_L = [], np.inf, None
    for it in range(iters):
        Z = torch.complex(torch.randn(frames, n_f, n_in, generator=rng,
                                      dtype=torch.float64),
                          torch.randn(frames, n_f, n_in, generator=rng,
                                      dtype=torch.float64)) / np.sqrt(2)
        u = fm.drives(L_of(Lr, Li), Z)
        P = fm.asd(u)
        loss = loss_of(P)
        if u_rms_limit:
            ex = torch.relu(u.pow(2).mean((0, 1)).sqrt() / u_rms_limit - 1)
            loss = loss + limit_weight * (ex ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        v = float(loss.detach())
        hist.append(v)
        # the loss is noisy (random frames): keep a running best of a
        # smoothed value
        sm = np.mean(hist[-10:])
        if it >= 10 and sm < best:
            best = sm
            best_L = L_of(Lr, Li).detach().numpy().copy()
        if verbose and it % log_every == 0:
            print(f'    iter {it:4d}: rms ASD error {10 * np.sqrt(v):.2f} dB'
                  ' (network, this draw)', flush=True)
    if best_L is None:
        best_L = L_of(Lr, Li).detach().numpy()
    if model.net is not None:
        for p in model.net.parameters():
            p.requires_grad_(True)
    Suu = np.einsum('fij,fkj->fik', best_L, best_L.conj())
    return Suu, fm.f, np.array(hist)


def network_asd(model, fs: float, Suu, f, seg: int = 256, settle: int = 192,
                frames: int = 256, seed: int = 1):
    """The response ASDs the network predicts for drive CPSD Suu (on lines
    f): (asd (n_fw, n_out), fw)."""
    torch = _torch()
    fm = _FrameModel(model, fs, seg, settle)
    S = interp_cpsd(np.asarray(Suu), np.asarray(f), fm.f)
    L = np.zeros_like(S)
    for j in range(len(fm.f)):
        ev, V = np.linalg.eigh(0.5 * (S[j] + S[j].conj().T))
        L[j] = V @ np.diag(np.sqrt(np.maximum(ev, 0)))
    rng = torch.Generator().manual_seed(seed)
    out = 0.0
    with torch.no_grad():
        for _ in range(frames // 64):
            Z = torch.complex(torch.randn(64, len(fm.f), model.n_in,
                                          generator=rng, dtype=torch.float64),
                              torch.randn(64, len(fm.f), model.n_in,
                                          generator=rng, dtype=torch.float64)
                              ) / np.sqrt(2)
            out = out + fm.asd(fm.drives(torch.as_tensor(L), Z)).numpy()
    if model.net is not None:
        for p in model.net.parameters():
            p.requires_grad_(True)
    return out / (frames // 64), fm.fw
