"""
cva_fastsolve.py
================
Fast, all-lines-at-once versions of the FRF drive solves in cva_ramp, for
large systems (12 drives x 24 controls and up, thousands of lines).

cva_ramp.asd_drive fits each frequency line on its own with
scipy.optimize.least_squares and a finite-difference Jacobian, so its cost
per line grows about as drives^4 x controls (8 s a line at 12 x 48). The
functions here solve the same problems with the analytic Jacobian and all
lines stacked as one batch of small matrices:

    cpsd_drive_fast(Hf, Syy, weights)    the pseudo-inverse drive CPSD,
                                         Suu = G Syy G^H, batched
    asd_drive_fast(Hf, asd, weights)     the drive CPSD whose response ASDs
                                         best fit the target ASDs in dB,
                                         cross terms free (same objective
                                         as cva_ramp.asd_drive)

asd_drive_fast: per line, Suu = L L^H with L a full complex n_in x n_in
matrix, and the residual r_k = w_k (log10 s_k - log10 asd_k), where
s_k = sum_m |(H L)_km|^2 is the response ASD of control k. With A = H L
and c_k = w_k / (s_k ln 10), the Jacobian never has to be formed:

    J J^T     = (c c^T) * 4 Re( conj(A A^H) * (H H^H) )     (n_out x n_out)
    J^T v     = 2 H^H diag(c v) A                           (as a step in L)

so a Levenberg-Marquardt step in residual space,
dL = J^T (J J^T + lambda I)^-1 (-r), costs one n_out x n_out solve per
line, and numpy does every line together. lambda is kept per line (down
after a step that lowers that line's cost, up after one that does not; a
rejected step is not taken).
"""
from __future__ import annotations

import numpy as np

LN10 = np.log(10.0)


def _cT(X):
    return np.conj(np.swapaxes(X, -1, -2))


def cpsd_drive_fast(Hf, Syy, weights=None, reg: float = 1e-6):
    """cva_ramp.cpsd_drive, batched over lines: Suu = G Syy G^H with
    G = (H^H W H + eps I)^-1 H^H W, eps = reg * ||W H||_F^2 / n_in."""
    Hf = np.asarray(Hf)
    n_f, n_out, n_in = Hf.shape
    w = np.ones(n_out) if weights is None else np.asarray(weights, float)
    Hw = Hf * w[None, :, None]
    eps = reg * np.sum(np.abs(Hw) ** 2, axis=(1, 2)) / n_in
    ok = eps > 0
    Suu = np.zeros((n_f, n_in, n_in), complex)
    if not ok.any():
        return Suu
    Hw = Hw[ok]
    HwH = np.conj(np.swapaxes(Hw, 1, 2))
    M = HwH @ Hw + eps[ok, None, None] * np.eye(n_in)
    G = np.linalg.solve(M, HwH) * w[None, None, :]
    Suu[ok] = G @ Syy[ok] @ np.conj(np.swapaxes(G, 1, 2))
    return Suu


def _sqrt_psd(S, floor):
    """A square root L (L L^H = S) of each Hermitian matrix in S, with the
    eigenvalues lifted slightly so L is full rank."""
    S = 0.5 * (S + np.conj(np.swapaxes(S, 1, 2)))
    ev, V = np.linalg.eigh(S)
    top = np.maximum(ev.max(axis=1, keepdims=True), floor)
    ev = np.maximum(ev, 0) + 1e-9 * top
    return V * np.sqrt(ev)[:, None, :]


def _cost_parts(H, L, la, wm, floor):
    A = H @ L
    s = np.einsum('fkm,fkm->fk', A, A.conj()).real
    sc = np.maximum(s, floor)
    r = wm * (np.log10(sc) - la)
    return A, sc, r


def drive_basis(Hf, cond: float = 1e-4):
    """Per line, the drive directions the solve may use and the scaling
    that makes the solve well conditioned. With H = U Sigma V^H, keep the
    right singular vectors whose singular value is at least cond x the
    largest, and scale each by 1/sigma: P = V_r Sigma_r^-1. Then H P = U_r
    has orthonormal columns, so every kept direction moves the controls
    equally per unit of the new variable, and the solve no longer crawls
    along weak directions. Directions below cond are left out: reaching
    the target through them takes drive power out of all proportion (on
    the RC plate, matching every ASD exactly needs about +34 dB more drive
    than the pseudo-inverse). cond = 0 keeps every direction.

    Returns P (n_f, n_in, n_in) and Pinv (its left inverse on the kept
    directions; dropped ones are zero) and the rank kept per line."""
    U, sv, Vh = np.linalg.svd(Hf, full_matrices=False)
    top = sv[:, :1]
    keep = (sv > 0) & (sv >= cond * top)
    inv = np.where(keep, 1.0 / np.where(keep, sv, 1.0), 0.0)
    P = _cT(Vh) * inv[:, None, :]
    Pinv = np.where(keep, sv, 0.0)[:, :, None] * Vh
    return P, Pinv, keep.sum(1)


def asd_drive_fast(Hf, asd, weights=None, iters: int = 100,
                   floor: float = 1e-12, start=None, tol: float = 1e-6,
                   cond: float = 1e-4, drive_weight: float = 0.0,
                   chunk: int = 4096, history: bool = False):
    """The drive CPSD whose response ASDs best fit the target ASDs, cross
    terms free: per line minimise sum_k w_k^2 (log10 Syy_kk - log10 asd_k)^2
    over Suu = L L^H. The objective of cva_ramp.asd_drive, solved for all
    lines at once by Levenberg-Marquardt with the analytic Jacobian, in the
    well-conditioned drive basis of drive_basis(Hf, cond).

    Any plant size: Hf is (n_f, n_out, n_in), lines x controls x drives,
    square or with more controls than drives.

    Hf    : FRF
    asd   : (n_f, n_out) target ASDs (zero where there is no target; a line
            with no target gets a zero drive)
    weights : (n_out,) control priorities (default all 1)
    start : (n_f, n_in, n_in) starting Suu, e.g. the drive applied last;
            on lines where the pseudo-inverse of the ASDs (as an
            uncorrelated CPSD, cva_ramp.asd_drive's start) fits better, that
            is used instead (and it is the default)
    iters : the most iterations (about 0.1 s each for 4000 lines at
            12 x 24 on a laptop); a line stops early once its cost stops
            falling (relative change below tol five times running)
    cond  : drive directions weaker than cond x the strongest are not used
            (drive_basis). Smaller: closer ASD fit, more drive.
    drive_weight : rho, a penalty on drive power: each line's cost gets
            rho x trace(Suu) / Sref, Sref = sum(asd) / ||H||_F^2 (the drive
            power that would give the target if every drive coupled fully
            to every control). The fit term is in (log10)^2 per control, so
            rho = 0.01 trades 1 dB of ASD error on one control for one
            Sref of drive. 0: no penalty.
    chunk : lines per batch (memory: about chunk x n_out^2 x 64 bytes)
    history : also return the total cost after each iteration
    Returns Suu (n_f, n_in, n_in) [, list of total costs]."""
    Hf = np.asarray(Hf)
    asd = np.asarray(asd, float)
    n_f, n_out, n_in = Hf.shape
    w = np.ones(n_out) if weights is None else np.asarray(weights, float)
    Suu = np.zeros((n_f, n_in, n_in), complex)
    # only the controlled lines (a target and a nonzero FRF) are solved;
    # every other line keeps a zero drive
    live = np.flatnonzero(np.any(asd > 0, axis=1)
                          & np.any(np.abs(Hf) > 0, axis=(1, 2)))
    Hl, al = Hf[live], asd[live]
    Syy = np.zeros((len(live), n_out, n_out), complex)
    Syy[:, range(n_out), range(n_out)] = al
    cold = cpsd_drive_fast(Hl, Syy, weights=weights)
    if start is None:
        start = cold
    else:
        # a start from another FRF or target can be far worse than the
        # pseudo-inverse: keep, line by line, whichever fits better
        start = np.asarray(start)[live]
        def fit(S):
            y = np.einsum('foi,fij,foj->fo', Hl, S, Hl.conj()).real
            on = al > 0
            e = np.where(on, np.log10(np.maximum(y, floor) / np.where(on, al, 1)), 0)
            return np.sum((w * e) ** 2, axis=1)
        start = np.where((fit(cold) < fit(start))[:, None, None], cold, start)
    costs = np.zeros(iters + 1) if history else None
    for c0 in range(0, len(live), chunk):
        idx = live[c0:c0 + chunk]
        P, Pinv, _ = drive_basis(Hf[idx], cond)
        K0 = Pinv @ start[c0:c0 + chunk] @ _cT(Pinv)
        rho = None
        if drive_weight > 0:
            sref = asd[idx].sum(1) / np.sum(np.abs(Hf[idx]) ** 2, axis=(1, 2))
            rho = drive_weight / sref
        K, h = _solve_chunk(Hf[idx] @ P, asd[idx], w, K0, iters, floor, tol,
                            P=P, rho=rho)
        PK = P @ K
        Suu[idx] = PK @ _cT(PK)
        if history:
            h = np.concatenate([h, np.full(iters + 1 - len(h), h[-1])])
            costs += h
    return (Suu, list(costs)) if history else Suu


_ALPHA = np.r_[0.0, np.logspace(-4, 0.5, 40)]


def _solve_chunk(H, a, w, S0, iters, floor, tol, P=None, rho=None):
    """LM in residual space with an exact line search: s(L + t dL) is
    quadratic in t, so the cost along the step is known for every t
    from three vectors per line, and the best t of a grid is taken.
    Lines that have converged drop out of the batch.

    H is the FRF in the solve's basis (H P), L the drive factor in it.
    rho (n,) > 0 adds the drive residual r_d = sqrt(rho) ||P L||_F (the
    physical drive rms on the line, weighted), so the cost becomes
    sum_k r_k^2 + rho trace(Suu)."""
    n, n_out, n_in = H.shape
    on = a > 0
    la = np.where(on, np.log10(np.where(on, a, 1.0)), 0.0)
    wm = np.where(on, w[None, :], 0.0)
    pen = rho is not None and np.any(rho > 0)
    if P is None:
        P = np.broadcast_to(np.eye(n_in), (n, n_in, n_in))
    PhP = _cT(P) @ P if pen else None
    rho = np.zeros(n) if rho is None else np.asarray(rho, float)
    L = _sqrt_psd(S0, floor)
    dead = np.einsum('fij,fij->f', L, L.conj()).real <= 0
    if dead.any():
        L[dead] = np.eye(n_in) * np.sqrt(floor)

    def drive2(Ls, PhPs):
        return np.einsum('fij,fik,fkj->f', Ls.conj(), PhPs, Ls).real

    A, s, r = _cost_parts(H, L, la, wm, floor)
    d2 = drive2(L, PhP) if pen else np.zeros(n)
    cost = np.sum(r ** 2, axis=1) + rho * d2
    hist = [cost.sum()]
    lam = np.full(n, 1e-3)
    stall = np.zeros(n, int)
    act = np.flatnonzero(cost > 1e-14)
    HHh = H @ _cT(H)
    m = n_out + 1 if pen else n_out
    eye = np.eye(m)
    t2 = _ALPHA[None, :, None]
    for _ in range(iters):
        if act.size == 0:
            break
        Ha, Aa, sa, ra, wa, laa = H[act], A[act], s[act], r[act], wm[act], la[act]
        na = act.size
        c = wa / (sa * LN10)
        JJ = np.zeros((na, m, m))
        M = 4 * np.real(np.conj(Aa @ _cT(Aa)) * HHh[act])
        JJ[:, :n_out, :n_out] = c[:, :, None] * c[:, None, :] * M
        rr = np.zeros((na, m))
        rr[:, :n_out] = ra
        unused = np.zeros((na, m), bool)
        unused[:, :n_out] = wa == 0
        if pen:
            rh, PhPa, La = rho[act], PhP[act], L[act]
            nd = np.sqrt(np.maximum(d2[act], 1e-300))
            gd = (np.sqrt(rh) / nd)[:, None, None] * (PhPa @ La)
            JJ[:, :n_out, -1] = JJ[:, -1, :n_out] = 2 * c * np.einsum(
                'fki,fij,fkj->fk', Ha, gd, Aa.conj()).real
            JJ[:, -1, -1] = np.einsum('fij,fij->f', gd, gd.conj()).real
            rr[:, -1] = np.sqrt(rh) * nd
            unused[:, -1] = rh <= 0
        sc = np.maximum(np.einsum('fkk->f', JJ) / m, 1e-300)
        Mlm = JJ + (lam[act] * sc)[:, None, None] * eye + unused[:, :, None] * eye
        v = np.linalg.solve(Mlm, -rr[..., None])[..., 0]
        dL = 2 * _cT(Ha) @ ((c * v[:, :n_out])[:, :, None] * Aa)
        if pen:
            dL = dL + v[:, -1, None, None] * gd
        B = Ha @ dL
        b = 2 * np.einsum('fkm,fkm->fk', Aa.conj(), B).real
        q = np.einsum('fkm,fkm->fk', B, B.conj()).real
        st = sa[:, None, :] + t2 * b[:, None, :] + t2 ** 2 * q[:, None, :]
        ct = np.sum((wa[:, None, :] * (np.log10(np.maximum(st, floor))
                                       - laa[:, None, :])) ** 2, axis=2)
        if pen:
            p1 = 2 * np.einsum('fij,fik,fkj->f', La.conj(), PhPa, dL).real
            p2 = drive2(dL, PhPa)
            ct = ct + rh[:, None] * (d2[act][:, None] + _ALPHA[None, :] * p1[:, None]
                                     + _ALPHA[None, :] ** 2 * p2[:, None])
        k = ct.argmin(1)
        cbest = ct[np.arange(na), k]
        t = _ALPHA[k]
        good = cbest < cost[act] * (1 - 1e-12)
        g = act[good]
        L[g] += t[good][:, None, None] * dL[good]
        A[g], s[g], r[g] = _cost_parts(H[g], L[g], la[g], wm[g], floor)
        if pen:
            d2[g] = drive2(L[g], PhP[g])
        gain = np.zeros(na)
        newc = np.sum(r[g] ** 2, axis=1) + rho[g] * d2[g]
        gain[good] = (cost[g] - newc) / np.maximum(cost[g], 1e-300)
        cost[g] = newc
        la_ = lam[act]
        la_ = np.where(good & (t > 0.3), np.maximum(la_ / 3, 1e-12),
                       np.where(good, la_, np.minimum(la_ * 10, 1e6)))
        lam[act] = la_
        stall[act] = np.where(gain < tol, stall[act] + 1, 0)
        hist.append(cost.sum())
        act = act[(stall[act] < 5) & (cost[act] > 1e-14)]
    return L, np.array(hist)
