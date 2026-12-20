"""
cva_residual.py
===============
A modal FRF backbone with a network-learned residual nonlinear force in
each mode, for transient (shock) waveform control of strongly nonlinear
plants (the 30 % softening plate, where neither FRF + TWR nor the
frequency-shift network of cva_transient.ScheduledModalModel controls).

ScheduledModalModel lets a network set each mode's frequency, block by
block, from its running level. That cannot describe what a strong
instantaneous nonlinearity does inside a block: harmonics, waveform
distortion, amplitude-dependent decay. Here each in-band mode of the
identification FRF is an oscillator with an extra force from a small
network of the mode's own state:

    q_m'' + 2 z_m w_m q_m' + w_m^2 q_m = x_m(t) + g_m(q_m, q_m')
    y(u) = irfft(H0 U) + sum_m phi_m [acc_m(nonlinear) - acc_m(linear)]

x_m = b_m^T u is the modal force (cva_transient's rank-one fit of each
mode of H0), g_m(q, v) = w_m^2 q_s,m [MLP_m(q/q_s,m, v/(w_m q_s,m)) -
MLP_m(0, 0)], one tanh MLP (2 -> hidden -> hidden -> 1) per mode, q_s,m
the largest modal displacement in the training shots. g_m(0, 0) = 0, so
the model is the FRF at low level.

Training (train):
  1. Equation error. From each measured shot the modal accelerations are
     the least-squares fit of phi to the residual y - FRF(u) (every control
     weighted by 1 / its rms), plus each mode's linear response; the modal
     displacement and velocity follow by inverting the discrete oscillator
     on the FFT lines of the band, and the residual force is what is left
     of the equation of motion. The network is a plain regression of that
     force on (q, v), by L-BFGS. No local minima from shifted resonances.
  2. Output error (optional, `oe_iters`): the model's own free run is
     fitted to the measured responses, gradients by the adjoint of the
     nonlinear oscillators.

Drive solve: Gauss-Newton. The model linearised about a trajectory is a
time-varying linear system (stiffness and damping of each mode change
sample by sample by dg/dq, dg/dv), with an exact adjoint, so each step is a
CGLS solve as in cva_transient. Offline (solve_drive) the trajectory is the
model's own; after a shot (correction) it is the trajectory measured on the
plant (step 1's states), and the right side is the measured error, so a
correction is a Newton step on the plant with the model's Jacobian.

    m = ResidualModalModel(H0, fs, N, band=(20, 4000))
    m.train([(u1, y1), (u2, y2), ...])
    u = m.solve_drive(r, u0=u)               # offline, through the model
    y = plant(u)
    u = u + m.correction(u, y, r)            # after each shot
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from cva_transient import ScheduledModalModel, nrms


class ResidualModalModel(ScheduledModalModel):

    def __init__(self, H0, fs: float, N: int, band=(20.0, 4000.0), hidden: int = 8,
                 n_pairs: int = 30, modes_f=None, seed: int = 0, l2: float = 1e-5,
                 odd: bool = True):
        super().__init__(H0, fs, N, band=band, hidden=0, n_pairs=n_pairs,
                         modes_f=modes_f, seed=seed)
        self.hidden = int(hidden)
        self.l2 = float(l2)
        self.odd = bool(odd)
        self.trained = False
        self.rng = np.random.default_rng(seed)
        nm = len(self.w)
        self.qs = np.ones(nm)
        self.theta = self._init_params(self.rng)
        T = 1.0 / self.fs
        a11, a12, a21, a22, g1, g2 = self._zoh(self.w)
        self.Ad = np.array([[a11, a12], [a21, a22]])          # (2, 2, modes)
        self.Bd = np.array([g1, g2])                          # (2, modes)
        self.c = np.array([-self.w ** 2, -2 * self.z * self.w])
        self.T = T

    # -- the per-mode networks ------------------------------------------------------
    def _shapes(self):
        nm, h = len(self.w), self.hidden
        return [('W1', (nm, 2, h)), ('b1', (nm, h)), ('W2', (nm, h, h)), ('b2', (nm, h)),
                ('W3', (nm, h))]

    def _init_params(self, rng):
        parts = []
        for k, sh in self._shapes():
            if k == 'W3':
                parts.append(1e-3 * rng.standard_normal(sh).ravel())
            elif k.startswith('W'):
                parts.append(rng.standard_normal(sh).ravel() / np.sqrt(sh[1]))
            else:
                parts.append(0.1 * rng.standard_normal(sh).ravel())
        return np.concatenate(parts)

    def _scale(self):
        """Input scales (q, v) and output scale per mode."""
        return self.qs, self.w * self.qs, self.w ** 2 * self.qs

    def _mlp_fwd(self, p, Xm):
        """Per-mode MLP on Xm (M, B, 2): output (M, B), input Jacobian (M, B,
        2) and a backward closure G (M, B) -> parameter gradient dict."""
        a1 = np.tanh(Xm @ p['W1'] + p['b1'][:, None])
        a2 = np.tanh(a1 @ p['W2'] + p['b2'][:, None])
        o = np.einsum('mbh,mh->mb', a2, p['W3'])
        d2 = (1 - a2 ** 2) * p['W3'][:, None]
        d1 = (d2 @ np.swapaxes(p['W2'], 1, 2)) * (1 - a1 ** 2)
        dX = d1 @ np.swapaxes(p['W1'], 1, 2)

        def back(G):
            out = {'W3': np.einsum('mb,mbh->mh', G, a2)}
            gz2 = G[..., None] * d2
            out['W2'] = np.swapaxes(a1, 1, 2) @ gz2
            out['b2'] = gz2.sum(1)
            gz1 = G[..., None] * d1
            out['W1'] = np.swapaxes(Xm, 1, 2) @ gz1
            out['b1'] = gz1.sum(1)
            return out
        return o, dX, back

    def net(self, q, v, th=None, grad: bool = False):
        """g (..., modes) for states q, v (..., modes). With grad, also
        dg/dq, dg/dv and a backward closure for parameter gradients.
        odd: g = so [MLP(z) - MLP(-z)] / 2; else so [MLP(z) - MLP(0)]."""
        th = self.theta if th is None else th
        p = self._unpack(th)
        sq, sv, so = self._scale()
        sh = q.shape
        M = len(self.w)
        X = np.stack([q / sq, v / sv], -1).reshape(-1, M, 2)
        Xm = np.swapaxes(X, 0, 1)                                         # (M, B, 2)
        o1, dX1, back1 = self._mlp_fwd(p, Xm)
        if self.odd:
            o2, dX2, back2 = self._mlp_fwd(p, -Xm)
            o = 0.5 * (o1 - o2)
            dX = 0.5 * (dX1 + dX2)
        else:
            o2, _, back2 = self._mlp_fwd(p, np.zeros((M, 1, 2)))
            o = o1 - o2
            dX = dX1
        g = (o * so[:, None]).T.reshape(sh)
        if not grad:
            return g
        gq = (dX[..., 0] * (so / sq)[:, None]).T.reshape(sh)
        gv = (dX[..., 1] * (so / sv)[:, None]).T.reshape(sh)

        def back(gg):
            """gg dL/dg (..., modes) -> dL/dtheta."""
            G = np.swapaxes(gg.reshape(-1, M), 0, 1) * so[:, None]        # (M, B)
            g1 = back1(G)
            if self.odd:
                g2 = back2(G)
                out = {k: 0.5 * (g1[k] - g2[k]) for k in g1}
            else:
                g2 = back2(G.sum(1, keepdims=True))
                out = {k: g1[k] - g2[k] for k in g1}
            return np.concatenate([out[k].ravel() for k, _ in self._shapes()])
        return g, gq, gv, back

    # -- the nonlinear oscillators ----------------------------------------------------
    def run_nl(self, x, th=None):
        """Free run of the nonlinear oscillators on modal forces x (N, ...,
        modes): acceleration, displacement, velocity, residual force."""
        th = self.theta if th is None else th
        p = self._unpack(th)
        sq, sv, so = self._scale()
        W1q, W1v = p['W1'][:, 0, :] / sq[:, None], p['W1'][:, 1, :] / sv[:, None]
        b1, W2, b2, W3 = p['b1'], p['W2'], p['b2'], p['W3'] * so[:, None]
        odd = self.odd
        a20 = np.tanh(np.einsum('mh,mhk->mk', np.tanh(b1), W2) + b2)
        o0 = np.einsum('mh,mh->m', a20, W3)
        Ad, Bd, c = self.Ad, self.Bd, self.c
        shp = x.shape[1:]
        q = np.zeros(shp)
        v = np.zeros(shp)
        acc, Q, V, G = (np.empty(x.shape) for _ in range(4))
        for n in range(x.shape[0]):
            lin = q[..., None] * W1q + v[..., None] * W1v                    # (..., M, H)
            a2 = np.tanh(np.einsum('...mh,mhk->...mk', np.tanh(lin + b1), W2) + b2)
            if odd:
                a2m = np.tanh(np.einsum('...mh,mhk->...mk', np.tanh(b1 - lin), W2) + b2)
                g = 0.5 * np.einsum('...mh,mh->...m', a2 - a2m, W3)
            else:
                g = np.einsum('...mh,mh->...m', a2, W3) - o0
            f = x[n] + g
            Q[n], V[n], G[n] = q, v, g
            acc[n] = f + c[0] * q + c[1] * v
            q, v = Ad[0, 0] * q + Ad[0, 1] * v + Bd[0] * f, Ad[1, 0] * q + Ad[1, 1] * v + Bd[1] * f
        return acc, Q, V, G

    def tv_forward(self, dx, gq, gv):
        """Tangent of the oscillators about a trajectory with Jacobians gq,
        gv (N, modes): d acc (N, modes) for d x (N, modes)."""
        Ad, Bd, c = self.Ad, self.Bd, self.c
        dq = np.zeros(dx.shape[1:])
        dv = np.zeros(dx.shape[1:])
        out = np.empty(dx.shape)
        for n in range(dx.shape[0]):
            df = dx[n] + gq[n] * dq + gv[n] * dv
            out[n] = df + c[0] * dq + c[1] * dv
            dq, dv = (Ad[0, 0] * dq + Ad[0, 1] * dv + Bd[0] * df,
                      Ad[1, 0] * dq + Ad[1, 1] * dv + Bd[1] * df)
        return out

    def tv_adjoint(self, a, gq, gv):
        """Adjoint of tv_forward: a (N, modes) -> d x bar (N, modes); also
        returns dL/dg per sample (the same thing: g enters as x does)."""
        Ad, Bd, c = self.Ad, self.Bd, self.c
        lq = np.zeros(a.shape[1:])
        lv = np.zeros(a.shape[1:])
        xb = np.empty(a.shape)
        for n in range(a.shape[0] - 1, -1, -1):
            fb = a[n] + Bd[0] * lq + Bd[1] * lv                 # dL/df_n
            xb[n] = fb
            lq, lv = (c[0] * a[n] + gq[n] * fb + Ad[0, 0] * lq + Ad[1, 0] * lv,
                      c[1] * a[n] + gv[n] * fb + Ad[0, 1] * lq + Ad[1, 1] * lv)
        return xb

    def acc_linear(self, x):
        W0 = np.broadcast_to(self.w, (self.n_blk, len(self.w)))
        return self.run_modes(x, W0)[0]

    def predict(self, u, return_states: bool = False):
        x = self.modal_force(u)
        acc, Q, V, G = self.run_nl(x)
        y = self.linear(u) + self.phi.T @ (acc - self.acc_linear(x)).T
        return (y, (Q, V, G)) if return_states else y

    # -- states from a measured shot ----------------------------------------------------
    def _weights(self, y):
        return 1 / np.maximum(np.sqrt(np.mean(y ** 2, axis=1)), 1e-12)

    def extract(self, u, y):
        """Modal force x, acceleration, displacement, velocity and residual
        force (each (N, modes)) of a measured shot (equation error)."""
        wch = self._weights(y)
        x = self.modal_force(u)
        acc_lin = self.acc_linear(x)
        P = self.phi * wch[None]
        res = (y - self.linear(u)) * wch[:, None]
        dacc = np.linalg.solve(P @ P.T, P @ res).T                        # (N, modes)
        acc = acc_lin + dacc
        # invert the discrete oscillator: s_{n+1} = (Ad - Bd c^T) s_n + Bd acc_n
        At = self.Ad - self.Bd[:, None] * self.c[None]                    # (2, 2, M)
        z = np.exp(2j * np.pi * self.f / self.fs)                         # (F,)
        A = np.fft.rfft(acc, axis=0)                                      # (F, M)
        # (zI - At)^-1 Bd, per line and mode
        a, b, cc, d = (z[:, None] - At[0, 0]), -At[0, 1], -At[1, 0], (z[:, None] - At[1, 1])
        det = a * d - b * cc
        det = np.where(np.abs(det) > 0, det, 1)
        hq = (d * self.Bd[0] - b * self.Bd[1]) / det
        hv = (-cc * self.Bd[0] + a * self.Bd[1]) / det
        # every line from the band's lower edge up: the nonlinear part of the
        # response has harmonics above the band
        mask = (self.f >= self.f[self.band][0])[:, None]
        Q = np.fft.irfft(A * hq * mask, self.N, axis=0)
        V = np.fft.irfft(A * hv * mask, self.N, axis=0)
        G = acc - x - self.c[0] * Q - self.c[1] * V
        return x, acc, Q, V, G

    # -- training -------------------------------------------------------------------------
    def train(self, records, iters: int = 300, oe_iters: int = 0, max_samples: int = 20000,
              verbose: bool = True, warm: bool = False):
        """Fit the networks to shots [(u, y), ...]: `iters` L-BFGS
        iterations of equation error, then `oe_iters` of output error. With
        warm, start from the current networks (rescaled if the shots reach
        larger modal displacements than before)."""
        t0 = time.time()
        ex = [self.extract(u, y) for u, y in records]
        Qa = np.concatenate([e[2] for e in ex], 0)
        Va = np.concatenate([e[3] for e in ex], 0)
        Ga = np.concatenate([e[4] for e in ex], 0)
        qs_new = np.max(np.abs(Qa), axis=0)
        if not warm or not self.trained:
            self.qs = qs_new
            self.theta = self._init_params(self.rng)
        elif np.any(qs_new > 1.05 * self.qs):
            # rescale, keeping the function: inputs q / qs and v / (w qs),
            # output w^2 qs o
            p = self._unpack(self.theta.copy())
            k = qs_new / self.qs
            p['W1'] = p['W1'] * k[:, None, None]
            p['W3'] = p['W3'] / k[:, None]
            self.theta = np.concatenate([p[n].ravel() for n, _ in self._shapes()])
            self.qs = qs_new
        # weight of mode m: its output size per unit force and its force scale
        wch = np.mean([self._weights(y) for _, y in records], axis=0)
        pm = np.sum((self.phi * wch[None]) ** 2, axis=1)                  # (M,)
        so = self._scale()[2]
        wm = pm * so ** 2
        wm = wm / wm.sum()
        # every shot counts the same whatever its level: samples weighted by
        # 1 / the shot's (mode-weighted) residual force energy
        ws = np.concatenate([np.full(self.N, 1 / max(np.sum(wm * np.mean((e[4] / so) ** 2, 0)),
                                                     1e-30)) for e in ex])
        idx = np.arange(len(Qa))
        if len(idx) > max_samples:
            # keep the busy samples of each shot, and a random rest
            e = np.sum((Qa / self.qs) ** 2, axis=1) * ws
            keep = np.argsort(e)[-max_samples // 2:]
            rest = self.rng.choice(np.setdiff1d(idx, keep), max_samples - len(keep), replace=False)
            idx = np.concatenate([keep, rest])
        Qs, Vs, Gs, ws = Qa[idx], Va[idx], Ga[idx], ws[idx]
        ws = ws / np.sum(ws[:, None] * wm * (Gs / so) ** 2)     # loss 1 at g = 0

        def fun(th):
            g, _, _, back = self.net(Qs, Vs, th, grad=True)
            d = (g - Gs) / so
            L = np.sum(ws[:, None] * wm * d ** 2)
            grad = back(2 * ws[:, None] * wm * d / so)
            return L + self.l2 * th @ th, grad + 2 * self.l2 * th

        if iters:
            r = minimize(fun, self.theta, jac=True, method='L-BFGS-B', options=dict(maxiter=iters))
            self.theta = r.x
            ee, nit = float(r.fun), r.nit
        else:
            ee, nit = float(fun(self.theta)[0]), 0
        self.trained = True
        oe = None
        if oe_iters:
            oe = self.train_output_error(records, oe_iters)
        fits = [nrms(self.predict(u), y) / max(nrms(self.linear(u), y), 1e-12)
                for u, y in records]
        self.train_info = dict(equation_error=ee, output_error=oe, nit=nit,
                               free_run_vs_linear=fits, seconds=time.time() - t0)
        if verbose:
            print(f'  residual network on {len(records)} shots in {time.time() - t0:.1f} s: '
                  f'force fit {ee:.3f} of the force energy; free-run error / FRF error '
                  + ' '.join(f'{x:.2f}' for x in fits), flush=True)
        return self

    def train_output_error(self, records, iters: int = 30):
        """Refine the networks on the free-run output error of every shot."""
        X = np.stack([self.modal_force(u) for u, _ in records], 1)        # (N, S, M)
        lin = [self.linear(u) for u, _ in records]
        W = [self._weights(y) for _, y in records]
        A0 = np.stack([self.acc_linear(X[:, s]) for s in range(X.shape[1])], 1)
        den = sum(np.sum(((y - l) * w[:, None]) ** 2) for (_, y), l, w in zip(records, lin, W))

        def fun(th):
            acc, Q, V, G = self.run_nl(X, th)
            L = 0.0
            abar = np.empty_like(acc)
            for s, ((_, y), l, w) in enumerate(zip(records, lin, W)):
                e = (l + self.phi.T @ (acc[:, s] - A0[:, s]).T - y) * w[:, None]
                L += np.sum(e ** 2)
                abar[:, s] = 2 * ((self.phi * w[None]) @ e).T / den
            _, gq, gv, back = self.net(Q, V, th, grad=True)
            fb = self.tv_adjoint(abar, gq, gv)
            return L / den + self.l2 * th @ th, back(fb) + 2 * self.l2 * th

        r = minimize(fun, self.theta, jac=True, method='L-BFGS-B', options=dict(maxiter=iters))
        self.theta = r.x
        return float(r.fun)

    # -- drive solve ----------------------------------------------------------------------
    def operator_at(self, gq, gv):
        """Forward and adjoint of du -> dy, linearised about a trajectory
        with residual-force Jacobians gq, gv (N, modes)."""
        def fwd(du):
            dx = self.modal_force(du)
            da = self.tv_forward(dx, gq, gv) - self.acc_linear(dx)
            return self.linear(du) + self.phi.T @ da.T

        def adj(e):
            a = (self.phi @ e).T
            W0 = np.broadcast_to(self.w, (self.n_blk, len(self.w)))
            xb = self.tv_adjoint(a, gq, gv) - self.run_modes_adj(a, W0)
            return self._linear_adj(e) + self._modal_force_adj(xb)
        return fwd, adj

    def _cgls(self, fwd0, adj0, r, u_ref, inner, reg, drive_mask, weights, precondition):
        """min ||W (r - J du)||^2 + lam ||P^-1 (u_ref + du)||^2, du = P x."""
        w = np.ones(self.n_out) if weights is None else np.asarray(weights, float)
        dm = np.ones(self.N) if drive_mask is None else np.asarray(drive_mask, float)
        g2 = np.mean(np.abs(self.H0) ** 2, axis=(1, 2))
        pc = np.zeros(len(self.f))
        pc[self.band] = 1 / np.sqrt(np.maximum(g2[self.band], 1e-300))
        if not precondition:
            pc[self.band] = 1 / np.sqrt(g2[self.band].max())
        Pm = lambda x: np.fft.irfft(np.fft.rfft(x, axis=1) * pc[None], self.N, axis=1)
        lam = reg * self.n_out
        fwd = lambda x: w[:, None] * fwd0(Pm(x) * dm[None])
        adj = lambda e: Pm(adj0(w[:, None] * e) * dm[None])
        U = np.fft.rfft(u_ref, axis=1)
        x0 = np.fft.irfft(np.where(pc > 0, U / np.where(pc > 0, pc, 1), 0), self.N, axis=1)
        x = np.zeros_like(x0)
        rr = w[:, None] * r
        sres = adj(rr) - lam * (x0 + x)
        p = sres.copy()
        gam = np.sum(sres ** 2)
        for _ in range(inner):
            q = fwd(p)
            al = gam / (np.sum(q ** 2) + lam * np.sum(p ** 2))
            x = x + al * p
            rr = rr - al * q
            sres = adj(rr) - lam * (x0 + x)
            gn = np.sum(sres ** 2)
            p = sres + gn / gam * p
            gam = gn
        return Pm(x) * dm[None]

    def solve_drive(self, r, u0=None, outer: int = 4, inner: int = 30, reg: float = 1e-4,
                    drive_mask=None, weights=None, precondition: bool = True,
                    verbose: bool = True):
        """Drive whose model response fits r: Gauss-Newton through the model."""
        t0 = time.time()
        u = np.zeros((self.n_in, self.N)) if u0 is None else np.array(u0, float)
        hist = []
        for it in range(outer):
            y, (Q, V, _) = self.predict(u, return_states=True)
            hist.append(nrms(y, r))
            _, gq, gv, _ = self.net(Q, V, grad=True)
            fwd, adj = self.operator_at(gq, gv)
            u = u + self._cgls(fwd, adj, r - y, u, inner, reg, drive_mask, weights, precondition)
            if verbose:
                print(f'  GN pass {it + 1}: model error before {hist[-1]:.4f} '
                      f'({time.time() - t0:.1f} s)', flush=True)
        hist.append(nrms(self.predict(u), r))
        self.solve_info = dict(seconds=time.time() - t0, history=hist)
        if verbose:
            print(f'  model error after {hist[-1]:.4f}', flush=True)
        return u

    def correction(self, u, y, r, inner: int = 30, reg: float = 1e-4, drive_mask=None,
                   weights=None, precondition: bool = True, about: str = 'measured'):
        """Drive correction after a shot: a Newton step on the plant, the
        Jacobian the model's linearised about the measured trajectory
        (about='measured') or about the model's own run of u ('model')."""
        if about == 'measured':
            _, _, Q, V, _ = self.extract(u, y)
        else:
            _, (Q, V, _) = self.predict(u, return_states=True)
        _, gq, gv, _ = self.net(Q, V, grad=True)
        fwd, adj = self.operator_at(gq, gv)
        return self._cgls(fwd, adj, r - y, u, inner, reg, drive_mask, weights, precondition)

    def correction_mismatch(self, u, y, r, outer: int = 3, **kw):
        """Drive correction after a shot by the model with the shot's
        mismatch added: the drive u' whose model response plus the measured
        mismatch (y - model(u)) fits r, by Gauss-Newton from u. Returns
        u' - u. Uses the model's nonlinearity over the whole step, not only
        its slope at u."""
        mis = y - self.predict(u)
        un = self.solve_drive(r - mis, u0=u, outer=outer, verbose=False, **kw)
        return un - u
