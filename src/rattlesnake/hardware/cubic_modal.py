# -*- coding: utf-8 -*-
"""
Sample-by-sample modal integration with a bounded cubic softening and quadratic damping, for the
state-space virtual hardware (state_space_virtual_hardware.py). Used when the state space file
holds ``cubic_qt`` (per mode, inf for a linear mode), ``cubic_c2`` and ``cubic_fraction``. Each
mode follows

    q'' + 2 z w q' + w^2 q (1 - fraction r^2 / (1 + r^2)) + c2 q' |q'| = f,   r = q / q_t

(the offline CubicModalPlate of control_laws/network_random/transient_plate.py). The
nonlinearity is instantaneous, so the plant is time invariant: a shot gives the same response
wherever it falls relative to the reads, unlike the per-read softening, and it softens during a
shock. A must be modal: 2x2 blocks [[0, 1], [-w^2, -2 z w]] on state pairs (q, v), with B only on
the v states. Each oversampled step is an exact zero-order-hold step of the linear part, with the
force held at the mean of the step's two end samples (no half-step delay, like lsim's linear
interpolation) plus the nonlinear force at the step's start.
"""
import numpy as np


class CubicModalIntegrator:
    def __init__(self, data, rate):
        A, B, C, D = (np.asarray(data[k], float) for k in "ABCD")
        n = A.shape[0]
        self.q = np.arange(0, n, 2)
        self.v = self.q + 1
        if not (np.allclose(A[self.q, self.v], 1.0) and np.allclose(B[self.q], 0.0)):
            raise ValueError("cubic hardware needs a modal A with forces on the velocity states")
        w = np.sqrt(-A[self.v, self.q])
        z = -A[self.v, self.v] / (2 * w)
        T = 1.0 / rate
        wd = w * np.sqrt(1 - z**2)
        e = np.exp(-z * w * T)
        c, s = np.cos(wd * T), np.sin(wd * T)
        self.a11, self.a12 = e * (c + z * w / wd * s), e * s / wd
        self.a21, self.a22 = -e * w**2 / wd * s, e * (c - z * w / wd * s)
        self.g1, self.g2 = (1 - self.a11) / w**2, self.a12
        self.Bv = B[self.v]
        self.Cq, self.Cv, self.D = C[:, self.q], C[:, self.v], D
        self.phi_acc = C[:, self.q] / (-(w**2))        # acceleration per unit modal force
        self.k = w**2 * float(np.ravel(data["cubic_fraction"])[0])
        self.inv_qt2 = 1.0 / np.ravel(data["cubic_qt"]).astype(float) ** 2
        self.c2 = np.ravel(data["cubic_c2"]).astype(float)
        self.reset()

    def reset(self):
        self.qs = np.zeros(self.q.size)
        self.vs = np.zeros(self.q.size)

    def run(self, force):
        """force (n_samples + 1, n_inputs) at the integration rate, as lsim takes it (the last
        sample starts the next read) -> outputs (n_outputs, n_samples), each from the state before
        that sample's step; the state carries over to the next call."""
        force = np.asarray(force, float)
        F = self.Bv @ force.T
        Fm = 0.5 * (F[:, :-1] + F[:, 1:])
        N = Fm.shape[1]
        Q = np.empty((self.q.size, N))
        V = np.empty((self.q.size, N))
        FN = np.empty((self.q.size, N))
        q, v = self.qs, self.vs
        a11, a12, a21, a22, g1, g2 = self.a11, self.a12, self.a21, self.a22, self.g1, self.g2
        k, inv_qt2, c2 = self.k, self.inv_qt2, self.c2
        for n in range(N):
            r2 = q * q * inv_qt2
            fnl = k * q * r2 / (1 + r2) - c2 * v * np.abs(v)
            Q[:, n], V[:, n], FN[:, n] = q, v, fnl
            ft = Fm[:, n] + fnl
            q, v = a11 * q + a12 * v + g1 * ft, a21 * q + a22 * v + g2 * ft
        self.qs, self.vs = q, v
        return self.Cq @ Q + self.Cv @ V + self.phi_acc @ FN + self.D @ force[:-1].T
