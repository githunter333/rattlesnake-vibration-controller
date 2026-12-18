"""Adjoint and SRS checks for cva_transient (no plate files needed)."""
import numpy as np

from cva_transient import ScheduledModalModel, srs


def _plant(fs=4096, N=4096):
    f = np.fft.rfftfreq(N, 1 / fs)
    s = 2j * np.pi * f[:, None, None]
    rng = np.random.default_rng(0)
    H = np.zeros((len(f), 4, 2), complex)
    for fn in (300.0, 700.0, 1100.0):
        w = 2 * np.pi * fn
        H += rng.standard_normal((4, 1)) @ rng.standard_normal((1, 2)) * s ** 2 / (s ** 2 + 0.02 * w * s + w ** 2)
    return H, fs, N


def test_operator_adjoint():
    H, fs, N = _plant()
    m = ScheduledModalModel(H, fs, N, band=(50, 1800), n_pairs=8)
    assert len(m.w) == 3
    rng = np.random.default_rng(1)
    wblk = m.w[None] * (1 - rng.uniform(0, 0.1, (m.n_blk, len(m.w))))
    fwd, adj = m.operator(wblk)
    u = rng.standard_normal((2, N))
    e = rng.standard_normal((4, N))
    a, b = np.sum(fwd(u) * e), np.sum(u * adj(e))
    assert abs(a - b) < 1e-8 * max(abs(a), 1)


def test_srs_high_frequency_limit():
    fs = 16384
    t = np.arange(fs) / fs
    y = np.where(t < 0.001, 100 * np.sin(np.pi * t / 0.001), 0)
    assert abs(srs(y, fs, [6000])[0, 0] - 100) < 10
