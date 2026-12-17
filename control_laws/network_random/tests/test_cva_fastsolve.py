"""The batched FRF drive solves against the line-by-line ones."""
import numpy as np

from cva_fastsolve import asd_drive_fast, cpsd_drive_fast, drive_basis
from cva_ramp import asd_drive, cpsd_drive


def _plant(n_f=40, n_out=6, n_in=3, seed=0):
    rng = np.random.default_rng(seed)
    H = rng.normal(size=(n_f, n_out, n_in)) + 1j * rng.normal(size=(n_f, n_out, n_in))
    asd = 10 ** rng.uniform(-1, 1, size=(n_f, n_out))
    return H, asd


def _db(H, S, asd):
    s = np.einsum('fij,fjk,fik->fi', H, S, H.conj()).real
    return 10 * np.log10(s / asd)


def test_cpsd_drive_fast_matches_loop():
    H, asd = _plant()
    Syy = np.zeros((len(asd), 6, 6), complex)
    Syy[:, range(6), range(6)] = asd
    w = np.linspace(1, 2, 6)
    np.testing.assert_allclose(cpsd_drive_fast(H, Syy, w), cpsd_drive(H, Syy, w),
                               rtol=1e-9, atol=1e-12)


def test_reachable_target_is_met_exactly():
    # square plant: every ASD set is reachable
    H, _ = _plant(n_out=3, n_in=3)
    asd = np.einsum('fij,fij->fi', H, H.conj()).real   # response to unit drives
    S = asd_drive_fast(H, asd, cond=0)
    assert np.abs(_db(H, S, asd)).max() < 1e-3


def test_fit_at_least_as_good_as_scipy():
    H, asd = _plant(n_f=8)
    S_fast = asd_drive_fast(H, asd, cond=0, iters=300)
    S_old = asd_drive(H, asd)
    e_fast = np.sqrt((_db(H, S_fast, asd) ** 2).mean())
    e_old = np.sqrt((_db(H, S_old, asd) ** 2).mean())
    assert e_fast <= e_old + 0.05


def test_output_is_a_valid_cpsd_and_zero_off_band():
    H, asd = _plant()
    asd[:5] = 0
    S = asd_drive_fast(H, asd)
    assert np.all(S[:5] == 0)
    np.testing.assert_allclose(S, np.conj(np.swapaxes(S, 1, 2)), atol=1e-12)
    assert np.linalg.eigvalsh(S[5:]).min() > -1e-9 * np.abs(S).max()


def test_drive_basis_drops_weak_directions():
    H, _ = _plant(n_f=4)
    U, sv, Vh = np.linalg.svd(H, full_matrices=False)
    sv[:, -1] = 1e-6 * sv[:, 0]
    Hw = U * sv[:, None, :] @ Vh
    P, Pinv, rank = drive_basis(Hw, cond=1e-3)
    assert np.all(rank == 2)
    Q = Hw @ P                                   # orthonormal kept columns
    G = np.conj(np.swapaxes(Q, 1, 2)) @ Q
    np.testing.assert_allclose(G, np.broadcast_to(np.diag([1., 1, 0]), G.shape), atol=1e-9)
