"""
Bounded (saturating) modal softening for the 33-mode frame plant.

Replaces the cubic  F = wn^2*q + k3*q^3  (k3<0), whose restoring force turns
negative at q_esc = wn/sqrt(|k3|) and which escaped on runs 42/44/46/48.

Kernel:      g(q) = alpha + (1-alpha)*exp(-(q/qt)**2)
Force:       F(q) = wn^2 * q * g(q)

Properties, all asserted in self_test():
  * g(0) = 1  -> the small-amplitude modal frequency is EXACTLY the measured wn,
    so the linear FRF the article starts from is unchanged.
  * F(q) > 0 for all q != 0 (alpha > 0)  -> potential V(q) ~ 0.5*alpha*wn^2*q^2
    at large q, unbounded.  There is no finite well, hence NO ESCAPE at any
    amplitude, at any drive level, ever.
  * dF/dq > 0 everywhere iff alpha >= 0.3086. Below that the tangent stiffness
    dips negative over a band: still bounded, still no escape, but jumpy and
    stiff to integrate. We keep alpha above the bound.
  * Small-q expansion g ~ 1 - (1-alpha)q^2/qt^2 is identical to the cubic with
    k3n = -(1-alpha)/qt^2, i.e. qt = q_esc*sqrt(1-alpha). The existing
    escapecal per-mode q_esc calibration therefore carries over unchanged.
"""
import numpy as np

ALPHA_MONOTONE_MIN = 0.3086      # min over u of exp(-u^2)(1-2u^2) = -0.44626
ALPHA_DEFAULT      = 0.35


# ---------------------------------------------------------------- kernel ----
def soften_g(q, alpha, qt):
    """Stiffness multiplier. g(0)=1, g(inf)=alpha."""
    return alpha + (1.0 - alpha) * np.exp(-(np.asarray(q, float) / qt) ** 2)


def soften_force(q, wn, alpha, qt):
    """Modal restoring force per unit modal mass."""
    q = np.asarray(q, float)
    return (wn ** 2) * q * soften_g(q, alpha, qt)


def qt_from_q_esc(q_esc, alpha):
    """Match the cubic's small-amplitude softening: qt = q_esc*sqrt(1-alpha)."""
    return np.asarray(q_esc, float) * np.sqrt(1.0 - alpha)


# ------------------------------------------------- describing function ------
_TH = np.linspace(0.0, 2.0 * np.pi, 20001)
_S = np.sin(_TH)
_S2 = _S ** 2

def freq_ratio(A, alpha, qt):
    """f(A)/f_linear by first-harmonic balance for q = A*sin(theta)."""
    A = np.atleast_1d(np.asarray(A, float))
    out = np.empty_like(A)
    for i, a in enumerate(A):
        if a <= 0:
            out[i] = 1.0
            continue
        g = soften_g(a * _S, alpha, qt)
        keq = np.trapezoid(g * _S2, _TH) / np.pi     # = k_eq / wn^2
        out[i] = np.sqrt(max(keq, 0.0))
    return out if out.size > 1 else float(out[0])


def qt_for_target_shift(A0, target_shift, alpha):
    """qt such that freq_ratio(A0) = 1 - target_shift. Monotone -> bisect."""
    lo, hi = 1e-6 * A0, 1e4 * A0          # small qt -> big shift
    want = 1.0 - target_shift
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if freq_ratio(A0, alpha, mid) < want:
            lo = mid                       # too much shift -> raise qt
        else:
            hi = mid
    return np.sqrt(lo * hi)


# ------------------------------------------------------ mode selection ------
def select_in_band(mode_freqs_hz, f_lo=100.0, f_hi=1000.0):
    """Boolean mask: modes whose resonance sits inside the control band."""
    f = np.asarray(mode_freqs_hz, float)
    return (f >= f_lo) & (f <= f_hi)


def calibrate(mode_freqs_hz, q_control, q_sysid, target_shift=0.05,
              alpha=ALPHA_DEFAULT, f_lo=100.0, f_hi=1000.0):
    """
    Per-mode design. q_control / q_sysid are the modal amplitudes expected at
    0 dB under the shaped control drive and under the flat sysid drive.

    Bias note: unlike escapecal, we do NOT take max(q_control, q_sysid) for
    safety -- there is nothing to be safe from. We size qt on q_control so the
    0 dB control run hits the target, and REPORT the sysid shift so we can
    confirm the identification stays in the near-linear regime.
    """
    f = np.asarray(mode_freqs_hz, float)
    qc = np.asarray(q_control, float)
    qs = np.asarray(q_sysid, float)
    mask = select_in_band(f, f_lo, f_hi)

    qt = np.full(f.shape, np.inf)          # inf -> g == 1 -> exactly linear
    for i in np.flatnonzero(mask):
        qt[i] = qt_for_target_shift(qc[i], target_shift, alpha)

    rows = []
    for i in range(f.size):
        if not mask[i]:
            rows.append((i, f[i], False, np.inf, 0.0, 0.0, 0.0))
            continue
        s0 = 100.0 * (1.0 - freq_ratio(qc[i], alpha, qt[i]))
        s18 = 100.0 * (1.0 - freq_ratio(qc[i] * 10 ** (-18 / 20.0), alpha, qt[i]))
        ss = 100.0 * (1.0 - freq_ratio(qs[i], alpha, qt[i]))
        rows.append((i, f[i], True, qt[i], s0, s18, ss))
    return mask, qt, rows


def report(rows, alpha, target_shift):
    out = ["bounded softening calibration   alpha=%.3f  target=%.1f%% @ 0 dB"
           % (alpha, 100 * target_shift),
           "  mode      f_Hz  soft            qt   shift0dB  shift-18dB  shiftSysID"]
    for i, f, soft, qt, s0, s18, ss in rows:
        if soft:
            out.append("  %4d  %8.2f   yes  %12.5e   %7.3f%%    %7.3f%%    %7.3f%%"
                       % (i, f, qt, s0, s18, ss))
        else:
            out.append("  %4d  %8.2f    no             -         -           -           -" % (i, f))
    return "\n".join(out)


# -------------------------------------------------------------- self test ---
def self_test():
    import numpy as np
    ok = True

    # 1. normalization
    assert abs(soften_g(0.0, 0.35, 1.0) - 1.0) < 1e-14
    assert abs(soften_g(1e9, 0.35, 1.0) - 0.35) < 1e-12

    # 2. NO ESCAPE: force strictly positive, potential unbounded
    for alpha in (0.15, 0.35, 0.60):
        q = np.linspace(1e-9, 500.0, 2_000_001)
        F = soften_force(q, 1.0, alpha, 1.0)
        assert F.min() > 0.0, "force reversed at alpha=%g" % alpha
        V = np.trapezoid(F, q)
        assert V > 0.4 * alpha * 500.0 ** 2, "potential not growing at alpha=%g" % alpha

    # 3. monotonicity threshold
    q = np.linspace(0.0, 20.0, 2_000_001)
    lo = np.gradient(soften_force(q, 1.0, ALPHA_MONOTONE_MIN - 0.05, 1.0), q).min()
    hi = np.gradient(soften_force(q, 1.0, ALPHA_MONOTONE_MIN + 0.05, 1.0), q).min()
    assert lo < 0.0 < hi, "monotonicity bound wrong (%.4f, %.4f)" % (lo, hi)

    # 4. agrees with the cubic at small amplitude (this is the drop-in claim)
    alpha, q_esc = 0.35, 1.0
    qt = qt_from_q_esc(q_esc, alpha)
    for A in (0.02, 0.05, 0.10):
        sat = 1.0 - freq_ratio(A, alpha, qt)
        cub = 1.0 - np.sqrt(1.0 - 0.75 * (A / q_esc) ** 2)   # cubic describing fn
        assert abs(sat - cub) / cub < 0.02, "cubic mismatch at A=%g: %.5f vs %.5f" % (A, sat, cub)

    # 5. inverse solve round-trips
    for tgt in (0.02, 0.05, 0.10):
        qt = qt_for_target_shift(1.0, tgt, 0.35)
        assert abs((1.0 - freq_ratio(1.0, 0.35, qt)) - tgt) < 1e-6

    print("self_test: all 5 checks pass")
    return ok


if __name__ == "__main__":
    self_test()
    rng = np.random.default_rng(0)
    f = np.sort(np.concatenate([rng.uniform(30, 99, 4),
                                rng.uniform(100, 1000, 22),
                                rng.uniform(1001, 3000, 7)]))
    qc = rng.uniform(0.4, 1.6, f.size)
    qs = qc * rng.uniform(0.25, 1.2, f.size)
    mask, qt, rows = calibrate(f, qc, qs, 0.05, ALPHA_DEFAULT)
    print()
    print(report(rows, ALPHA_DEFAULT, 0.05))
    print()
    print("softened %d of %d modes; all linear-plant modes outside 100-1000 Hz untouched"
          % (mask.sum(), f.size))
    ss = np.array([r[6] for r in rows if r[2]])
    print("sysid-level shift across softened modes: min %.3f%%  max %.3f%%  (want << 5%%)"
          % (ss.min(), ss.max()))


# ------------------------------------------- sysid contamination check ------
def sysid_backoff_db(q_control, q_sysid, target_shift, allow_shift=0.005,
                     alpha=ALPHA_DEFAULT, mask=None):
    """
    In the small-amplitude regime the shift is quadratic in amplitude, so
        shift_sysid = target_shift * (q_sysid/q_control)**2 .
    Returns the dB the SYSID drive must be backed off so that no softened mode
    identifies with more than `allow_shift` of softening baked into its FRF.
    This is the number that decides whether the identified plant is a clean
    linear reference or an already-softened one.
    """
    qc = np.asarray(q_control, float); qs = np.asarray(q_sysid, float)
    if mask is None:
        mask = np.ones(qc.shape, bool)
    r = np.where(mask, qs / qc, 0.0)
    worst = r.max()
    shift_now = target_shift * worst ** 2
    need = np.sqrt(allow_shift / target_shift) / worst
    return worst, 100 * shift_now, 20 * np.log10(need)
