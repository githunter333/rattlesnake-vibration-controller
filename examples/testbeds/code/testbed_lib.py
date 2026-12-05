"""
testbed_lib.py -- shared pieces for the SDynPy test beds (2026-11-07).

What this provides
------------------
frame_model(n_rows, n_cols, crossed)
    The lumped-mass lattice of build_sdynpy_demo_frame6x12.py, generalised to
    any size, optionally with CROSSED diagonal braces.  The 18-node 3x6 frame
    (uncrossed) is NOT rebuilt here -- its stored file
    sdynpy_frame6x12_system.npz differs from what its builder now produces
    (springs +/-11 %), so the 10x14 test bed reuses that file byte-for-byte.

synth_control_drive(...)
    A 0 dB control drive computed on the LINEAR plant -- match-trace
    pseudoinverse, Gxx = Z S Z^H with Z = pinv(H, rcond), scaled so
    trace(H Gxx H^H) = trace(S) at every line.  It stands in for the measured
    run-40 drive that build_nonlinear_frf_system_boundedsoften.py sizes the
    softening on, because the new layouts have no run yet.
    Checked against run 40 on the 6x12 rig (rcond 1e-2): drive level 13.67 vs
    13.50 V rms; modal response on the 27 softened modes median 1.08x run 40's,
    range 0.64-2.48x.  rcond 1e-3 is NOT usable on the rank-5 6x12 layout
    (drive 89.7 V rms) -- the dropped direction blows up.

design_bounded_softening(...)
    build_nonlinear_frf_system_boundedsoften.py as a function, same constants,
    same equations, same guards (fixed-point loop gain < 1, escape check,
    system-ID backoff).  build_testbeds.py --validate checks it reproduces the
    stored 6x12 article from run 40 exactly.

write_flat_spec, write_channel_csv, write_profiles
    Spec .mat (Rattlesnake load_specification format), channel table .csv,
    and linear/nonlinear profiles cloned from the CURRENT schema
    (sixdrive12resp profile_44: hardware 9 = SDYNPY_NONLINEAR, 6 = SDYNPY_SYSTEM).
"""
import copy
import csv
import os
import sys

import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
SIX = os.path.join(REPO, 'examples', 'sixdrive12resp')
sys.path.insert(0, os.path.join(SIX, 'code'))
from bounded_softening import ALPHA_DEFAULT, BAND_DEFAULT, select_in_band  # noqa: E402

HW_LINEAR = 6       # HardwareType.SDYNPY_SYSTEM
HW_NONLINEAR = 9    # HardwareType.SDYNPY_NONLINEAR


def dof(node, direction):
    """0-based DOF index; direction 1 = X, 2 = Y (coordinate order node-major)."""
    return 2 * (node - 1) + (direction - 1)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def frame_model(n_rows, n_cols, crossed=True, k_diag=0.6, target_low_hz=120.0,
                zeta_target=0.01):
    """Lattice frame, same construction as build_sdynpy_demo_frame6x12.py.

    Row springs, riser springs, diagonal braces (0.6) between adjacent rows,
    deterministic +/-6 % spring and +/-8 % mass variation, K scaled so the
    lowest flexible mode is target_low_hz, Rayleigh damping at zeta_target on
    the first flexible mode and the one 2/3 of the way up.
    crossed=True adds the second brace of each bay ((r, c+1)-(r+1, c)).
    Without it the corner node's x DOF is joined only to its neighbour's x DOF
    (the 5x/6x rank loss in frame_plant.py); with it every bottom-row DOF can
    be driven at full rank.
    Returns dict(mass, stiffness, damping, coordinate, transformation,
    enforce_symmetry) -- the keys of an SDynPy System .npz -- plus fn_hz.
    """
    n_nodes = n_rows * n_cols
    ndof = 2 * n_nodes

    def idx(r, c):
        return r * n_cols + c

    pos = np.array([[c, r] for r in range(n_rows) for c in range(n_cols)], float)
    K = np.zeros((ndof, ndof))
    counter = [0]

    def kvar(base):
        i = counter[0]
        counter[0] += 1
        return base * (1.0 + 0.06 * np.sin(1.7 * i + 0.3))

    def spring(a, b, k):
        ia, ib = idx(*a), idx(*b)
        d = pos[ib] - pos[ia]
        c, s = d / np.linalg.norm(d)
        t = np.array([c, s, -c, -s])
        I = [2 * ia, 2 * ia + 1, 2 * ib, 2 * ib + 1]
        K[np.ix_(I, I)] += k * np.outer(t, t)

    for r in range(n_rows):
        for c in range(n_cols - 1):
            spring((r, c), (r, c + 1), kvar(1.0))
    for r in range(n_rows - 1):
        for c in range(n_cols):
            spring((r, c), (r + 1, c), kvar(1.0))
    for r in range(n_rows - 1):
        for c in range(n_cols - 1):
            spring((r, c), (r + 1, c + 1), kvar(k_diag))
            if crossed:
                spring((r, c + 1), (r + 1, c), kvar(k_diag))

    m = np.array([0.5 + 0.04 * np.sin(0.9 * i + 0.5) for i in range(n_nodes)])
    M = np.diag(np.repeat(m, 2))
    ev, _ = sla.eigh(K, M)
    fu = np.sqrt(np.clip(ev, 0, None)) / (2 * np.pi)
    K *= (target_low_hz / fu[3:].min()) ** 2
    ev, _ = sla.eigh(K, M)
    wn = np.sqrt(np.clip(ev, 0, None))
    i1 = 3
    i2 = 3 + (len(wn) - 3) * 2 // 3
    A = 0.5 * np.array([[1 / wn[i1], wn[i1]], [1 / wn[i2], wn[i2]]])
    a, b = np.linalg.solve(A, [zeta_target, zeta_target])
    C = a * M + b * K

    coord = np.zeros(ndof, dtype=[('node', '<u8'), ('direction', 'i1')])
    coord['node'] = np.repeat(np.arange(1, n_nodes + 1), 2)
    coord['direction'] = np.tile([1, 2], n_nodes)
    return dict(mass=M, stiffness=K, damping=C, coordinate=coord,
                transformation=np.eye(ndof), enforce_symmetry=np.array(True),
                fn_hz=wn / (2 * np.pi))


def accelerance(lin, f, rows, cols):
    M, K, C = lin['mass'], lin['stiffness'], lin['damping']
    ndof = M.shape[0]
    H = np.zeros((len(f), len(rows), len(cols)), complex)
    for k, fk in enumerate(f):
        w = 2 * np.pi * fk
        if w == 0:
            continue
        X = np.linalg.solve(K - w ** 2 * M + 1j * w * C, np.eye(ndof)[:, cols])
        H[k] = -w ** 2 * X[rows]
    return H


def conditioning(lin, drives, controls, band=(100.0, 1000.0), df=5.0):
    f = np.arange(band[0], band[1] + df / 2, df)
    H = accelerance(lin, f, controls, drives)
    s = np.linalg.svd(H, compute_uv=False)
    r = s[:, -1] / s[:, 0]
    rank = int(np.min(np.sum(s > 1e-10 * s[:, :1], axis=1)))
    return dict(rank=rank, median=float(np.median(r)),
                p10=float(np.percentile(r, 10)), min=float(r.min()))


# ---------------------------------------------------------------------------
# reference control drive
# ---------------------------------------------------------------------------
def flat_spec(f, n_control, level=1e-3, band=(100.0, 1000.0)):
    S = np.zeros((len(f), n_control, n_control), complex)
    S[(f >= band[0]) & (f <= band[1])] = level * np.eye(n_control)
    return S


def synth_control_drive(lin, f, S, drives, controls, rcond=1e-2,
                        band=(100.0, 1000.0)):
    """0 dB match-trace pseudoinverse drive on the linear plant."""
    D = np.zeros((len(f), len(drives), len(drives)), complex)
    use = (f >= band[0]) & (f <= band[1]) & (np.real(np.einsum('fmm->f', S)) > 0)
    H = accelerance(lin, f[use], controls, drives)
    for j, i in enumerate(np.where(use)[0]):
        Z = np.linalg.pinv(H[j], rcond=rcond)
        Di = Z @ S[i] @ Z.conj().T
        R = H[j] @ Di @ H[j].conj().T
        D[i] = Di * (np.real(np.trace(S[i])) / max(np.real(np.trace(R)), 1e-300))
    return D


# ---------------------------------------------------------------------------
# bounded softening -- build_nonlinear_frf_system_boundedsoften.py as a function
# ---------------------------------------------------------------------------
TARGET_SHIFT = 0.01
ZETA_RATIO = 1.10
ALLOW_SYSID_SHIFT = 0.005
SOFTEN_BAND = (300.0, 1.0e9)
LEVELS_DB = (-18.0, -12.0, -6.0, 0.0)


def design_bounded_softening(lin, didx, D, f, alpha=ALPHA_DEFAULT,
                             target_shift=TARGET_SHIFT, zeta_ratio=ZETA_RATIO,
                             soften_band=SOFTEN_BAND, band=BAND_DEFAULT,
                             log=print):
    """Return the nonlinear .npz dict.  Raises SystemExit if loop gain >= 1."""
    M, C, K = lin['mass'], lin['damping'], lin['stiffness']
    didx = np.asarray(didx)
    ndof = M.shape[0]
    ev, V = sla.eigh(K, M)
    wn = np.sqrt(np.maximum(ev, 0.0))
    o = np.argsort(wn)
    wn, V = wn[o], V[:, o]
    flex = np.where(wn / (2 * np.pi) > 1.0)[0]
    PHI = V[:, flex]
    wn_f = wn[flex]
    fn_f = wn_f / (2 * np.pi)
    zeta0 = np.einsum('di,de,ei->i', PHI, C, PHI) / (2 * wn_f)
    n_modes = len(flex)
    W = PHI.T @ M
    log(f'  {n_modes} flexible modes, {fn_f.min():.1f} - {fn_f.max():.1f} Hz')

    def modal_std(fg, S):
        dfg = fg[1] - fg[0]
        w = 2 * np.pi * fg
        use = (fg >= band[0]) & (fg <= band[1])
        Hq = np.zeros((len(fg), n_modes, len(didx)), complex)
        for i in np.where(use)[0]:
            Hq[i] = W @ np.linalg.solve(-(w[i] ** 2) * M + 1j * w[i] * C + K,
                                        np.eye(ndof)[:, didx])
        Sq = np.real(np.einsum('fmk,fkl,fml->fm', Hq.conj(), S, Hq))
        return np.sqrt(np.sum(np.maximum(Sq[use], 0.0), axis=0) * dfg)

    df = f[1] - f[0]
    q_control = modal_std(f, D)
    f_flat = np.arange(0, 1025) * 2.0
    inb_flat = (f_flat >= band[0]) & (f_flat <= band[1])
    df_flat = f_flat[1] - f_flat[0]
    Sflat = np.zeros((len(f_flat), len(didx), len(didx)), complex)
    Sflat[inb_flat] = np.eye(len(didx)) * (1.0 / (len(didx) * inb_flat.sum() * df_flat))
    q_sysid = modal_std(f_flat, Sflat)

    PhiD = PHI[didx, :]
    SQ = np.maximum(np.real(np.einsum('km,fkl,lm->fm', PhiD.conj(), D, PhiD)), 0.0)
    Sflat_Q = np.maximum(np.real(np.einsum('km,fkl,lm->fm', PhiD.conj(), Sflat, PhiD)), 0.0)
    wn2 = wn_f ** 2

    def modal_sigma(g, S, fg, scale=1.0, zr=1.0):
        w = 2 * np.pi * fg
        dfg = fg[1] - fg[0]
        g = np.broadcast_to(np.atleast_1d(np.asarray(g, float)), (n_modes,))
        Hm = 1.0 / (-(w[:, None] ** 2)
                    + 2j * zr * zeta0[None, :] * wn_f[None, :] * w[:, None]
                    + g[None, :] * wn2[None, :])
        return np.sqrt(np.sum(S * np.abs(Hm) ** 2, axis=0) * dfg) * scale

    def solve_g(qt, S, fg, scale=1.0, n_it=400):
        g = np.ones(n_modes)
        for _ in range(n_it):
            sg = modal_sigma(g, S, fg, scale)
            gn = alpha + (1 - alpha) * (1 + 2 * (sg / qt) ** 2) ** -1.5
            gn = np.where(np.isfinite(gn), gn, 1.0)
            if np.max(np.abs(gn - g)) < 1e-13:
                g = gn
                break
            g = 0.7 * g + 0.3 * gn
        return g, modal_sigma(g, S, fg, scale)

    chk = modal_sigma(np.ones(n_modes), SQ, f)
    log(f'  closed-form vs direct modal response: max rel dev '
        f'{np.max(np.abs(chk - q_control) / q_control):.3%}')
    mask = select_in_band(fn_f, soften_band)
    g_t = (1.0 - target_shift) ** 2
    sig_t = modal_sigma(np.full(n_modes, g_t), SQ, f)
    u = ((1.0 - alpha) / (g_t - alpha)) ** (2.0 / 3.0)
    qt = np.full(n_modes, np.inf)
    qt[mask] = sig_t[mask] * np.sqrt(2.0 / (u - 1.0))
    c2 = np.zeros(n_modes)
    c2[mask] = (zeta_ratio - 1.0) * zeta0[mask] * 3 * np.pi / (4 * sig_t[mask])

    eps = 1e-3
    g_hi = alpha + (1 - alpha) * (1 + 2 * ((sig_t * (1 + eps)) / qt) ** 2) ** -1.5
    s_hi = modal_sigma(g_hi, SQ, f)
    gain = np.abs((s_hi - sig_t) / (sig_t * eps))
    gmax = float(np.nanmax(gain[mask]))
    log(f'  fixed-point loop gain at design point: {gmax:.3f} (must stay below 1.0)')
    if gmax >= 1.0:
        raise SystemExit(f'ABORT: loop gain {gmax:.3f} >= 1 -- design point unstable; '
                         'lower target_shift.')
    lin_modes = np.flatnonzero(~mask)
    log(f'  softening {int(mask.sum())}/{n_modes} modes above {soften_band[0]:g} Hz; '
        f'linear control group: {len(lin_modes)} modes '
        f'({", ".join(f"{fn_f[i]:.1f}" for i in lin_modes)} Hz)')
    shifts = {}
    for dbl in LEVELS_DB:
        gg, _ = solve_g(qt, SQ, f, 10 ** (dbl / 20.0))
        shifts[dbl] = 100 * (1 - np.sqrt(gg))
        v = shifts[dbl][mask]
        log(f'  {dbl:+6.1f} dB: shift median {np.median(v):6.3f}%  range [{v.min():.3f}, {v.max():.3f}]')
    g_sys, _ = solve_g(qt, Sflat_Q, f_flat, 1.0)
    sh_sys = 100 * (1 - np.sqrt(g_sys))
    need_db = None
    for cand in np.arange(0.0, -40.1, -0.5):
        gs, _ = solve_g(qt, Sflat_Q, f_flat, 10 ** (cand / 20.0))
        if np.max(100 * (1 - np.sqrt(gs))[mask]) <= 100 * ALLOW_SYSID_SHIFT:
            need_db = float(cand)
            break
    log(f'  system ID at 1 V rms: softening median {np.median(sh_sys[mask]):.2f}%, '
        f'worst {np.max(sh_sys[mask]):.2f}%  ==> run system ID at {need_db:+.1f} dB')
    qq = np.linspace(0.0, 1e4, 200001)
    worst = np.inf
    for i in np.where(mask)[0]:
        F = wn2[i] * qq * (alpha + (1 - alpha) * np.exp(-(qq / qt[i]) ** 2))
        worst = min(worst, F[1:].min())
    log(f'  escape check: min restoring force {worst:.4e} (positive = no escape)')

    inb = (np.real(np.einsum('fnn->f', D)) > 0) & (f >= band[0]) & (f <= band[1])
    out = {k: v for k, v in lin.items() if k != 'fn_hz'}
    out.update(
        nl_target_mode_shapes=PHI, nl_soft_qts=qt, nl_soft_wn2s=wn2,
        nl_soft_alpha=np.array(float(alpha)), nl_soft_mask=mask, nl_c2s=c2,
        nl_q0_refs=q_control, nl_q_design_refs=sig_t, nl_q_sysid_refs=q_sysid,
        nl_target_freqs_hz=fn_f, nl_target_zetas=zeta0, nl_drive_dof_indices=didx,
        nl_design_target_shift=np.array(float(target_shift)),
        nl_sysid_backoff_db=np.array(float(need_db if need_db is not None else -40.0)),
        nl_reference_drive_level_vrms=np.array(
            float(np.sqrt(np.sum(np.real(np.einsum('fnn->f', D))[inb]) * df))))
    return out, dict(loop_gain=gmax, sysid_backoff_db=need_db, shifts=shifts,
                     mask=mask, fn=fn_f)


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def write_flat_spec(path, n_control, sample_rate=4096.0, df=1.0, level=1e-3,
                    band=(100.0, 1000.0)):
    from scipy.io import savemat
    f = np.arange(0.0, sample_rate / 2 + df / 2, df)
    cpsd = np.zeros((n_control, n_control, len(f)), complex)
    inb = (f >= band[0]) & (f <= band[1])
    cpsd[np.arange(n_control), np.arange(n_control), :] = level * inb[None, :]
    savemat(path, {'f': f, 'cpsd': cpsd})


def channel_list(controls, responses, drives):
    """[(node, 'X+'|'Y+', kind)] in Rattlesnake order: controls, responses, forces."""
    d = {1: 'X+', 2: 'Y+'}
    return ([(n, d[k], 'Accel') for n, k in controls]
            + [(n, d[k], 'Accel') for n, k in responses]
            + [(n, d[k], 'Force') for n, k in drives])


def write_channel_csv(path, channels, n_control):
    """Channel table .csv in the format of channel_table_frame10x14.csv.

    Never overwrites: if the file exists it must already describe the same
    channels (else ValueError), so a committed table is left untouched.
    """
    rows = [['channel', 'node_number', 'node_direction', 'channel_type', 'role']]
    for i, (n, dr, kind) in enumerate(channels, 1):
        role = 'drive' if kind == 'Force' else ('control' if i <= n_control else 'response only')
        rows.append([str(i), str(n), dr, kind, role])
    if os.path.exists(path):
        with open(path, newline='') as fh:
            have = [r for r in csv.reader(fh)]
        if [r[:4] for r in have[1:]] != [r[:4] for r in rows[1:]]:
            raise ValueError(f'{path} exists and describes different channels -- not overwriting')
        return 'kept existing (same channels)'
    with open(path, 'w', newline='') as fh:
        csv.writer(fh).writerows(rows)
    return 'written'


TEMPLATE = os.path.join(SIX, 'results', 'case', 'profiles',
                        'profile_44_optdiagfast_bsoft_trimoff.xlsx')
# The placeholder law: run 40's (match_trace_pseudoinverse, the law whose
# drive the softening is sized on).  Change it once the law list is settled.
LAW_SCRIPT = os.path.join(os.path.expanduser('~/Code/python/rattlesnake-vibration-controller'),
                          'control_laws', 'control_laws.py')
LAW_FUNCTION = 'match_trace_pseudoinverse'
LAW_PARAMS = '1e-3,0.95,-9.0,,1,0.05,1'


def write_profiles(out_linear, out_nonlinear, env_name, channels, n_control,
                   linear_npz, nonlinear_npz, spec_mat, sysid_level_vrms):
    import openpyxl
    for path, hw, npz in ((out_linear, HW_LINEAR, linear_npz),
                          (out_nonlinear, HW_NONLINEAR, nonlinear_npz)):
        if path is None:                 # e.g. a 3 % build: nonlinear profile only
            continue
        wb = openpyxl.load_workbook(TEMPLATE)
        ct = wb['Channel Table']
        style = {c: copy.copy(ct.cell(3, c)._style) for c in range(1, 25)}
        fstyle = {c: copy.copy(ct.cell(15, c)._style) for c in range(1, 25)}
        ct.delete_rows(3, ct.max_row)
        for i, (n, dr, kind) in enumerate(channels):
            r = 3 + i
            for c in range(1, 25):
                ct.cell(r, c)._style = (fstyle if kind == 'Force' else style)[c]
            ct.cell(r, 1, i + 1)
            ct.cell(r, 2, n)
            ct.cell(r, 3, dr)
            ct.cell(r, 12, 'Virtual')
            ct.cell(r, 14, kind)
            if kind == 'Force':
                ct.cell(r, 20, 'Shaker')
            ct.cell(r, 24, 'X')
        hwws = wb['Hardware']
        hwws.cell(1, 2, hw)
        hwws.cell(2, 2, npz)
        old = wb.sheetnames[2]
        env = wb[old]
        env.title = env_name
        env.cell(13, 2, LAW_SCRIPT)
        env.cell(14, 2, LAW_FUNCTION)
        for c in range(2, 40):          # clear the template's stray cells in row 15/16
            env.cell(15, c).value = None
            env.cell(16, c).value = None
        env.cell(15, 2, LAW_PARAMS)
        for j in range(n_control):
            env.cell(16, 2 + j, j + 1)
        env.cell(24, 2, round(float(sysid_level_vrms), 3))
        env.cell(34, 2, spec_mat)
        tp = wb['Test Profile']
        tp.delete_rows(2, tp.max_row)
        rows = [('0.0', env_name, 'Adjust Test Level', '-18'),
                ('1', env_name, 'Start Environment', None),
                ('1', 'Global', 'Start Streaming', None)]
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                if v is not None:
                    tp.cell(2 + i, 1 + j, v)
        wb.save(path)
