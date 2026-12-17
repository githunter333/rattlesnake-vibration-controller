"""
run_plate_law_compare.py
========================
The fast FRF solve with a measured-FRF update (the 12x24 random law chosen
on 2026-12-16) against two of the fork's Rattlesnake class laws, on the same
12 drive x 24 control cut of Brandon Zwink's RC plate and the same
-12 .. 0 dB ramp in 3 dB steps as run_plate_ramp.py:

    fastsolve   run_plate_ramp's `updated` law: one asd_drive_fast solve per
                step on the FRF measured over the last step, with the
                model-mismatch correction (log predicted / measured, gain 0.7)
    optdiag     optimal_diagonal_control_fast (default parameters, or --od_params)
    broyden     match_diagonal_congruence_broyden (default parameters, or --br_params)
    hybrid      optimal_diagonal_then_broyden (hybrid_odf_broyden.py)

The class laws are loaded from a checkout of the fork's
merge/dev-control-2026-12 branch (--laws_dir .../control_laws) and called as
Rattlesnake calls them: constructed with the full specification CPSD,
system_id_update with the identification FRF, set_test_level_db at each level
change, then control() once per new CPSD estimate with every spectrum
referred to full level (response / level, drive returned at 0 dB and played
x level). "Update transfer function during control" is on: each call gets the
FRF averaged over the response buffer.

Timing as the hardware: one 0.5 s read at a time with the plant's mode
frequencies jumping after each read (SpectralPlate.run_reads). A step is 16
reads (8 s). The fast solve solves once per step; a class law is called every
`--read_per_call` reads (default 2, a 1 s frame) with the response averaged
over the last 8 s (64-average scatter when full, as the fast solve gets).
Every law is scored on the same thing: the response averaged over each step,
against the specification at that level.

    python run_plate_law_compare.py --models .../examples/rc_plate/models \
        --laws_dir .../control_laws --laws fastsolve,optdiag,broyden
"""
from __future__ import annotations

import argparse
import importlib.util
import time
from collections import deque
from pathlib import Path

import numpy as np

from cva_fastsolve import asd_drive_fast
from spectral_plate import SpectralPlate

LBF, G = 4.4482216152605, 9.80665
CLASS_LAWS = {
    'optdiag': ('optimal_diagonal_control_fast.py', 'optimal_diagonal_control_fast'),
    'broyden': ('broyden_congruence_control.py', 'match_diagonal_congruence_broyden'),
    'hybrid': ('hybrid_odf_broyden.py', 'optimal_diagonal_then_broyden'),
}


def spec_cpsd(models, f, idx):
    """The BARC specification's CPSD (n_f, n_ctrl, n_ctrl) at the chosen
    controls (build_spec.py); its diagonal is run_plate_ramp.spec_asd."""
    resp = np.load(Path(models) / 'barc_response_shapes.npy')
    force = np.load(Path(models) / 'barc_force_shapes.npy')
    w, wn, z = 2 * np.pi * f, 2 * np.pi * resp['frequency'], resp['damping']
    lev = np.where((f >= 20) & (f <= 4000), 0.001 * LBF ** 2, 0.0)
    den = wn ** 2 - w[:, None] ** 2 + 2j * z * wn * w[:, None]
    den[den == 0] = np.inf
    H = np.einsum('mr,fm,md->frd', resp['shape_matrix'][:, idx], -w[:, None] ** 2 / den,
                  force['shape_matrix']) / G
    return np.einsum('frd,f,fsd->frs', H, lev, H.conj())


def load_law(laws_dir, key):
    fname, cls = CLASS_LAWS[key]
    path = Path(laws_dir) / fname
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, cls)


def scatter(Y, averages, rng):
    if not averages:
        return Y
    g = rng.chisquare(2 * averages, size=Y.shape[:2]) / (2 * averages)
    return Y * np.sqrt(g[:, :, None] * g[:, None, :])


def score(meas_asd, goal):
    e = 10 * np.log10(meas_asd / goal)
    return dict(rms_db=float(np.sqrt((e ** 2).mean())),
                worst_ctrl_db=float(np.sqrt((e ** 2).mean(0)).max()),
                over3=float(np.mean(e > 3)))


def run(models, laws_dir, laws, plant='rc_plate_softening8_state_space', n_ctrl=24,
        steps=4, reads=16, read_per_call=2, buffer_reads=16, averages=64,
        levels=(-12, -9, -6, -3, 0), sysid_db=-40.0, gain=0.7, drive_weight=1e-3,
        cond=1e-4, iters=40, od_params='', br_params='', hy_params='', seed=0, log=print):
    f = np.arange(20, 4001.0)
    idx = np.arange(0, 48, 48 // n_ctrl)[:n_ctrl]
    P = SpectralPlate.from_npz(Path(models) / f'{plant}.npz', idx, f)
    spec = spec_cpsd(models, f, idx)
    asd = np.einsum('fii->fi', spec).real
    df = P.df
    # identification, exactly as run_plate_ramp: flat uncorrelated drive at sysid_db
    S_lin = asd_drive_fast(P.frf(P.soft['omega0']), asd, iters=60,
                           drive_weight=drive_weight, cond=cond)
    pw = np.einsum('fii->', S_lin).real / len(f) / S_lin.shape[1]
    S_id = np.eye(S_lin.shape[1])[None] * pw * 10 ** (sysid_db / 10) * np.ones((len(f), 1, 1))
    Y_id, H_id, _ = P.respond(S_id, averages=averages, seed=seed)
    n_drv = H_id.shape[2]
    params = dict(optdiag=od_params, broyden=br_params, hybrid=hy_params)
    out = {}
    for law in laws:
        rng = np.random.default_rng(seed + 1)
        P.reset_reads()
        rows = []
        t_law0 = time.time()
        if law == 'fastsolve':
            S, logm, H_model = None, np.zeros_like(asd), H_id
            for lv in levels:
                lv2 = 10 ** (lv / 10)
                goal_base = asd * lv2
                logm[:] = 0.0
                for k in range(steps):
                    t0 = time.time()
                    S = asd_drive_fast(H_model, goal_base * 10 ** logm, start=S, iters=iters,
                                       drive_weight=drive_weight, cond=cond)
                    t_solve = time.time() - t0
                    Y, H_true, _, _ = P.run_reads(S, reads)
                    meas = np.einsum('fii->fi', scatter(Y, averages, rng)).real
                    pred = np.einsum('foi,fij,foj->fo', H_model, S, H_model.conj()).real
                    logm = (1 - gain) * logm + gain * np.clip(np.log10(pred / meas), -1, 1)
                    H_model = H_true
                    rows.append(dict(level=lv, step=k, calls=1, t_solve=t_solve,
                                     drive_rms=float(np.sqrt(np.einsum('fii->', S).real * df)),
                                     **score(meas, goal_base)))
                    log(f'  {law} {lv:+d} dB step {k}: {rows[-1]["rms_db"]:.2f} dB, '
                        f'{100 * rows[-1]["over3"]:.1f}% >+3, solve {t_solve:.1f} s')
        else:
            Law = load_law(laws_dir, law)
            # Rattlesnake constructs the law before system ID, then hands it the FRF
            ctl = Law(spec, None, None, params[law])
            ctl.system_id_update(transfer_function=H_id, noise_response_cpsd=None,
                                 noise_reference_cpsd=None, sysid_response_cpsd=Y_id,
                                 sysid_reference_cpsd=S_id,
                                 multiple_coherence=np.ones((len(f), n_ctrl)),
                                 frames=averages, total_frames=averages)
            buf = deque(maxlen=max(1, buffer_reads // read_per_call))
            X_last, H_buf, total = None, H_id, 0
            calls_per_step = reads // read_per_call
            for lv in levels:
                lv2 = 10 ** (lv / 10)
                goal_base = asd * lv2
                if hasattr(ctl, 'set_test_level_db'):
                    ctl.set_test_level_db(lv)
                for k in range(steps):
                    Ys, t_solve, drv = [], 0.0, 0.0
                    for c in range(calls_per_step):
                        if buf:
                            Yb = np.mean([b[0] for b in buf], 0)
                            n_avg = max(1, round(averages * len(buf) * read_per_call / reads))
                            resp = scatter(Yb, n_avg, rng) / lv2
                            H_buf = np.mean([b[1] for b in buf], 0)
                        else:
                            resp, n_avg = None, 0
                        t0 = time.time()
                        X = ctl.control(transfer_function=H_buf,
                                        multiple_coherence=np.ones((len(f), n_ctrl)),
                                        frames=n_avg, total_frames=total,
                                        last_response_cpsd=resp, last_output_cpsd=X_last)
                        t_solve += time.time() - t0
                        X = np.asarray(X)
                        X_last = X
                        Yc, Hc, _, _ = P.run_reads(X * lv2, read_per_call)
                        buf.append((Yc, Hc))
                        total += read_per_call
                        Ys.append(Yc)
                        drv += np.einsum('fii->', X * lv2).real
                    Y = np.mean(Ys, 0)
                    meas = np.einsum('fii->fi', scatter(Y, averages, rng)).real
                    rows.append(dict(level=lv, step=k, calls=calls_per_step, t_solve=t_solve,
                                     drive_rms=float(np.sqrt(drv / calls_per_step * df)),
                                     **score(meas, goal_base)))
                    log(f'  {law} {lv:+d} dB step {k}: {rows[-1]["rms_db"]:.2f} dB, '
                        f'{100 * rows[-1]["over3"]:.1f}% >+3, {calls_per_step} calls '
                        f'{t_solve:.1f} s')
        log(f'{law}: {time.time() - t_law0:.0f} s wall')
        out[law] = rows
    return out


def table(out):
    lines = []
    for law, rows in out.items():
        lines.append(f'== {law}')
        lines.append('level  step  ASD err dB rms  worst ctrl  lines >+3 dB  calls  solve s  drive rms')
        for r in rows:
            lines.append(f"{r['level']:+5d}  {r['step']:4d}  {r['rms_db']:14.2f}  {r['worst_ctrl_db']:10.2f}"
                         f"  {100 * r['over3']:11.1f}%  {r['calls']:5d}  {r['t_solve']:7.1f}"
                         f"  {r['drive_rms']:9.1f}")
    return '\n'.join(lines)


def summary(out):
    lines = ['law         first step at 0 dB      step 4 at 0 dB        solve s per step (mean)',
             '            dB rms   % >+3 dB       dB rms   % >+3 dB']
    for law, rows in out.items():
        z = [r for r in rows if r['level'] == 0]
        a, b = z[0], z[-1]
        t = np.mean([r['t_solve'] for r in rows])
        lines.append(f"{law:10s}  {a['rms_db']:6.2f}   {100 * a['over3']:7.1f}%       "
                     f"{b['rms_db']:6.2f}   {100 * b['over3']:7.1f}%       {t:6.1f}")
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True)
    ap.add_argument('--laws_dir', required=True,
                    help="control_laws/ of the fork's merge/dev-control-2026-12 branch")
    ap.add_argument('--laws', default='fastsolve,optdiag,broyden')
    ap.add_argument('--plant', default='rc_plate_softening8_state_space')
    ap.add_argument('--steps', type=int, default=4)
    ap.add_argument('--reads', type=int, default=16, help='0.5 s reads per step')
    ap.add_argument('--read_per_call', type=int, default=2)
    ap.add_argument('--buffer_reads', type=int, default=16,
                    help='reads in the response average a class law is handed')
    ap.add_argument('--od_params', default='')
    ap.add_argument('--br_params', default='')
    ap.add_argument('--hy_params', default='')
    a = ap.parse_args()
    res = run(a.models, a.laws_dir, a.laws.split(','), a.plant, steps=a.steps, reads=a.reads,
              read_per_call=a.read_per_call, buffer_reads=a.buffer_reads,
              od_params=a.od_params, br_params=a.br_params,
              hy_params=a.hy_params, log=lambda s: print(s, flush=True))
    print(table(res))
    print()
    print(summary(res))
