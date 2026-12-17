"""
run_plate_ramp.py
=================
Closed-loop random control of Brandon Zwink's RC plate cut to 12 drives x
24 controls, on the spectral softening plant (spectral_plate.py), through
a -12 .. 0 dB ramp in 3 dB steps. Every law uses the fast FRF solve
(cva_fastsolve.asd_drive_fast) with the model-mismatch correction of
cva_rattlesnake (log ratio of predicted to measured ASD, relaxed by gain).
They differ only in the FRF they solve on:

    fixed     the identification FRF throughout (the FRF law today)
    updated   the FRF measured at the level just run (Rattlesnake's
              "update transfer function during control"); at a level step
              it is the previous level's
    modal     option 3, mode by mode (cva_modalfrf): before each step,
              each mode's frequency at the new level is predicted by
              ShiftNet from its modal power under the last drive scaled to
              the new level, and the last measured FRF is moved by the
              predicted change of each mode; then the FRF measured at the level
    warp      option 3, band by band: before each step, the FRF predicted for the new
              level by cva_frfwarp.LevelFrf from the levels run so far;
              then the FRF measured at the level, as `updated`

    python run_plate_ramp.py --models /path/to/examples/rc_plate/models
    python run_plate_ramp.py --models ... --laws fixed,warp --steps 4

The plate files are on the fork's merge/dev-control-2026-12 branch
(examples/rc_plate). Prints a table per law: ASD error (dB rms over all
controls and lines, and the worst control's rms) at the first and last
step of each level, and the time per solve.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from cva_fastsolve import asd_drive_fast
from cva_frfwarp import LevelFrf
from cva_modalfrf import ModalFrf, ShiftNet
from spectral_plate import SpectralPlate

LBF, G = 4.4482216152605, 9.80665


def spec_asd(models, f, idx):
    """The BARC specification's ASDs at the chosen controls (build_spec.py)."""
    resp = np.load(Path(models) / 'barc_response_shapes.npy')
    force = np.load(Path(models) / 'barc_force_shapes.npy')
    w, wn, z = 2 * np.pi * f, 2 * np.pi * resp['frequency'], resp['damping']
    lev = np.where((f >= 20) & (f <= 4000), 0.001 * LBF ** 2, 0.0)
    den = wn ** 2 - w[:, None] ** 2 + 2j * z * wn * w[:, None]
    den[den == 0] = np.inf
    H = np.einsum('mr,fm,md->frd', resp['shape_matrix'][:, idx], -w[:, None] ** 2 / den,
                  force['shape_matrix']) / G
    return np.einsum('frd,f,frd->fr', H, lev, H.conj()).real


def run(models, plant='rc_plate_softening8_state_space', n_ctrl=24,
        laws=('fixed', 'updated', 'warp'), steps=4, gain=0.7,
        drive_weight=1e-3, cond=1e-4, iters=40, averages=64, sysid_db=-40.0,
        levels=(-12, -9, -6, -3, 0), seed=0, inner=0, reads=0,
        hold=0.0, settle=0):
    f = np.arange(20, 4001.0)
    idx = np.arange(0, 48, 48 // n_ctrl)[:n_ctrl]
    P = SpectralPlate.from_npz(Path(models) / f'{plant}.npz', idx, f)
    asd = spec_asd(models, f, idx)
    df = P.df
    # identification: flat, uncorrelated drive well below the test levels
    S_lin = asd_drive_fast(P.frf(P.soft['omega0']), asd, iters=60,
                           drive_weight=drive_weight, cond=cond)
    pw = np.einsum('fii->', S_lin).real / len(f) / S_lin.shape[1]
    S_id = np.eye(S_lin.shape[1])[None] * pw * 10 ** (sysid_db / 10) * np.ones((len(f), 1, 1))
    Y_id, H_id, _ = P.respond(S_id, averages=averages, seed=seed)
    asd_id = np.einsum('fii->fi', Y_id).real
    out = {}
    for law in laws:
        rng_seed = seed + 1
        S = None
        logm = np.zeros_like(asd)
        H_model = H_id
        lf = LevelFrf(H_id, f, asd_id) if law == 'warp' else None
        if law == 'modal':
            mf = ModalFrf(H_id, f)
            net = ShiftNet(len(mf.w))
            w_prev = mf.w
        rows = []
        lv_prev = None
        P.reset_reads()
        held = False
        for lv in levels:
            lv2 = 10 ** (lv / 10)
            goal_base = asd * lv2
            if law == 'warp' and lf.net is not None:
                H_model = lf.predict(goal_base)
            if law == 'modal' and net.P is not None:
                # the drive expected at the new level: the last one, scaled
                S_next = S * 10 ** ((lv - lv_prev) / 10)
                for _ in range(1 + inner):
                    w_pred = mf.w * net.ratio(mf.modal_power(S_next, w_prev))
                    H_model = mf.frf(w_pred, base=H_true, w_base=w_prev)
                    if _ < inner:
                        # the shifts depend on the drive: solve, and predict
                        # again from the drive the solve gives
                        S_next = asd_drive_fast(H_model, goal_base, start=S_next,
                                                iters=iters, drive_weight=drive_weight,
                                                cond=cond)
            logm[:] = 0.0          # new level, new mismatch (as the law)
            for k in range(steps):
                goal = goal_base * 10 ** logm
                t0 = time.time()
                if not held:
                    S = asd_drive_fast(H_model, goal, start=S, iters=iters,
                                       drive_weight=drive_weight, cond=cond)
                t_solve = time.time() - t0
                if reads:
                    if settle and not held:
                        P.run_reads(S, settle)          # frames thrown away
                    Y, H_true, _, (Ya, Yb) = P.run_reads(S, reads, averages=averages,
                                                         seed=rng_seed)
                    da = np.einsum('fii->fi', Ya).real
                    db = np.einsum('fii->fi', Yb).real
                    moving = float(np.sqrt(np.mean((10 * np.log10(db / da)) ** 2)))
                else:
                    Y, H_true, w = P.respond(S, averages=averages, seed=rng_seed)
                    moving = 0.0
                rng_seed += 1
                meas = np.einsum('fii->fi', Y).real
                held = hold > 0 and moving > hold
                e = 10 * np.log10(meas / goal_base)
                pred = np.einsum('foi,fij,foj->fo', H_model, S, H_model.conj()).real
                lm = np.clip(np.log10(pred / meas), -1, 1)
                if not held:
                    logm = (1 - gain) * logm + gain * lm
                rows.append(dict(level=lv, step=k, held=held, moving=moving,
                                 rms_db=float(np.sqrt((e ** 2).mean())),
                                 worst_ctrl_db=float(np.sqrt((e ** 2).mean(0)).max()),
                                 over3=float(np.mean(e > 3)), t_solve=t_solve,
                                 drive_rms=float(np.sqrt(np.einsum('fii->', S).real * df))))
                if law in ('updated', 'warp', 'modal') and not held:
                    H_model = H_true            # the FRF measured at this level
                    H_set = H_true
            if law == 'warp':
                lf.add(H_set, meas)
            if law == 'modal':
                H_true = H_set                  # the last settled window's FRF
                w_prev = mf.fit_shifts(H_true, w_start=w_prev)
                net.add(mf.modal_power(S, w_prev), w_prev / mf.w)
            lv_prev = lv
        out[law] = rows
    return out


def table(out):
    lines = []
    for law, rows in out.items():
        lines.append(f'== {law}')
        lines.append('level  step  ASD err dB rms  worst ctrl  lines >+3 dB  solve s  drive rms  moving dB  held')
        for r in rows:
            lines.append(f"{r['level']:+5d}  {r['step']:4d}  {r['rms_db']:14.2f}  {r['worst_ctrl_db']:10.2f}"
                         f"  {100 * r['over3']:11.1f}%  {r['t_solve']:7.1f}  {r['drive_rms']:9.1f}"
                         f"  {r.get('moving', 0):9.2f}  {'yes' if r.get('held') else ''}")
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True)
    ap.add_argument('--plant', default='rc_plate_softening8_state_space')
    ap.add_argument('--laws', default='fixed,updated,warp')
    ap.add_argument('--steps', type=int, default=4)
    ap.add_argument('--controls', type=int, default=24)
    ap.add_argument('--drive_weight', type=float, default=1e-3)
    ap.add_argument('--inner', type=int, default=0,
                    help='modal law: predict-solve passes at a level step')
    ap.add_argument('--reads', type=int, default=0,
                    help='0.5 s hardware reads per control step (0: settled plant)')
    ap.add_argument('--settle', type=int, default=0,
                    help='reads thrown away after each new drive, before the averaged ones')
    ap.add_argument('--hold', type=float, default=0.0,
                    help='skip updates when the two halves of a step differ by more '
                         'than this (dB rms); 0: never')
    a = ap.parse_args()
    res = run(a.models, a.plant, a.controls, a.laws.split(','), a.steps,
              drive_weight=a.drive_weight, inner=a.inner,
              reads=a.reads, hold=a.hold, settle=a.settle)
    print(table(res))
