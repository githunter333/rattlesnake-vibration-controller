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
    warp      option 3: before each step, the FRF predicted for the new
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
        levels=(-12, -9, -6, -3, 0), seed=0):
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
        rows = []
        for lv in levels:
            lv2 = 10 ** (lv / 10)
            goal_base = asd * lv2
            if law == 'warp' and lf.net is not None:
                H_model = lf.predict(goal_base)
            logm[:] = 0.0          # new level, new mismatch (as the law)
            for k in range(steps):
                goal = goal_base * 10 ** logm
                t0 = time.time()
                S = asd_drive_fast(H_model, goal, start=S, iters=iters,
                                   drive_weight=drive_weight, cond=cond)
                t_solve = time.time() - t0
                Y, H_true, w = P.respond(S, averages=averages, seed=rng_seed)
                rng_seed += 1
                meas = np.einsum('fii->fi', Y).real
                e = 10 * np.log10(meas / goal_base)
                pred = np.einsum('foi,fij,foj->fo', H_model, S, H_model.conj()).real
                lm = np.clip(np.log10(pred / meas), -1, 1)
                logm = (1 - gain) * logm + gain * lm
                rows.append(dict(level=lv, step=k, rms_db=float(np.sqrt((e ** 2).mean())),
                                 worst_ctrl_db=float(np.sqrt((e ** 2).mean(0)).max()),
                                 over3=float(np.mean(e > 3)), t_solve=t_solve,
                                 drive_rms=float(np.sqrt(np.einsum('fii->', S).real * df))))
                if law in ('updated', 'warp'):
                    H_model = H_true            # the FRF measured at this level
            if law == 'warp':
                lf.add(H_true, meas)
        out[law] = rows
    return out


def table(out):
    lines = []
    for law, rows in out.items():
        lines.append(f'== {law}')
        lines.append('level  step  ASD err dB rms  worst ctrl  lines >+3 dB  solve s  drive rms')
        for r in rows:
            lines.append(f"{r['level']:+5d}  {r['step']:4d}  {r['rms_db']:14.2f}  {r['worst_ctrl_db']:10.2f}"
                         f"  {100 * r['over3']:11.1f}%  {r['t_solve']:7.1f}  {r['drive_rms']:9.1f}")
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True)
    ap.add_argument('--plant', default='rc_plate_softening8_state_space')
    ap.add_argument('--laws', default='fixed,updated,warp')
    ap.add_argument('--steps', type=int, default=4)
    ap.add_argument('--controls', type=int, default=24)
    ap.add_argument('--drive_weight', type=float, default=1e-3)
    a = ap.parse_args()
    res = run(a.models, a.plant, a.controls, a.laws.split(','), a.steps,
              drive_weight=a.drive_weight)
    print(table(res))
