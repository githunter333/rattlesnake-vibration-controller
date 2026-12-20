"""Transient control of the cubic RC plate (12 x 24) through the residual-force model
(cva_residual.ResidualModalModel): the modal FRF backbone plus a small network per mode that
learns the mode's nonlinear force from its own displacement and velocity. Same plate code, target
and level schedule as compare_transient_cubic.py, so the errors compare with the FRF + TWR and
frequency-shift network runs there.

    python examples/rc_plate/compare_transient_residual.py --fraction 0.30
    python examples/rc_plate/compare_transient_residual.py --fraction 0.30 --gain 0.5 --oe 20

Each shot: the shot is added to the training set, the networks are refitted on every shot so far,
and the drive is corrected by a Newton step on the plant (measured error, the model's Jacobian
about the measured trajectory), times --gain. At a new level the drive is first solved offline
through the model (Gauss-Newton), from the last drive scaled. Writes the drives, responses and
errors to --save (npz) for plotting.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LAWDIR = REPO / 'control_laws' / 'network_random'
for p in (HERE, LAWDIR, REPO / 'src'):
    sys.path.insert(0, str(p))
from run_rc_plate_transient import hardware_run, FS, N      # noqa: E402
from compare_transient_cubic import plate, linear_frf, IDX, SCHEDULE  # noqa: E402
from cva_residual import ResidualModalModel                 # noqa: E402
from cva_transient import srs                               # noqa: E402


def drive_mask(n, end=0.6):
    t = np.arange(n) / n
    m = np.ones(n)
    k = (t > end) & (t < end + 0.1)
    m[k] = 0.5 * (1 + np.cos(np.pi * (t[k] - end) / 0.1))
    m[t >= end + 0.1] = 0
    return m


def srs_within(y, r, fs=FS, db=3.0):
    fn = np.logspace(np.log10(20), np.log10(4000), 40)
    a, b = srs(y, fs, fn), srs(r, fs, fn)
    d = 20 * np.log10(a / b)
    return float(np.mean(np.abs(d) <= db)), float(np.max(np.abs(d)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fraction', type=float, default=0.30)
    p.add_argument('--gain', type=float, default=1.0)
    p.add_argument('--hidden', type=int, default=8)
    p.add_argument('--ee', type=int, default=300, help='equation-error L-BFGS iterations, first fit')
    p.add_argument('--ee-warm', type=int, default=0, help='equation-error iterations on later shots')
    p.add_argument('--oe', type=int, default=15, help='output-error L-BFGS iterations per shot')
    p.add_argument('--model-cache', default='', help='pickle of the model (skips the mode search)')
    p.add_argument('--reg', type=float, default=1e-4)
    p.add_argument('--outer', type=int, default=4, help='Gauss-Newton passes at a new level')
    p.add_argument('--about', choices=('measured', 'model'), default='measured')
    p.add_argument('--max-shots', type=int, default=12)
    p.add_argument('--schedule', default=','.join(str(x) for x in SCHEDULE))
    p.add_argument('--cont-db', type=float, default=0.0,
                   help='at a level change, solve through the model in steps of this many dB')
    p.add_argument('--cont-from', type=float, default=-12.0,
                   help='level (dB) the first continuation solve starts from')
    p.add_argument('--sysid', default='',
                   help='levels (dB) of random burst shots run before control to train the model, '
                        'e.g. -12,-6,-3,0')
    p.add_argument('--correct', choices=('newton', 'mismatch'), default='newton',
                   help='newton: one linearised step on the measured error; mismatch: solve '
                        'through the model with the measured mismatch added')
    p.add_argument('--safeguard', action='store_true',
                   help='if a shot is worse than the best so far at this level, step back halfway '
                        'to the best drive instead of correcting')
    p.add_argument('--init-cache', default='', help='npz of the model and drive after the first '
                                                    'offline solve (skips system id and solve)')
    p.add_argument('--save', default='')
    a = p.parse_args()
    schedule = [int(x) for x in a.schedule.split(',')]
    npz, spec = plate(a.fraction)
    H = linear_frf(npz)
    t0 = time.time()
    if a.model_cache and Path(a.model_cache).exists():
        import pickle
        m = pickle.load(open(a.model_cache, 'rb'))
    else:
        m = ResidualModalModel(H, FS, N, band=(20, 4000), hidden=a.hidden)
        if a.model_cache:
            import pickle
            pickle.dump(m, open(a.model_cache, 'wb'))
    print(f'{len(m.w)} modes: ' + ' '.join(f'{w / 2 / np.pi:.0f}' for w in m.w)
          + f' Hz  ({time.time() - t0:.1f} s)', flush=True)
    dm = drive_mask(N)
    kw = dict(reg=a.reg, drive_mask=dm)
    shots, errs, log = [], [], []
    level = None
    u = None
    n_id = 0
    init = None
    if a.init_cache and Path(a.init_cache).exists():
        import pickle
        init = pickle.load(open(a.init_cache, 'rb'))
        m.theta, m.qs, m.trained = init['theta'], init['qs'], True
        shots, n_id = list(init['shots']), init['n_id']
    elif a.sysid:
        from run_plate_transient import burst
        f = np.fft.rfftfreq(N, 1 / FS)
        for seed, L in enumerate(float(x) for x in a.sysid.split(',')):
            ui = burst(N, FS, (f >= 20) & (f <= 4000), seed + 1, L, rise=0.004, start=0.15)
            yi, _ = hardware_run(npz, ui, 8192)
            shots.append((ui, yi[IDX]))
        n_id = len(shots)
        tt = time.time()
        m.train(shots, iters=a.ee, oe_iters=3 * a.oe, verbose=False)
        print(f'system id: {n_id} bursts; model free-run error / FRF error '
              + ' '.join(f'{x:.2f}' for x in m.train_info['free_run_vs_linear'])
              + f' ({time.time() - tt:.0f} s)', flush=True)
    for L in schedule:
        s = 10 ** (L / 20)
        r = spec * s
        if level is None and init is not None:
            u = init['u'].copy()
        elif level is None and not m.trained:
            u = m.solve_drive(r, outer=1, verbose=False, **kw)        # untrained: the FRF solve
        elif level is None or s != level:
            # offline through the model: from the lowest level (or the last), in
            # cont_db steps when asked
            L0 = (a.cont_from if a.cont_db else L) if level is None else 20 * np.log10(level)
            steps = (list(np.arange(L0 + a.cont_db, L, a.cont_db)) if a.cont_db else []) + [L]
            if level is None:
                steps = [L0] + [x for x in steps if x > L0]
                u = m.solve_drive(spec * 10 ** (L0 / 20), outer=1, verbose=False, **kw)
                lv = 10 ** (L0 / 20)
            else:
                lv = level
            t1, hh = time.time(), []
            for Lk in steps:
                sk = 10 ** (Lk / 20)
                u = m.solve_drive(spec * sk, u0=u * (sk / lv), outer=a.outer, verbose=False, **kw)
                lv = sk
                hh.append(m.solve_info['history'][-1])
            print(f'  level {L:+d} dB: offline solve in {len(steps)} step(s), model error at '
                  'each ' + ' '.join(f'{h:.3f}' for h in hh) + f' ({time.time() - t1:.0f} s)',
                  flush=True)
        if a.init_cache and init is None:
            import pickle
            pickle.dump(dict(theta=m.theta, qs=m.qs, shots=shots, n_id=n_id, u=u),
                        open(a.init_cache, 'wb'))
            init = {}
        if level != s:
            best = (np.inf, None)
        level = s
        y, _ = hardware_run(npz, u, 8192)
        y = y[IDX]
        e = np.linalg.norm(y - r) / np.linalg.norm(r)
        within, worst = srs_within(y, r)
        errs.append(e)
        shots.append((u.copy(), y))
        shots = shots[:n_id] + shots[n_id:][-a.max_shots:]
        tt = time.time()
        m.train(shots, iters=a.ee if not m.trained else a.ee_warm, oe_iters=a.oe,
                warm=True, verbose=False)
        fit = m.train_info['free_run_vs_linear'][-1]
        if a.safeguard and e > best[0]:
            u = best[1] + 0.5 * (u - best[1])
            how = 'stepped back'
        else:
            if e < best[0]:
                best = (e, u.copy())
            if a.correct == 'newton':
                du = m.correction(u, y, r, about=a.about, **kw)
            else:
                du = m.correction_mismatch(u, y, r, outer=a.outer, **kw)
            u = u + a.gain * du
            how = a.correct
        log.append(dict(level=L, err=e, srs_within=within, srs_worst=worst, fit=fit,
                        drive_rms=float(np.sqrt(np.mean(shots[-1][0] ** 2)))))
        print(f'{L:+d} dB shot {len(errs)}: error {e:.3f}, SRS {100 * within:.0f}% within 3 dB '
              f'(worst {worst:.1f} dB); model free-run error / FRF error {fit:.2f}; '
              f'train+{how} {time.time() - tt:.0f} s', flush=True)
    print(f'fraction {a.fraction:.2f} residual network gain {a.gain} oe {a.oe} about {a.about} '
          f'({time.time() - t0:.0f} s)')
    print('  ' + ' '.join(f'{L:+d}:{e:.3f}' for L, e in zip(schedule, errs)), flush=True)
    if a.save:
        np.savez(a.save, spec=spec, errs=np.array(errs), schedule=np.array(schedule),
                 u=np.array([s_[0] for s_ in shots]), y=np.array([s_[1] for s_ in shots]),
                 log=np.array([list(d.values()) for d in log]))
