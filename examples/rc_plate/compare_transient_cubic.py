"""Offline comparison of the network transient law and FRF + TWR on the cubic RC plate, through the
same plate code the GUI's state-space hardware runs (cubic_modal.py via run_rc_plate_transient's
hardware_run), with Rattlesnake's calling sequence (set_test_level at each level, control after
every shot, everything normalised to 0 dB).

    python examples/rc_plate/compare_transient_cubic.py --fraction 0.16 --law network --params "handover = 2"
    python examples/rc_plate/compare_transient_cubic.py --fraction 0.30 --law twr --gain 1.0

--fraction: stiffness-loss asymptote of the 11 in-band modes; half of it at each mode's peak under
the 0 dB burst (the GUI's cubic8 plate is 0.08). Writes models/rc_plate_cubic<pct>_state_space.npz
and transient_target_cubic<pct>_8192.npz if missing. The FRF given to the laws is the plate's exact
linear FRF (what a low-level System ID measures). Prints the waveform error of every shot.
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

IDX = 12 + np.arange(0, 48, 2)
SCHEDULE = (-12, -6, -3, 0, 0, 0, 0, 0, 0)


def plate(fraction, zeta_add=0.005):
    tag = f'cubic{round(100 * fraction)}'
    npz = HERE / 'models' / f'rc_plate_{tag}_state_space.npz'
    tgt = HERE / f'transient_target_{tag}_8192.npz'
    if not npz.exists():
        from transient_plate import CubicModalPlate
        from run_plate_transient import burst
        f = np.fft.rfftfreq(N, 1 / FS)
        u = burst(N, FS, (f >= 20) & (f <= 4000), 100, 0.0, rise=0.004, start=0.15)
        src = HERE / 'models' / 'rc_plate_softening8_state_space.npz'
        P = CubicModalPlate.from_npz(src, np.arange(48), fs=FS, fraction=fraction, zeta_add=zeta_add)
        P.calibrate(u, np.where((P.w0 / 2 / np.pi > 20) & (P.w0 / 2 / np.pi < 4000))[0])
        d = {k: v for k, v in np.load(src).items() if not k.startswith('softening')}
        d.update(cubic_qt=P.qt, cubic_c2=P.c2, cubic_fraction=np.array([fraction]))
        np.savez(npz, **d)
    if not tgt.exists():
        from run_plate_transient import burst
        f = np.fft.rfftfreq(N, 1 / FS)
        u = burst(N, FS, (f >= 20) & (f <= 4000), 100, 0.0, rise=0.004, start=0.15)
        y, _ = hardware_run(npz, u, 8192)
        np.savez(tgt, signal=y[IDX], drive=u)
    return npz, np.load(tgt)['signal']


def linear_frf(npz):
    z = np.load(npz)
    A, B, C, D = (z[k] for k in 'ABCD')
    f = np.fft.rfftfreq(N, 1 / FS)
    I = np.eye(len(A))
    return np.array([C[IDX] @ np.linalg.solve(2j * np.pi * fi * I - A, B) + D[IDX] for fi in f])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fraction', type=float, default=0.16)
    p.add_argument('--law', choices=('network', 'twr'), default='network')
    p.add_argument('--gain', type=float, default=0.5, help='TWR gain (twr law)')
    p.add_argument('--params', default='', help='extra network law parameters, ; separated')
    a = p.parse_args()
    npz, spec = plate(a.fraction)
    H = linear_frf(npz)
    t0 = time.time()
    if a.law == 'network':
        from rattlesnake_nn_transient import NetworkTransientControl
        params = 'band = 20, 4000; gain = 0.25; handover = 2; twr_gain = 0.5; ' + a.params
        law = NetworkTransientControl(FS, spec, 1, params, 1.0, H)
        u = law.control()
        label = f'network ({params})'
    else:
        from run_rattlesnake_nn_transient import FrfTwrLaw
        law = FrfTwrLaw(FS, spec, N, H, gain=a.gain)
        u = law.control()
        label = f'twr gain {a.gain}'
    errs = []
    for L in SCHEDULE:
        s = 10 ** (L / 20)
        if a.law == 'network':
            v = law.set_test_level(s)
            u = u if v is None else v
        y, _ = hardware_run(npz, u * s, 8192)
        y = y[IDX] / s
        errs.append(np.linalg.norm(y - spec) / np.linalg.norm(spec))
        u = law.control(u, y)
    print(f'fraction {a.fraction:.2f}  {label}  ({time.time() - t0:.0f} s)')
    print('  ' + ' '.join(f'{L:+d}:{e:.3f}' for L, e in zip(SCHEDULE, errs)), flush=True)
