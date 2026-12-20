"""Local convergence on the cubic RC plate: start a fixed fraction away from the drive that makes
the 0 dB target exactly (the burst that generated it) and correct shot by shot, either through the
residual-force model (cva_residual, trained on random ID bursts) or by FRF time waveform
replication. Separates "do the corrections converge near the answer" from "can the first drive
get near it".

    python examples/rc_plate/residual_local_test.py --fraction 0.30 --offset 0.2
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / 'control_laws' / 'network_random', REPO / 'src'):
    sys.path.insert(0, str(p))
from run_rc_plate_transient import hardware_run, FS, N      # noqa: E402
from compare_transient_cubic import plate, linear_frf, IDX  # noqa: E402
from compare_transient_residual import drive_mask           # noqa: E402
from run_plate_transient import burst                       # noqa: E402
from cva_residual import ResidualModalModel                 # noqa: E402
from cva_transient import frf_drive                         # noqa: E402

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fraction', type=float, default=0.30)
    p.add_argument('--offset', type=float, default=0.2, help='drive error at the start (fraction)')
    p.add_argument('--shots', type=int, default=5)
    p.add_argument('--twr-gain', type=float, default=0.5)
    p.add_argument('--model-cache', default='')
    a = p.parse_args()
    npz, spec = plate(a.fraction)
    f = np.fft.rfftfreq(N, 1 / FS)
    band = (f >= 20) & (f <= 4000)
    if a.model_cache and Path(a.model_cache).exists():
        import pickle
        m = pickle.load(open(a.model_cache, 'rb'))
    else:
        m = ResidualModalModel(linear_frf(npz), FS, N, band=(20, 4000))
    t0 = time.time()
    recs = []
    for seed, L in enumerate((-12, -6, -3, 0)):
        u = burst(N, FS, band, seed + 1, L, rise=0.004, start=0.15)
        y, _ = hardware_run(npz, u, 8192)
        recs.append((u, y[IDX]))
    m.train(recs, iters=300, oe_iters=45, verbose=True)
    dm = drive_mask(N)
    ustar = burst(N, FS, band, 100, 0.0, rise=0.004, start=0.15)       # makes the target
    d = burst(N, FS, band, 7, 0.0, rise=0.004, start=0.15)
    u0 = ustar + a.offset * d * np.linalg.norm(ustar) / np.linalg.norm(d)
    for law in ('model', 'twr'):
        u, errs = u0.copy(), []
        for k in range(a.shots):
            y, _ = hardware_run(npz, u, 8192)
            y = y[IDX]
            errs.append(np.linalg.norm(y - spec) / np.linalg.norm(spec))
            if law == 'model':
                u = u + m.correction(u, y, spec, drive_mask=dm)
            else:
                u = u + a.twr_gain * frf_drive(m.H0, spec - y, m.band) * dm
        print(f'{law:5s} ' + ' '.join(f'{e:.3f}' for e in errs), flush=True)
    print(f'({time.time() - t0:.0f} s)')
