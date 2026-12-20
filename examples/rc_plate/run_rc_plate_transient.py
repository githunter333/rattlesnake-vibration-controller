"""Shock (transient) control of the RC plate in the Rattlesnake GUI with the network transient law
(control_laws/network_random/rattlesnake_nn_transient.py, NetworkTransientControl).

    python examples/rc_plate/run_rc_plate_transient.py --gui
    python examples/rc_plate/run_rc_plate_transient.py --plant soft8_noise --read 1024 --gui

System: the state-space RC plate, 12 drives, every 2nd accelerometer (24 controls), 16384 Hz.
The hardware re-sets each softening mode's frequency once per read, so the read is short (512
samples, 31 ms by default) to let the plate soften during the shock itself; at 0.5 s reads it
stays almost linear through a shot.

Target: the plate's own response at 0 dB to the shock-like burst of run_plate_transient.py (band
noise 20-4000 Hz under a t exp(-t) envelope with a 4 ms rise starting at 0.15 s, 10 lbf rms per
shaker at the envelope peak, seed 100), computed by emulating the hardware's read loop (lsim per
read, softening reset after every read; hardware_run below), so it is reachable up to where the
shot falls relative to the read boundaries. 16384 samples (1 s).

System ID: random 20-4000 Hz at 0.1 lbf rms, H1, 16384-sample frames (1 Hz lines), 40 averages.
At that level the plate barely softens; the network learns the softening from the shots.

Writes examples/rc_plate/transient_target_<plant>_<read>.npz and runs/<name>.xlsx (empty Test
Profile: run the shots from the Run tab), and the law logs to runs/<name>_law.log.
"""
import argparse
import os
import resource
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LAWDIR = REPO / 'control_laws' / 'network_random'
sys.path.insert(0, str(HERE))
from run_rc_plate import PLANTS, run_gui          # noqa: E402

# cubic8: the 8 % plate's 11 in-band modes with instantaneous bounded cubic softening (fraction 0.08,
# half of it at each mode's peak under the 0 dB burst) and quadratic damping (+0.5 % there), the
# offline CubicModalPlate; integrated sample by sample by the hardware (cubic_modal.py), so a shot
# softens during the shock and repeats wherever it falls relative to the reads
PLANTS = dict(PLANTS, cubic8='rc_plate_cubic8_state_space', cubic16='rc_plate_cubic16_state_space',
              cubic30='rc_plate_cubic30_state_space')     # 16, 30: compare_transient_cubic.py builds them

FS, N = 16384.0, 16384


def hardware_run(npz, u, read, oversample=4, lead=8, tail=8):
    """Response of the STATE_SPACE hardware to the drive u (12, n) lbf at FS, emulating its read loop:
    the drive is FFT-upsampled as the law writes it, each read of `read` samples is integrated by
    lsim from the last state, and the softening modes are reset after every read from the read's
    modal displacements (state_space_virtual_hardware.py). `lead` and `tail` quiet reads around the
    shot. Returns all 60 channels (n_out, n) and the frequencies of the softening modes per read, Hz."""
    from scipy import signal
    d = dict(np.load(npz))
    if 'cubic_qt' in d:
        sys.path.insert(0, str(REPO / 'src'))
        from rattlesnake.hardware.cubic_modal import CubicModalIntegrator
        integ = CubicModalIntegrator(d, FS * oversample)
    A, B, C, D = (np.asarray(d[k], float) for k in 'ABCD')
    if 'cubic_qt' in d:
        d.update(softening_displacement_states=np.arange(0, A.shape[0], 2),
                 softening_velocity_states=np.arange(1, A.shape[0], 2),
                 softening_reference_rms=np.ones(A.shape[0] // 2), softening_fraction=[0.0])
    q = np.ravel(d['softening_displacement_states']).astype(int)
    v = np.ravel(d['softening_velocity_states']).astype(int)
    w0 = np.sqrt(-A[v, q])
    zeta = -A[v, v] / (2 * w0)
    ref = np.ravel(d['softening_reference_rms']).astype(float)
    frac = float(np.ravel(d['softening_fraction'])[0])
    smooth = float(np.ravel(d['softening_smoothing'])[0]) if 'softening_smoothing' in d else 0.25
    n = u.shape[-1]
    U = np.fft.rfft(u, axis=-1)
    Uz = np.zeros((u.shape[0], n * oversample // 2 + 1), complex)
    Uz[:, :U.shape[-1] - 1] = U[:, :-1]
    uo = np.fft.irfft(Uz, n * oversample, axis=-1) * oversample
    m = read * oversample
    uo = np.concatenate([np.zeros((u.shape[0], lead * m)), uo, np.zeros((u.shape[0], tail * m + 1))], 1)
    t = np.arange(m + 1) / (FS * oversample)
    x = np.zeros(A.shape[0])
    ms, w, reads, out, hist = np.zeros(q.size), w0.copy(), 0, [], []
    for k in range(uo.shape[1] // m):
        if 'cubic_qt' in d:
            out.append(integ.run(uo[:, k * m:k * m + m + 1].T)[:, ::oversample])
            hist.append(w0 / 2 / np.pi)
            continue
        Ak, Ck = A.copy(), C.copy()
        Ak[v, q], Ak[v, v] = -w ** 2, -2 * zeta * w
        Ck[:, q] *= (w / w0) ** 2
        Ck[:, v] *= w / w0
        _, y, xs = signal.lsim(signal.StateSpace(Ak, B, Ck, D), uo[:, k * m:k * m + m + 1].T, t, x)
        x = xs[-1]
        blk = np.mean(xs[:-1, q] ** 2, axis=0)
        ms = blk if reads == 0 else ms + smooth * (blk - ms)
        reads += 1
        r2 = ms / ref ** 2
        hist.append(w / 2 / np.pi)
        w = w0 * (1 - frac * r2 / (1 + r2))
        out.append(y.T[:, :-1:oversample])
    y = np.concatenate(out, 1)[:, lead * read:lead * read + n]
    return y, np.array(hist)


def target(plant, read, n_ctrl=24):
    out = HERE / f'transient_target_{plant}_{read}.npz'
    if out.exists():
        return out
    sys.path.insert(0, str(LAWDIR))
    from run_plate_transient import burst
    f = np.fft.rfftfreq(N, 1 / FS)
    band = (f >= 20) & (f <= 4000)
    u = burst(N, FS, band, 100, 0.0, rise=0.004, start=0.15)
    idx = np.arange(0, 48, 48 // n_ctrl)[:n_ctrl]
    y_all, h = hardware_run(HERE / 'models' / f'{PLANTS[plant]}.npz', u, read)
    y = y_all[12 + idx]
    inb = (h[0] > 20) & (h[0] < 4000)
    shift = 100 * (1 - h.min(0) / h[0])[inb]
    np.savez(out, signal=y, drive=u, mode_hz=h[0][inb], shift_pct=shift)
    print(f'target {out.name}: peak {np.abs(y).max():.0f} g'
          + ('' if 'cubic' in plant else ', in-band mode shifts (%) ' + ' '.join(f'{s:.1f}' for s in shift)))
    return out


def write_profile(a):
    import openpyxl
    name = a.name or f'transient_{a.plant}_{a.read}'
    sig = target(a.plant, a.read)
    book = openpyxl.load_workbook(HERE / 'profile_template.xlsx')
    hw = book['Hardware']
    hw['B2'] = str(HERE / 'models' / f'{PLANTS[a.plant]}.npz')
    hw['B4'] = hw['B5'] = a.read / FS
    rnd = book['Random']
    ws = book.create_sheet('Transient', index=book.sheetnames.index('Random'))
    rows = {1: ('Control Type', 'Transient'), 2: ('Signal File', str(sig)), 3: ('Ramp Time', 0.0),
            4: ('Control Python Script:', str(LAWDIR / 'rattlesnake_nn_transient.py')),
            5: ('Control Python Function:', 'NetworkTransientControl'),
            6: ('Control Parameters:', a.params + f'\nlog = {HERE / "runs" / (name + "_law.log")}'),
            7: ('Control Channels (1-based):', None)}
    for r, (k, v) in rows.items():
        ws.cell(r, 1, k)
        ws.cell(r, 2, v)
    for c, ch in enumerate(range(0, 48, 2)):           # every 2nd accelerometer, channels 13.. (1-based)
        ws.cell(7, 2 + c, 13 + ch)
    for r in range(18, 34):                            # system ID block: Random rows 18-33 -> 8-23
        ws.cell(r - 10, 1, rnd.cell(r, 1).value)
        ws.cell(r - 10, 2, rnd.cell(r, 2).value)
    sysid = {'System ID Averages:': 40, 'Noise Averages:': 5, 'System ID Level (V RMS):': 0.1,
             'System ID Low Bandwidth': 20, 'System ID High Bandwidth': 4000,
             'System ID Samples per Frame': N, 'System ID Signal Type:': 'Random'}
    for r in range(8, 24):
        k = ws.cell(r, 1).value
        if k in sysid:
            ws.cell(r, 2, sysid[k])
    ws.cell(24, 1, 'Response Transformation Matrix:')
    ws.cell(24, 2, 'None')
    ws.cell(25, 1, 'Output Transformation Matrix:')
    ws.cell(25, 2, 'None')
    del book['Random']
    ch = book['Channel Table']
    ch.cell(2, 24, 'Transient')
    prof = book['Test Profile']
    prof.delete_rows(2, prof.max_row)
    (HERE / 'runs').mkdir(exist_ok=True)
    xlsx = HERE / 'runs' / f'{name}.xlsx'
    book.save(xlsx)
    print('profile', xlsx)
    return xlsx


if __name__ == '__main__':                  # required: macOS starts Rattlesnake's processes by 'spawn'
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--plant', choices=PLANTS, default='soft8')
    p.add_argument('--read', type=int, default=512, help='samples per read (and per write)')
    p.add_argument('--params', default='band = 20, 4000\ngain = 0.25\nhandover = 2\ntwr_gain = 0.5')
    p.add_argument('--name', default='')
    p.add_argument('--gui', action='store_true')
    a = p.parse_args()
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
    xlsx = write_profile(a)
    os.chdir(HERE / 'runs')
    if a.gui:
        print('In the GUI: Load Template ->', xlsx.name,
              '; run System ID, then shots from the Run tab at -12, -6, -3 dB and six at 0 dB')
        run_gui()
