"""
run_rattlesnake_nn_transient.py
===============================
Drives rattlesnake_nn_transient.NetworkTransientControl exactly as
Rattlesnake's transient environment calls a class law, on the cubic
softening RC plate (transient_plate.CubicModalPlate, 12 drives x 24
controls), without Rattlesnake itself:

    law = NetworkTransientControl(fs, spec, oversample, params, df, H, ...)
    (system identification: H1 on frames of --frame samples)
    for each run in the schedule:
        drive = law.set_test_level(level) or the drive the law gave last
        shot: response = plant(drive x level) / level     (normalised to 0 dB)
        drive = law.control(drive, response)

and an FRF inverse + TWR law (FrfTwrLaw) the same way, for comparison.
The spec is the plate's response to an unseen shock-like drive at 0 dB.

    python run_rattlesnake_nn_transient.py --models /path/to/examples/rc_plate/models
    python run_rattlesnake_nn_transient.py --models ... --schedule=-12,-6,-3,0,0,0,0,0,0
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from cva_transient import frf_drive, frf_on_signal_grid, h1_frf, nrms, srs, twr_update
from rattlesnake_nn_transient import NetworkTransientControl
from run_plate_transient import band_noise, burst, drive_window
from transient_plate import CubicModalPlate



class FrfTwrLaw:
    """The FRF baseline with the same class-law interface: the regularised
    FRF inverse for the first drive, then time waveform replication after
    every run, u += gain H^+ (r - y), at 0 dB normalisation. (Rattlesnake's
    own pseudoinverse_control_class can't be used here: its __init__ reads
    attributes before setting them and its einsum has the spectrum
    transposed.)"""

    def __init__(self, fs, spec, frame, H, gain=0.1, reg=1e-3):
        self.spec = spec
        self.N = spec.shape[1]
        f = np.fft.rfftfreq(self.N, 1 / fs)
        self.band = (f >= 20) & (f <= 4000)
        self.H = frf_on_signal_grid(H, self.N)
        self.gain, self.reg = gain, reg
        self.dm = drive_window(self.N, fs)
        self.u = frf_drive(self.H, spec, self.band, reg) * self.dm[None]

    def control(self, last_excitation_signals=None, last_response_signals=None):
        if last_excitation_signals is not None:
            self.u = twr_update(self.H, last_excitation_signals, self.spec,
                                last_response_signals, self.band, self.gain, self.reg,
                                drive_mask=self.dm)
        return self.u


def run(models, plant='rc_plate_softening8_state_space', n_ctrl=24, fs=16384.0, N=16384,
        frame=4096, schedule=(-12, -6, -3, 0, 0, 0, 0, 0, 0), params='band = 20, 4000',
        log=lambda *a: print(*a, flush=True)):
    f = np.fft.rfftfreq(N, 1 / fs)
    band = (f >= 20) & (f <= 4000)
    idx = np.arange(0, 48, 48 // n_ctrl)[:n_ctrl]
    P = CubicModalPlate.from_npz(Path(models) / f'{plant}.npz', idx, fs=fs)
    u_ref = burst(N, fs, band, 100, 0.0, rise=0.004, start=0.15)
    inb = np.where((P.w0 / 2 / np.pi > 20) & (P.w0 / 2 / np.pi < 4000))[0]
    P.calibrate(u_ref, inb)
    spec, _ = P.run(u_ref)
    # system identification as Rattlesnake would: low-level random, H1
    t0 = time.time()
    ns = int(40 * fs)
    fl = np.fft.rfftfreq(ns, 1 / fs)
    u_id = 0.1 * band_noise((12, ns), fl, (fl >= 20) & (fl <= 4000), 7)
    y_id, _ = P.run(u_id)
    H = h1_frf(u_id, y_id, fs, frame)
    log(f'system id: H1 on {frame}-sample frames ({fs / frame:.0f} Hz lines), '
        f'{time.time() - t0:.0f} s')
    fn = 100 * 2 ** (np.arange(0, 31) / 6)
    srs_r = srs(spec, fs, fn)
    out = {}
    laws = {
        'network': lambda: NetworkTransientControl(fs, spec, 1, params, fs / frame, H),
        'frf_twr': lambda: FrfTwrLaw(fs, spec, frame, H),
    }
    for name, make in laws.items():
        t0 = time.time()
        law = make()
        t_init = time.time() - t0
        drive = law.control(None, None)
        rows = []
        for lv in schedule:
            level = 10 ** (lv / 20)
            if hasattr(law, 'set_test_level'):
                d = law.set_test_level(level)
                if d is not None:
                    drive = d
            y, _ = P.run(drive * level)
            yn = y / level
            e = nrms(yn, spec)
            s = 20 * np.log10(srs(yn, fs, fn) / srs_r)
            rows.append((lv, e, np.mean(np.abs(s) <= 3), np.max(np.abs(s))))
            t0 = time.time()
            drive = law.control(drive, yn)
            rows[-1] += (time.time() - t0,)
        out[name] = dict(rows=rows, init=t_init)
        log(f'{name}: ' + ' '.join(f'{lv:+d}dB {e:.3f}' for lv, e, *_ in rows))
    return out


def table(out):
    lines = ['Rattlesnake calling sequence, cubic RC plate 12 x 24; per run: level, waveform error '
             '(normalised), SRS share within +/-3 dB, worst SRS error, law time after the run']
    for name, d in out.items():
        lines.append(f'{name}  (set-up after system id {d["init"]:.1f} s)')
        for lv, e, sh, w, t in d['rows']:
            lines.append(f'   {lv:+4d} dB  {e:6.3f}  {100 * sh:4.0f}%  {w:5.1f} dB  {t:5.1f} s')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', required=True)
    ap.add_argument('--frame', type=int, default=4096)
    ap.add_argument('--schedule', default='-12,-6,-3,0,0,0,0,0,0')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = run(a.models, frame=a.frame, schedule=tuple(int(x) for x in a.schedule.split(',')))
    txt = table(out)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt + '\n')


if __name__ == '__main__':
    main()
