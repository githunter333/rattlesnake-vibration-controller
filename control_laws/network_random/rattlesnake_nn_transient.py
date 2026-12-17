"""
rattlesnake_nn_transient.py
===========================
The file to give Rattlesnake's Transient environment as the Control Python
Script, with Control Python Function = NetworkTransientControl and the
function type set to Class. It is the transient law of
cva_transient.ScheduledModalModel: the identification FRF by FFT plus the
in-band modes of that FRF as oscillators whose frequencies a small network
sets from each mode's own running level (option 4).

What it does in a test
----------------------
1. After system identification: finds the modes of the FRF (~20 s) and
   solves the first drive through the model with the modes unshifted, which
   is the FRF solve, preconditioned line by line.
2. After every shot Rattlesnake hands the law the aligned drive and
   response. The law keeps them (at their physical level), refits the
   network on all shots so far, finds the frequency history the plant went
   through on that shot, and corrects the drive through that time-varying
   model: u += gain x (solve of r - y). After `handover` shots at one
   level the network has done the large steps and its model error becomes
   the floor (about 8 % on the cubic plate), so the law switches to plain
   FRF time waveform replication, which converges further from there.
3. When the test level changes (Rattlesnake's transient environment calls
   set_test_level at the start of a run, a hook added in this fork), the
   drive for the new level is solved offline through the trained network,
   starting from the last drive scaled to the new level; with no shots
   yet, the last drive is just scaled.

Rattlesnake normalises everything to 0 dB (frames divided by the test
level, drives multiplied by it). The network needs physical levels, so the
law multiplies by the level it was told; without the hook it assumes 0 dB.

Extra Parameters (key = value, one per line; all optional):

    band = 20, 4000          drive band, Hz (default: all lines but DC)
    gain = 1.0               network correction gain per shot (0.25 on jumping plants)
    reg = 1e-4               regularisation of the drive solve
    hidden = 8               hidden units of the network (0: one logistic unit)
    block = 64               samples per frequency update of the model
    n_pairs = 30             vector-fitting pole pairs for the mode search
    drive_end = 0.6          drive allowed up to this fraction of the signal
                             (then a cosine taper over 0.1), 1 = whole signal
    max_shots = 12           shots kept for training (the latest)
    handover = 2             after this many shots at a level, correct by plain
                             FRF time waveform replication instead (0: never)
    twr_gain = 1.0           gain of that replication step
    log = /path/to/law.log   append progress lines here

Needs numpy and scipy only.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_here = str(Path(__file__).resolve().parent)
if _here not in sys.path:
    sys.path.insert(0, _here)

from cva_transient import ScheduledModalModel, frf_drive, frf_on_signal_grid  # noqa: E402

DEFAULTS = dict(band='', gain='1.0', reg='1e-4', hidden='8', block='64',
                n_pairs='30', drive_end='0.6', max_shots='12', handover='2',
                twr_gain='1.0', log='')


def parse_parameters(text):
    p = dict(DEFAULTS)
    for line in (text or '').replace(';', '\n').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        k = k.strip().lower()
        if k not in DEFAULTS:
            raise ValueError(f'unknown control parameter {k!r}')
        p[k] = v.strip()
    return p


class NetworkTransientControl:
    def __init__(self, sample_rate, specification_signals, output_oversample_factor,
                 extra_parameters, frequency_spacing, transfer_function,
                 noise_response_cpsd=None, noise_reference_cpsd=None,
                 sysid_response_cpsd=None, sysid_reference_cpsd=None,
                 multiple_coherence=None, frames=None, total_frames=None,
                 last_excitation_signals=None, last_response_signals=None):
        p = parse_parameters(extra_parameters)
        self.fs = float(sample_rate)
        self.spec = np.asarray(specification_signals, float)       # (n_ctrl, N), 0 dB
        self.N = self.spec.shape[-1]
        self.os = int(output_oversample_factor)
        self.gain = float(p['gain'])
        self.reg = float(p['reg'])
        self.hidden = int(p['hidden'])
        self.block = int(p['block'])
        self.n_pairs = int(p['n_pairs'])
        self.max_shots = int(p['max_shots'])
        self.handover = int(p['handover'])
        self.twr_gain = float(p['twr_gain'])
        self.shots_at_level = 0
        self.band = (tuple(float(x) for x in p['band'].split(','))
                     if p['band'] else (self.fs / self.N, self.fs / 2 * 0.999))
        de = float(p['drive_end'])
        t = np.arange(self.N) / self.N
        self.drive_mask = np.ones(self.N)
        if de < 1:
            k = (t > de) & (t < de + 0.1)
            self.drive_mask[k] = 0.5 * (1 + np.cos(np.pi * (t[k] - de) / 0.1))
            self.drive_mask[t >= de + 0.1] = 0
        self.log_path = p['log'] or None
        self.level = 1.0                 # linear test level (Rattlesnake's)
        self.model = None
        self.shots = []                  # (u, y) physical
        self.u = None                    # last drive, physical, at self.level
        if transfer_function is not None:
            self.system_id_update(frequency_spacing, transfer_function)

    # -- helpers -----------------------------------------------------------------
    def log(self, msg):
        if self.log_path:
            with open(self.log_path, 'a') as fh:
                fh.write(time.strftime('%H:%M:%S ') + msg + '\n')

    def _out(self, u_phys):
        """Physical drive at self.level -> Rattlesnake's 0 dB, oversampled."""
        u = u_phys / max(self.level, 1e-12)
        if self.os == 1:
            return u
        U = np.fft.rfft(u, axis=-1)
        n = self.N * self.os
        Uz = np.zeros(U.shape[:-1] + (n // 2 + 1,), complex)
        Uz[..., :U.shape[-1] - 1] = U[..., :-1]
        return np.fft.irfft(Uz, n, axis=-1) * self.os

    # -- Rattlesnake's class-law interface -----------------------------------------
    def system_id_update(self, frequency_spacing, transfer_function, *args):
        t0 = time.time()
        H = np.asarray(transfer_function)
        H0 = frf_on_signal_grid(H, self.N)
        self.model = ScheduledModalModel(H0, self.fs, self.N, band=self.band,
                                         block=self.block, hidden=self.hidden,
                                         n_pairs=self.n_pairs)
        self.shots = []
        self.log(f'system id: {len(self.model.w)} modes ('
                 + ' '.join(f'{w / 2 / np.pi:.0f}' for w in self.model.w)
                 + f' Hz) in {time.time() - t0:.1f} s')
        r = self.spec * self.level
        W0 = np.broadcast_to(self.model.w, (self.model.n_blk, len(self.model.w)))
        self.u = self.model.solve_drive(r, drive_mask=self.drive_mask, wblk=W0,
                                        reg=self.reg, verbose=False)

    def set_test_level(self, level):
        """Called by the transient environment at the start of a run with
        the linear test level. Returns the drive (0 dB, oversampled) to use,
        solved for that level, or None to keep the current one."""
        level = float(level)
        if self.model is None or self.u is None or abs(level - self.level) < 1e-9:
            self.level = level
            return None
        u0 = self.u * (level / self.level)
        self.level = level
        self.shots_at_level = 0
        if not self.shots:
            self.u = u0
            return self._out(self.u)
        t0 = time.time()
        self.u = self.model.solve_drive(self.spec * level, u0=u0, drive_mask=self.drive_mask,
                                        reg=self.reg, verbose=False)
        self.log(f'level {20 * np.log10(level):+.1f} dB: drive solved through the network '
                 f'in {time.time() - t0:.1f} s')
        return self._out(self.u)

    def control(self, last_excitation_signals=None, last_response_signals=None):
        if last_excitation_signals is None or last_response_signals is None:
            return self._out(self.u)
        t0 = time.time()
        u = np.asarray(last_excitation_signals, float)[:, :self.N] * self.level
        y = np.asarray(last_response_signals, float)[:, :self.N] * self.level
        r = self.spec * self.level
        self.shots.append((u, y))
        self.shots = self.shots[-self.max_shots:]
        self.shots_at_level += 1
        m = self.model
        m.train(self.shots, verbose=False)
        if self.handover and self.shots_at_level >= self.handover:
            how = 'FRF replication'
            du = frf_drive(m.H0, r - y, m.band) * self.drive_mask[None]
            self.u = u + self.twr_gain * du
        else:
            how = 'network'
            wb = m.identify(u, y)
            du = m.solve_drive(r - y, drive_mask=self.drive_mask, wblk=wb, reg=self.reg,
                               verbose=False)
            self.u = u + self.gain * du
        err = np.linalg.norm(y - r) / np.linalg.norm(r)
        self.log(f'shot {len(self.shots)} at {20 * np.log10(self.level):+.1f} dB: '
                 f'error {err:.3f}; {how} correction, network on {len(self.shots)} shots, '
                 f'in {time.time() - t0:.1f} s')
        return self._out(self.u)
