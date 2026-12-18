"""
run_plate_transient.py
======================
MIMO transient (shock) waveform control of Brandon Zwink's RC plate cut to
12 drives x 24 controls (every 2nd accelerometer), on the time-domain
softening plate (transient_plate.py) whose modes jump in frequency with
level during the shock itself. Compares, shot by shot at full level:

    twr       the identification FRF's regularised inverse for the first
              shot, then time waveform replication: u += gain H^+ (r - y)
    network   option 4 (cva_transient.ScheduledModalModel): the FRF by FFT
              plus the ~10 in-band modes as oscillators whose frequencies a
              network sets from their own running level. Trained on a few
              burst shots at -12 .. 0 dB, then the drive is solved offline
              through the model (no plant run). After each shot the shot
              is added to the training, and the next drive is solved on
              the target corrected by the model's mismatch on that shot.

The reference is the plate's own response, at 0 dB, to a shock-like burst
drive not used in training, so it is reachable. 0 dB here moves the
in-band modes 0 .. 12 % (in 4 % jumps), many half-power widths.

    python run_plate_transient.py --models /path/to/examples/rc_plate/models
    python run_plate_transient.py --models ... --shots 6 --steps 4 --out results.txt

The plate files are on the fork's merge/dev-control-2026-12 branch
(examples/rc_plate). Prints the waveform error of every shot for each law
and the time each solve took.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from cva_transient import (ScheduledModalModel, frf_drive, frf_on_signal_grid, h1_frf,
                           nrms, srs, twr_update)
from transient_plate import CubicModalPlate, TransientPlate


def band_noise(shape, f, band, seed):
    rng = np.random.default_rng(seed)
    n = shape[-1]
    x = rng.standard_normal(shape)
    X = np.fft.rfft(x, axis=-1)
    X[..., ~band] = 0
    x = np.fft.irfft(X, n, axis=-1)
    return x / x.std()


def burst(N, fs, band, seed, level_db=0.0, amp=10.0, rise=0.01, start=0.05, stop=0.6):
    """A shock-like drive: band-limited noise under a t exp(-t) envelope
    peaking `rise` s after `start`; amp lbf rms at the envelope's peak at 0 dB."""
    f = np.fft.rfftfreq(N, 1 / fs)
    x = band_noise((12, N), f, band, seed)
    t = np.arange(N) / fs
    tt = np.clip(t - start, 0, None)
    env = (tt / rise) * np.exp(1 - tt / rise)
    env[t > stop] = 0
    return amp * 10 ** (level_db / 20) * x * env


def long_drive(N, fs, band, seed, level_db=0.0, amp=10.0):
    """A long transient: band-limited noise whose rms wanders slowly
    (three overlapping swells, 0.3 .. 1 of amp) over the record, ramped in
    over 0.2 s and out by 0.5 s before the end."""
    f = np.fft.rfftfreq(N, 1 / fs)
    x = band_noise((12, N), f, band, seed)
    t = np.arange(N) / fs
    T = N / fs
    env = 0.3 + 0.7 * np.clip(np.sin(np.pi * t / (T - 0.5)) ** 2
                              * (0.6 + 0.4 * np.cos(2 * np.pi * 3 * t / T)), 0, None)
    env *= np.clip(t / 0.2, 0, 1) * np.clip((T - 0.5 - t) / 0.2, 0, 1)
    return amp * 10 ** (level_db / 20) * x * env


def drive_window(N, fs, end=0.6, taper=0.1):
    t = np.arange(N) / fs
    w = np.ones(N)
    k = (t > end) & (t < end + taper)
    w[k] = 0.5 * (1 + np.cos(np.pi * (t[k] - end) / taper))
    w[t >= end + taper] = 0
    return w


def peak_db(y, r):
    """Each control's peak |y| over peak |r|, dB."""
    return 20 * np.log10(np.max(np.abs(y), 1) / np.max(np.abs(r), 1))


def run(models, plant='rc_plate_softening8_state_space', n_ctrl=24, fs=16384.0,
        N=16384, steps=4, block=128, shots=8, gain=0.1, train_levels=(-12, -9, -6, -3, 0),
        sysid_s=40.0, sysid_rms=0.1, ref_rise=0.004, ref_start=0.15, cache=None,
        hidden=8, net_gain=0.25, kind='jump', fraction=0.08, zeta_add=0.005, precondition=True,
        ref='shock', duration=4.0, switch=0, log=print):
    if ref == 'long':
        N = int(round(duration * fs))
    f = np.fft.rfftfreq(N, 1 / fs)
    band = (f >= 20) & (f <= 4000)
    idx = np.arange(0, 48, 48 // n_ctrl)[:n_ctrl]
    u_ref = (long_drive(N, fs, band, 100) if ref == 'long'
             else burst(N, fs, band, 100, 0.0, rise=ref_rise, start=ref_start))
    if kind == 'cubic':
        P = CubicModalPlate.from_npz(Path(models) / f'{plant}.npz', idx, fs=fs,
                                     fraction=fraction, zeta_add=zeta_add)
        inb = np.where((P.w0 / 2 / np.pi > 20) & (P.w0 / 2 / np.pi < 4000))[0]
        P.calibrate(u_ref, inb)          # 0 dB: the reference drive
    else:
        P = TransientPlate.from_npz(Path(models) / f'{plant}.npz', idx, fs=fs,
                                    block=block, steps=steps)
    out = dict(shots={}, times={})

    # 1. identification: low-level random, H1 on 1 Hz lines
    tag = f'cubic{fraction}_{zeta_add}' if kind == 'cubic' else 'jump'
    cpath = None if cache is None else Path(cache) / f'H0_{plant}_{n_ctrl}_{tag}.npy'
    if cpath is not None and cpath.exists():
        H0 = np.load(cpath)
        log(f'identification FRF from {cpath}')
    else:
        t0 = time.time()
        ns = int(sysid_s * fs)
        fl = np.fft.rfftfreq(ns, 1 / fs)
        u_id = sysid_rms * band_noise((12, ns), fl, (fl >= 20) & (fl <= 4000), 7)
        y_id, h = P.run(u_id)
        H0 = h1_frf(u_id, y_id, fs, 16384)
        log(f'identification: {sysid_s:.0f} s random at {sysid_rms} lbf rms, largest shift '
            f'{(100 * np.max(1 - h.min(0) / h[0])) if h is not None else 0:.1f} %, H1 in {time.time() - t0:.1f} s')
        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            np.save(cpath, H0)

    if H0.shape[0] != len(f):
        H0 = frf_on_signal_grid(H0, N)
    # 2. reference: the plate's own response to an unseen shock-like drive
    r, h_ref = P.run(u_ref)
    if kind == 'cubic':
        shift_ref = np.array([])
        log(f'reference: peak {np.abs(r).max():.0f} g; cubic plate, fraction {fraction}, '
            f'added damping {zeta_add} at each mode\'s reference peak')
    else:
        tm = P.soft['idx'][(P.w0[P.soft['idx']] / 2 / np.pi > 20) & (P.w0[P.soft['idx']] / 2 / np.pi < 4000)]
        shift_ref = 100 * (1 - h_ref.min(0) / h_ref[0])[tm]
        log(f'reference: peak {np.abs(r).max():.0f} g, in-band mode shifts during it (%): '
            + ' '.join(f'{x:.0f}' for x in shift_ref))
    dm = drive_window(N, fs, end=(N / fs - 0.4) if ref == 'long' else 0.6)

    fn = 100 * 2 ** (np.arange(0, 31) / 6)             # 1/6 octave, 100 .. 3200 Hz
    srs_r = srs(r, fs, fn)

    def score(y):
        return dict(err=nrms(y, r), peak=peak_db(y, r),
                    srs=20 * np.log10(srs(y, fs, fn) / srs_r))

    def record(law, shots_out):
        out['shots'][law] = {k: [d[k] for d in shots_out] for k in ('err', 'peak', 'srs')}
        log(f'{law:9s}' + ' '.join(f'{d["err"]:6.3f}' for d in shots_out))

    # 3. FRF + TWR
    t0 = time.time()
    u = frf_drive(H0, r, band) * dm[None]
    t_frf = time.time() - t0
    res = []
    for k in range(shots):
        y, _ = P.run(u)
        res.append(score(y))
        t0 = time.time()
        u = twr_update(H0, u, r, y, band, gain=gain, drive_mask=dm)
        t_frf += time.time() - t0
    record('twr', res)
    out['times']['twr'] = t_frf / shots

    # 4. network model: training shots at -12 .. 0 dB
    t0 = time.time()
    m = ScheduledModalModel(H0, fs, N, hidden=hidden)
    t_setup = time.time() - t0
    log(f'modes of the FRF ({t_setup:.1f} s): ' + ' '.join(f'{w / 2 / np.pi:.0f}' for w in m.w)
        + ' Hz')
    recs = []
    for i, lv in enumerate(train_levels):
        ut = burst(N, fs, band, i + 1, lv)
        yt, _ = P.run(ut)
        recs.append((ut, yt))
    m.train(recs, verbose=False)
    log(f'network trained on {len(recs)} shots in {m.train_info["seconds"]:.1f} s')
    pv = nrms(m.predict(u_ref), r)
    pl = nrms(m.linear(u_ref), r)
    log(f'prediction of the reference from its own drive: FRF {pl:.3f}, network model {pv:.3f}')
    out['prediction'] = dict(frf=pl, network=pv)
    u = m.solve_drive(r, drive_mask=dm, precondition=precondition, verbose=False)
    t_solve = m.solve_info['seconds']
    t_corr = []
    res = []
    for k in range(shots):
        y, _ = P.run(u)
        res.append(score(y))
        # the frequency history the plant went through on this shot, and
        # the drive correction through that time-varying model
        t0 = time.time()
        if switch and k + 1 >= switch:
            # hand over to FRF TWR once the network has done the large steps
            u = twr_update(H0, u, r, y, band, gain=gain, drive_mask=dm)
        else:
            wb = m.identify(u, y)
            du = m.solve_drive(r - y, drive_mask=dm, wblk=wb, precondition=precondition,
                               verbose=False)
            u = u + net_gain * du
        t_corr.append(time.time() - t0)
    record('network', res)
    out['times']['network_solve'] = t_solve
    out['times']['network_correct'] = float(np.mean(t_corr))
    out['times']['network_train'] = m.train_info['seconds']
    out['times']['network_setup'] = t_setup
    out['shift_ref'] = shift_ref
    out['r'] = r
    out['settings'] = dict(steps=steps, gain=gain, net_gain=net_gain, block=block, kind=kind, precondition=precondition, ref=ref, switch=switch,
                           duration=N / fs,
                           fraction=fraction, zeta_add=zeta_add)
    return out


def table(out):
    st = out['settings']
    n = len(out['shots']['twr']['err'])
    if st['kind'] == 'cubic':
        head = (f"plant: modal bounded cubic softening (fraction {st['fraction']}) and quadratic "
                f"damping (+{st['zeta_add']} at the reference peak) on the in-band modes")
    else:
        head = (f"plant: {'smooth softening' if not st['steps'] else str(st['steps']) + ' discrete frequency states per mode'}"
                f", updated every {st['block']} samples; reference shifts the in-band modes "
                + ' '.join(f'{x:.0f}' for x in out['shift_ref']) + ' %')
    if st.get('ref') == 'long':
        head += f"; long reference, {st['duration']:.1f} s"
    lines = [head,
             f"prediction of the reference from its own drive (waveform error): FRF "
             f"{out['prediction']['frf']:.3f}, network model {out['prediction']['network']:.3f}",
             '',
             f'waveform error ||y - r|| / ||r|| over all {out["r"].shape[0]} controls, by shot at 0 dB',
             'shot      ' + ' '.join(f'{k + 1:6d}' for k in range(n))]
    for law, d in out['shots'].items():
        lines.append(f'{law:9s} ' + ' '.join(f'{e:6.3f}' for e in d['err']))
    lines.append('')
    lines.append('SRS error (Q 10, 1/6 octave 100-3200 Hz, every control), dB: '
                 'share within +/-3 dB, worst |.|')
    lines.append('shot      ' + ' '.join(f'{k + 1:11d}' for k in range(n)))
    for law, d in out['shots'].items():
        lines.append(f'{law:9s} ' + ' '.join(
            f'{100 * np.mean(np.abs(x) <= 3):4.0f}% {np.max(np.abs(x)):5.1f}' for x in d['srs']))
    lines.append('')
    lines.append('peak |y| / peak |r| per control, dB: median, worst |.|')
    for law, d in out['shots'].items():
        lines.append(f'{law:9s} ' + ' '.join(
            f'{np.median(x):+5.1f} {np.max(np.abs(x)):4.1f}' for x in d['peak']))
    t = out['times']
    lines.append('')
    lines.append(f"compute: FRF/TWR {t['twr']:.2f} s per shot; network: mode fit once "
                 f"{t['network_setup']:.0f} s, training {t['network_train']:.1f} s, offline "
                 f"solve {t['network_solve']:.1f} s, correction per shot {t['network_correct']:.1f} s")
    lines.append(f"TWR gain {st['gain']}, network correction gain {st['net_gain']}, "
                 f"{'network hands over to TWR after shot ' + str(st['switch']) + ', ' if st.get('switch') else ''}"
                 f"per-line preconditioning {'on' if st['precondition'] else 'off'}")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', required=True)
    ap.add_argument('--plant', default='rc_plate_softening8_state_space')
    ap.add_argument('--controls', type=int, default=24)
    ap.add_argument('--shots', type=int, default=8)
    ap.add_argument('--steps', type=int, default=4,
                    help='discrete frequency states per mode (0: smooth softening)')
    ap.add_argument('--gain', type=float, default=0.1, help='TWR gain')
    ap.add_argument('--kind', default='jump', choices=['jump', 'cubic'],
                    help='jump: level-driven frequency states; cubic: modal cubic softening + quadratic damping')
    ap.add_argument('--ref', default='shock', choices=['shock', 'long'],
                    help='shock: short burst reference; long: a several-second waveform')
    ap.add_argument('--duration', type=float, default=4.0, help='long reference length, s')
    ap.add_argument('--switch', type=int, default=0,
                    help='after this many network shots, correct by FRF TWR (0: never)')
    ap.add_argument('--no-precondition', action='store_true',
                    help='network solve without per-line scaling')
    ap.add_argument('--fraction', type=float, default=0.08, help='cubic: stiffness loss asymptote')
    ap.add_argument('--zeta-add', type=float, default=0.005, help='cubic: added damping at the reference peak')
    ap.add_argument('--net-gain', type=float, default=0.25, help='network correction gain')
    ap.add_argument('--cache', default=None, help='folder to keep the identification FRF')
    ap.add_argument('--out', default=None, help='write the tables here')
    a = ap.parse_args()
    out = run(a.models, a.plant, a.controls, shots=a.shots, steps=a.steps, gain=a.gain,
              net_gain=a.net_gain, cache=a.cache, kind=a.kind,
              fraction=a.fraction, zeta_add=a.zeta_add,
              precondition=not a.no_precondition, ref=a.ref,
              duration=a.duration, switch=a.switch)
    txt = table(out)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt + '\n')


if __name__ == '__main__':
    main()
