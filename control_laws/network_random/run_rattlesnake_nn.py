"""
run_rattlesnake_nn.py
=====================
Offline test of the Rattlesnake random control law in
rattlesnake_nn_random.py (cva_rattlesnake.HybridRandomControl), in a loop
that calls it the way Rattlesnake's random environment does, on the
simulated article of the ramp study (cva_sim.MimoChain: two drives, four
accelerations, a hardening joint that is 3.5% off linear at -12 dB and
40% off at 0 dB).

What is copied from Rattlesnake (sandialabs/rattlesnake-vibration-
controller, components/random_vibration_sys_id_data_analysis.py):
  - the law file is loaded with importlib from its path, and the class is
    built with Rattlesnake's arguments in Rattlesnake's order;
  - system identification: H1 FRF from flat random at the identification
    level, then system_id_update(...) and control(...) with no measured
    data (the prediction);
  - control: the response and drive CPSDs are divided by the test level
    before the law sees them, and the law's output is multiplied by it;
    control() is called once per new frame with the rolling average;
  - the time data go to a stream file laid out as Rattlesnake's netCDF4
    stream ('time_data', channels x samples, sample_rate attribute),
    responses in rows 0-3 and the drives in rows 4-5.
What is not: the real-time processes, output buffering and the ramp
between levels (each level starts from rest here). So this tests the
law's logic and numbers, not its timing inside Rattlesnake; that needs
Rattlesnake's own simulated hardware next.

Laws compared over a -12, -9, -6, -3, 0 dB ramp (4 drive updates per
level), target flat ASD 2-16 Hz on each control, uncorrelated:
  pinv      Rattlesnake's pseudoinverse_control (open loop, full CPSD)
  frf       this law with mode = frf: linear ASD fit, cross terms free,
            corrected by the FRF's mismatch (the fallback)
  network   this law: FRF + network, trained at identification from the
            stream, updated at each level, drive capped at the trained rms
Two set-ups:
  four      2 drives, 4 controls (the best-fit case; floor ~1.8 dB)
  square    2 drives, 2 controls at the drive points (reachable)
  strong    as square, with the joint's cubic term 34x stronger and the
            identification at -24 dB: under the flat acceleration spec
            the joint of the other two set-ups hardly acts (1% of its
            linear force at 0 dB), so their random ASDs barely change
            with level; this one is clearly nonlinear at 0 dB

    python run_rattlesnake_nn.py                 # both set-ups, then plots
    python run_rattlesnake_nn.py square          # one set-up
    python run_rattlesnake_nn.py plot            # plots from saved runs
    python run_rattlesnake_nn.py --quick square  # smoke test

Writes to results/rattlesnake_nn/: ramp_error.png, asd_0db.png, tables.txt
and one log per law (the law's own log).
"""
import importlib.util
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT = HERE / 'results' / 'rattlesnake_nn'
QUICK = False

FS = 64.0
BETA = 5.25e7
SPF = 512                   # samples per frame: 257 lines at 0.125 Hz
FRAMES = 32                 # frames in the rolling CPSD average
                            # (the ASD estimate itself scatters ~0.8 dB rms)
SYSID_FRAMES = 64           # identification: 64 frames = 512 s
SYSID_DB = -12.0
ASD_BAND = (2.0, 16.0)
DRIVE_BAND = (1.5, 18.0)
LEVELS = [-12, -9, -6, -3, 0]
UPDATES = 4                 # drive updates per level
NOISE = 0.01
SETUPS = dict(four=[0, 1, 2, 3], square=[0, 3], strong=[0, 3])
STRONG = 34.0              # 'strong': the joint's cubic term 34x: under the
                           # controlled (flat acceleration) spec the joint
                           # force is then ~35% of its linear force at 0 dB
                           # (1% at 1x: the spec drive avoids the modes)
STRONG_SYSID_DB = -24.0    # its identification lower, to stay near linear
LAWS = ['pinv', 'frf', 'network']


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# a stand-in for Rattlesnake's stream file and spectral processing
# ---------------------------------------------------------------------------
class Stream:
    """Rattlesnake's netCDF4 stream layout, written with h5py: dataset
    time_data (channels, samples), growing, sample_rate attribute."""

    def __init__(self, path, n_ch):
        import h5py
        self.path = path
        with h5py.File(path, 'w') as h:
            h.attrs['sample_rate'] = FS
            h.create_dataset('time_data', shape=(n_ch, 0),
                             maxshape=(n_ch, None), dtype='f8',
                             chunks=(n_ch, 4096))

    def write(self, data):
        import h5py
        with h5py.File(self.path, 'a') as h:
            d = h['time_data']
            n = d.shape[1]
            d.resize(n + data.shape[1], axis=1)
            d[:, n:] = data


def cpsd(x, y=None):
    """One-sided CPSD matrices (n_f, nx, ny) by Welch, Hann frames of SPF,
    no overlap, as a rolling average of FRAMES frames gives."""
    y = x if y is None else y
    n = (len(x) // SPF) * SPF
    w = np.hanning(SPF)
    X = np.fft.rfft(x[:n].reshape(-1, SPF, x.shape[1]) * w[:, None], axis=1)
    Y = np.fft.rfft(y[:n].reshape(-1, SPF, y.shape[1]) * w[:, None], axis=1)
    S = np.einsum('kfi,kfj->fij', X, Y.conj()) / X.shape[0]
    S *= 2.0 / (FS * (w ** 2).sum())
    S[0] /= 2
    S[-1] /= 2
    return S


def drive_from_cpsd(S, n, seed):
    """A random drive of n samples with the one-sided CPSD S given on the
    SPF lines (cva_ramp.realize on the finer grid)."""
    from cva_ramp import interp_cpsd, realize
    f = np.fft.rfftfreq(SPF, 1 / FS)
    fn = np.fft.rfftfreq(n, 1 / FS)
    return realize(interp_cpsd(S, f, fn), FS, n, seed=seed)


def band_noise(n, seed):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(6, DRIVE_BAND, btype='band', fs=FS, output='sos')
    u = sosfiltfilt(sos, np.random.default_rng(seed).standard_normal((n, 2)),
                    axis=0)
    return u / u.std(0)


def load_law(path, name):
    """As Rattlesnake does: module from the file path, then the class."""
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, name)


# ---------------------------------------------------------------------------
def run_case(setup, law):
    from cva_sim import MimoChain
    ctl = SETUPS[setup]
    nc = len(ctl)
    sysm = MimoChain(fs=FS, beta=BETA * (STRONG if setup == 'strong' else 1))
    rng = np.random.default_rng(5)
    OUT.mkdir(parents=True, exist_ok=True)
    stream = Stream(OUT / f'stream_{setup}_{law}.h5', 6)
    f = np.fft.rfftfreq(SPF, 1 / FS)
    df = f[1]
    inb = (f >= ASD_BAND[0]) & (f <= ASD_BAND[1])

    def measure(u):
        a = sysm.run(u)
        a = a + NOISE * a.std(0) * rng.standard_normal(a.shape)
        stream.write(np.vstack([a.T, u.T]))
        return a[:, ctl]

    # -- system identification at -12 dB: flat random, H1 FRF ---------------
    n_id = (16 if QUICK else SYSID_FRAMES) * SPF
    sid_db = STRONG_SYSID_DB if setup == 'strong' else SYSID_DB
    u = 10 ** (sid_db / 20) * band_noise(n_id + 2 * SPF, 1)
    y = measure(u)
    u, y = u[2 * SPF:], y[2 * SPF:]
    Suu, Syu = cpsd(u), cpsd(y, u)
    frf = np.einsum('fij,fjk->fik', Syu, np.linalg.inv(
        Suu + 1e-12 * np.eye(2)))
    coh = np.ones((len(f), nc))

    # -- specification: flat ASD over the band, scaled so the linear ASD
    #    fit needs drives of about unit rms at 0 dB (as the ramp study) ----
    from cva_ramp import asd_drive
    asd = np.zeros((len(f), nc))
    asd[inb] = 1.0
    S_fit = asd_drive(frf, asd)
    c = 1.0 / (np.real(np.einsum('fii->f', S_fit)).sum() * df / 2)
    asd *= c
    spec = np.zeros((len(f), nc, nc), complex)
    spec[:, range(nc), range(nc)] = asd
    warn = np.full((2, len(f), nc), np.nan)

    if law == 'pinv':
        def ctrl(S_resp, S_drive):
            G = np.linalg.pinv(frf)
            return G @ spec @ G.conj().transpose(0, 2, 1)
        law_obj = None
        out = ctrl(None, None)
    else:
        cls = load_law(str(HERE / 'rattlesnake_nn_random.py'),
                       'NetworkRandomControl')
        params = '\n'.join([
            f'stream = {stream.path}', 'control_rows = '
            + ','.join(str(i) for i in ctl), 'drive_rows = 4,5',
            f'mode = {law}', 'blocking = 0', 'seg = 512',
            f'sysid_record = {n_id / FS:.0f}',
            f'log = {OUT / f"law_{setup}_{law}.log"}']
            + (['epochs = 8', 'update_epochs = 4', 'iters = 15',
                'iters_corr = 8', 'hidden = 32'] if QUICK else []))
        (OUT / f'law_{setup}_{law}.log').unlink(missing_ok=True)
        # Rattlesnake order: spec, warning, abort, extra parameters, FRF,
        # noise CPSDs, sysid CPSDs, coherence, frames, total, last resp,
        # last drive
        law_obj = cls(spec, warn, warn, params, None, None, None, None,
                      None, None, None, None, None, None)
        law_obj.system_id_update(frf, None, None, cpsd(y), Suu, coh,
                                 n_id // SPF, n_id // SPF)
        law_obj.wait()
        out = law_obj.control(frf, coh, n_id // SPF, n_id // SPF, None,
                              None)

    res = dict(setup=setup, law=law, f=f, asd=asd, steps=[])
    seed = 100
    for L in LEVELS:
        lv2 = 10 ** (L / 10)
        for k in range(UPDATES + 1):
            seed += 1
            n = (FRAMES + 2) * SPF
            u = drive_from_cpsd(out * lv2, n, seed)
            y = measure(u)
            u, y = u[2 * SPF:], y[2 * SPF:]
            Syy, Sdd = cpsd(y) / lv2, cpsd(u) / lv2
            P = np.real(np.einsum('fii->fi', Syy))
            db = 10 * np.log10(P[inb] / asd[inb])
            rms_db = np.sqrt((db ** 2).mean(0))
            st = dict(level=L, k=k, rms_db=rms_db,
                      within3=float((np.abs(db) <= 3).mean()),
                      peak_db=float(db.max()), P=P,
                      u_rms=u.std(0))
            res['steps'].append(st)
            log(f'{setup} {law}: {L:+d} dB update {k}: ASD error '
                f'{np.round(rms_db, 2)} dB rms, worst line {db.max():+.1f}'
                f' dB, drive rms {np.round(u.std(0), 3)}')
            if k == UPDATES:
                break
            if law_obj is None:
                out = ctrl(Syy, Sdd)
                continue
            t0 = time.time()
            for _ in range(FRAMES):      # one call per new frame
                out = law_obj.control(frf, coh, FRAMES, FRAMES, Syy, Sdd)
            law_obj.wait()              # the new drive, once it is solved
            out = law_obj.out
            st['law_seconds'] = time.time() - t0
    if law_obj is not None:
        res['law_history'] = law_obj.history
    return res


# ---------------------------------------------------------------------------
def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f'{name}.pkl', 'wb') as fh:
        pickle.dump(obj, fh)


def load(name):
    p = OUT / f'{name}.pkl'
    if not p.exists():
        return None
    with open(p, 'rb') as fh:
        return pickle.load(fh)


def plot_all():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = {s: load(f'case_{s}') for s in SETUPS}
    data = {s: d for s, d in data.items() if d}
    if not data:
        return
    colors = dict(pinv='#9aa0a6', frf='#1f6fb2', network='#d4552b')
    fig, axes = plt.subplots(len(data), 1, figsize=(10, 3.6 * len(data)),
                             squeeze=False)
    for ax, (s, d) in zip(axes[:, 0], data.items()):
        for law, r in d.items():
            st = r['steps']
            x = np.arange(len(st))
            ax.plot(x, [np.mean(t['rms_db']) for t in st], 'o-', ms=3,
                    color=colors[law], label=law)
        lv = [t['level'] for t in st]
        for i in range(1, len(lv)):
            if lv[i] != lv[i - 1]:
                ax.axvline(i - 0.5, color='0.85', lw=0.8)
        for i, L in enumerate(LEVELS):
            ax.text(i * (UPDATES + 1) + UPDATES / 2, ax.get_ylim()[1] * 0.95,
                    f'{L:+d} dB', ha='center', va='top', fontsize=8,
                    color='0.4')
        ax.set_ylabel('ASD error, rms dB\n(mean over controls)')
        ax.set_title(f'{s}: {len(SETUPS[s])} controls, 2 drives; '
                     'first point at each level is before any correction '
                     'there', fontsize=9)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel('drive update through the ramp')
    fig.tight_layout()
    fig.savefig(OUT / 'ramp_error.png', dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(len(data), 4, figsize=(13, 3.0 * len(data)),
                             squeeze=False)
    for row, (s, d) in zip(axes, data.items()):
        for j in range(4):
            ax = row[j]
            if j >= len(SETUPS[s]):
                ax.axis('off')
                continue
            for law, r in d.items():
                last = [t for t in r['steps'] if t['level'] == 0][-1]
                ax.semilogy(r['f'], last['P'][:, j], color=colors[law],
                            lw=1, label=law)
            r0 = next(iter(d.values()))
            a = r0['asd'][:, j]
            m = a > 0
            ax.semilogy(r0['f'][m], a[m], 'k--', lw=0.8, label='spec')
            ax.semilogy(r0['f'][m], a[m] * 2, 'k:', lw=0.6)
            ax.semilogy(r0['f'][m], a[m] / 2, 'k:', lw=0.6)
            ax.set_xlim(0, 20)
            ax.set_ylim(a[m].max() / 30, a[m].max() * 30)
            ax.set_title(f'{s}, control {SETUPS[s][j] + 1}, 0 dB final',
                         fontsize=9)
            if j == 0:
                ax.legend(frameon=False, fontsize=7)
            ax.set_xlabel('Hz')
    fig.tight_layout()
    fig.savefig(OUT / 'asd_0db.png', dpi=130)
    plt.close(fig)
    tables(data)


def tables(data):
    lines = ['RATTLESNAKE RANDOM CONTROL LAW THROUGH THE FRF + NETWORK, offline '
             'loop that calls the law as Rattlesnake does',
             'ramp -12 to 0 dB in 3 dB steps, flat ASD 2-16 Hz, identification '
             'at -12 dB; rms dB error of each control ASD over the band',
             'first = the first drive at a level (before any correction there),'
             f' last = after {UPDATES} corrections', '']
    for s, d in data.items():
        lines.append(f'== {s}: {len(SETUPS[s])} controls, 2 drives ==')
        hdr = '  level   ' + ''.join(f'{law:>24s}' for law in d)
        lines.append(hdr)
        lines.append('          ' + ''.join(f'{"first -> last  (worst line)":>24s}'
                                            for _ in d))
        for L in LEVELS:
            row = f'  {L:+3d} dB  '
            for law, r in d.items():
                st = [t for t in r['steps'] if t['level'] == L]
                a = np.mean(st[0]['rms_db'])
                b = np.mean(st[-1]['rms_db'])
                row += f'{a:7.2f} -> {b:5.2f} ({st[0]["peak_db"]:+5.1f})'
            lines.append(row)
        if 'network' in d and d['network'].get('law_history'):
            lines.append('  network law: its own error on each new level '
                         '(free run, before -> after learning it)')
            for h in d['network']['law_history']:
                if 'model_error_before' in h:
                    lines.append(
                        f'    {h["level_db"]:+5.1f} dB: '
                        f'{np.round(100 * h["model_error_before"], 1)} % -> '
                        f'{np.round(100 * h["model_error_after"], 1)} %')
            secs = [h['seconds'] for h in d['network']['law_history']]
            lines.append(f'  network solve per update: {np.median(secs):.0f} s'
                         f' median, {max(secs):.0f} s max')
        for law, r in d.items():
            last = [t for t in r['steps'] if t['level'] == 0][-1]
            lines.append(f'  {law:8s} 0 dB final per control '
                         f'{np.round(last["rms_db"], 2)} dB, '
                         f'{last["within3"]:.0%} of lines within 3 dB, '
                         f'drive rms {np.round(last["u_rms"], 3)}')
        lines.append('')
    (OUT / 'tables.txt').write_text('\n'.join(lines))
    print('\n'.join(lines))


def main(argv):
    global QUICK, OUT
    args = [a for a in argv if not a.startswith('--')]
    if '--quick' in argv:
        QUICK = True
        OUT = HERE / 'results' / 'rattlesnake_nn_quick'
    if args == ['plot']:
        plot_all()
        return
    setups = args or ['four', 'square']
    for s in setups:
        res = {}
        for law in LAWS:
            log(f'== {s}: law {law} ==')
            res[law] = run_case(s, law)
        save(f'case_{s}', res)
    plot_all()


if __name__ == '__main__':
    main(sys.argv[1:])
