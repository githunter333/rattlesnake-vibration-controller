"""Plot Rattlesnake "Save Current Spectral Data" files from an RC plate run against the specification.

    python examples/rc_plate/plot_saved_spectra.py runs/a.nc4 runs/b.nc4 ... --out runs/plots --controls 24

For each file: the level (from the file's live drive and the law log if given), the per-line ASD error
in dB rms over the controlled band, and the % of controlled lines outside +/-3 dB and +/-6 dB, per control
and overall. Writes a summary figure and an ASD overlay figure for the last file. The saved response CPSD
is Rattlesnake's normalised one (divided by the test level), so it is compared with the 0 dB spec.
"""
import argparse
import sys
from pathlib import Path

import netCDF4 as nc4
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def load(path):
    with nc4.Dataset(path) as d:
        g = d.groups[list(d.groups)[0]]
        r = np.asarray(g['response_cpsd_real'][:])
        frames = getattr(g, 'spectral_data_frames', None)
        src = getattr(g, 'spectral_data_source', '?')
    return np.einsum('fii->fi', r), frames, src


def spec(n, n_f):
    s = np.load(HERE / (f'barc_response_spec_{n}.npz' if n != 48 else 'barc_response_spec.npz'))
    a = np.real(np.einsum('fii->fi', s['cpsd']))
    f = np.arange(n_f) * (8192 / (n_f - 1))
    return f, np.stack([np.interp(f, s['f'], a[:, i], left=0, right=0) for i in range(a.shape[1])], 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--labels', default='', help='comma separated, one per file (e.g. -12 dB,-9 dB,...)')
    p.add_argument('--controls', type=int, default=24)
    p.add_argument('--out', default=str(HERE / 'runs' / 'plots'))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = a.labels.split(',') if a.labels else [Path(x).stem for x in a.files]
    rows = []
    for fn, lab in zip(a.files, labels):
        P, frames, src = load(fn)
        f, T = spec(a.controls, P.shape[0])
        band = (T > 0).all(1) & (P > 0).all(1)
        e = 10 * np.log10(P[band] / T[band])
        rows.append(dict(label=lab, rms=np.sqrt((e ** 2).mean(0)), out3=100 * (np.abs(e) > 3).mean(0),
                         out6=100 * (np.abs(e) > 6).mean(0), bias=e.mean(0), P=P, f=f, T=T, src=src))
        r = rows[-1]
        print(f'{lab:>10}: {src}, rms {r["rms"].mean():.2f} dB (worst {r["rms"].max():.2f}), '
              f'bias {r["bias"].mean():+.2f} dB, lines out of +/-3 dB {r["out3"].mean():.1f} %, '
              f'+/-6 dB {r["out6"].mean():.1f} %')

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(rows))
    for k, (key, title) in enumerate([('rms', 'ASD error, dB rms per line'), ('out3', '% lines outside ±3 dB'),
                                      ('bias', 'mean dB error (+ = over spec)')]):
        v = np.array([r[key] for r in rows])
        ax[k].plot(x, v.mean(1), 'o-', color='C0', label='mean over controls')
        ax[k].fill_between(x, v.min(1), v.max(1), color='C0', alpha=0.2, label='range over controls')
        ax[k].set_xticks(x, [r['label'] for r in rows])
        ax[k].set_title(title)
        ax[k].grid(alpha=0.3)
    ax[0].legend()
    fig.suptitle(f'Fast FRF law, RC plate 12 x {a.controls}, soft8_noise')
    fig.tight_layout()
    fig.savefig(out / 'error_per_level.png', dpi=130)

    r = rows[-1]
    worst = np.argsort(r['rms'])[::-1]
    pick = list(worst[:3]) + list(worst[-3:])
    fig, ax = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    for i, c in enumerate(pick):
        axi = ax.flat[i]
        m = r['T'][:, c] > 0
        axi.semilogy(r['f'][m], r['T'][m, c], 'k', lw=1.2, label='spec')
        axi.semilogy(r['f'][m], r['T'][m, c] * 10 ** 0.3, 'k:', lw=0.8)
        axi.semilogy(r['f'][m], r['T'][m, c] / 10 ** 0.3, 'k:', lw=0.8, label='±3 dB')
        axi.semilogy(r['f'][m], r['P'][m, c], 'C3', lw=0.7, label='control')
        axi.set_title(f'control {c + 1}: {r["rms"][c]:.1f} dB rms, {r["out3"][c]:.0f} % out of ±3 dB'
                      + ('  (worst)' if i < 3 else '  (best)'))
        axi.set_xscale('log')
        axi.grid(alpha=0.3, which='both')
    ax.flat[0].legend()
    for axi in ax[-1]:
        axi.set_xlabel('Hz')
    fig.suptitle(f'ASD vs spec at {r["label"]} (normalised to 0 dB), 3 worst and 3 best controls')
    fig.tight_layout()
    fig.savefig(out / 'asd_overlay_last.png', dpi=130)
    print('plots in', out)


if __name__ == '__main__':
    sys.exit(main())
