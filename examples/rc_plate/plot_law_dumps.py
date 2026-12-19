"""Plot the per-step dumps of the network/fast FRF law (its `dump = <stem>` parameter).

    python examples/rc_plate/plot_law_dumps.py runs/<stem> [--out runs/plots]

Per level (last step at each level): ASD error in dB rms per line, % of controlled lines outside +/-3 and
+/-6 dB, mean dB error (bias) and total drive power, as the mean and range over controls. Also every
step's error and drive over time, and ASD overlays (3 worst, 3 best controls) at the last step.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(stem):
    steps = []
    for fn in sorted(glob.glob(f'{stem}_[0-9][0-9][0-9].npz')):
        d = dict(np.load(fn))
        b = d['band'] & (d['asd_target'] > 0).all(1) & (d['asd_measured'] > 0).all(1)
        e = 10 * np.log10(d['asd_measured'][b] / d['asd_target'][b])
        df = d['f'][1] - d['f'][0]
        steps.append(dict(level=float(d['level_db']), t=float(d['time']), rms=np.sqrt((e ** 2).mean(0)),
                          out3=100 * (np.abs(e) > 3).mean(0), out6=100 * (np.abs(e) > 6).mean(0),
                          bias=e.mean(0), drive=d['drive_asd_applied'].sum(0) * df, d=d))
    if not steps:
        raise SystemExit(f'no dumps {stem}_NNN.npz')
    return steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stem')
    p.add_argument('--out', default='')
    p.add_argument('--title', default='')
    a = p.parse_args()
    s = load(a.stem)
    out = Path(a.out or Path(a.stem).parent / 'plots')
    out.mkdir(parents=True, exist_ok=True)
    name = Path(a.stem).name
    title = a.title or name
    lv = np.array([x['level'] for x in s])
    levels = sorted(set(np.round(lv)))
    last = [s[np.where(np.round(lv) == L)[0][-1]] for L in levels]

    print(f'{"level":>6} {"rms dB":>7} {"worst":>6} {"bias":>6} {"±3 dB %":>8} {"±6 dB %":>8} {"drive lbf²":>11}')
    for L, x in zip(levels, last):
        print(f'{L:+6.0f} {x["rms"].mean():7.2f} {x["rms"].max():6.2f} {x["bias"].mean():+6.2f} '
              f'{x["out3"].mean():8.1f} {x["out6"].mean():8.1f} {x["drive"].sum():11.3g}')

    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    t = (np.array([x['t'] for x in s]) - s[0]['t']) / 60
    for k, (key, lab) in enumerate([('rms', 'ASD error, dB rms per line'), ('out3', '% lines outside ±3 dB'),
                                    ('bias', 'mean dB error (+ = over spec)')]):
        v = np.array([x[key] for x in s])
        ax[0, k].fill_between(t, v.min(1), v.max(1), alpha=0.2, color='C0', label='range over controls')
        ax[0, k].plot(t, v.mean(1), 'o-', color='C0', ms=4, label='mean over controls')
        for L in levels:
            i = np.where(np.round(lv) == L)[0][0]
            ax[0, k].axvline(t[i], color='0.75', lw=0.8)
            ax[0, k].text(t[i], ax[0, k].get_ylim()[1], f' {L:+.0f} dB', va='top', fontsize=8)
        ax[0, k].set_title(lab + ', every step')
        ax[0, k].set_xlabel('minutes')
        ax[0, k].grid(alpha=0.3)
        lastv = np.array([x[key] for x in last])
        xx = np.arange(len(levels))
        ax[1, k].bar(xx, lastv.mean(1), 0.6, color='C1', label='mean over controls')
        ax[1, k].errorbar(xx, lastv.mean(1), [lastv.mean(1) - lastv.min(1), lastv.max(1) - lastv.mean(1)],
                          fmt='none', color='k', capsize=4, label='range over controls')
        for i in xx:
            ax[1, k].text(i, lastv[i].mean(), f'{lastv[i].mean():.1f}', ha='center', va='bottom', fontsize=9)
        ax[1, k].set_xticks(xx, [f'{L:+.0f} dB' for L in levels])
        ax[1, k].set_title(lab + ', last step per level')
        ax[1, k].grid(alpha=0.3, axis='y')
    ax[0, 0].legend(fontsize=8)
    ax[1, 0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / f'{name}_error.png', dpi=130)

    x = s[-1]
    d = x['d']
    worst = np.argsort(x['rms'])[::-1]
    pick = list(worst[:3]) + list(worst[-3:])
    fig, ax = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    m = d['band']
    for i, c in enumerate(pick):
        a_ = ax.flat[i]
        T, P = d['asd_target'][m, c], d['asd_measured'][m, c]
        a_.fill_between(d['f'][m], T / 2, T * 2, color='0.85', label='spec ±3 dB')
        a_.semilogy(d['f'][m], T, 'b', lw=1, label='spec')
        a_.semilogy(d['f'][m], P, 'r', lw=0.6, label='control')
        a_.set_title(f'control {c + 1}: {x["rms"][c]:.1f} dB rms, {x["out3"][c]:.0f} % of lines out of ±3 dB'
                     + ('  (worst)' if i < 3 else '  (best)'), fontsize=10)
        a_.grid(alpha=0.3, which='both')
    ax.flat[0].legend(fontsize=8)
    for a_ in ax[-1]:
        a_.set_xlabel('Hz')
    fig.suptitle(f'{title}: ASD vs spec at {x["level"]:+.0f} dB, last step')
    fig.tight_layout()
    fig.savefig(out / f'{name}_asd.png', dpi=130)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k in range(d['drive_asd_applied'].shape[1]):
        ax.semilogy(d['f'][m], d['drive_asd_applied'][m, k], lw=0.6)
    ax.set_title(f'{title}: drive ASDs applied at the last step ({x["level"]:+.0f} dB)')
    ax.set_xlabel('Hz')
    ax.set_ylabel('lbf²/Hz')
    ax.grid(alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(out / f'{name}_drive.png', dpi=130)
    print('plots in', out)


if __name__ == '__main__':
    main()
