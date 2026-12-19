"""Plot the network/fast FRF law's log (log = ... in its parameters): ASD error per control step and per level.

    python examples/rc_plate/plot_law_log.py runs/soft8_noise_fastfrf_24_law.log [--out runs/plots/x.png]
"""
import argparse
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STEP = re.compile(r'\[(\d\d):(\d\d):(\d\d)\] NN random: level ([+-][\d.]+) dB: ASD error \[([^\]]*)\] dB rms; '
                  r'model mismatch \[([^\]]*)\]')


def parse(path):
    text = open(path).read().replace('\n ', ' ').replace('\n', ' \n')
    steps = []
    for m in STEP.finditer(text):
        t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        steps.append(dict(t=t, level=float(m.group(4)), err=np.array(m.group(5).split(), float),
                          mm=np.array(m.group(6).split(), float)))
    return steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument('log')
    p.add_argument('--out', default='')
    p.add_argument('--title', default='')
    a = p.parse_args()
    s = parse(a.log)
    t0 = s[0]['t']
    t = np.array([x['t'] - t0 for x in s]) / 60
    E = np.array([x['err'] for x in s])
    lv = np.array([x['level'] for x in s])
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[2, 1]))
    ax[0].fill_between(t, E.min(1), E.max(1), color='C0', alpha=0.2, label='range over controls')
    ax[0].plot(t, E.mean(1), 'o-', color='C0', label='mean over controls')
    for L in np.unique(lv):
        k = np.where(lv == L)[0]
        ax[0].text(t[k[0]], E.max() * 1.02, f'{L:+.0f} dB', fontsize=9)
        ax[0].axvline(t[k[0]] - 0.1, color='0.8', lw=0.8)
    ax[0].set_xlabel('minutes from the first control step')
    ax[0].set_ylabel('ASD error, dB rms per line')
    ax[0].set_title('every control step')
    ax[0].grid(alpha=0.3)
    ax[0].legend(loc='upper right')
    levels = sorted(np.unique(lv))
    first = [E[lv == L][0].mean() for L in levels]
    last = [E[lv == L][-1].mean() for L in levels]
    worst = [E[lv == L][-1].max() for L in levels]
    x = np.arange(len(levels))
    ax[1].bar(x - 0.2, first, 0.4, label='first step at the level')
    ax[1].bar(x + 0.2, last, 0.4, label='last step at the level')
    ax[1].plot(x + 0.2, worst, 'k_', ms=18, mew=2, label='worst control, last step')
    for i in x:
        ax[1].text(i + 0.2, last[i] + 0.1, f'{last[i]:.1f}', ha='center', fontsize=9)
    ax[1].set_xticks(x, [f'{L:+.0f} dB' for L in levels])
    ax[1].set_ylabel('mean ASD error, dB rms per line')
    ax[1].set_title('per level')
    ax[1].grid(alpha=0.3, axis='y')
    ax[1].legend(fontsize=8, loc='lower left')
    fig.suptitle(a.title or Path(a.log).stem)
    fig.tight_layout()
    out = a.out or str(Path(a.log).with_suffix('.png'))
    fig.savefig(out, dpi=130)
    for L, f, l, w in zip(levels, first, last, worst):
        print(f'{L:+5.0f} dB: first {f:.2f}, last {l:.2f}, worst control {w:.2f} dB')
    print(out)


if __name__ == '__main__':
    main()
