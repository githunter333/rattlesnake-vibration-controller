"""Timing and convergence from the timed_laws logs, plus the scored levels.

Segments follow the schedule: 150 control updates at each of -12, 0, 0, +2, +2 dB,
so call k (k >= 1, call 0 is the startup synthesis) belongs to segment (k-1)//150.
Settling: calls after a level step until the mean over channels of the per-channel
rms dB error is within 0.5 dB of its value over the last 30 calls of that segment.
"""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAWS = ['broyden', 'optdiag', 'optdiag_fast']
SEG = ['-12', '0', '0 hold', '+2', '+2 hold']
out = {}
for law in LAWS:
    p = os.path.join(HERE, law, 'timing.jsonl')
    if not os.path.exists(p):
        continue
    rec = [json.loads(l) for l in open(p)]
    wall = np.array([r['wall_ms'] for r in rec]); cpu = np.array([r['cpu_ms'] for r in rec])
    ch = np.array([r['changed'] if r.get('changed') is not None else np.nan for r in rec], float)
    lines = rec[0]['lines']
    err = np.array([np.mean(r['err_db']) if r.get('err_db') else np.nan for r in rec])
    o = dict(calls=len(rec), lines=lines, startup_ms=float(wall[0]),
             wall_med=float(np.median(wall[1:])), wall_p95=float(np.percentile(wall[1:], 95)),
             wall_max=float(wall[1:].max()), cpu_med=float(np.median(cpu[1:])),
             changed_med=float(np.nanmedian(ch[1:])),
             ms_per_changed=float(np.nansum(wall[1:])/max(np.nansum(ch[1:]), 1)),
             frac_full=float(np.nanmean(ch[1:] >= 0.9*lines)),
             settle=[])
    for s in range(len(SEG)):
        k0, k1 = 1+150*s, 1+150*(s+1)
        e = err[k0:k1]
        if len(e) < 40 or not np.isfinite(e).any():
            o['settle'].append(None); continue
        fin = np.nanmean(e[-30:])
        ok = np.abs(e - fin) <= 0.5
        # first call after which it stays within the band
        bad = np.flatnonzero(~ok)
        o['settle'].append(int(bad[-1]+1) if len(bad) else 0)
    for j in glob.glob(os.path.join(HERE, law, '*_spec*.json')):
        r = json.load(open(j))
        o.setdefault('scores', {})[os.path.basename(j)] = dict(
            vs_spec=r['rms'], floor=r['reach_rms'], vs_floor=r['ach_rms'],
            matched_floor=r['budget_rms'], vs_matched=r['budget_ach_rms'],
            pout=r['pout'], ch_mean_db=r['mean_db'], drive=r['budget_law_trace'],
            match_db=r['budget_match_db'])
    out[law] = o
json.dump(out, open(os.path.join(HERE, 'summary.json'), 'w'), indent=1)
for law, o in out.items():
    print(f"\n{law}: {o['calls']} calls, {o['lines']} in-band lines")
    print(f"  per call: wall median {o['wall_med']:.1f} ms, 95th {o['wall_p95']:.1f}, max {o['wall_max']:.0f}; "
          f"cpu median {o['cpu_med']:.1f}; startup {o['startup_ms']:.0f} ms")
    print(f"  lines changed per call: median {o['changed_med']:.0f} "
          f"({100*o['frac_full']:.0f}% of calls touch >=90% of lines); {o['ms_per_changed']:.2f} ms per changed line")
    print(f"  calls to settle within 0.5 dB, by segment {SEG}: {o['settle']}")
    for k, v in sorted(o.get('scores', {}).items()):
        print(f"  {k:24s} vs spec {v['vs_spec']:.2f}  floor {v['floor']:.2f}  matched {v['matched_floor']:.2f}  "
              f"vs matched {v['vs_matched']:.2f}  >6dB {v['pout']:.0f}%  drive {v['drive']:.3g}  "
              f"ch mean dB {np.round(v['ch_mean_db'], 1)}")
