"""Score the head-to-head runs with the committed compute_report_data.one().

Same adapter as DailyLog/ControlLaws/mimo-report-2026-11-13/report_today.py,
so these numbers sit in the same frame as the November Broyden runs.  The
committed script is exec'd with three text patches; the file is untouched:
  1. the timing wrappers' class names map to the laws they wrap;
  2. a blank or missing cap field means the law's default (0.95);
  3. Broyden is added to the law tables (cap field 1, post-processed, 'error').
Usage: python score.py <spec.nc4> ...   (writes <name>.json next to each)
"""
import json, os, sys, time, types

SRC = os.path.expanduser(
    '~/Code/python/rattlesnake-vibration-controller/examples/sixdrive12resp/code')
src = open(os.path.join(SRC, 'compute_report_data.py')).read()
for old, new in [
    ("    law = g.getncattr('control_python_function')\n",
     "    law = g.getncattr('control_python_function')\n"
     "    law = MAPNAME.get(law, law)\n"),
    ("    cap = float(par[CAPPOS[law]])",
     "    _i = CAPPOS[law]\n"
     "    _cf = par[_i].strip() if len(par) > _i else ''\n"
     "    cap = float(_cf) if _cf else CAPDEF[law]"),
]:
    assert src.count(old) == 1, 'patch target not found: ' + old[:40]
    src = src.replace(old, new)

here = os.getcwd()
os.chdir(SRC)
cr = types.ModuleType('cr'); cr.__file__ = os.path.join(SRC, 'x.py')
B = 'match_diagonal_congruence_broyden'
cr.MAPNAME = {'timed_broyden': B, 'timed_optdiag': 'optimal_diagonal_control',
              'timed_optdiag_fast': 'optimal_diagonal_control_fast'}
cr.CAPDEF = {B: 0.95, 'optimal_diagonal_control': 0.95,
             'optimal_diagonal_control_fast': 0.95}
exec(compile(src, cr.__file__, 'exec'), cr.__dict__)
cr.CAPPOS[B] = 1; cr.SHORT[B] = 'broyden_congruence'; cr.LOOP[B] = 'error'
# FORCE_RANK=5 overrides the gap test (plant_rank).  Needed 2026-11-17 for the fast law's
# +2 dB files, where the gap test returned rank 1 (margin 1.25) on a frame known to be rank 5
# and the floor came out ABOVE the measured error.  The gap test's own margin is kept.
if os.environ.get('FORCE_RANK'):
    _pr = cr.plant_rank
    cr.plant_rank = lambda sv, inb: (int(os.environ['FORCE_RANK']), _pr(sv, inb)[1])
os.chdir(here)

for p in sys.argv[1:]:
    p = os.path.abspath(p)
    out = p.replace('.nc4', '.json')
    if os.path.exists(out):
        print('cached', out); continue
    t = time.time()
    r = cr.one(p)
    r['src'] = p
    json.dump(r, open(out, 'w'), indent=1)
    print(f"{os.path.basename(p):24s} {r['law']:22s} vs spec {r['rms']:5.2f}  "
          f"floor {r['reach_rms']:5.2f}  vs floor {r['ach_rms']:5.2f}  "
          f"matched floor {r['budget_rms']:5.2f}  rank {r['numeric_rank']}  "
          f"({time.time()-t:.0f}s)", flush=True)
