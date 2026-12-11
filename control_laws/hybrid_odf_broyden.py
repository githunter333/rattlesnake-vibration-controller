"""
hybrid_odf_broyden.py

optimal_diagonal_then_broyden: the fast optimal diagonal law until it stops improving, then
match_diagonal_congruence_broyden, started from the optimal diagonal drive, to take out what the
FRF model cannot see. Back to the optimal diagonal law on every test-level change.

WHY
---
optimal_diagonal_control_fast is model-based: each line's drive is solved from the FRF, so it
gets to a good drive quickly and follows a moving plant, but it stops at the error floor of the
linear H1 model. On a structure with real nonlinear dynamics (harmonics, intermodulation,
amplitude-dependent damping, a response that depends on the drive shape and not only its level)
that floor is invisible to it: its own prediction says the job is done. The Broyden congruence
law corrects from the MEASURED response with a sensitivity it learns in the loop, so it can take
out systematic error no FRF explains; it is slow from a cold start and needs care with noise,
which is why it starts from the optimal diagonal drive, not from scratch.

On the RC plate (8 % softening) the two were close on their own: Broyden 1.86 dB, fast optimal
diagonal 2.03-2.25 dB (Nov-Dec 2026).

SWITCHING
---------
Error measure: the mean |1/6-octave band error| (dB) over the controlled channels, from the
response the law is handed each call (already referred to full level), smoothed by an
exponential average (error_smoothing).

  optimal diagonal -> Broyden   once at least handoff_min_calls have run in this mode and the
                                smoothed error changed by less than handoff_tol_db, EITHER way,
                                over the last handoff_window calls (flat; a rising error is the
                                plant still moving, not convergence -- 10 Dec 2026 the one-sided
                                test handed off mid-softening at -3 and 0 dB).
  Broyden -> optimal diagonal   on a test-level change, or if the smoothed error rises more than
                                revert_db above the best value it reached since the hand-off (after
                                revert_grace_calls). After a revert, no new hand-off until the
                                next level change.

BAND-SELECTIVE (broyden_band_db > 0, the default): at the hand-off only the 1/6-octave bands whose
smoothed error (mean |dB| over the channels) is still above broyden_band_db go to Broyden, as a
Broyden law built on those lines alone; every other line keeps the optimal diagonal drive. On the RC
plate the all-lines hand-off (10 Dec 2026) took 1500-4000 Hz from 5.3 to 3.5 dB but roughened
20-500 Hz from 0.65 to 1.04 dB, where the optimal diagonal law was already on the specification.
Broyden's problem holds only its own lines, and what it returns on them is what is played, so its
secant updates and its commanded-drive base are always the drive that was played.

While Broyden drives, the optimal diagonal law is called every background_every calls with the
current FRF, so it stays current (and keeps refining the lines it still drives) at a fraction of
the cost; between those calls its last solution is reused. Leave the optimal diagonal
response trim off with this law: it compares the measured response with the law's own command,
and while Broyden drives that command is not the one played.

PARAMETERS (named form, "name: value" separated by ';' or new lines)
----------
  handoff_min_calls   60    calls in optimal-diagonal mode before a hand-off is considered
  handoff_window      30    calls over which the improvement is measured
  handoff_tol_db      0.05  |change| in smoothed error over the window below this = converged
  revert_db           0.5   Broyden error rise that sends control back
  revert_grace_calls  20    calls after a hand-off before revert_db is checked
  error_smoothing     0.1   weight of the newest call in the smoothed error
  broyden_band_db     2.0   bands above this smoothed error go to Broyden at the hand-off
                            (0 = every line, the first version's behaviour)
  background_every    10    while Broyden drives, call the optimal diagonal law every n calls
  broyden_params      ',,,,,,,,,,,,,,,,,,19'   the Broyden law's own comma string (default: its
                      defaults with effective_averages 19, as in the RC plate runs)
Every other name is passed to optimal_diagonal_control_fast (e.g. frf_divergence_limit: 100).
"""
import importlib.util
import os

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))


def _load(fname, modname):
    spec = importlib.util.spec_from_file_location(modname, os.path.join(_here, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_ODF = _load('optimal_diagonal_control_fast.py', '_hybrid_odf').optimal_diagonal_control_fast
_BROYDEN = _load('broyden_congruence_control.py', '_hybrid_broyden').match_diagonal_congruence_broyden

_OWN = {'handoff_min_calls': (60, int), 'handoff_window': (30, int), 'handoff_tol_db': (0.05, float),
        'revert_db': (0.5, float), 'revert_grace_calls': (20, int), 'error_smoothing': (0.1, float),
        'broyden_band_db': (2.0, float), 'background_every': (10, int),
        'broyden_params': (',,,,,,,,,,,,,,,,,,19', str)}


def _split_parameters(text):
    """(own settings, optimal diagonal string, Broyden string)."""
    own = {k: d for k, (d, _) in _OWN.items()}
    if not text or ':' not in str(text):
        return own, str(text or ''), own['broyden_params']
    odf = []
    for part in str(text).replace('\n', ';').split(';'):
        if ':' not in part:
            continue
        name, value = (s.strip() for s in part.split(':', 1))
        if name in _OWN:
            own[name] = _OWN[name][1](value)
        elif name:
            odf.append(f'{name}: {value}')
    return own, '; '.join(odf), own['broyden_params']


class optimal_diagonal_then_broyden:
    """Fast optimal diagonal law, handing over to the Broyden congruence law once converged."""

    def __init__(self, specification, warning_levels, abort_levels, extra_parameters,
                 transfer_function=None, noise_response_cpsd=None, noise_reference_cpsd=None,
                 sysid_response_cpsd=None, sysid_reference_cpsd=None, multiple_coherence=None,
                 frames=None, total_frames=None, last_response_cpsd=None, last_output_cpsd=None):
        own, odf_text, broyden_text = _split_parameters(extra_parameters)
        for k, v in own.items():
            setattr(self, k, v)
        kw = dict(transfer_function=transfer_function, noise_response_cpsd=noise_response_cpsd,
                  noise_reference_cpsd=noise_reference_cpsd, sysid_response_cpsd=sysid_response_cpsd,
                  sysid_reference_cpsd=sysid_reference_cpsd, multiple_coherence=multiple_coherence,
                  frames=frames, total_frames=total_frames)
        self.odf = _ODF(specification, warning_levels, abort_levels, odf_text, **kw)
        self.broyden = None
        self._broyden_text = broyden_text
        self._specification = specification
        self.sel = None                     # lines Broyden drives, (F,) bool
        spec = np.real(np.einsum('fmm->fm', specification))
        self.spec = np.nan_to_num(spec, nan=0.0, posinf=0.0, neginf=0.0)
        # 1/6-octave bands by line index (the lines are evenly spaced from 0 Hz, so index ratios
        # are frequency ratios); only bands where every line in it is specified on some channel
        idx = np.arange(self.spec.shape[0])
        live = np.flatnonzero(self.spec.max(axis=1) > 0)
        self.bands = []
        if live.size:
            lo, hi = max(live[0], 1), live[-1]
            edges = lo * 2.0 ** (np.arange(0, np.log2(hi / lo) * 6 + 1) / 6)
            for a, b in zip(edges[:-1], edges[1:]):
                m = (idx >= a) & (idx < b) & (self.spec.max(axis=1) > 0)
                if m.sum() >= 2:
                    self.bands.append(m)
        self.band_ema = np.full(len(self.bands), np.nan)
        self.mode = 'odf'
        self.calls_in_mode = 0
        self.history = []
        self.err_ema = None
        self.err_at_handoff = None
        self.err_best = None
        self.handoff_blocked = False
        self.n_handoffs = 0
        self.n_calls = 0
        self._last_out = None
        print(f'[optimal_diagonal_then_broyden] hand-off after >= {self.handoff_min_calls} calls when '
              f'the smoothed band error changes < {self.handoff_tol_db:g} dB (either way) over {self.handoff_window} '
              f'calls; revert at +{self.revert_db:g} dB; optimal diagonal parameters: '
              f'{odf_text or "(defaults)"}; Broyden parameters: {broyden_text!r}; '
              f'{len(self.bands)} bands', flush=True)

    # Rattlesnake lists a class only if its own __dict__ defines both methods.
    def system_id_update(self, *args, **kwargs):
        return self.odf.system_id_update(*args, **kwargs)

    def set_test_level_db(self, test_level_db):
        self.odf.set_test_level_db(test_level_db)
        prev = getattr(self, '_level', None)
        self._level = test_level_db
        if prev is not None and test_level_db != prev:
            self.handoff_blocked = False
            self._switch('odf', f'test level {prev:g} -> {test_level_db:g} dB')

    def _band_error(self, response_cpsd):
        if response_cpsd is None or not self.bands:
            return None
        y = np.real(np.einsum('fmm->fm', response_cpsd))
        errs = []
        al = self.error_smoothing
        for k, m in enumerate(self.bands):
            s, a = self.spec[m].sum(axis=0), y[m].sum(axis=0)
            ok = (s > 0) & (a > 0)
            be = np.abs(10 * np.log10(a[ok] / s[ok]))
            errs.append(be)
            if be.size:
                v = float(be.mean())
                self.band_ema[k] = v if np.isnan(self.band_ema[k]) else (1 - al) * self.band_ema[k] + al * v
        e = np.concatenate(errs)
        return float(np.mean(e)) if e.size else None

    def _band_hz(self, k):
        idx = np.flatnonzero(self.bands[k])
        return f'line {np.sqrt(max(idx[0], 1) * idx[-1]):.0f}'

    def _switch(self, mode, why):
        if mode == self.mode:
            self.calls_in_mode = 0
            self.history = []
            return
        if mode == 'broyden':
            F = self.spec.shape[0]
            if self.broyden_band_db > 0:
                sel = np.zeros(F, bool)
                picked = [k for k in range(len(self.bands)) if self.band_ema[k] > self.broyden_band_db]
                for k in picked:
                    sel |= self.bands[k]
                if not sel.any():
                    self.handoff_blocked = True
                    print(f'[optimal_diagonal_then_broyden] call {self.n_calls}: converged with no band '
                          f'above {self.broyden_band_db:g} dB; staying with the optimal diagonal law',
                          flush=True)
                    self.calls_in_mode = 0
                    self.history = []
                    return
                why += (f'; Broyden takes {len(picked)} of {len(self.bands)} bands, {int(sel.sum())} '
                        f'lines, ' + ', '.join(f'{self._band_hz(k)} {self.band_ema[k]:.1f}'
                                                for k in picked[:12]) + (' ...' if len(picked) > 12 else ''))
            else:
                sel = np.ones(F, bool)
            self.sel = sel
            b = _BROYDEN(self._specification[sel], None, None, self._broyden_text)
            b._reset_learning()
            b._ensure_target()
            b._cmd_full = self._last_out[sel].copy()
            b._cmd_last = np.real(np.einsum('fii->fi', b._cmd_full)).copy()
            b._cmd_prev = None
            b.n_cycles = 0
            self.broyden = b
            self.err_at_handoff = self.err_ema
            self.err_best = self.err_ema
            self.n_handoffs += 1
        else:
            self.broyden = None
            self.sel = None
        print(f'[optimal_diagonal_then_broyden] call {self.n_calls}: {self.mode} -> {mode} ({why}); '
              f'smoothed band error {self.err_ema if self.err_ema is not None else float("nan"):.2f} dB',
              flush=True)
        self.mode = mode
        self.calls_in_mode = 0
        self.history = []

    def control(self, transfer_function=None, multiple_coherence=None, frames=None,
                total_frames=None, last_response_cpsd=None, last_output_cpsd=None):
        self.n_calls += 1
        e = self._band_error(last_response_cpsd)
        if e is not None:
            a = self.error_smoothing
            self.err_ema = e if self.err_ema is None else (1 - a) * self.err_ema + a * e
            self.history.append(self.err_ema)
        self.calls_in_mode += 1

        if (self.mode == 'odf' and not self.handoff_blocked and self._last_out is not None
                and last_output_cpsd is not None and self.calls_in_mode >= self.handoff_min_calls
                and len(self.history) > self.handoff_window
                and abs(self.history[-1 - self.handoff_window] - self.history[-1]) < self.handoff_tol_db):
            self._switch('broyden', f'converged: {self.history[-1 - self.handoff_window]:.2f} -> '
                                    f'{self.history[-1]:.2f} dB over {self.handoff_window} calls')
        elif (self.mode == 'broyden' and self.calls_in_mode > self.revert_grace_calls
              and self.err_best is not None and self.err_ema is not None
              and self.err_ema > self.err_best + self.revert_db):
            self.handoff_blocked = True
            self._switch('odf', f'error rose {self.err_ema - self.err_best:+.2f} dB above its best '
                                f'({self.err_best:.2f} dB) since the hand-off; no new hand-off until '
                                f'the next level change')
        if self.mode == 'broyden' and self.err_ema is not None:
            self.err_best = self.err_ema if self.err_best is None else min(self.err_best, self.err_ema)

        args = (transfer_function, multiple_coherence, frames, total_frames, last_response_cpsd,
                last_output_cpsd)
        if self.mode == 'broyden':
            if self.calls_in_mode % max(1, self.background_every) == 1 or self.background_every <= 1:
                self.odf.control(*args)               # keep it current with the FRF
            s = self.sel
            out = np.array(self.odf.output_cpsd, copy=True)
            sub = lambda a: None if a is None else a[s]
            out[s] = self.broyden.control(sub(transfer_function), sub(multiple_coherence), frames,
                                          total_frames, sub(last_response_cpsd), sub(last_output_cpsd))
            # (Broyden's own memory, set inside its control(), is exactly out[s]: the drive played
            # on its lines.  The optimal diagonal lines are not in its problem at all.)
        else:
            out = self.odf.control(*args)
        self._last_out = out
        if self.n_calls % 20 == 0:
            print(f'[optimal_diagonal_then_broyden] call {self.n_calls}: mode {self.mode}, '
                  f'smoothed band error {self.err_ema if self.err_ema is not None else float("nan"):.2f} dB '
                  f'(this call {e if e is not None else float("nan"):.2f})', flush=True)
        return out
