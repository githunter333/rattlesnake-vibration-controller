"""Timing wrappers for a head-to-head of three control laws on the 6x8 bed.

Each class here subclasses a law from control_laws/ unchanged and times its
control() call.  Nothing about the law's behaviour is altered: the wrapper
calls super().control() with the same arguments and returns its output
untouched.  Per call it appends one JSON line to $TIMED_LAW_LOG with

  wall_ms   perf_counter time inside the law's control()
  cpu_ms    thread CPU time inside it (immune to other processes' load)
  changed   in-band lines whose returned drive CPSD moved by more than
            0.1% (relative Frobenius norm) since the previous call
  lines     in-band lines (spec diagonal > 0 on any channel)
  frames    the frame count Rattlesnake passed
  err_db    per-control-channel dB error of the last response against the
            specification as passed at construction (an absolute level
            offset is fine: the analysis uses changes, not the level)

Point the profile's Control Python Script at this file and the Control
Python Function at one of the class names below.
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np

LAWDIR = os.path.expanduser(
    '~/Code/python/rattlesnake-vibration-controller/control_laws')
LOG = os.environ.get('TIMED_LAW_LOG') or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'timing_default.jsonl')


def _load(filename, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(LAWDIR, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _diag(C):
    return np.real(np.einsum('fii->fi', C))


def _timed(base, tag):
    class Timed(base):
        def __init__(self, specification, *args, **kwargs):
            super().__init__(specification, *args, **kwargs)
            self._t_spec = _diag(np.asarray(specification))
            self._t_band = np.any(self._t_spec > 0, axis=1)
            self._t_prev = None
            self._t_call = 0

        def control(self, *args, **kwargs):
            t0, c0 = time.perf_counter(), time.thread_time()
            out = super().control(*args, **kwargs)
            dt, dc = time.perf_counter() - t0, time.thread_time() - c0
            rec = dict(law=tag, call=self._t_call, t=time.time(),
                       wall_ms=1e3*dt, cpu_ms=1e3*dc,
                       lines=int(self._t_band.sum()))
            try:
                X = np.asarray(out)
                if self._t_prev is not None and self._t_prev.shape == X.shape:
                    d = np.linalg.norm((X - self._t_prev).reshape(len(X), -1), axis=1)
                    n = np.linalg.norm(self._t_prev.reshape(len(X), -1), axis=1)
                    rel = d/np.maximum(n, 1e-300)
                    rec['changed'] = int(np.sum((rel > 1e-3) & self._t_band))
                else:
                    rec['changed'] = None
                self._t_prev = X.copy()
                fr = args[2] if len(args) > 2 else kwargs.get('frames')
                rec['frames'] = None if fr is None else float(fr)
                resp = args[4] if len(args) > 4 else kwargs.get('last_response_cpsd')
                if resp is not None:
                    a = _diag(np.asarray(resp))[:, :self._t_spec.shape[1]]
                    s = self._t_spec
                    ok = self._t_band[:, None] & (s > 0) & (a > 0)
                    e = np.where(ok, 10*np.log10(np.where(ok, a/np.where(ok, s, 1), 1)), np.nan)
                    rec['err_db'] = [float(np.sqrt(np.nanmean(e[:, j]**2))) for j in range(e.shape[1])]
                    rec['err_mean_db'] = [float(np.nanmean(e[:, j])) for j in range(e.shape[1])]
            except Exception as x:          # never let the probe break the run
                rec['probe_error'] = repr(x)[:200]
            with open(LOG, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            self._t_call += 1
            return out
    Timed.__name__ = Timed.__qualname__ = 'timed_' + tag
    return Timed


_broy = _load('broyden_congruence_control.py', '_tl_broyden')
_od = _load('optimal_diagonal_control.py', '_tl_optdiag')
_odf = _load('optimal_diagonal_control_fast.py', '_tl_optdiag_fast')

timed_broyden = _timed(_broy.match_diagonal_congruence_broyden, 'broyden')
timed_optdiag = _timed(_od.optimal_diagonal_control, 'optdiag')
timed_optdiag_fast = _timed(_odf.optimal_diagonal_control_fast, 'optdiag_fast')
