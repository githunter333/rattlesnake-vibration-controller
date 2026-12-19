"""
cva_rattlesnake.py
==================
A random-vibration control law for Rattlesnake (Sandia's open-source
vibration controller) that solves the drive through the FRF + network
hybrid of cva_ramp, and teaches the network as the test ramps up.

Rattlesnake calls a random control law with spectra only: the
specification CPSD, the FRF from system identification, and the last
measured response and drive CPSDs, all normalised to 0 dB (it divides the
measured frames by the test level and multiplies the law's output by it).
A network needs time histories and the true level, so this law also reads
Rattlesnake's own time-data stream (the netCDF4 file it writes when
streaming is on). From it the law takes
  - the identification record, to train the hybrid if no trained model
    is given,
  - a record at each test level, to update the network as the level
    rises (cva_ramp.update_network: the FRF part is kept, the network
    learns the remainder),
  - the true level: the rms of the streamed drive over the rms of the
    normalised drive CPSD. In this fork Rattlesnake also tells the law
    its test level (set_test_level_db, wired in
    random_vibration_sys_id_data_analysis.py); once that has been called,
    the commanded level is used and the stream estimate is only checked
    against it (a disagreement over 1 dB is logged: wrong drive_rows, or
    a stream that is not the running test's).

Each control step, once a full fresh average is in:
  1. mismatch: the hybrid's predicted response ASDs for the drive just
     applied, against the measured ASDs. The correction is built on this
     model error, not on the tracking error: with fewer drives than
     controls the tracking error holds a part no drive can remove, and
     feeding it back pushes the drive up without end.
  2. the drive CPSD is solved through the network for the target ASDs
     times the (relaxed) mismatch, cross terms free
     (cva_ramp.network_asd_drive), started from the drive just applied,
     and capped at the drive rms the network was trained on: past it the
     network buys a better predicted fit with drives it has never seen.
  3. the output is put back on Rattlesnake's lines and divided by the
     level squared.

Warning and fallback: at every new level the network's free run on the
new record is scored before it learns from it (the error trend per 3 dB
is the warning that worked in the ramp study). If the network cannot fit
the level's data after the update either, the law falls back to the FRF
law: the linear ASD fit (cva_fastsolve.asd_drive_fast; frf_solver = scipy
for cva_ramp.asd_drive) with the same mismatch
correction, the FRF's prediction in place of the network's. mode = frf
runs that FRF law throughout, for comparison.

The slow work (training, solves) runs on a worker thread, so control()
returns at once with the latest drive and Rattlesnake keeps running.

The file Rattlesnake loads is rattlesnake_nn_random.py (next to this
module): it puts this folder on the path and exposes the class
NetworkRandomControl. Control parameters (Rattlesnake's "extra
parameters" box), one per line, key = value:

    stream          path of Rattlesnake's streaming file (netCDF4)
    sysid_stream    the file holding the identification time data, if
                    it is not `stream`: with system identification
                    streaming on and file name X, Rattlesnake writes the
                    identification run to X_tf (and its noise to
                    X_noise); give the X_tf path here
    control_rows    rows of the control channels in the stream, 0-based,
                    in the order of the specification (e.g. 0,1,2,3)
    drive_rows      rows of the drive (output feedback) channels, in the
                    order of Rattlesnake's outputs (e.g. 4,5)
    model           a trained hybrid (torch.save of a NarxModel); if not
                    given, one is trained at system identification from
                    the stream
    fs              sample rate of the time data (default: from the stream)
    decimate        integer decimation of the stream before the network
                    (default 1); the model then runs at fs / decimate
    record          seconds of stream taken at each step (default: the
                    CPSD averaging time, frames x frame length, so the
                    record holds only the drive and level just measured)
    sysid_record    seconds of stream taken at identification (default 64)
    cap             drive cap as a share of the trained drive rms
                    (default 1.0)
    gain            relaxation of the mismatch correction, 0-1 (0.7)
    iters           network iterations for a level's first drive (150)
    iters_corr      network iterations per correction (60)
    weights         control weights, comma separated (default all 1)
    max_model_error network free-run nrmse above which the FRF law is
                    used (default 0.5)
    lags, hidden, epochs   network size and training, when trained here
                    (8, 64, 60)
    mode            network (default) or frf
    frf_solver      fast (default: cva_fastsolve.asd_drive_fast, all lines
                    at once) or scipy (cva_ramp.asd_drive, line by line;
                    practical only for small systems)
    cond            fast solver: drive directions weaker than cond x the
                    strongest are not used (default 1e-4)
    drive_weight    fast solver: penalty on drive power (default 1e-3;
                    0 fits the ASDs regardless of drive)
    frf_iters       fast solver: most iterations per solve (default 100)
    frf_update      1 (default) to solve the FRF law on the FRF Rattlesnake
                    passes with each new average: with "Update transfer
                    function during control" on, that is the FRF measured
                    at the running level, so the FRF follows the level as
                    it changes. 0 keeps the identification FRF throughout.
                    The model mismatch is reset at each new level while
                    the FRF is updated. Only the FRF law (mode = frf, or
                    the fallback) solves on it.
    blocking        1 to do the work inside control() (tests; default 0)
    dump            a file stem: each control step writes <stem>_NNN.npz with
                    the measured and target ASDs (physical level), the drive
                    ASDs applied and the next drive ASDs, for plotting
                    (examples/rc_plate/plot_law_dumps.py); default off
    log             a file the law writes its log to (default: print only)
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# parameters and the stream
# ---------------------------------------------------------------------------
DEFAULTS = dict(stream='', sysid_stream='', control_rows='', drive_rows='', model='',
                fs='', decimate='1', record='', sysid_record='64',
                cap='1.0', gain='0.7', iters='150', iters_corr='60',
                weights='', max_model_error='0.5', lags='8', hidden='64',
                epochs='60', mode='network', blocking='0', log='',
                frames='64', lr='0.02', lr_corr='0.01', seg='256',
                settle='192', update_epochs='30', frf_solver='fast',
                cond='1e-4', drive_weight='1e-3', frf_iters='100',
                frf_update='1', dump='')


def parse_parameters(text: str) -> dict:
    """Rattlesnake's extra-parameter text, 'key = value' per line (or
    separated by ';'), into a dict over DEFAULTS. Lines starting with #
    are skipped."""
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


def _ints(s):
    return [int(x) for x in str(s).replace(' ', '').split(',') if x != '']


class StreamReader:
    """The newest samples of Rattlesnake's time-data stream (netCDF4,
    read through h5py with file locking off, since Rattlesnake keeps the
    file open while it writes). Rattlesnake writes 'time_data' with shape
    (channels, samples), and 'time_data_1', 'time_data_2', ... for each
    new stream; the newest is read."""

    def __init__(self, path, control_rows, drive_rows, decimate: int = 1):
        self.path = str(path)
        self.c, self.d = list(control_rows), list(drive_rows)
        self.q = int(decimate)

    def _open(self):
        import h5py
        try:
            return h5py.File(self.path, 'r', locking=False)
        except TypeError:                                   # old h5py
            return h5py.File(self.path, 'r')

    @staticmethod
    def _newest(h):
        names = [k for k in h.keys() if k.startswith('time_data')]
        if not names:
            return None
        return max(names, key=lambda k: int(k.split('_')[-1])
                   if k.split('_')[-1].isdigit() else 0)

    def sample_rate(self):
        with self._open() as h:
            return float(np.ravel(h.attrs['sample_rate'])[0])

    def latest(self, n, tries: int = 5):
        """(u (n, n_drive), y (n, n_control)) of the newest n samples at
        the model rate, or None if the stream has fewer. Rattlesnake is
        writing the file while it is read, so a read that meets a half
        written state is tried again a few times."""
        if not Path(self.path).exists():
            return None                 # not streaming (yet) to this file
        for k in range(tries):
            try:
                return self._latest(n)
            except (OSError, KeyError, ValueError, RuntimeError):
                if k == tries - 1:
                    raise
                time.sleep(0.2 * (k + 1))

    def _latest(self, n):
        with self._open() as h:
            name = self._newest(h)
            if name is None:
                return None
            v = h[name]
            N = v.shape[1]
            m = n * self.q
            if N < m:
                return None
            u = np.asarray(v[self.d, N - m:N], float).T
            y = np.asarray(v[self.c, N - m:N], float).T
        if self.q > 1:
            from scipy.signal import decimate
            u = decimate(u, self.q, axis=0, ftype='fir', zero_phase=True)
            y = decimate(y, self.q, axis=0, ftype='fir', zero_phase=True)
        return u, y


# ---------------------------------------------------------------------------
# the control law
# ---------------------------------------------------------------------------
class HybridRandomControl:
    """Rattlesnake random control law (class form) through the FRF +
    network hybrid. See the module notes. The constructor and the methods
    have Rattlesnake's signatures; time_source and model_object are for
    tests and scripts (a StreamReader-like object and a NarxModel)."""

    def __init__(self, specification, warning_levels, abort_levels,
                 extra_parameters, transfer_function=None,
                 noise_response_cpsd=None, noise_reference_cpsd=None,
                 sysid_response_cpsd=None, sysid_reference_cpsd=None,
                 multiple_coherence=None, frames=None, total_frames=None,
                 last_response_cpsd=None, last_output_cpsd=None,
                 time_source=None, model_object=None):
        self.p = p = parse_parameters(extra_parameters)
        self.spec = np.asarray(specification)
        self.asd = np.maximum(np.real(np.einsum('fii->fi', self.spec)), 0)
        self.asd[~np.isfinite(self.asd)] = 0
        self.n_f, self.n_c = self.asd.shape
        self.w = (np.ones(self.n_c) if not p['weights']
                  else np.asarray([float(x) for x in p['weights'].split(',')]))
        self.mode = p['mode'].lower()
        self.blocking = p['blocking'] == '1'
        self.gain = float(p['gain'])
        self.cap = float(p['cap'])
        self.max_err = float(p['max_model_error'])
        self.q = int(p['decimate'])
        self._log_path = p['log']
        self.source = time_source
        self._own_source = time_source is None
        if self.source is None and (p['stream'] or p['sysid_stream']):
            self.source = StreamReader(p['stream'] or p['sysid_stream'],
                                       _ints(p['control_rows']),
                                       _ints(p['drive_rows']), self.q)
        fs = float(p['fs']) if p['fs'] else (
            self.source.sample_rate() if self.source is not None else None)
        if fs is None:
            raise ValueError('give fs, or a stream to read it from')
        self.fs_rs = fs                                   # Rattlesnake rate
        self.fs = fs / self.q                             # model rate
        self.df = fs / (2 * (self.n_f - 1))
        self.f = self.df * np.arange(self.n_f)
        self.band = self.asd.sum(1) > 0

        self.model = model_object
        if self.model is None and p['model']:
            self.model = _load_model(p['model'])
        self.u_rms = None                   # drive rms the net was trained on
        self.records = {}                   # level key -> (u, y)
        self.frf = (None if transfer_function is None
                    else np.asarray(transfer_function))
        self.out = None                     # last output (0 dB, RS lines)
        self.S_phys = None                  # last drive solved, model lines
        self.f_phys = None
        self.logm = np.zeros((self.n_f, self.n_c))   # relaxed log mismatch
        self.level_key = None
        self.test_level_db = None           # from Rattlesnake, if it says
        self.fallback = self.mode == 'frf'
        self.frf_update = p['frf_update'] == '1'
        self.history = []                   # one dict per control step
        self._lock = threading.Lock()
        self._busy = False
        self._fresh = 0
        self._total = None
        self._thread = None
        self.log(f'law ready: mode {self.mode}, {self.n_c} controls, '
                 f'{self.n_f} lines at {self.df:.4g} Hz, model rate '
                 f'{self.fs:.6g} Hz')
        if self.model is not None:
            self._set_trained_rms_from_model()

    # -- Rattlesnake calls ---------------------------------------------------
    def set_test_level_db(self, level_db):
        """Rattlesnake's current test level in dB (20 log10 of its
        amplitude scale), sent when control starts and on each level
        change."""
        self.test_level_db = None if level_db is None else float(level_db)
        self.log(f'test level from Rattlesnake: {self.test_level_db} dB')

    def system_id_update(self, transfer_function=None,
                         noise_response_cpsd=None, noise_reference_cpsd=None,
                         sysid_response_cpsd=None, sysid_reference_cpsd=None,
                         multiple_coherence=None, frames=None,
                         total_frames=None):
        """After system identification: keep the FRF, take the
        identification record from the stream, and train the hybrid on it
        if no trained model was given."""
        if transfer_function is not None:
            self.frf = np.asarray(transfer_function)
        self.out = None
        if self.mode == 'frf' or self.source is None:
            return
        n = int(float(self.p['sysid_record']) * self.fs)
        src = self.source
        if self.p['sysid_stream'] and self._own_source:
            src = StreamReader(self.p['sysid_stream'],
                               _ints(self.p['control_rows']),
                               _ints(self.p['drive_rows']), self.q)
        rec = src.latest(n)
        if rec is None and src is not self.source:
            rec = self.source.latest(n)
        if rec is None:
            self.log('identification: the stream has no record yet; the FRF '
                     'law runs until a model is trained')
            return
        self.records['sysid'] = rec
        self._run(self._train_sysid)

    def control(self, transfer_function=None, multiple_coherence=None,
                frames=None, total_frames=None, last_response_cpsd=None,
                last_output_cpsd=None):
        """Return the drive CPSD (n_f, n_drive, n_drive) at 0 dB. The first
        call gives the FRF solution. Later, once the response CPSD is a
        full average of frames taken since the last drive change, a step
        is started (on the worker thread unless blocking)."""
        if transfer_function is not None and self.frf is None:
            self.frf = np.asarray(transfer_function)
        if self.out is None:
            self.out = self._frf_solution()
        if last_response_cpsd is None:
            return self.out
        self._total = total_frames
        self._fresh += 1
        ready = (frames is None or total_frames is None
                 or (frames >= total_frames
                     and self._fresh >= total_frames))
        if ready and not self._busy:
            self._fresh = 0
            meas = (np.asarray(last_response_cpsd),
                    np.asarray(last_output_cpsd),
                    None if transfer_function is None
                    else np.array(transfer_function))
            self._run(self._step, meas)
        with self._lock:
            return self.out

    # -- worker --------------------------------------------------------------
    def _run(self, fn, *args):
        if self.blocking:
            self._busy = True
            try:
                fn(*args)
            finally:
                self._busy = False
            return
        if self._busy:
            return
        self._busy = True

        def job():
            try:
                fn(*args)
            except Exception as e:          # never take the controller down
                self.log(f'ERROR in the control law worker: {e!r}; the FRF '
                         'law is used from here')
                self.fallback = True
            finally:
                self._busy = False

        self._thread = threading.Thread(target=job, daemon=True)
        self._thread.start()

    def wait(self, timeout=None):
        """Wait for the worker (scripts and tests)."""
        if self._thread is not None:
            self._thread.join(timeout)

    def _train_sysid(self):
        if self.model is not None:
            return
        from cva_replicate import fit_levels
        u, y = self.records['sysid']
        t0 = time.time()
        self.log(f'identification: training the FRF + network model on '
                 f'{len(u) / self.fs:.0f} s of stream')
        self.model = fit_levels([(u, y)], self.fs, lags=int(self.p['lags']),
                                hidden=int(self.p['hidden']),
                                epochs=int(self.p['epochs']), steps=5,
                                tune_epochs=8)
        self.u_rms = float(u.std(0).max())
        self.log(f'identification: model trained in {time.time() - t0:.0f} s'
                 f', drive rms {np.round(u.std(0), 4)}')

    def _set_trained_rms_from_model(self):
        r = getattr(self.model, 'trained_u_rms', None)
        self.u_rms = None if r is None else float(r)

    # -- one control step ----------------------------------------------------
    def _level2(self, Suu_meas, rec):
        """True level squared: Rattlesnake's commanded level if it has
        sent one, otherwise the streamed drive power over the normalised
        measured drive CPSD's power."""
        est = None
        p_norm = np.real(np.einsum('fii->', Suu_meas)) * self.df
        if rec is not None and p_norm > 0:
            est = float((rec[0] ** 2).mean(0).sum() / p_norm)
        if self.test_level_db is not None:
            lv2 = 10 ** (self.test_level_db / 10)
            if est is not None and abs(10 * np.log10(est / lv2)) > 1.0:
                self.log(f'stream level {10 * np.log10(est):+.1f} dB, '
                         f'Rattlesnake level {self.test_level_db:+.1f} dB: '
                         'check drive_rows and the stream file')
            return lv2
        return 1.0 if est is None else est

    def _step(self, meas):
        from cva_replicate import free_run_record
        Syy_n, Suu_n, frf_now = meas
        rec = None
        if self.source is not None:
            sec = (float(self.p['record']) if self.p['record'] else
                   (self._total or 1) * 2 * (self.n_f - 1) / self.fs_rs)
            rec = self.source.latest(int(sec * self.fs))
        if rec is not None and _level_steady(rec[0]) is False:
            self.log('the stream record spans a level change; waiting for '
                     'a full average at the new level')
            self._fresh = 0
            return
        lv2 = self._level2(Suu_n, rec)
        lv_db = 10 * np.log10(lv2)
        # a new level: more than 1 dB from the level the network last
        # learned (the estimate itself scatters by a few tenths of a dB)
        H = {'level_db': lv_db}
        new_level = (self.level_key is None
                     or abs(lv_db - self.level_key) > 1.0)
        if new_level:
            self.level_key = round(lv_db, 1)
        key = self.level_key

        has_net = (self.mode == 'network' and self.model is not None
                   and getattr(self.model, 'net', None) is not None)
        # learning needs this level's time data; solving through the
        # network needs only the true level, which Rattlesnake can send
        use_net = has_net and rec is not None
        if has_net and rec is None and new_level:
            self.logm[:] = 0.0
            if self.test_level_db is None:
                self.log(f'level {lv_db:+.1f} dB: no stream data and no test '
                         'level from Rattlesnake; FRF law')
            else:
                self.log(f'level {lv_db:+.1f} dB: no stream data, so the '
                         'network is not updated at this level')
        if use_net and new_level:
            # warning: the network on this level's data before it learns it
            e0 = _nrmse(rec[1], free_run_record(self.model, *rec))
            self.records[key] = rec
            t0 = time.time()
            self._update()
            e1 = _nrmse(rec[1], free_run_record(self.model, *rec))
            H.update(model_error_before=e0, model_error_after=e1)
            self.log(f'level {lv_db:+.1f} dB: network error on the new data '
                     f'{np.round(100 * e0, 1)} % before learning it, '
                     f'{np.round(100 * e1, 1)} % after '
                     f'({time.time() - t0:.0f} s)')
            self.fallback = float(np.max(e1)) > self.max_err
            if self.fallback:
                self.log(f'level {lv_db:+.1f} dB: the network cannot fit this '
                         f'level (above {self.max_err:.0%}); FRF law at this '
                         'level')
            self.logm[:] = 0.0                # new level, new mismatch
        elif use_net:
            self.records[key] = rec
        net = (has_net and not self.fallback
               and (rec is not None or self.test_level_db is not None))
        if not net and self.frf_update and frf_now is not None:
            self._take_frf(frf_now)
            if new_level and not has_net:
                self.logm[:] = 0.0            # new level, new mismatch

        # measured (physical) and the model's prediction for the drive
        # actually applied
        P_meas = np.real(np.einsum('fii->fi', Syy_n)) * lv2
        Suu_phys = Suu_n * lv2
        if net:
            from cva_ramp import network_asd
            Pn, fn = network_asd(self.model, self.fs, Suu_phys, self.f,
                                 seg=int(self.p['seg']),
                                 settle=int(self.p['settle']))
            P_pred = np.stack([np.interp(self.f, fn, Pn[:, i])
                               for i in range(self.n_c)], 1)
        else:
            from cva_ramp import response_cpsd
            P_pred = np.real(np.einsum(
                'fii->fi', response_cpsd(self.frf, Suu_phys)))
        on = self.band[:, None] & (P_meas > 0) & (P_pred > 0)
        lm = np.zeros_like(self.logm)
        lm[on] = np.log10(P_pred[on] / P_meas[on])
        lm = np.clip(_smooth(lm, self.band), -1.0, 1.0)     # +/- 10 dB
        self.logm = (1 - self.gain) * self.logm + self.gain * lm
        goal = self.asd * lv2 * 10 ** self.logm             # physical
        db_err = _db_err(P_meas, self.asd * lv2, self.band)
        H.update(rms_db=db_err, net=net, mismatch_db=10 * np.sqrt(
            np.mean(lm[self.band] ** 2, 0)))
        self.log(f'level {lv_db:+.1f} dB: ASD error {np.round(db_err, 2)} '
                 f'dB rms; model mismatch {np.round(H["mismatch_db"], 2)} '
                 f'dB; solving with the {"network" if net else "FRF"}')

        t0 = time.time()
        if net:
            out = self._solve_net(goal, Suu_phys, new_level, lv2)
        else:
            out = self._asd_drive(goal, start=Suu_phys) / lv2
        out[~self.band] = 0
        H['drive_rms_0db'] = np.sqrt(np.real(np.einsum('fii->i', out))
                                     * self.df)
        H['seconds'] = time.time() - t0
        self.history.append(H)
        if self.p['dump']:
            try:
                np.savez(f"{self.p['dump']}_{len(self.history):03d}.npz",
                         f=self.f, band=self.band, level_db=lv_db,
                         time=time.time(), asd_measured=P_meas,
                         asd_target=self.asd * lv2,
                         drive_asd_applied=np.real(
                             np.einsum('fii->fi', Suu_phys)),
                         drive_asd_next=np.real(
                             np.einsum('fii->fi', out)) * lv2,
                         rms_db=db_err)
            except OSError as e:
                self.log(f'dump failed: {e!r}')
        with self._lock:
            self.out = out
            self._fresh = 0       # frames so far were taken on the old drive

    def _update(self):
        from cva_ramp import update_network
        recs = list(self.records.values())
        if self.u_rms is None and 'sysid' in self.records:
            self.u_rms = float(self.records['sysid'][0].std(0).max())
        update_network(self.model, recs, epochs=int(self.p['update_epochs']),
                       steps=5, tune_epochs=8)
        self.u_rms = max([self.u_rms or 0.0]
                         + [float(u.std(0).max()) for u, _ in recs])

    def _solve_net(self, goal, Suu_phys, first, lv2):
        from cva_ramp import interp_cpsd, network_asd_drive
        f, band = self.f, self.band

        def goal_fn(ff):
            g = np.stack([np.interp(ff, f, goal[:, i], left=0, right=0)
                          for i in range(self.n_c)], 1)
            inb = np.interp(ff, f, band.astype(float), left=0, right=0) > 0.999
            return np.where(inb[:, None], g, 0.0)

        p = self.p
        kw = dict(iters=int(p['iters'] if first else p['iters_corr']),
                  lr=float(p['lr'] if first else p['lr_corr']),
                  frames=int(p['frames']), seg=int(p['seg']),
                  settle=int(p['settle']))
        lim = None if self.u_rms is None else self.cap * self.u_rms
        S, fS, h = network_asd_drive(self.model, self.fs, goal_fn, Suu_phys,
                                     f, weights=self.w, u_rms_limit=lim,
                                     **kw)
        self.S_phys, self.f_phys = S, fS
        return interp_cpsd(S, fS, f) / lv2

    def _take_frf(self, frf):
        """Use the FRF Rattlesnake measured over the average just taken
        (its lines with no data, NaN or all zero, keep the FRF they had)."""
        if frf.shape != self.frf.shape:
            self.log(f'FRF of shape {frf.shape} passed, {self.frf.shape} '
                     'expected; FRF not updated')
            return
        ok = (np.all(np.isfinite(frf), axis=(1, 2))
              & np.any(np.abs(frf) > 0, axis=(1, 2)))
        b = self.band & ok
        if not b.any():
            return
        old = self.frf[b]
        change = (np.linalg.norm((frf[b] - old).ravel())
                  / (np.linalg.norm(old.ravel()) + 1e-30))
        frf_new = self.frf.copy()
        frf_new[ok] = frf[ok]
        self.frf = frf_new
        self.log(f'FRF updated from Rattlesnake: {100 * change:.1f} % change '
                 'on the controlled lines')

    def _frf_solution(self):
        """The FRF law's drive at 0 dB: the linear best fit of the ASDs,
        cross terms free (cva_ramp.asd_drive)."""
        if self.frf is None:
            raise ValueError('no FRF yet: run system identification first')
        out = self._asd_drive(self.asd)
        out[~self.band] = 0
        return out

    def _asd_drive(self, goal, start=None):
        """The linear ASD fit through the FRF, by the solver chosen."""
        if self.p['frf_solver'].lower() == 'scipy':
            from cva_ramp import asd_drive
            return asd_drive(self.frf, goal, weights=self.w, start=start)
        from cva_fastsolve import asd_drive_fast
        return asd_drive_fast(self.frf, goal, weights=self.w, start=start,
                              cond=float(self.p['cond']),
                              drive_weight=float(self.p['drive_weight']),
                              iters=int(self.p['frf_iters']))

    # -- log -----------------------------------------------------------------
    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] NN random: {msg}"
        print(line, flush=True)
        if self._log_path:
            with open(self._log_path, 'a') as fh:
                fh.write(line + '\n')


# ---------------------------------------------------------------------------
def _nrmse(y, p):
    return np.sqrt(((p - y) ** 2).mean(0)) / y.std(0)


def _level_steady(u, tol_db: float = 0.5):
    """False if the drive power of the record's two halves differs by
    more than tol_db (the record spans a level change)."""
    h = len(u) // 2
    a, b = (u[:h] ** 2).mean(0).sum(), (u[h:] ** 2).mean(0).sum()
    if a <= 0 or b <= 0:
        return None
    return abs(10 * np.log10(a / b)) <= tol_db


def _smooth(lm, band, k: int = 5):
    """Running mean over k lines within the band (each control)."""
    out = lm.copy()
    ker = np.ones(k) / k
    idx = np.flatnonzero(band)
    if len(idx) >= k:
        for i in range(lm.shape[1]):
            out[idx, i] = np.convolve(lm[idx, i], ker, mode='same')
    return out


def _db_err(P, T, band):
    m = band & (T > 0).all(1) & (P > 0).all(1)
    return np.sqrt(np.mean((10 * np.log10(P[m] / T[m])) ** 2, 0))


def _load_model(path):
    import torch
    return torch.load(str(path), weights_only=False)


def save_model(model, path, trained_u_rms=None):
    """Save a hybrid for the law's `model` parameter (torch.save), with the
    drive rms it was trained on (the law's drive cap)."""
    import torch
    if trained_u_rms is not None:
        model.trained_u_rms = float(trained_u_rms)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, str(path))


def train_from_stream(path, control_rows, drive_rows, seconds=None,
                      decimate: int = 1, lags: int = 8, hidden: int = 64,
                      epochs: int = 60, save_to=None):
    """Train a hybrid from a Rattlesnake stream file (for example a
    system identification streamed earlier), offline. Returns the model."""
    from cva_replicate import fit_levels
    rd = StreamReader(path, control_rows, drive_rows, decimate)
    fs = rd.sample_rate() / decimate
    with rd._open() as h:
        N = h[rd._newest(h)].shape[1] // decimate
    n = N if seconds is None else min(N, int(seconds * fs))
    u, y = rd.latest(n)
    m = fit_levels([(u, y)], fs, lags=lags, hidden=hidden, epochs=epochs,
                   steps=5, tune_epochs=8)
    m.trained_u_rms = float(u.std(0).max())
    if save_to:
        save_model(m, save_to)
    return m
