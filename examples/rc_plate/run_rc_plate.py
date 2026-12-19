"""Run Brandon Zwink's RC plate test in Rattlesnake: 12 drives, 48 controls, the BARC specification
(20-4000 Hz, 16384 Hz, 1 Hz lines), on a state-space plant that is linear or softens with level.

    python examples/rc_plate/run_rc_plate.py --plant soft8 --gui
    python examples/rc_plate/run_rc_plate.py --plant soft8 --params "frf_divergence_limit: 100"
    python examples/rc_plate/run_rc_plate.py --plant linear --schedule short --law control_laws/control_laws.py --function pseudoinverse_control

--plant     linear | noise | soft4 | soft4_noise | soft8 | soft8_noise   (default soft8_noise)
            softN: the modes soften N % at full level (2N % asymptote); _noise adds white response noise
--schedule  long:  -12 dB at 60 s, +3 dB every 120 s, 0 dB from 540 to 1020 s   (about 19 min with system ID)
            short: -12 dB at 60 s, +3 dB every 30 s,  0 dB from 180 to 270 s    (about 6 min)
--law, --function, --params   the control law file (relative to the repository), its class or function,
            and its parameter string (default: the fast optimal diagonal law, default parameters)
--gui       open the GUI with the profile written (Load Template, then run system ID and the profile)
            instead of running it headless

Writes examples/rc_plate/runs/<name>.xlsx with this machine's paths, and headless, <name>.nc4 (about
1 GB per 2 minutes of control). The plant logs its mode frequencies to models/<plant>_softening.csv.
Builds barc_response_spec.npz the first time (build_spec.py). Needs the Rattlesnake environment
(numpy, scipy, openpyxl, netCDF4, qtpy + PyQt for the GUI); run from anywhere.
"""
import argparse
import os
import queue
import resource
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'src'))
PLANTS = {'linear': 'rc_plate_state_space', 'noise': 'rc_plate_noise_state_space',
          'soft4': 'rc_plate_softening_state_space', 'soft4_noise': 'rc_plate_softening4_noise_state_space',
          'soft8': 'rc_plate_softening8_state_space', 'soft8_noise': 'rc_plate_softening8_noise_state_space'}
SCHEDULES = {'long': (120, 1020), 'short': (30, 270)}          # seconds per 3 dB step, stop streaming


def write_profile(a):
    import openpyxl
    if not (HERE / 'barc_response_spec.npz').exists():
        sys.path.insert(0, str(HERE))
        from build_spec import build
        print('building the specification...', build())
    name = a.name or f'{a.plant}_{a.schedule}_{Path(a.law).stem}'
    book = openpyxl.load_workbook(HERE / 'profile_template.xlsx')
    book['Hardware']['B2'] = str(HERE / 'models' / f'{PLANTS[a.plant]}.npz')
    rnd = book['Random']
    rnd['B13'], rnd['B14'], rnd['B15'] = str(REPO / a.law), a.function, a.params or None
    rnd['B34'] = str(HERE / 'barc_response_spec.npz')
    if a.controls != 48:                    # every (48 / n)th accelerometer, as in run_plate_ramp.py
        rnd['B34'] = str(cut_spec(a.controls))
        keep = list(range(0, 48, 48 // a.controls))[:a.controls]
        for col in range(2, 2 + 48):
            rnd.cell(16, col).value = 13 + keep[col - 2] if col - 2 < len(keep) else None
    step, stop = SCHEDULES[a.schedule]
    events = [(0, 'Random', 'Adjust Test Level', -12), (60, 'Random', 'Adjust Test Level', -12),
              (60, 'Random', 'Start Environment', None), (60, 'Global', 'Start Streaming', None)]
    events += [(60 + step * k, 'Random', 'Adjust Test Level', -12 + 3 * k) for k in range(1, 5)]
    events += [(stop, 'Global', 'Stop Streaming', None), (stop + 4, 'Global', 'Stop Hardware', None)]
    prof = book['Test Profile']
    prof.delete_rows(2, prof.max_row)
    for row in events:
        prof.append(list(row))
    (HERE / 'runs').mkdir(exist_ok=True)
    xlsx = HERE / 'runs' / f'{name}.xlsx'
    book.save(xlsx)
    print('profile', xlsx)
    return xlsx, HERE / 'runs' / f'{name}.nc4', stop + 4


def cut_spec(n):
    """The BARC specification at every (48 / n)th control accelerometer, written beside the full one."""
    import numpy as np
    out = HERE / f'barc_response_spec_{n}.npz'
    if not out.exists():
        s = dict(np.load(HERE / 'barc_response_spec.npz'))
        k = np.arange(0, 48, 48 // n)[:n]
        s['cpsd'] = s['cpsd'][:, k][:, :, k]
        s['held'], s['coordinate'] = s['held'][np.ix_(k, k)], s['coordinate'][np.ix_(k, k)]
        s['dof'] = s['dof'][k]
        for w in ('warning_lower', 'warning_upper', 'abort_lower', 'abort_upper'):
            s[w] = s[w][:, k]
        np.savez(out, **s)
    return out


def run_headless(xlsx, nc4, wait):
    """The Run tab's sequence without the GUI (after Brandon Zwink's studies/rc_plate/run_headless.py)."""
    import openpyxl
    from rattlesnake.engine import RattlesnakeController
    from rattlesnake.load_utilities import load_metadata_from_workbook
    from rattlesnake.process.streaming import StreamType, StreamMetadata
    from rattlesnake.environment.random_vibration_sys_id_environment import RandomVibrationInstructions

    hardware, environments, events = load_metadata_from_workbook(openpyxl.load_workbook(xlsx))
    env = environments[0]
    level = 0.0
    for ev in events:                       # what the Run tab does to the workbook's events at launch
        name = getattr(ev.command, 'name', '')
        if name == 'ADJUST_TEST_LEVEL':
            ev.data = level = float(ev.data)
        elif name == 'START_ENVIRONMENT':
            ev.data = RandomVibrationInstructions(ev.environment_name, level)
    nc4.unlink(missing_ok=True)
    rat = RattlesnakeController(threaded=False, timeout=600)
    stop = threading.Event()

    def drain(q):                           # nothing else empties the GUI queue headless; it fills memory
        while not stop.is_set():
            try:
                q.get(timeout=0.25)
            except queue.Empty:
                pass
    threading.Thread(target=drain, args=(rat.queue_container.gui_update_queue,), daemon=True).start()
    try:
        rat.initialize_hardware(hardware)
        rat.initialize_environments(environments)
        rat.initialize_system_id(env.sysid_metadata, env.environment_name)
        print('system ID (real time, about 2 min)...', flush=True)
        rat.run_system_id(env.sysid_metadata, env.environment_name)
        stream = StreamMetadata(StreamType.PROFILE_INSTRUCTION, str(nc4))
        rat.set_stream_metadata(stream)
        rat.start_acquisition(stream)
        rat.clear_blocking()
        rat.start_profile(events)
        t0 = time.time()
        while time.time() - t0 < wait + 15:
            time.sleep(30)
            print(f'  {time.time() - t0:5.0f} s of {wait} s', flush=True)
    except Exception:
        traceback.print_exc()
    finally:
        stop.set()
        rat.shutdown()
        print('stream', nc4)


def run_gui():
    from qtpy import QtCore, QtWidgets
    from rattlesnake.engine import RattlesnakeController
    from rattlesnake.user_interface.user_interface import build_rattlesnake_app
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    if hasattr(app.styleHints(), 'setColorScheme'):        # readable on a Mac in Dark mode
        app.styleHints().setColorScheme(QtCore.Qt.ColorScheme.Light)
    app.setStyle('Fusion')
    from qtpy import QtGui                 # Rattlesnake disables the run-tab lists while a test runs;
    pal = app.palette()                     # Fusion's pale disabled text is unreadable there
    for role in (QtGui.QPalette.Text, QtGui.QPalette.WindowText, QtGui.QPalette.ButtonText):
        pal.setColor(QtGui.QPalette.Disabled, role, QtGui.QColor(70, 70, 70))
    app.setPalette(pal)
    with build_rattlesnake_app(RattlesnakeController()) as (_, ui, app):
        ui.show()
        app.exec_()


if __name__ == '__main__':                  # required: macOS starts Rattlesnake's processes by 'spawn'
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--plant', choices=PLANTS, default='soft8_noise')
    p.add_argument('--schedule', choices=SCHEDULES, default='long')
    p.add_argument('--law', default='control_laws/optimal_diagonal_control_fast.py')
    p.add_argument('--function', default='optimal_diagonal_control_fast')
    p.add_argument('--params', default='')
    p.add_argument('--name', default='')
    p.add_argument('--controls', type=int, default=48, help='48, or 24 for every 2nd accelerometer')
    p.add_argument('--gui', action='store_true')
    a = p.parse_args()
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))   # many multiprocessing queues
    xlsx, nc4, wait = write_profile(a)
    os.chdir(HERE / 'runs')                 # Rattlesnake.log lands here
    if a.gui:
        print('In the GUI: Load Template ->', xlsx.name, '; stream to', nc4.name)
        run_gui()
    else:
        run_headless(xlsx, nc4, wait)
