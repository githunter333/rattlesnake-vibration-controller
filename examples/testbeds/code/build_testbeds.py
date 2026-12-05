#!/usr/bin/env python3
"""
build_testbeds.py -- SDynPy test beds beyond the 6x12 rig (2026-11-07).

    10x14 linear       the 18-node frame as frame_plant.py has it (linear part of
                       sdynpy_frame6x12_system_nonlinear.npz: 4x nominal damping),
                       layout '10x14' of frame_plant.py
    10x14 nonlinear    same, plus the bounded-softening kernel of the 6x12
                       nonlinear article, re-sized for the 10x14 drives
    12x24 linear       NEW 24-node frame, 4 rows x 6, CROSSED braces, 4x damping
    12x24 nonlinear    same, plus bounded softening sized for it

Run (the sdynpy conda env has numpy/scipy/netCDF4/openpyxl):
    /opt/anaconda3/envs/sdynpy/bin/python build_testbeds.py --validate
    /opt/anaconda3/envs/sdynpy/bin/python build_testbeds.py
    ... --ref-run <spec.nc4> --bed 10x14   re-size the softening on a REAL
                                           0 dB control drive instead of the
                                           synthesized one (see testbed_lib)

--validate rebuilds the stored 6x12 nonlinear article from run 40's drive and
checks every field matches, then reports the synthesized-drive error on that
same rig.  Nothing is written by --validate.
"""
import argparse
import os

import netCDF4
import numpy as np

import testbed_lib as T

SIX_CASE = os.path.join(T.SIX, 'results', 'case')
LINEAR_18 = os.path.join(SIX_CASE, 'sdynpy_frame6x12_system.npz')     # nominal damping (validate only)
# The 10x14 work (README, frame_plant.py / tests/data/frame18_model.npz) uses the
# linear part of the OLD cubic file: same M and K, every modal zeta 4x nominal
# (0.028-0.0475).  The 10x14 test bed keeps that, and the 12x24 frame is given
# the same 4x damping (zeta_target 0.04) so the two larger beds are one family.
LINEAR_18_4XZ = os.path.join(SIX_CASE, 'sdynpy_frame6x12_system_nonlinear.npz')
SYSTEM_KEYS = ('mass', 'stiffness', 'damping', 'transformation', 'coordinate', 'enforce_symmetry')
RUN40 = os.path.join(T.SIX, 'results', 'runs', 'run40_matchtrace_refresh005_spec.nc4')
# Paths written INTO profiles: Rattlesnake runs on this Mac at this path.
PROFILE_ROOT = os.path.expanduser('~/Code/python/rattlesnake-vibration-controller')

F = np.arange(0, 2049) * 1.0          # 4096 S/s, 4096-sample frames: 1 Hz lines

BEDS = {
    '10x14': dict(
        folder='tendrive14resp', stem='frame10x14', env='Frame 10x14 Random',
        model='frame18',
        # frame_plant.py LAYOUTS['10x14'] and channel_table_frame10x14.csv
        drives=[(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2), (4, 2), (5, 2), (6, 1), (6, 2)],
        controls=[(n, d) for n in range(7, 13) for d in (1, 2)] + [(13, 1), (14, 1)],
        responses=[(15, 1), (16, 1), (17, 1), (18, 1)]),
    '12x24': dict(
        folder='twelvedrive24resp', stem='frame12x24', env='Frame 12x24 Random',
        model='frame24',
        drives=[(n, d) for n in range(1, 7) for d in (1, 2)],          # row A, x and y
        controls=[(n, d) for n in range(7, 19) for d in (1, 2)],       # rows B and C
        responses=[(n, d) for n in range(19, 25) for d in (1, 2)]),    # row D, monitor only
}


def load_run_drive(path):
    ds = netCDF4.Dataset(path)
    g = next(ds[n] for n in ds.groups if 'drive_cpsd_real' in ds[n].variables)
    D = np.array(g['drive_cpsd_real'][:]) + 1j * np.array(g['drive_cpsd_imag'][:])
    f = np.array(g['specification_frequency_lines'][:], float)
    S = np.array(g['specification_cpsd_matrix_real'][:]) + 1j * np.array(g['specification_cpsd_matrix_imag'][:])
    ds.close()
    return f, D, S


def validate():
    print('== VALIDATE 1: rebuild the stored 6x12 bounded-softening article from run 40')
    lin = dict(np.load(LINEAR_18, allow_pickle=True))
    ref = np.load(os.path.join(SIX_CASE, 'sdynpy_frame6x12_system_nonlinear_boundedsoften.npz'),
                  allow_pickle=True)
    f, D, S = load_run_drive(RUN40)
    out, _ = T.design_bounded_softening(lin, ref['nl_drive_dof_indices'], D, f)
    bad = []
    for k in ref.files:
        a, b = np.asarray(ref[k]), np.asarray(out[k])
        same = (a.shape == b.shape) and (np.array_equal(a, b) if a.dtype.kind in 'biuV'
                                         else np.allclose(a, b, rtol=1e-9, atol=0, equal_nan=True))
        if not same:
            bad.append(k)
    print('  every field matches' if not bad else f'  MISMATCH in {bad}')
    print('\n== VALIDATE 2: synthesized drive vs run 40 on the same rig (6 x drives, 8 controls)')
    drives = [T.dof(n, 1) for n in range(1, 7)]
    controls = [T.dof(n, 1) for n in range(7, 15)]
    Ds = T.synth_control_drive(lin, f, S, drives, controls)
    outs, _ = T.design_bounded_softening(lin, drives, Ds, f, log=lambda *a: None)
    m = out['nl_soft_mask']
    r = outs['nl_soft_qts'][m] / out['nl_soft_qts'][m]
    print(f'  drive level {float(outs["nl_reference_drive_level_vrms"]):.2f} vs run 40 '
          f'{float(out["nl_reference_drive_level_vrms"]):.2f} V rms')
    print(f'  qt(synth)/qt(run 40) on softened modes: median {np.median(r):.3f}, '
          f'range [{r.min():.3f}, {r.max():.3f}]')
    return not bad


def build(name, ref_run=None, target_shift=T.TARGET_SHIFT):
    """Default (1 %) writes everything.  Any other target writes ONLY the
    nonlinear .npz and nonlinear profile, suffixed _<n>pct, and leaves the
    linear files, spec, channel table and 1 % versions untouched."""
    b = BEDS[name]
    case = os.path.join(T.REPO, 'examples', b['folder'], 'results', 'case')
    os.makedirs(case, exist_ok=True)
    stem = b['stem']
    lin_path = os.path.join(case, f'sdynpy_{stem}_system.npz')
    default = abs(target_shift - T.TARGET_SHIFT) < 1e-12
    sfx = '' if default else f'_{100 * target_shift:g}pct'
    nl_path = os.path.join(case, f'sdynpy_{stem}_system_nonlinear_boundedsoften{sfx}.npz')
    spec_path = os.path.join(case, f'flat_spec_{stem}.mat')
    print(f'\n== {name}  target {100 * target_shift:g}% at 0 dB  ->  {case}')

    if b['model'] == 'frame18':
        src = np.load(LINEAR_18_4XZ, allow_pickle=True)
        lin = {k: src[k] for k in SYSTEM_KEYS}
        if default:
            np.savez(lin_path, **lin)
        print('  linear model: 18-node frame, linear part of sdynpy_frame6x12_system_nonlinear.npz '
              '(= frame_plant.py frame18_model, 4x nominal damping)')
    else:
        lin = T.frame_model(4, 6, crossed=True, zeta_target=0.04)
        fn = lin['fn_hz'][3:]
        lin = {k: v for k, v in lin.items() if k != 'fn_hz'}
        if default:
            np.savez(lin_path, **lin)
        print(f'  linear model: NEW 24-node frame (4x6, crossed braces), 48 DOFs, '
              f'{len(fn)} flexible modes {fn.min():.1f}-{fn.max():.1f} Hz')

    drives = [T.dof(*x) for x in b['drives']]
    controls = [T.dof(*x) for x in b['controls']]
    c = T.conditioning(lin, drives, controls)
    print(f'  {len(drives)} drives x {len(controls)} controls: rank {c["rank"]}, '
          f'sigma_min/sigma_max 100-1000 Hz median {c["median"]:.2e}, p10 {c["p10"]:.2e}, '
          f'min {c["min"]:.2e}')

    S = T.flat_spec(F, len(controls))
    if ref_run:
        f, D, _ = load_run_drive(ref_run)
        print(f'  softening sized on the MEASURED drive in {ref_run}')
    else:
        f, D = F, T.synth_control_drive(lin, F, S, drives, controls)
        print('  softening sized on a SYNTHESIZED 0 dB match-trace pinv drive (rcond 1e-2)')
    nl, rep = T.design_bounded_softening(lin, drives, D, f, target_shift=target_shift)
    nl['nl_reference_drive_source'] = np.array(ref_run or 'synthesized match-trace pinv, rcond 1e-2')
    np.savez(nl_path, **nl)

    if default:
        T.write_flat_spec(spec_path, len(controls))
    channels = T.channel_list(b['controls'], b['responses'], b['drives'])
    ct_path = os.path.join(T.REPO, 'examples', b['folder'], f'channel_table_{stem}.csv')
    if default:
        print(f'  channel table {os.path.basename(ct_path)}: {T.write_channel_csv(ct_path, channels, len(controls))}')
    rel = os.path.relpath(case, T.REPO)
    sysid_vrms = 10 ** (rep['sysid_backoff_db'] / 20.0)
    T.write_profiles(os.path.join(case, f'sdynpy_{stem}_profile.xlsx') if default else None,
                     os.path.join(case, f'sdynpy_{stem}_profile_nonlinear{sfx}.xlsx'),
                     b['env'], channels, len(controls),
                     os.path.join(PROFILE_ROOT, rel, os.path.basename(lin_path)),
                     os.path.join(PROFILE_ROOT, rel, os.path.basename(nl_path)),
                     os.path.join(PROFILE_ROOT, rel, os.path.basename(spec_path)),
                     sysid_vrms)
    if default:
        print(f'  wrote {os.path.basename(lin_path)}, {os.path.basename(nl_path)}, '
              f'{os.path.basename(spec_path)}, linear + nonlinear profiles '
              f'(system ID level {sysid_vrms:.3f} V rms in both)')
    else:
        print(f'  wrote {os.path.basename(nl_path)} and sdynpy_{stem}_profile_nonlinear{sfx}.xlsx '
              f'(system ID level {sysid_vrms:.3f} V rms); linear files untouched')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--bed', choices=sorted(BEDS), action='append')
    ap.add_argument('--ref-run')
    ap.add_argument('--target-shift', type=float, default=T.TARGET_SHIFT,
                    help='frequency shift at 0 dB, fraction (default 0.01); non-default writes _<n>pct files')
    a = ap.parse_args()
    if a.validate:
        raise SystemExit(0 if validate() else 1)
    for name in a.bed or sorted(BEDS):
        build(name, a.ref_run, a.target_shift)
