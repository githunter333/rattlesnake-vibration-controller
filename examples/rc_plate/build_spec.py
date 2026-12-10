"""Rebuild barc_response_spec.npz, the RC plate study's random specification, from the BARC mode shapes.

The specification is the response of the BARC (the field article) to twelve uncorrelated forces, flat at
0.001 lbf^2/Hz over 20-4000 Hz, at its 48 accelerometers, in g^2/Hz on 1 Hz lines from 0 to 4096 Hz, with
warning and abort limits at +-3 and +-6 dB on each ASD. Brandon Zwink built it in Visual Dynamics
(rattlesnake-band-average, studies/rc_plate/make_barc_vdyn.py); this reproduces his file from the two
small shape files in models/ with numpy alone, to 1e-15 relative (checked 2026-12-10), so the 157 MB file
need not be stored.

    python build_spec.py            # writes barc_response_spec.npz next to this file
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'barc_response_spec.npz'
LBF, G = 4.4482216152605, 9.80665          # N per lbf, m/s^2 per g
WARNING_DB, ABORT_DB = 3.0, 6.0


def build(out=OUT):
    resp = np.load(HERE / 'models' / 'barc_response_shapes.npy')
    force = np.load(HERE / 'models' / 'barc_force_shapes.npy')
    f = np.arange(0.0, 4096.5, 1.0)
    w, wn, zeta = 2 * np.pi * f, 2 * np.pi * resp['frequency'], resp['damping']
    level = np.where((f >= 20) & (f <= 4000), 0.001 * LBF ** 2, 0.0)          # N^2/Hz on each drive
    den = wn ** 2 - w[:, None] ** 2 + 2j * zeta * wn * w[:, None]
    den[den == 0] = np.inf                                                     # rigid modes at 0 Hz, line 0
    modal = -w[:, None] ** 2 / den                                             # acceleration per modal force
    H = np.einsum('mr,fm,md->frd', resp['shape_matrix'], modal, force['shape_matrix']) / G   # g/N
    cpsd = np.einsum('frd,f,fsd->frs', H, level, H.conj())
    asd = np.real(np.einsum('fii->fi', cpsd))
    coord = resp['coordinate'][0]
    names = np.array([f"{c['node']}{'XYZ'[abs(int(c['direction'])) - 1]}{'+' if c['direction'] > 0 else '-'}"
                      for c in coord])
    pairs = np.empty((48, 48, 2), dtype=coord.dtype)
    pairs[:, :, 0], pairs[:, :, 1] = coord[:, None], coord[None, :]
    np.savez(out, f=f, cpsd=cpsd, dof=names, held=np.ones((48, 48), bool), coordinate=pairs,
             **{f'{kind}_{side}': asd * 10 ** (sign * db / 10)
                for kind, db in (('warning', WARNING_DB), ('abort', ABORT_DB))
                for side, sign in (('lower', -1), ('upper', 1))})
    return out


if __name__ == '__main__':
    print('wrote', build())
