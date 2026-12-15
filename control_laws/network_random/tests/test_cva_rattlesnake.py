"""Rattlesnake random control law through the FRF + network (cva_rattlesnake)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cva_rattlesnake import StreamReader, parse_parameters

ROOT = Path(__file__).resolve().parents[1]
FS = 64.0
SPF = 256


def test_parse_parameters_defaults_and_overrides():
    p = parse_parameters('stream = /tmp/a.nc\n# note\ncap=0.9; mode = frf')
    assert p['stream'] == '/tmp/a.nc'
    assert p['cap'] == '0.9' and p['mode'] == 'frf'
    assert p['gain'] == '0.7'
    with pytest.raises(ValueError):
        parse_parameters('nonsense = 1')


def _stream(path, data):
    import h5py
    with h5py.File(path, 'w') as h:
        h.attrs['sample_rate'] = FS
        h.create_dataset('time_data', data=np.zeros((data.shape[0], 10)))
        h.create_dataset('time_data_1', data=data)


def test_stream_reader_takes_the_newest_stream_and_rows(tmp_path):
    x = np.arange(6 * 100, dtype=float).reshape(6, 100)
    p = tmp_path / 's.nc'
    _stream(p, x)
    rd = StreamReader(p, [0, 1, 2, 3], [4, 5])
    assert rd.sample_rate() == FS
    u, y = rd.latest(20)
    assert u.shape == (20, 2) and y.shape == (20, 4)
    assert np.allclose(u[:, 0], x[4, -20:]) and np.allclose(y[:, 3], x[3, -20:])
    assert rd.latest(200) is None


def _cpsd(x, y=None):
    y = x if y is None else y
    n = (len(x) // SPF) * SPF
    w = np.hanning(SPF)
    X = np.fft.rfft(x[:n].reshape(-1, SPF, x.shape[1]) * w[:, None], axis=1)
    Y = np.fft.rfft(y[:n].reshape(-1, SPF, y.shape[1]) * w[:, None], axis=1)
    S = np.einsum('kfi,kfj->fij', X, Y.conj()) / X.shape[0]
    return S * 2.0 / (FS * (w ** 2).sum())


@pytest.fixture(scope='module')
def law_cls():
    spec = importlib.util.spec_from_file_location(
        'rattlesnake_nn_random', ROOT / 'rattlesnake_nn_random.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.NetworkRandomControl


def test_frf_law_in_a_rattlesnake_loop_finds_the_level_and_converges(
        tmp_path, law_cls):
    """Load the law as Rattlesnake does, run its FRF mode (the fallback) on
    a linear chain at -6 dB: it reads the true level from the stream and
    its corrected drive meets the ASDs."""
    from cva_ramp import interp_cpsd, realize
    from cva_sim import MimoChain
    s = MimoChain(fs=FS)
    rng = np.random.default_rng(0)
    u = rng.standard_normal((64 * SPF, 2)) * 0.3
    y = s.run(u)[:, [0, 3]]
    frf = np.einsum('fij,fjk->fik', _cpsd(y, u), np.linalg.inv(_cpsd(u)))
    f = np.fft.rfftfreq(SPF, 1 / FS)
    asd = np.zeros((len(f), 2))
    inb = (f >= 2) & (f <= 16)
    asd[inb] = 1e-3
    spec = np.zeros((len(f), 2, 2), complex)
    spec[:, [0, 1], [0, 1]] = asd
    p = tmp_path / 's.nc'
    params = f'stream = {p}\ncontrol_rows = 0,1\ndrive_rows = 2,3\n' \
             'mode = frf\nblocking = 1\nfs = 64'
    law = law_cls(spec, None, None, params, None, None, None, None, None,
                  None, None, None, None, None)
    law.system_id_update(frf)
    out = law.control(frf, None, 16, 16, None, None)
    assert out.shape == (len(f), 2, 2)
    assert np.allclose(out, out.conj().transpose(0, 2, 1))
    lv2 = 10 ** (-6 / 10)
    errs = []
    for k in range(3):
        n = 18 * SPF
        fn = np.fft.rfftfreq(n, 1 / FS)
        ud = realize(interp_cpsd(out * lv2, f, fn), FS, n, seed=k)
        yd = s.run(ud)[:, [0, 3]]
        ud, yd = ud[2 * SPF:], yd[2 * SPF:]
        _stream(p, np.vstack([yd.T, ud.T]))
        Syy, Suu = _cpsd(yd) / lv2, _cpsd(ud) / lv2
        P = np.real(np.einsum('fii->fi', Syy))
        errs.append(np.sqrt(np.mean((10 * np.log10(P[inb] / asd[inb])) ** 2)))
        for _ in range(16):
            out = law.control(frf, None, 16, 16, Syy, Suu)
    h = law.history[-1]
    assert abs(h['level_db'] + 6) < 0.5
    assert not h['net']
    assert errs[-1] < 1.6          # ~1.1 dB is the scatter of 16 averages


def test_level_from_rattlesnake_wins_over_the_stream_estimate(law_cls):
    """In this fork Rattlesnake sends the test level (set_test_level_db);
    the law uses it, and logs when the stream disagrees."""
    f = np.fft.rfftfreq(SPF, 1 / FS)
    spec = np.zeros((len(f), 2, 2), complex)
    spec[(f >= 2) & (f <= 16), 0, 0] = 1e-3
    spec[(f >= 2) & (f <= 16), 1, 1] = 1e-3
    law = law_cls(spec, None, None, 'mode = frf\nfs = 64', None, None, None,
                  None, None, None, None, None, None, None)
    Suu = np.zeros((len(f), 2, 2), complex)
    Suu[:, 0, 0] = Suu[:, 1, 1] = 1.0
    p_norm = 2 * len(f) * law.df
    rec = (np.full((100, 2), np.sqrt(p_norm / 2 * 10 ** (-6 / 10))), None)
    assert abs(10 * np.log10(law._level2(Suu, rec)) + 6) < 1e-9
    msgs = []
    law.log = msgs.append
    law.set_test_level_db(-12.0)
    assert abs(10 * np.log10(law._level2(Suu, rec)) + 12) < 1e-9
    assert any('check drive_rows' in m for m in msgs)


def test_missing_stream_file_reads_as_no_data(tmp_path):
    assert StreamReader(tmp_path / 'none.nc', [0], [1]).latest(10) is None


def test_identification_read_from_sysid_stream(tmp_path, law_cls):
    """sysid_stream (Rattlesnake's X_tf file) feeds identification while
    stream names the control file, which need not exist yet."""
    x = np.random.default_rng(1).standard_normal((4, 64 * 70))
    _stream(tmp_path / 'id_tf.nc', x)
    f = np.fft.rfftfreq(SPF, 1 / FS)
    spec = np.zeros((len(f), 2, 2), complex)
    spec[(f >= 2) & (f <= 16), 0, 0] = 1e-3
    params = (f"stream = {tmp_path / 'run.nc'}\n"
              f"sysid_stream = {tmp_path / 'id_tf.nc'}\n"
              'control_rows = 0,1\ndrive_rows = 2,3\nfs = 64\nblocking = 1')
    law = law_cls(spec, None, None, params, None, None, None, None, None,
                  None, None, None, None, None)
    law._train_sysid = lambda: None          # training itself tested above
    law.system_id_update(np.zeros((len(f), 2, 2)))
    u, y = law.records['sysid']
    assert u.shape == (64 * 64, 2)
    assert np.allclose(u[:, 1], x[3, -64 * 64:])
