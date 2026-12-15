"""The law reads Rattlesnake's stream while Rattlesnake writes it.

A writer process appends frames to a netCDF4 file the way
components/streaming.py does (an unlimited 'time_samples' dimension,
'time_data' channels x samples, sync() after writes) while this process
reads it through StreamReader. The reader must always get whole, correct
frames, and the newest data must show up within a fraction of a second.
"""
import multiprocessing as mp
import time

import numpy as np
import pytest

from cva_rattlesnake import StreamReader

N_CH = 6
SPW = 256           # samples per write
WRITES = 120
FS = 1024.0


def _frame(k):
    # sample j of channel c holds c * 1e6 + global sample index
    j = np.arange(k * SPW, (k + 1) * SPW)
    return np.arange(N_CH)[:, None] * 1e6 + j[None, :]


def _writer(path, ready, done):
    import netCDF4 as nc
    h = nc.Dataset(path, 'w', format='NETCDF4', clobber=True)
    h.createDimension('response_channels', N_CH)
    h.createDimension('time_samples', None)
    h.sample_rate = FS
    h.createVariable('time_data', 'f8', ('response_channels', 'time_samples'))
    h.sync()
    ready.set()
    for k in range(WRITES):
        n = h.dimensions['time_samples'].size
        h.variables['time_data'][:, slice(n, None)] = _frame(k)
        h.sync()
        time.sleep(0.01)
    h.close()
    done.set()


def test_reader_gets_whole_frames_while_the_file_is_written(tmp_path):
    pytest.importorskip('netCDF4')
    path = str(tmp_path / 'stream.nc')
    ctx = mp.get_context('spawn')
    ready, done = ctx.Event(), ctx.Event()
    w = ctx.Process(target=_writer, args=(path, ready, done))
    w.start()
    try:
        assert ready.wait(30)
        rd = StreamReader(path, [0, 1, 2, 3], [4, 5])
        assert rd.sample_rate() == FS
        reads, last_end = 0, -1
        while not done.is_set():
            r = rd.latest(SPW)
            if r is None:
                continue
            u, y = r
            idx = y[:, 0]                       # channel 0 = sample index
            assert np.all(np.diff(idx) == 1)    # contiguous, no holes
            for c in range(4):
                assert np.allclose(y[:, c] - idx, c * 1e6)
            for c, row in enumerate([4, 5]):
                assert np.allclose(u[:, c] - idx, row * 1e6)
            assert idx[-1] >= last_end           # never goes back
            last_end = idx[-1]
            reads += 1
        assert reads > 10
    finally:
        w.join(30)
    u, y = StreamReader(path, [0], [1]).latest(SPW)
    assert y[-1, 0] == WRITES * SPW - 1


def test_streaming_process_flushes_while_writing(tmp_path):
    """Rattlesnake's own StreamingProcess (needs Rattlesnake's packages):
    the file is readable, with the newest frame, while it is still open."""
    import sys
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[3])
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from components import streaming
    except ImportError as e:             # Rattlesnake's GUI packages
        pytest.skip(f'Rattlesnake components not importable: {e}')
    import netCDF4 as nc
    sp = object.__new__(streaming.StreamingProcess)   # no queues needed
    sp.sync_interval = 0.0
    sp.stream_variable, sp.stream_dimension = 'time_data', 'time_samples'
    sp.last_sync = 0.0
    path = str(tmp_path / 's.nc')
    sp.netcdf_handle = h = nc.Dataset(path, 'w', format='NETCDF4')
    h.createDimension('response_channels', N_CH)
    h.createDimension('time_samples', None)
    h.sample_rate = FS
    h.createVariable('time_data', 'f8', ('response_channels', 'time_samples'))
    h.sync()
    for k in range(4):
        sp.write_data(_frame(k))
    u, y = StreamReader(path, [0], [1]).latest(SPW)
    assert y[-1, 0] == 4 * SPW - 1
    h.close()
