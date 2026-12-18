# Network random control law

A random-vibration control law that solves the drive through an FRF + neural
network model of the test article, and keeps teaching the network as the
test level ramps up. It comes from cvapy (githunter333/cvapy, PR 6:
`cva_rattlesnake.py`, with the model code from `cva_ramp.py`,
`cva_replicate.py`, `cva_nn.py`, `cva_inverse.py`). Copies of those modules sit
in this folder so the law runs from the Rattlesnake repo alone.

## Use in Rattlesnake

1. Install the extra packages into Rattlesnake's Python:
   `pip install -r control_laws/network_random/requirements.txt`
2. Turn on streaming. The law reads time data from Rattlesnake's netCDF
   stream files:
   - identification: tick "stream" on the system identification tab with a
     file name X; Rattlesnake writes the identification run to `X_tf.nc4`
     (and the noise run to `X_noise.nc4`). Give `X_tf.nc4` as `sysid_stream`.
   - control: the global streaming file, given as `stream`. The law learns
     from it at each new level. Without it the law still runs, solving
     through the network at the level Rattlesnake reports, but the network
     is not updated as the level rises.
3. In the random environment's definition:
   - Control Python Script: `control_laws/network_random/rattlesnake_nn_random.py`
   - Control Python Function: `NetworkRandomControl`, type **Class**
   - Leave "update transfer function during control" off: the law corrects by
     its own model mismatch.
   - Extra parameters, one `key = value` per line, for example

         stream = /Users/me/tests/run1_stream.nc4
         sysid_stream = /Users/me/tests/run1_sysid_tf.nc4
         fs = 2048
         control_rows = 0,1,2,3
         drive_rows = 4,5
         decimate = 4
         log = /Users/me/tests/run1_nn_law.log

     Give `fs` (the acquisition sample rate) when the control stream file
     does not exist yet as the law is loaded.
     `control_rows` and `drive_rows` are the rows of the control and drive
     feedback channels in the stream (the channel table order, 0-based).
     All parameters are listed at the top of `cva_rattlesnake.py`;
     `mode = frf` runs the FRF-only version for comparison.

   **The fast FRF law alone** (the random law chosen for 12 x 24 plants) needs
   no stream and no torch, only numpy and scipy:

         mode = frf
         fs = 16384
         log = /Users/me/tests/run1_frf_law.log

   Turn on *Update transfer function during control*: the law then solves on
   the FRF Rattlesnake measures over each new average (`frf_update = 1`, the
   default), so the FRF follows the plant as the level changes, and the
   model mismatch is reset at each new level. Only the controlled lines (those
   with a specification) are solved; every other line gets a zero drive.

At system identification the law takes the identification record from the
stream and trains the network on a worker thread (Rattlesnake keeps running on
the FRF law meanwhile). During control each new level's record updates the
network, the network's error on the new level is logged as a warning, and the
law falls back to the FRF law at any level the network cannot fit.

## What is different from the cvapy copy

- **Test level from Rattlesnake.** This fork already sends the test level to
  class control laws (`set_test_level_db`). The law uses it, and checks the
  stream's own level estimate against it (a gap over 1 dB is logged: usually
  wrong `drive_rows` or the wrong stream file).
- **Stream flushing.** `components/streaming.py` now calls `sync()` on the
  stream file at most every 0.5 s (and when a stream is created), so a reader
  sees the newest samples while Rattlesnake has the file open. Before this,
  HDF5 could hold them in memory until the file closed.
- **Retrying reads.** The stream reader tries again if it meets the file in a
  half-written state.

## Check on the simulated hardware first

From reading Rattlesnake's code (not yet seen in a run): when acquisition
shuts down at the end of system identification, the acquisition process
sends FINALIZE_STREAMING, which closes the global stream file, and the
identification's own streaming re-initialises the streaming process to the
`X_noise`/`X_tf` files. So the control phase may not reach the global stream
file unless streaming is started again for control (manual start, or
streaming at a test level). The law's log says "no stream data" at each level
when that happens. This is the first thing to check in a run on simulated
hardware.

## Tests

    cd control_laws/network_random
    python -m pytest tests          # about 10 s
    python run_rattlesnake_nn.py --quick square   # offline ramp, about 6 min

`tests/test_stream_while_writing.py` writes a stream from another process the
way Rattlesnake does while the law reads it, and drives Rattlesnake's own
`StreamingProcess.write_data`. `run_rattlesnake_nn.py` runs the law in a loop
that calls it as Rattlesnake's random environment does, on a simulated
two-drive article with a hardening joint, against Rattlesnake's pseudoinverse
law. It has not yet been run inside Rattlesnake on its simulated hardware.
