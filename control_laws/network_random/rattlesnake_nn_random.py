"""
rattlesnake_nn_random.py
========================
The file to give Rattlesnake as the random control law (Control Python
Script), with Control Python Function = NetworkRandomControl and the
function type set to Class. It puts this folder on the path and hands
over to cva_rattlesnake.HybridRandomControl; see that module for the parameters
(the Extra Parameters box), for example:

    stream = /Users/me/tests/run1_stream.nc4
    sysid_stream = /Users/me/tests/run1_sysid_tf.nc4
    fs = 2048
    control_rows = 0,1,2,3
    drive_rows = 4,5
    decimate = 4
    log = /Users/me/tests/run1_nn_law.log

Rattlesnake's Python must have numpy, scipy, h5py and torch installed
(requirements.txt in this folder).
For the network (mode = network), turn on streaming (identification and
control; see README.md) so the law can read the time data, and keep the
FRF update during control off: the network corrects by its own model
mismatch. For the fast FRF law alone (mode = frf), no stream or torch is
needed: give fs, and turn "Update transfer function during control" on so
the law solves on the FRF measured at each level (frf_update = 1, the
default).
"""
import sys
from pathlib import Path

_here = str(Path(__file__).resolve().parent)
if _here not in sys.path:
    sys.path.insert(0, _here)

from cva_rattlesnake import HybridRandomControl  # noqa: E402


class NetworkRandomControl(HybridRandomControl):
    """Random control through the FRF + network hybrid (Rattlesnake class
    control law)."""
