import sys
from pathlib import Path

# the law's modules sit one folder up (control_laws/network_random)
_here = str(Path(__file__).resolve().parents[1])
if _here not in sys.path:
    sys.path.insert(0, _here)
