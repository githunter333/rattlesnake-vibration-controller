"""Control-law classes written for the old constructor run through the wrapper
in rattlesnake.control_laws.legacy_control_class."""

import pathlib
import textwrap
import types

import numpy as np
import pytest

from rattlesnake.control_laws.abstract_control_law import AbstractControlClass
from rattlesnake.control_laws.control_law_utilities import (
    ControlLawType,
    ControlParameters,
    check_control_parameters,
    find_control_laws,
    get_control_law_environment_type,
    get_control_law_type,
    load_control_module,
)
from rattlesnake.control_laws.legacy_control_class import (
    is_legacy_control_class,
    is_legacy_wrapper,
    legacy_parameters,
)
from rattlesnake.environment.environment_utilities import EnvironmentType
from rattlesnake.utilities import load_python_module

LEGACY_LAW = textwrap.dedent(
    '''
    import numpy as np

    class old_law:
        """A law with the old constructor"""
        def __init__(self, specification, warning_levels, abort_levels,
                     extra_parameters, transfer_function, noise_response_cpsd,
                     noise_reference_cpsd, sysid_response_cpsd,
                     sysid_reference_cpsd, multiple_coherence, frames,
                     total_frames, last_response_cpsd, last_output_cpsd):
            self.init_args = (specification, warning_levels, abort_levels,
                              extra_parameters, transfer_function,
                              noise_response_cpsd, noise_reference_cpsd,
                              sysid_response_cpsd, sysid_reference_cpsd,
                              multiple_coherence, frames, total_frames,
                              last_response_cpsd, last_output_cpsd)
            self.sysid_args = None
            self.level = None

        def system_id_update(self, transfer_function, noise_response_cpsd,
                             noise_reference_cpsd, sysid_response_cpsd,
                             sysid_reference_cpsd, multiple_coherence, frames,
                             total_frames):
            self.sysid_args = (transfer_function, noise_response_cpsd,
                               noise_reference_cpsd, sysid_response_cpsd,
                               sysid_reference_cpsd, multiple_coherence,
                               frames, total_frames)

        def set_test_level_db(self, level):
            self.level = level

        def control(self, transfer_function, multiple_coherence, frames,
                    total_frames, last_response_cpsd=None, last_output_cpsd=None):
            # Refers to its own class by name: must still be the original
            assert type(self) is old_law
            return np.full((2, 1, 1), frames, dtype=complex)

    class old_law_subclass(old_law):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

    class not_a_law:
        def __init__(self, specification, warning_levels):
            pass
    '''
)


@pytest.fixture(name="legacy_path")
def fixture_legacy_path(tmp_path):
    path = tmp_path / "old_laws.py"
    path.write_text(LEGACY_LAW)
    return str(path)


def _metadata():
    return types.SimpleNamespace(
        specification_cpsd_matrix="spec",
        specification_warning_matrix="warn",
        specification_abort_matrix="abort",
    )


def _package(tag=""):
    return types.SimpleNamespace(
        sysid_frf="frf" + tag,
        sysid_response_noise="rnoise" + tag,
        sysid_reference_noise="xnoise" + tag,
        sysid_response_cpsd="rcpsd" + tag,
        sysid_reference_cpsd="xcpsd" + tag,
        sysid_coherence="coh" + tag,
        sysid_frames=20,
    )


def test_detection(legacy_path):
    module = load_python_module(legacy_path)
    assert is_legacy_control_class(module.old_law)
    assert is_legacy_control_class(module.old_law_subclass)  # *args: base decides
    assert not is_legacy_control_class(module.not_a_law)
    assert not is_legacy_control_class(AbstractControlClass)


def test_loader_wraps_and_leaves_module(legacy_path):
    view = load_control_module(legacy_path)
    law = view.old_law
    assert is_legacy_wrapper(law) and issubclass(law, AbstractControlClass)
    assert law.__name__ == "old_law" and law.__module__ == view.__name__
    assert get_control_law_type(law) == ControlLawType.CLASS
    assert get_control_law_environment_type(law) == EnvironmentType.RANDOM
    listed = {d.name for d in find_control_laws(view, (), AbstractControlClass)}
    assert {"old_law", "old_law_subclass"} <= listed
    assert check_control_parameters(law, {"extra_parameters": "a:1"}) == []
    assert check_control_parameters(law, {"rcond": 1}) != []
    assert not is_legacy_wrapper(view.not_a_law)


def test_wrapper_passes_old_arguments(legacy_path):
    law_class = load_control_module(legacy_path).old_law
    law = law_class(
        _metadata(), None, _package(), 7, 20, "last_r", "last_x",
        extra_parameters="error_domain:relative",
    )
    assert law.legacy_law.init_args == (
        "spec", "warn", "abort", "error_domain:relative",
        "frf", "rnoise", "xnoise", "rcpsd", "xcpsd", "coh",
        7, 20, "last_r", "last_x",
    )
    assert law.legacy_law.sysid_args is None  # the old construction did not call it

    law.system_id_update(_package("2"), 20, 20)
    assert law.legacy_law.sysid_args == (
        "frf2", "rnoise2", "xnoise2", "rcpsd2", "xcpsd2", "coh2", 20, 20
    )
    assert law.sysid_data.sysid_frf == "frf2"

    law.set_test_level_db(-6.0)  # reached through attribute forwarding
    assert law.legacy_law.level == -6.0

    out = law.control("H", "coh", 11, 20, None, None)
    assert out.shape == (2, 1, 1) and out[0, 0, 0] == 11
    assert law.frames == 11


def test_wrapper_without_sysid_data(legacy_path):
    law = load_control_module(legacy_path).old_law(_metadata())
    assert law.legacy_law.init_args[3] == ""
    assert law.legacy_law.init_args[4:10] == (None,) * 6


def test_legacy_parameters():
    assert legacy_parameters(["error_domain:relative"]) == {
        "extra_parameters": "error_domain:relative"
    }
    # Rattlesnake writes the parameter back as extra_parameters=<text>
    assert legacy_parameters(["extra_parameters=,,,0.125,,19"]) == {
        "extra_parameters": ",,,0.125,,19"
    }
    assert legacy_parameters(["a:1", "b:2"]) == {"extra_parameters": "a:1\nb:2"}
    assert not legacy_parameters([]) and not legacy_parameters(["  "])


def test_control_parameters_keeps_unparsed_text():
    # An old stream file's text that is not key=value lines is passed on,
    # not dropped
    params = ControlParameters("x.py", "law", None, "error_domain:relative")
    assert params.control_parameters == {"extra_parameters": "error_domain:relative"}
    assert ControlParameters("x.py", "law", None, "rcond=1e-3").control_parameters == {
        "rcond": 1e-3
    }
    assert ControlParameters("x.py", "law", None, "").control_parameters == {}


FORK_LAWS = pathlib.Path(__file__).resolve().parents[2] / "control_laws"


@pytest.mark.skipif(
    not (FORK_LAWS / "optimal_diagonal_control_fast.py").exists(),
    reason="the fork's control_laws folder is not present",
)
@pytest.mark.parametrize(
    "file, name, parameters",
    [
        ("optimal_diagonal_control_fast.py", "optimal_diagonal_control_fast", "error_domain:relative"),
        ("broyden_congruence_control.py", "match_diagonal_congruence_broyden", ",,,0.125,,,,,0.3,,,,,,,,,,19"),
    ],
)
def test_real_law_same_drive(file, name, parameters):
    """The wrapper gives the same drive, bit for bit, as building the law the old way"""
    path = str(FORK_LAWS / file)
    F, M, N = 129, 6, 3
    r = np.random.default_rng(0)
    H = r.standard_normal((F, M, N)) + 1j * r.standard_normal((F, M, N))
    spec = np.zeros((F, M, M), complex)
    spec[5:120] = np.eye(M) * 1e-2
    d = spec.diagonal(0, 1, 2).real
    warn, abort = np.stack([d * 0.5, d * 2]), np.stack([d * 0.25, d * 4])
    coh = np.full((F, M), 0.99)
    noise_r = np.tile(np.eye(M, dtype=complex) * 1e-8, (F, 1, 1))
    noise_x = np.tile(np.eye(N, dtype=complex) * 1e-8, (F, 1, 1))
    resp = H @ H.conj().transpose(0, 2, 1)
    ref = np.tile(np.eye(N, dtype=complex), (F, 1, 1))
    metadata = types.SimpleNamespace(
        specification_cpsd_matrix=spec,
        specification_warning_matrix=warn,
        specification_abort_matrix=abort,
    )
    package = types.SimpleNamespace(
        sysid_frf=H, sysid_response_noise=noise_r, sysid_reference_noise=noise_x,
        sysid_response_cpsd=resp, sysid_reference_cpsd=ref, sysid_coherence=coh,
        sysid_frames=20,
    )
    old = getattr(load_python_module(path), name)(
        spec, warn, abort, parameters, H, noise_r, noise_x, resp, ref, coh, 20, 20, None, None
    )
    new = getattr(load_control_module(path), name)(
        metadata, None, package, 20, 20, None, None, extra_parameters=parameters
    )
    for law in (old, new):
        if hasattr(law, "set_test_level_db"):
            law.set_test_level_db(0.0)
    a = old.control(H, coh, 20, 20, None, None)
    b = new.control(H, coh, 20, 20, None, None)
    assert np.array_equal(a, b)
    assert np.array_equal(
        old.control(H, coh, 20, 20, resp, a), new.control(H, coh, 20, 20, resp, b)
    )
