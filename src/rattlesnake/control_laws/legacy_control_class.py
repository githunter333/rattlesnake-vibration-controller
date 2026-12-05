"""Runs random-vibration control-law classes written for the old constructor.

Before December 2026, Rattlesnake built a class-based random control law as

    law = cls(specification, warning_levels, abort_levels, extra_parameters,
              transfer_function, noise_response_cpsd, noise_reference_cpsd,
              sysid_response_cpsd, sysid_reference_cpsd, multiple_coherence,
              frames, total_frames, last_response_cpsd, last_output_cpsd)

with extra_parameters the text of the profile's "Control Parameters" cell
(B15), which the law parsed itself, and told it about a new system
identification with

    law.system_id_update(transfer_function, noise_response_cpsd,
                         noise_reference_cpsd, sysid_response_cpsd,
                         sysid_reference_cpsd, multiple_coherence,
                         frames, total_frames)

Rattlesnake now builds an AbstractControlClass from metadata objects and
keyword parameters, and passes a SysIdDataPackage to system_id_update.  The
"control" call is unchanged.

wrap_legacy_control_class makes an AbstractControlClass subclass that builds
the old class with the old arguments and forwards to it, so such a law runs
unchanged.  Its one parameter, extra_parameters, carries the old text to the
law as it was written in the profile.  load_control_module applies it to every
class in a loaded module that has the old constructor (see
with_legacy_control_classes), leaving the module itself untouched, so code
inside the law that names its own class still finds that class.

Only the random-vibration constructor is recognised.  Interactive control laws
and the transient and sine environments are not affected.
"""

import inspect
import types

import numpy as np

from rattlesnake.control_laws.abstract_control_law import AbstractControlClass
from rattlesnake.environment.environment_utilities import EnvironmentType

# The first arguments of the old random-vibration constructor, after self
LEGACY_RANDOM_ARGUMENTS = (
    "specification",
    "warning_levels",
    "abort_levels",
    "extra_parameters",
)
# The keyword parameter that carries the old text to the wrapped law
LEGACY_PARAMETER_ARGUMENT = "extra_parameters"
# Marks a wrapper class and names the class it wraps
LEGACY_CLASS_ATTRIBUTE = "_legacy_control_class_"


def is_legacy_control_class(obj) -> bool:
    """True if obj is a random-vibration control-law class with the old
    constructor: a class with a control method whose __init__ starts with
    specification, warning_levels, abort_levels, extra_parameters, and that is
    not already an AbstractControlClass (or an interactive control law)"""
    if not inspect.isclass(obj) or getattr(obj, LEGACY_CLASS_ATTRIBUTE, None):
        return False
    if issubclass(obj, AbstractControlClass) or not callable(
        getattr(obj, "control", None)
    ):
        return False
    # Interactive control laws have their own base and constructor
    from rattlesnake.control_laws.abstract_interactive_control_law import (  # pylint: disable=import-outside-toplevel
        AbstractControlLawComputation,
    )

    if issubclass(obj, AbstractControlLawComputation):
        return False
    # A subclass's __init__ often takes only *args, **kwargs and passes them
    # on; the first __init__ in the MRO that names its arguments decides.
    for cls in obj.mro():
        if cls is object or "__init__" not in cls.__dict__:
            continue
        try:
            parameters = list(inspect.signature(cls.__init__).parameters.values())
        except (TypeError, ValueError):
            return False
        names = tuple(
            p.name
            for p in parameters[1:]
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        )
        if names:
            return names[: len(LEGACY_RANDOM_ARGUMENTS)] == LEGACY_RANDOM_ARGUMENTS
    return False


def is_legacy_wrapper(obj) -> bool:
    """True if obj is a class made by wrap_legacy_control_class"""
    return inspect.isclass(obj) and getattr(obj, LEGACY_CLASS_ATTRIBUTE, None) is not None


def legacy_parameters(entries) -> dict:
    """The control parameters for a wrapped law: the profile's entries joined
    into the old text, or none if there is no text

    Rattlesnake saves a profile's parameters as key=value cells, so a wrapped
    law's text comes back as "extra_parameters=<text>"; that prefix is removed.
    """
    prefix = LEGACY_PARAMETER_ARGUMENT + "="
    lines = []
    for entry in entries:
        if entry is None:
            continue
        entry = str(entry)
        if entry.strip().startswith(prefix):
            entry = entry.strip()[len(prefix) :]
        lines.append(entry)
    text = "\n".join(lines).strip()
    return {LEGACY_PARAMETER_ARGUMENT: text} if text else {}


def _sysid_arrays(sysid_data):
    """The six system identification arrays of the old calls, in their order"""
    if sysid_data is None:
        return (None,) * 6
    return (
        sysid_data.sysid_frf,
        sysid_data.sysid_response_noise,
        sysid_data.sysid_reference_noise,
        sysid_data.sysid_response_cpsd,
        sysid_data.sysid_reference_cpsd,
        sysid_data.sysid_coherence,
    )


def wrap_legacy_control_class(legacy_class: type) -> type:
    """Makes an AbstractControlClass that runs a law with the old constructor

    The wrapper has the legacy class's name, module and docstring, declares
    the random environment, and takes the old parameter text as its one
    keyword parameter, extra_parameters.  Attributes it does not have itself
    (set_test_level_db, for example) are looked up on the wrapped law, so
    Rattlesnake's optional hooks reach it.
    """

    class LegacyControlClass(AbstractControlClass):
        # pylint: disable=too-many-arguments
        def __init__(
            self,
            environment_metadata,
            sysid_metadata=None,
            sysid_data=None,
            frames: int = None,
            total_frames: int = None,
            last_response_cpsd: np.ndarray = None,
            last_output_cpsd: np.ndarray = None,
            *,
            extra_parameters: str = "",
            environment_type: EnvironmentType = EnvironmentType.RANDOM,
        ):
            # The base class would call system_id_update with the data package;
            # the old construction did not, the law got the arrays here instead.
            super().__init__(
                environment_metadata,
                sysid_metadata,
                None,
                frames,
                total_frames,
                last_response_cpsd,
                last_output_cpsd,
                environment_type=environment_type,
            )
            self._sysid_data_ = sysid_data
            self._legacy_law_ = legacy_class(
                environment_metadata.specification_cpsd_matrix,
                environment_metadata.specification_warning_matrix,
                environment_metadata.specification_abort_matrix,
                "" if extra_parameters is None else str(extra_parameters),
                *_sysid_arrays(sysid_data),
                frames,
                total_frames,
                last_response_cpsd,
                last_output_cpsd,
            )

        @property
        def legacy_law(self):
            """The wrapped control law object"""
            return self._legacy_law_

        def system_id_update(self, sysid_data, frames=None, total_frames=None):
            super().system_id_update(sysid_data, frames, total_frames)
            if hasattr(self._legacy_law_, "system_id_update"):
                self._legacy_law_.system_id_update(
                    *_sysid_arrays(sysid_data), frames, total_frames
                )

        def control(
            self,
            transfer_function,
            multiple_coherence,
            frames,
            total_frames,
            last_response_cpsd=None,
            last_output_cpsd=None,
        ):
            super().control(
                transfer_function,
                multiple_coherence,
                frames,
                total_frames,
                last_response_cpsd,
                last_output_cpsd,
            )
            return self._legacy_law_.control(
                transfer_function,
                multiple_coherence,
                frames,
                total_frames,
                last_response_cpsd,
                last_output_cpsd,
            )

        def __getattr__(self, name):
            # Only reached for attributes the wrapper does not have
            if name == "_legacy_law_":
                raise AttributeError(name)
            return getattr(self._legacy_law_, name)

    LegacyControlClass.__name__ = legacy_class.__name__
    LegacyControlClass.__qualname__ = legacy_class.__qualname__
    LegacyControlClass.__module__ = legacy_class.__module__
    LegacyControlClass.__doc__ = (
        (inspect.getdoc(legacy_class) or "")
        + "\n\n(Written for the old control-law constructor; run through "
        "rattlesnake.control_laws.legacy_control_class.  Its parameters are "
        "the text of extra_parameters.)"
    ).strip()
    setattr(LegacyControlClass, LEGACY_CLASS_ATTRIBUTE, legacy_class)
    return LegacyControlClass


def with_legacy_control_classes(module):
    """Returns module, or if it defines classes with the old constructor, a
    copy of its namespace with each of them wrapped

    The copy has the module's name, so the wrapped classes still count as
    defined in it.  The module itself is not changed: inside the law's code
    its own names still refer to the original classes.
    """
    legacy = {
        name: obj
        for name, obj in vars(module).items()
        if getattr(obj, "__module__", None) == module.__name__
        and is_legacy_control_class(obj)
    }
    if not legacy:
        return module
    view = types.ModuleType(module.__name__, module.__doc__)
    view.__dict__.update(vars(module))
    for name, obj in legacy.items():
        setattr(view, name, wrap_legacy_control_class(obj))
    return view
