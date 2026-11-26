"""Small native-package surface used by MC2000B adapter tests."""

from enum import Enum, IntEnum
from types import SimpleNamespace


class Blade(IntEnum):
    """Mock blade enum with blade-dependent semantic choices."""

    MC1F10HP = 6
    MC2F47 = 11

    @property
    def frequency_range(self):
        """Return the fixture blade's native internal-frequency range.

        Returns
        -------
        tuple of int or None
            Inclusive internal-frequency limits in hertz, or unknown bounds.
        """
        return {Blade.MC1F10HP: None, Blade.MC2F47: (14, 700)}[self]

    @property
    def reference_input_modes(self):
        """Return supported semantic inputs for this blade.

        Returns
        -------
        tuple of ReferenceInputMode
            Repo-owned fixture choices for this blade.
        """
        return (
            (ReferenceInputMode.INTERNAL_OUTER, ReferenceInputMode.INTERNAL_INNER)
            if self is Blade.MC1F10HP
            else (ReferenceInputMode.INTERNAL,)
        )

    @property
    def reference_output_modes(self):
        """Return supported semantic outputs for this blade.

        Returns
        -------
        tuple of ReferenceOutputMode
            Repo-owned fixture choices for this blade.
        """
        return (
            (ReferenceOutputMode.INNER,)
            if self is Blade.MC1F10HP
            else (ReferenceOutputMode.ACTUAL,)
        )


class ReferenceInputMode(str, Enum):
    """Mock semantic input choices."""

    INTERNAL = "internal"
    INTERNAL_OUTER = "internal_outer"
    INTERNAL_INNER = "internal_inner"
    EXTERNAL = "external"


class ReferenceOutputMode(str, Enum):
    """Mock semantic output choices."""

    INNER = "inner"
    ACTUAL = "actual"


def mock_native_package():
    """Create the minimal public enum export surface used by the adapter.

    Returns
    -------
    SimpleNamespace
        Repo-owned enum exports used instead of an installed driver package.
    """
    return SimpleNamespace(
        Blade=Blade,
        ReferenceInputMode=ReferenceInputMode,
        ReferenceOutputMode=ReferenceOutputMode,
    )
