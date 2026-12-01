"""Thorlabs MC2000B chopper adapter against the native virtual driver."""

import pytest
from thorlabs_mc2000b import Blade, ReferenceInputMode, ReferenceOutputMode

from eqe.instruments.adapters.mc2000b import MC2000BChopper, VirtualMC2000BResource
from eqe.instruments.config import Mode
from tests.support.drivers import spy_writes

WRITES = ("frequency", "blade", "enable", "reference_input_mode")


@pytest.fixture
def resource():
    """Provide a connected virtual MC2000B resource, disconnected afterwards.

    The virtual controller starts on blade MC1F2 (4-200 Hz) at 100 Hz, stopped.

    Returns
    -------
    VirtualMC2000BResource
        Connected resource owning the native virtual driver.
    """
    resource = VirtualMC2000BResource("virtual-mc2000b")
    resource.connect()
    yield resource
    resource.disconnect()


@pytest.fixture
def writes(resource):
    """Record native writes made after this point.

    Parameters
    ----------
    resource : VirtualMC2000BResource
        Connected resource whose driver is observed.

    Returns
    -------
    list of tuple
        Ordered (property, value) writes reaching the native driver.
    """
    return spy_writes(resource.driver, WRITES)


@pytest.fixture
def chopper(resource):
    """Create and initialize the adapter on the connected resource.

    Parameters
    ----------
    resource : VirtualMC2000BResource
        Borrowed connected resource.

    Returns
    -------
    MC2000BChopper
        Initialized adapter.
    """
    adapter = MC2000BChopper("chopper", resource, mode=Mode.VIRTUAL)
    adapter.initialize()
    return adapter


def test_frequency_is_native_internal_hz(chopper, writes):
    """Read and write frequency without an adapter-side unit conversion."""
    assert chopper.frequency == 100.0
    chopper.frequency = 120
    assert chopper.frequency == 120.0
    assert writes == [("frequency", 120)]


def test_frequency_limits_refresh_from_native_blade(resource):
    """Initialization publishes the selected blade's native range in hertz."""
    resource.driver.blade = Blade.MC2F47
    adapter = MC2000BChopper("other", resource)
    adapter.initialize()
    assert adapter.attributes["frequency"].minimum == 14
    assert adapter.attributes["frequency"].maximum == 700
    adapter.frequency = 14
    with pytest.raises(ValueError, match="Expected value <= 700"):
        adapter.frequency = 701


def test_fractional_frequency_is_rejected_by_the_driver(chopper, writes):
    """Fractional hertz reaches the native check and is not written."""
    with pytest.raises(ValueError, match="integer"):
        chopper.frequency = 40.5
    assert writes == []


def test_validate_frequency_uses_configured_blade_without_writing(
    chopper, resource, writes
):
    """Check frequency against the blade that will be selected, not the current one."""
    settings = {"blade": "MC2F47", "reference_input_mode": "internal"}
    assert chopper.validate_frequency(700, settings) == 700.0
    for value in (701, 13):
        with pytest.raises(ValueError, match="MC2F47 frequency must be from 14"):
            chopper.validate_frequency(value, settings)
    with pytest.raises(ValueError, match="Expected value >= 0"):
        chopper.validate_frequency(-1)
    with pytest.raises(ValueError, match="unknown value"):
        chopper.validate_frequency(100, {"blade": "NO_SUCH_BLADE"})
    assert resource.driver.blade is Blade.MC1F2
    assert writes == []


def test_validate_frequency_without_blade_uses_current_blade(chopper):
    """Use the currently selected blade when settings configure none."""
    assert chopper.validate_frequency(200) == 200.0
    with pytest.raises(ValueError, match="MC1F2 frequency must be from 4"):
        chopper.validate_frequency(201, {"reference_input_mode": "internal"})
    chopper.blade = "MC1F10HP"
    assert chopper.validate_frequency(5000) == 5000.0


@pytest.mark.parametrize("settings", [None, {"blade": "MC2F47"}])
def test_validate_frequency_requires_whole_hertz(chopper, settings):
    """Reject fractional hertz through the native blade check."""
    with pytest.raises(ValueError, match="must be an integer"):
        chopper.validate_frequency(40.5, settings)


@pytest.mark.parametrize("value", ["40", True])
def test_validate_frequency_requires_a_real_number(chopper, value):
    """Reject values the native float conversion would otherwise accept."""
    with pytest.raises(TypeError):
        chopper.validate_frequency(value, {"blade": "MC2F47"})


def test_settings_use_strings_and_forward_native_enums(chopper, resource):
    """Expose blade names and semantic mode values while assigning enums."""
    assert chopper.blade == "MC1F2"
    assert chopper.reference_input_mode == "internal_outer"
    assert chopper.reference_output_mode == "target"
    chopper.blade = "MC2F47"
    assert resource.driver.blade is Blade.MC2F47
    assert chopper.attributes["frequency"].minimum == 14
    chopper.reference_input_mode = "internal"
    chopper.reference_output_mode = "outer"
    assert resource.driver.reference_input_mode is ReferenceInputMode.INTERNAL
    assert resource.driver.reference_output_mode is ReferenceOutputMode.OUTER


def test_driver_rejects_modes_unavailable_for_the_blade(chopper, resource, writes):
    """Native mode setters enforce the current blade's supported modes."""
    chopper.blade = "MC2F47"
    reference = resource.driver.reference
    with pytest.raises(ValueError, match="not available"):
        chopper.reference_input_mode = "internal_outer"
    assert resource.driver.reference == reference
    assert ("reference_input_mode", ReferenceInputMode.INTERNAL_OUTER) not in writes


@pytest.mark.parametrize("name", ["blade", "reference_input_mode"])
def test_unknown_string_settings_are_rejected(chopper, writes, name):
    """Reject misspelled values against discovered choices before native writes."""
    with pytest.raises(ValueError, match="Expected one of"):
        setattr(chopper, name, "unknown")
    assert writes == []


def test_enabled_maps_without_automatic_motor_enable(chopper, writes):
    """Keep initialization passive and map explicit enable operations."""
    assert not chopper.enabled
    chopper.enabled = True
    assert chopper.enabled
    assert writes == [("enable", True)]


def test_cleanup_preserves_motion_without_disconnect(chopper, resource, writes):
    """Cleanup leaves the motor running for alignment and retains ownership."""
    chopper.enabled = True
    chopper.cleanup()
    assert resource.driver.enable
    assert writes == [("enable", True)]
    assert resource.connected


def test_disconnected_access_fails(chopper, resource):
    """Reject reads and writes when the shared resource is disconnected."""
    resource.disconnect()
    with pytest.raises(RuntimeError, match="not connected"):
        _ = chopper.enabled
    with pytest.raises(RuntimeError, match="not connected"):
        chopper.enabled = True


def test_initialize_discovers_choices_without_writing(resource, writes):
    """Initialization discovers metadata without writing instrument state."""
    adapter = MC2000BChopper("chopper", resource)
    adapter.initialize()
    assert writes == []
    assert "external" in (adapter.attributes["reference_input_mode"].choices or ())
    assert adapter.mode is Mode.HARDWARE


def test_virtual_resource_constructs_lazily_and_guards_disconnected_driver():
    """Construct the virtual driver only on demand and preserve resource guards."""
    resource = VirtualMC2000BResource("virtual", connect_options={})
    assert not resource.connected
    with pytest.raises(RuntimeError, match="disconnected"):
        _ = resource.driver
    assert not resource.native_driver.connected
    assert resource.driver_id == "virtual_thorlabs_mc2000b"
