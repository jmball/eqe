"""Rigol DP800 LED channel adapter against the native virtual driver."""

from unittest.mock import patch

import pytest
from dp800.channel import DP800Channel
from virtual_dp800 import DP800 as VirtualDP800

from eqe.instruments.adapters.common import DriverResource
from eqe.instruments.adapters.dp800 import DP800LEDDriver, VirtualDP800Resource
from eqe.instruments.config import Mode
from tests.support.assertions import (
    assert_cleanup_idempotent,
    assert_disconnected_write_rejected,
    assert_resource_readonly,
)
from tests.support.drivers import spy_calls, spy_writes

CHANNEL_WRITES = (
    "current",
    "voltage",
    "output_enabled",
    "ovp_value",
    "ovp_enabled",
    "ocp_value",
    "ocp_enabled",
)


def model_resource(model):
    """Create a disconnected virtual supply resource of a specific DP800 model.

    Parameters
    ----------
    model : str
        Virtual DP800 model, such as DP811 or DP831.

    Returns
    -------
    DriverResource
        Resource owning a native virtual driver of that model.
    """
    return DriverResource(
        "virtual-dp800", driver_factory=lambda: VirtualDP800(model=model)
    )


@pytest.fixture
def resource():
    """Provide a disconnected virtual DP832A supply, disconnected afterwards.

    Returns
    -------
    VirtualDP800Resource
        Resource owning the native virtual driver.
    """
    resource = VirtualDP800Resource("virtual-dp800")
    yield resource
    resource.disconnect()


def record(resource):
    """Connect if needed and record channel writes and waits in one sequence.

    Parameters
    ----------
    resource : DriverResource
        Supply resource to observe.

    Returns
    -------
    list of tuple
        Shared history of ("chN.property", value) writes and ("wait",) calls.
    """
    if not resource.connected:
        resource.connect()
    driver = resource.driver
    history = spy_calls(driver, ["wait"])
    for number in driver.available_channels:
        spy_writes(
            driver.channels[number], CHANNEL_WRITES, history, prefix=f"ch{number}."
        )
    return history


def test_construction_and_initialization_do_not_write(resource):
    """Construction is passive and initialization only checks the connection."""
    first = DP800LEDDriver("red", resource, channel=1)
    second = DP800LEDDriver("blue", resource, channel=2, mode=Mode.VIRTUAL)
    assert_resource_readonly(first, resource)
    with pytest.raises(RuntimeError, match="disconnected"):
        first.initialize()
    history = record(resource)
    first.initialize()
    second.initialize()
    assert history == []


def test_channel_settings_are_independent_and_wait_after_writes(resource):
    """Each adapter touches only its mapped physical channel."""
    first = DP800LEDDriver("red", resource, channel=1)
    second = DP800LEDDriver("blue", resource, channel=2)
    history = record(resource)
    first.current = 0.12
    first.voltage_limit = 4.5
    first.enabled = True
    second.current = 0.23
    assert (first.current, first.voltage_limit, first.enabled) == (0.12, 4.5, True)
    assert second.current == 0.23
    assert not second.enabled
    assert history == [
        ("ch1.current", 0.12),
        ("wait",),
        ("ch1.voltage", 4.5),
        ("wait",),
        ("ch1.output_enabled", True),
        ("wait",),
        ("ch2.current", 0.23),
        ("wait",),
    ]


def test_disconnected_writes_fail_without_queuing(resource):
    """Hardware-backed properties reject writes while disconnected."""
    led = DP800LEDDriver("red", resource, channel=1)
    assert_disconnected_write_rejected(lambda: setattr(led, "current", 0.1), [])
    resource.connect()
    assert led.current == 0.0


def test_protection_limits_set_threshold_then_enable_without_output(resource):
    """Protection applies per channel in threshold, then enable order."""
    first = DP800LEDDriver("red", resource, channel=1)
    second = DP800LEDDriver("blue", resource, channel=2)
    history = record(resource)
    first.overvoltage_limit = 5.5
    first.overcurrent_limit = 0.025
    second.overvoltage_limit = 8.0
    assert (first.overvoltage_limit, first.overcurrent_limit) == (5.5, 0.025)
    assert second.overvoltage_limit == 8.0
    assert history == [
        ("ch1.ovp_value", 5.5),
        ("wait",),
        ("ch1.ovp_enabled", True),
        ("wait",),
        ("ch1.ocp_value", 0.025),
        ("wait",),
        ("ch1.ocp_enabled", True),
        ("wait",),
        ("ch2.ovp_value", 8.0),
        ("wait",),
        ("ch2.ovp_enabled", True),
        ("wait",),
    ]
    assert not first.enabled
    assert not second.enabled


@pytest.mark.parametrize("name", ["overvoltage_limit", "overcurrent_limit"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_protection_values_fail_before_io(resource, name, value):
    """Invalid thresholds fail validation even while disconnected."""
    led = DP800LEDDriver("red", resource, channel=1)
    with pytest.raises(ValueError):
        setattr(led, name, value)


def test_disconnected_protection_write_is_rejected(resource):
    """A valid threshold still requires a connection."""
    led = DP800LEDDriver("red", resource, channel=1)
    assert_disconnected_write_rejected(
        lambda: setattr(led, "overvoltage_limit", 5.5), []
    )


def test_ignored_protection_enable_is_detected(resource):
    """An enable command that does not take effect raises."""
    led = DP800LEDDriver("red", resource, channel=1)
    resource.connect()
    ignored = property(lambda channel: False, lambda channel, value: None)
    with (
        patch.object(DP800Channel, "ocp_enabled", ignored),
        pytest.raises(RuntimeError, match="did not enable"),
    ):
        led.overcurrent_limit = 0.02


def test_native_protection_errors_propagate(resource):
    """Native communication failures are not swallowed."""
    led = DP800LEDDriver("red", resource, channel=1)
    resource.connect()

    def fail(channel, value):
        """Simulate a native SCPI failure.

        Parameters
        ----------
        channel : DP800Channel
            Channel view being written.
        value : bool
            Requested protection state.
        """
        raise OSError("SCPI failure")

    failing = property(lambda channel: False, fail)
    with (
        patch.object(DP800Channel, "ovp_enabled", failing),
        pytest.raises(OSError, match="SCPI failure"),
    ):
        led.overvoltage_limit = 5.0


def test_cleanup_disables_only_its_channel(resource):
    """Cleanup is harmless disconnected and disables only its own channel."""
    first = DP800LEDDriver("red", resource, channel=1)
    second = DP800LEDDriver("blue", resource, channel=2)
    first.cleanup()
    resource.connect()
    first.initialize()
    second.initialize()
    first.enabled = True
    second.enabled = True
    history = record(resource)
    first.cleanup()
    assert history == [("ch1.output_enabled", False), ("wait",)]
    assert not first.enabled
    assert second.enabled
    assert_cleanup_idempotent(first, lambda: not first.enabled)


@pytest.mark.parametrize("channel", [True, 0, -1])
def test_invalid_channel_numbers_are_rejected(resource, channel):
    """Reject booleans and nonpositive channel numbers at construction."""
    with pytest.raises((TypeError, ValueError)):
        DP800LEDDriver("red", resource, channel=channel)


def test_channel_unavailable_on_the_connected_model_is_rejected():
    """Initialization rejects a channel the connected model does not have."""
    resource = model_resource("DP811")
    resource.connect()
    led = DP800LEDDriver("red", resource, channel=2)
    with pytest.raises(ValueError, match="unavailable"):
        led.initialize()
    resource.disconnect()


def test_initialization_discovers_each_channels_signed_ranges():
    """Limits come from the driver per channel, including negative outputs."""
    resource = model_resource("DP831")
    resource.connect()
    negative = DP800LEDDriver("negative", resource, channel=3)
    negative.initialize()
    driver = resource.driver
    assert (
        negative.attributes["voltage_limit"].minimum,
        negative.attributes["voltage_limit"].maximum,
    ) == driver.channels[3].voltage_limits
    assert (
        negative.attributes["current"].minimum,
        negative.attributes["current"].maximum,
    ) == driver.channels[3].current_limits
    minimum = negative.attributes["voltage_limit"].minimum
    assert minimum is not None and minimum < 0
    negative.voltage_limit = -8.0
    assert driver.channels[3].voltage == -8.0
    history = record(resource)
    with pytest.raises(ValueError):
        negative.voltage_limit = 1.0
    assert history == []
    negative.cleanup()
    assert not negative.enabled
    resource.disconnect()
