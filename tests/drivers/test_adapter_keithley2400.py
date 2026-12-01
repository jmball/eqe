"""Keithley 2400 shunt converter adapter against the native virtual driver."""

from unittest.mock import patch

import pytest

from eqe.instruments.adapters.keithley2400 import (
    Keithley2400Converter,
    VirtualKeithley2400Resource,
)
from eqe.instruments.config import Mode
from tests.support.assertions import assert_resource_readonly
from tests.support.drivers import spy_calls, spy_writes

WRITES = (
    "output_off_mode",
    "source_function",
    "source_voltage_mode",
    "source_voltage_level",
    "output_enabled",
    "current_compliance",
    "remote_sense",
    "sense_current_auto_range",
    "current_range_synchronized",
    "sense_current_range",
)
CALLS = ("wait_complete", "check_errors")
BARRIER = [("wait_complete",), ("check_errors",)]


@pytest.fixture
def resource():
    """Provide a disconnected virtual Keithley resource, disconnected afterwards.

    Returns
    -------
    VirtualKeithley2400Resource
        Resource owning the native virtual driver.
    """
    resource = VirtualKeithley2400Resource("virtual-keithley-2400")
    yield resource
    resource.disconnect()


@pytest.fixture
def adapter(resource):
    """Create the converter with a fixed 100 ohm shunt, without I/O.

    Parameters
    ----------
    resource : VirtualKeithley2400Resource
        Borrowed resource.

    Returns
    -------
    Keithley2400Converter
        Adapter borrowing the resource.
    """
    adapter = Keithley2400Converter("converter", resource, shunt_resistance=100.0)
    assert_resource_readonly(adapter, resource)
    return adapter


def record(resource):
    """Connect if needed and record native writes and completion barriers.

    Parameters
    ----------
    resource : VirtualKeithley2400Resource
        Resource to observe.

    Returns
    -------
    list of tuple
        Shared ordered history of writes and barrier calls.
    """
    if not resource.connected:
        resource.connect()
    history = spy_writes(resource.driver, WRITES)
    spy_calls(resource.driver, CALLS, history)
    return history


def test_construction_and_fixed_gain_are_io_free_and_read_only(adapter, resource):
    """The shunt gain is installation data and cannot be assigned."""
    assert adapter.mode is Mode.HARDWARE
    assert adapter.gain == 100.0
    with pytest.raises(AttributeError, match="read-only"):
        adapter.gain = 200.0
    assert not resource.connected


def test_initialization_configures_source_without_compliance_write(adapter, resource):
    """Initialize fixed-voltage sourcing and high impedance off state only."""
    with pytest.raises(RuntimeError, match="disconnected"):
        adapter.initialize()
    history = record(resource)
    adapter.initialize()
    assert history == [
        ("output_off_mode", "HIMP"),
        ("source_function", "VOLT"),
        ("source_voltage_mode", "FIX"),
        ("sense_current_auto_range", False),
        ("current_range_synchronized", True),
        *BARRIER,
    ]
    assert not adapter.bias_enabled
    info = adapter.attributes["current_compliance"]
    assert (info.minimum, info.maximum) == (
        resource.driver.current_compliance_minimum,
        resource.driver.current_compliance_maximum,
    )


def test_initialize_refuses_to_reconfigure_an_enabled_output(adapter, resource):
    """Initialization requires an already disabled source."""
    resource.connect()
    resource.driver.output_enabled = True
    history = record(resource)
    with pytest.raises(RuntimeError, match="Disable Keithley output"):
        adapter.initialize()
    assert history == []


def test_bias_is_programmed_separately_from_enable(adapter, resource):
    """Bias writes wait for completion but never enable the output."""
    resource.connect()
    adapter.initialize()
    history = record(resource)
    adapter.bias = 1.25
    assert adapter.bias == 1.25
    assert not adapter.bias_enabled
    assert history == [("source_voltage_level", 1.25), *BARRIER]
    history.clear()
    adapter.bias_enabled = True
    assert adapter.bias_enabled
    assert history == [
        ("output_off_mode", "HIMP"),
        ("output_enabled", True),
        *BARRIER,
    ]


def test_bias_requires_fixed_voltage_source(adapter, resource):
    """Unsupported source configuration rejects bias changes without writes."""
    resource.connect()
    resource.driver.source_function = "CURR"
    history = record(resource)
    with pytest.raises(RuntimeError, match="fixed voltage sourcing"):
        adapter.bias = 2.0
    with pytest.raises(RuntimeError, match="fixed voltage sourcing"):
        adapter.bias_enabled = True
    assert history == []


def test_compliance_selects_a_fixed_range_containing_it(adapter, resource):
    """Range first (autorange off), then compliance, without touching the source."""
    resource.connect()
    adapter.initialize()
    history = record(resource)
    adapter.current_compliance = 0.005
    assert history == [
        ("sense_current_auto_range", False),
        ("sense_current_range", 0.005),
        ("current_compliance", 0.005),
        *BARRIER,
    ]
    assert adapter.current_compliance == 0.005
    # The 10 mA range is the smallest containing 5 mA; it reads 5% over nominal.
    assert adapter.current_range == pytest.approx(0.0105)
    assert not resource.driver.sense_current_auto_range
    assert resource.driver.current_range_synchronized
    assert resource.driver.source_voltage_level == 0.0
    assert not resource.driver.output_enabled


def test_current_range_is_read_only(adapter, resource):
    """The range follows the compliance and cannot be assigned directly."""
    resource.connect()
    with pytest.raises(AttributeError, match="read-only"):
        adapter.current_range = 0.01
    with pytest.raises(RuntimeError, match="disconnected"):
        resource.disconnect()
        _ = adapter.current_range


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, 2.0])
def test_compliance_rejects_invalid_values_before_io(adapter, resource, value):
    """Out-of-limit, nonpositive, nonfinite, and boolean requests perform no I/O."""
    resource.connect()
    adapter.initialize()
    history = record(resource)
    with pytest.raises((TypeError, ValueError)):
        adapter.current_compliance = value
    assert history == []


def test_compliance_propagates_native_range_failure(adapter, resource):
    """A native range rejection stops before the compliance is written."""
    resource.connect()
    adapter.initialize()
    history = record(resource)
    driver_type = type(resource.driver)

    def reject(driver, value):
        """Simulate a native range rejection.

        Parameters
        ----------
        driver : object
            Native driver.
        value : float
            Requested range in amperes.
        """
        raise RuntimeError("range rejected")

    rejecting = property(driver_type.sense_current_range.fget, reject)
    with (
        patch.object(driver_type, "sense_current_range", rejecting),
        pytest.raises(RuntimeError, match="range rejected"),
    ):
        adapter.current_compliance = 0.02
    assert history == [("sense_current_auto_range", False)]


@pytest.mark.parametrize(
    ("name", "stuck", "message"),
    [
        ("sense_current_auto_range", True, "autoranging remained enabled"),
        ("current_range_synchronized", False, "synchronization is off"),
    ],
)
def test_fixed_range_conditions_are_verified(adapter, resource, name, stuck, message):
    """Initialization and compliance changes fail if the range is not fixed."""
    resource.connect()
    ignored = property(lambda driver: stuck, lambda driver, value: None)
    with (
        patch.object(type(resource.driver), name, ignored),
        pytest.raises(RuntimeError, match=message),
    ):
        adapter.initialize()


def test_cleanup_zeroes_bias_then_selects_himp_and_disables(adapter, resource):
    """Cleanup follows the role's safe ordered shutdown."""
    resource.connect()
    adapter.initialize()
    adapter.bias = 2.5
    adapter.bias_enabled = True
    history = record(resource)
    adapter.cleanup()
    assert history == [
        ("source_voltage_level", 0.0),
        *BARRIER,
        ("output_off_mode", "HIMP"),
        ("output_enabled", False),
        *BARRIER,
    ]
    assert adapter.bias == 0.0
    assert not adapter.bias_enabled


@pytest.mark.parametrize(
    ("name", "value"),
    [("bias", 1.0), ("bias_enabled", True), ("remote_sense", True)],
)
def test_disconnected_writes_fail_without_queuing(adapter, name, value):
    """Settings assignments reject disconnected access instead of caching."""
    with pytest.raises(RuntimeError, match="disconnected"):
        setattr(adapter, name, value)


def test_cleanup_is_noop_when_resource_is_disconnected(adapter, resource):
    """Cleanup does not access the driver while disconnected."""
    adapter.cleanup()
    assert not resource.connected


def test_remote_sense_is_independent_and_waited(adapter, resource):
    """Remote DUT sensing maps to its own native setting."""
    history = record(resource)
    adapter.remote_sense = True
    assert adapter.remote_sense
    assert history == [("remote_sense", True), *BARRIER]


def test_current_compliance_write_requires_connection(adapter):
    """Compliance assignment never queues a disconnected value."""
    with pytest.raises(RuntimeError, match="disconnected"):
        adapter.current_compliance = 0.01


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_nonpositive_shunt_resistance_is_rejected(resource, value):
    """The fixed shunt resistance must be positive."""
    with pytest.raises(ValueError):
        Keithley2400Converter("converter", resource, shunt_resistance=value)


def test_virtual_resource_constructs_lazily_and_reset_checks_completion(resource):
    """Only connect constructs the driver; reset is explicit and confirmed."""
    assert resource.driver_id == "virtual_keithley_2400"
    with pytest.raises(RuntimeError, match="disconnected"):
        _ = resource.driver
    resource.connect()
    history = spy_calls(resource.driver, ["reset", *CALLS])
    resource.reset()
    assert history == [("reset",), *BARRIER]
