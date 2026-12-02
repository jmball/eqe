"""SRS SR830 lock-in adapter against the native virtual driver.

The virtual SR830 models filter settling and acquisition on elapsed monotonic
time. A simulated clock makes waits instantaneous while keeping that model
consistent, so settling and buffered records behave as on the instrument.
"""

import threading
import time
from math import hypot
from unittest.mock import PropertyMock, patch

import pytest
from sr830 import settings

import eqe.instruments.adapters.sr830 as sr830_adapter
from eqe.instruments.adapters.sr830 import SR830LockInAmplifier, VirtualSR830Resource
from eqe.instruments.config import Mode
from eqe.instruments.filters import RCFilter
from eqe.instruments.stopping import MeasurementStopped
from tests.support.drivers import spy_calls, spy_writes

RANGES = sorted(settings.Sensitivity, key=lambda item: item.multiplier)
FLAGS = settings.LiaStatusFlag


class SimulatedClock:
    """Monotonic time that advances only when something sleeps."""

    def __init__(self) -> None:
        """Start at an arbitrary positive time."""
        self.now = 1000.0

    def monotonic(self) -> float:
        """Return the simulated time.

        Returns
        -------
        float
            Seconds on the simulated monotonic clock.
        """
        return self.now

    def sleep(self, seconds: float) -> None:
        """Advance the simulated time instead of blocking.

        Parameters
        ----------
        seconds : float
            Requested sleep duration in seconds.
        """
        self.now += max(0.0, seconds)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """Run the driver, virtual instrument, and adapter on a simulated clock.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores the real clock after each test.

    Returns
    -------
    SimulatedClock
        The shared simulated clock.
    """
    simulated = SimulatedClock()
    monkeypatch.setattr(time, "monotonic", simulated.monotonic)
    monkeypatch.setattr(time, "sleep", simulated.sleep)
    monkeypatch.setattr(sr830_adapter, "monotonic", simulated.monotonic)
    monkeypatch.setattr(sr830_adapter, "sleep", simulated.sleep)
    return simulated


@pytest.fixture
def resource():
    """Provide a connected virtual SR830, disconnected afterwards.

    Returns
    -------
    VirtualSR830Resource
        Connected resource owning the native virtual driver.
    """
    resource = VirtualSR830Resource("virtual-sr830")
    resource.connect()
    yield resource
    resource.disconnect()


@pytest.fixture
def driver(resource):
    """Return the connected native virtual driver.

    Parameters
    ----------
    resource : VirtualSR830Resource
        Connected resource.

    Returns
    -------
    VirtualSR830
        Native virtual driver.
    """
    return resource.driver


@pytest.fixture
def lockin(resource):
    """Create an initialized adapter with a short filter for fast settling.

    Parameters
    ----------
    resource : VirtualSR830Resource
        Borrowed connected resource.

    Returns
    -------
    SR830LockInAmplifier
        Initialized adapter using a 10 ms, 6 dB/oct filter.
    """
    adapter = SR830LockInAmplifier("lia", resource, mode=Mode.VIRTUAL)
    adapter.initialize()
    adapter.low_pass_filter = RCFilter(0.01, 1)
    return adapter


def sensitivity_writes(history):
    """Return the full-scale ranges written, in volts.

    Parameters
    ----------
    history : list of tuple
        Recorded driver writes.

    Returns
    -------
    list of float
        Full-scale range of each sensitivity write.
    """
    return [entry[1].multiplier for entry in history if entry[0] == "sensitivity"]


def test_filter_and_sample_rate_round_trip_through_native_enums(lockin, driver):
    """Physical settings map to native codes and read back unchanged."""
    history = spy_writes(driver, ["time_constant", "lowpass_filter_slope"])
    lockin.low_pass_filter = RCFilter(0.1, 2)
    assert [name for name, _ in history] == ["time_constant", "lowpass_filter_slope"]
    assert lockin.low_pass_filter == RCFilter(0.1, 2)
    lockin.sample_rate = 8.0
    assert lockin.sample_rate == 8.0
    lockin.low_pass_filter = RCFilter(0.3, 2)
    assert lockin.low_pass_filter == RCFilter(0.3, 2)


@pytest.mark.parametrize("requested", [RCFilter(0.2, 2), RCFilter(0.1, 5)])
def test_unsupported_filters_are_rejected_before_native_writes(
    lockin, driver, requested
):
    """Reject unsupported time constants or slopes before touching settings."""
    history = spy_writes(driver, ["time_constant", "lowpass_filter_slope"])
    with pytest.raises(ValueError):
        lockin.low_pass_filter = requested
    assert history == []


def test_filter_accepts_float_rounding(lockin):
    """Match a physical setting within floating-point rounding."""
    lockin.low_pass_filter = RCFilter(30e-6 + 1e-18, 1)
    assert lockin.low_pass_filter.time_constant == pytest.approx(30e-6)
    assert lockin.low_pass_filter.order == 1


def test_sample_rate_choices_exclude_trigger_mode(lockin, driver):
    """Expose periodic choices, reject trigger mode, and validate before writes."""
    assert lockin.attributes["sample_rate"].choices == lockin.sample_rates
    assert 512.0 in lockin.sample_rates
    driver.sample_rate = settings.SampleRate.TRIGGER
    with pytest.raises(ValueError, match="periodic"):
        _ = lockin.sample_rate
    history = spy_writes(driver, ["sample_rate"])
    with pytest.raises(ValueError):
        lockin.sample_rate = 3.0
    assert history == []


def test_native_enum_settings_are_discoverable_and_writable(lockin):
    """Expose native enum names and delegate valid setting changes."""
    assert lockin.attributes["reference_trigger"].choices == tuple(
        item.name for item in settings.ReferenceTrigger
    )
    assert lockin.attributes["line_notch_filter"].choices == tuple(
        item.name for item in settings.LineNotchFilter
    )
    lockin.reference_trigger = "TTL_FALLING_EDGE"
    lockin.line_notch_filter = "BOTH"
    assert lockin.reference_trigger == "TTL_FALLING_EDGE"
    assert lockin.line_notch_filter == "BOTH"
    for name in ("reference_trigger", "line_notch_filter"):
        with pytest.raises(ValueError):
            setattr(lockin, name, "unsupported")


def test_snapshot_returns_settled_xy_pair_and_auxiliary_inputs(lockin, driver):
    """A one-shot acquisition reports the settled input and auxiliary voltages."""
    driver.amplitude = 0.002
    for channel, voltage in enumerate((0.1, 0.2, 0.3, 0.4), start=1):
        driver.set_aux_input(channel, voltage)
    record = lockin.acquire(settling_time_constants=None)
    # The recommended wait settles to within about one percent.
    assert record.x[0] == pytest.approx(0.002, rel=0.01)
    assert record.y[0] == pytest.approx(0.0, abs=1e-6)
    assert record.sample_rate is None
    assert tuple(record.time) == (0.0,)
    assert record.auxiliary == pytest.approx(
        {"aux1": 0.1, "aux2": 0.2, "aux3": 0.3, "aux4": 0.4}, abs=1e-3
    )
    assert record.settings["reference_trigger_code"] == int(driver.reference_trigger)
    assert record.settings["line_notch_filter_code"] == int(
        driver.line_notch_filter_status
    )


def test_snapshot_overload_raises_and_stale_events_are_discarded(lockin, driver):
    """A signal beyond full scale fails; the latched event does not outlive it."""
    driver.sensitivity = RANGES[-1]
    driver.amplitude = 2.0
    with pytest.raises(RuntimeError, match="Output overload"):
        lockin.acquire(settling_time_constants=None)
    driver.amplitude = 0.5
    record = lockin.acquire(settling_time_constants=None)
    assert record.x[0] == pytest.approx(0.5, rel=0.05)


@pytest.mark.parametrize(
    ("flag", "message"),
    [
        (FLAGS.INPUT_OVERLOAD, "Input or amplifier overload"),
        (FLAGS.FILTER_OVERLOAD, "Time constant filter overload"),
        (FLAGS.OUTPUT_OVERLOAD, "Output overload"),
        (FLAGS.REFERENCE_UNLOCK, "Reference unlock detected"),
    ],
)
def test_each_native_status_fault_is_reported(lockin, driver, flag, message):
    """Each LIAS fault reported during a snapshot raises its own message."""
    # Discarded pre-measurement read, then the post-measurement check.
    status = PropertyMock(side_effect=[0, flag])
    with (
        patch.object(type(driver), "lia_status", status),
        pytest.raises(RuntimeError, match=message),
    ):
        lockin.acquire(settling_time_constants=0)


def test_buffered_record_clears_starts_pauses_and_reads_exact_count(lockin, driver):
    """Timed acquisition returns exactly the requested regular samples."""
    driver.amplitude = 0.05
    lockin.sample_rate = 4.0
    history = spy_calls(
        driver,
        ["pause", "reset_data_buffers", "start", "set_display"],
    )
    record = lockin.acquire(0.51, settling_time_constants=None)
    assert len(record.x) == len(record.y) == 3
    assert tuple(record.time) == (0.0, 0.25, 0.5)
    assert record.x[0] == pytest.approx(0.05, rel=1e-3)
    assert record.sample_rate == 4.0
    assert record.requested_duration == 0.51
    storage = [entry for entry in history if entry[0] != "set_display"]
    assert storage == [
        ("pause",),
        ("reset_data_buffers",),
        ("start",),
        ("pause",),
        ("pause",),
    ]
    assert [entry for entry in history if entry[0] == "set_display"] == [
        ("set_display", 1, 0, 0),
        ("set_display", 2, 0, 0),
    ]


def test_capacity_limit_does_not_change_rate_or_start_storage(resource, driver):
    """Oversized records fail before storage starts and keep the selected rate."""
    limited = SR830LockInAmplifier("limited", resource, max_record_samples=2)
    limited.initialize()
    limited.sample_rate = 4.0
    history = spy_calls(driver, ["reset_data_buffers", "start"])
    with pytest.raises(ValueError, match="exceeds capacity"):
        limited.acquire(1.0, settling_time_constants=0)
    assert limited.sample_rate == 4.0
    assert history == []


def test_buffer_failure_still_leaves_storage_paused(lockin, driver):
    """An overload during collection propagates after storage is paused."""
    lockin.sample_rate = 1.0
    driver.sensitivity = RANGES[0]
    driver.amplitude = 0.5
    history = spy_calls(driver, ["start", "pause"])
    with pytest.raises(RuntimeError, match="Output overload"):
        lockin.acquire(1.0, settling_time_constants=0)
    assert history[-1] == ("pause",)
    assert ("start",) in history


def test_sync_filter_activity_comes_from_native_driver(lockin, driver):
    """Report the driver's synchronous-filter activity, including unknown state."""
    lockin.synchronous_filter_enabled = True
    driver.reference_frequency = 100.0
    assert lockin.synchronous_filter_active
    driver.reference_frequency = 1000.0
    assert not lockin.synchronous_filter_active
    driver.reference_source = settings.ReferenceSource.EXTERNAL
    driver.set_external_reference(1000.0, locked=False)
    with pytest.raises(RuntimeError, match="activity is unknown"):
        _ = lockin.synchronous_filter_active


def test_native_autorange_forwards_timeouts(lockin, driver):
    """Native mode delegates to Auto Gain, forwarding only explicit budgets."""
    history = spy_calls(driver, ["auto_gain"])
    lockin.auto_range()
    lockin.auto_range(timeout=None)
    lockin.auto_range(timeout=0.25)
    assert history == [("auto_gain",), ("auto_gain",), ("auto_gain", {"timeout": 0.25})]


def test_native_autorange_errors_propagate(lockin, driver):
    """Native validation, eligibility, and wait failures reach the caller."""
    with pytest.raises(ValueError, match="positive"):
        lockin.auto_range(timeout=0)
    with (
        patch.object(driver, "auto_gain", side_effect=TimeoutError("timed out")),
        pytest.raises(TimeoutError, match="timed out"),
    ):
        lockin.auto_range(timeout=0.5)
    lockin.low_pass_filter = RCFilter(3.0, 1)
    with pytest.raises(RuntimeError, match="1 second or less"):
        lockin.auto_range()


def test_range_mode_is_validated_and_hardware_backed(lockin, resource):
    """Expose native/custom choices and reject invalid or disconnected writes."""
    assert lockin.auto_range_mode == "native"
    assert lockin.attributes["auto_range_mode"].choices == ("native", "custom")
    lockin.auto_range_mode = "custom"
    assert lockin.auto_range_mode == "custom"
    with pytest.raises(ValueError):
        lockin.auto_range_mode = "unknown"
    resource.disconnect()
    with pytest.raises(RuntimeError):
        lockin.auto_range_mode = "native"


def test_custom_range_steps_down_declared_ranges_and_settles_long_filters(
    lockin, driver
):
    """Search from full scale downward, reserving and settling at each range."""
    lockin.low_pass_filter = RCFilter(3.0, 1)
    lockin.auto_range_mode = "custom"
    driver.amplitude = 0.05
    history = spy_writes(driver, ["sensitivity"])
    spy_calls(driver, ["auto_reserve", "settling_delay"], history)
    lockin.auto_range()
    ranges = sensitivity_writes(history)
    expected = [item.multiplier for item in reversed(RANGES)][: len(ranges)]
    assert ranges == expected
    assert 0.2 * ranges[-1] <= 0.05 <= 0.8 * ranges[-1]
    assert [entry for entry in history if entry[0] == "auto_reserve"] == [
        ("auto_reserve",)
    ] * len(ranges)
    assert [entry for entry in history if entry[0] == "settling_delay"] == [
        ("settling_delay", {"time_constants": None})
    ] * len(ranges)
    assert lockin.low_pass_filter == RCFilter(3.0, 1)


def test_custom_range_accepts_weak_minimum_and_full_scale_signal(lockin, driver):
    """Weak signals end at the minimum range; strong ones stay at the maximum."""
    lockin.auto_range_mode = "custom"
    driver.amplitude = 0.0
    history = spy_writes(driver, ["sensitivity"])
    lockin.auto_range()
    assert sensitivity_writes(history) == [item.multiplier for item in reversed(RANGES)]
    history.clear()
    driver.amplitude = 0.9
    lockin.auto_range()
    assert sensitivity_writes(history) == [RANGES[-1].multiplier]


def test_custom_range_bounds_reversal_at_conservative_known_safe_range(lockin, driver):
    """Stop after one reversal and recheck the larger, previously safe range."""
    lockin.auto_range_mode = "custom"
    # Readings at 1 V, 0.5 V, then the 1 V recheck: weak, then above 80%.
    readings = iter([(0.1, 0.0), (0.45, 0.0), (0.45, 0.0)])
    history = spy_writes(driver, ["sensitivity"])
    with patch.object(
        driver, "measure_multiple", side_effect=lambda parameters: next(readings)
    ):
        lockin.auto_range()
    assert sensitivity_writes(history) == [1.0, 0.5, 1.0]


def test_custom_range_rejects_reference_loss(lockin, driver):
    """Losing the external reference while measuring a range raises."""
    lockin.auto_range_mode = "custom"
    driver.reference_source = settings.ReferenceSource.EXTERNAL
    measure = driver.measure_multiple

    def measure_then_unlock(parameters):
        """Measure, then lose the external reference before status is read.

        Parameters
        ----------
        parameters : tuple of int
            Native measurement parameters.

        Returns
        -------
        tuple of float
            The real native measurement.
        """
        values = measure(parameters)
        driver.set_external_reference(1000.0, locked=False)
        return values

    with (
        patch.object(driver, "measure_multiple", side_effect=measure_then_unlock),
        pytest.raises(RuntimeError, match="reference unlocked"),
    ):
        lockin.auto_range()


def test_custom_range_rejects_overload_at_the_largest_range(lockin, driver):
    """A signal beyond the largest full scale cannot be ranged."""
    lockin.auto_range_mode = "custom"
    driver.amplitude = 2.0
    with pytest.raises(RuntimeError, match="overload persists"):
        lockin.auto_range()


def test_custom_range_fails_if_reserve_changes_requested_filter(lockin, driver):
    """Detect Auto Reserve changing the requested RC filter before measuring."""
    lockin.auto_range_mode = "custom"
    history = spy_calls(driver, ["measure_multiple"])

    def change_filter(**options):
        """Simulate Auto Reserve forcing a longer time constant.

        Parameters
        ----------
        **options : object
            Native Auto Reserve options.
        """
        driver.time_constant = settings.TimeConstant.ms_300

    with (
        patch.object(driver, "auto_reserve", side_effect=change_filter),
        pytest.raises(RuntimeError, match="changed the requested RC filter"),
    ):
        lockin.auto_range()
    assert history == []


def test_custom_range_validates_and_forwards_its_budget(lockin, driver):
    """Reject nonpositive budgets before I/O and pass the remainder to reserve."""
    lockin.auto_range_mode = "custom"
    history = spy_writes(driver, ["sensitivity"])
    with pytest.raises(ValueError, match="positive"):
        lockin.auto_range(timeout=0)
    assert history == []
    driver.amplitude = 0.5
    calls = spy_calls(driver, ["auto_reserve"])
    lockin.auto_range(timeout=5.0)
    assert len(calls) == 1
    name, options = calls[0]
    assert name == "auto_reserve"
    assert isinstance(options, dict)
    assert 0 < options["timeout"] <= 5.0


def test_construction_reads_native_capabilities_without_connecting():
    """Adapter construction reads native metadata before any connection."""
    resource = VirtualSR830Resource("virtual-sr830")
    adapter = SR830LockInAmplifier("lazy", resource, mode=Mode.VIRTUAL)
    assert not resource.connected
    native = resource.native_driver
    assert adapter.hardware_buffer_capacity == native.buffer_capacity
    minimum, maximum = native.harmonic_limits
    assert adapter.attributes["harmonic"].minimum == minimum
    assert adapter.attributes["harmonic"].maximum == maximum
    assert adapter.mode is Mode.VIRTUAL


def test_ranging_reading_uses_xy_magnitude(lockin, driver):
    """The ranging decision uses the X/Y magnitude, not X alone."""
    lockin.auto_range_mode = "custom"
    driver.amplitude = 0.05
    driver.phase = 90.0
    history = spy_writes(driver, ["sensitivity"])
    lockin.auto_range()
    final = sensitivity_writes(history)[-1]
    assert 0.2 * final <= hypot(0.0, 0.05) <= 0.8 * final


def stop_after(seconds: float) -> threading.Event:
    """Return a stop event that another thread sets after a real delay.

    Parameters
    ----------
    seconds : float
        Real time before the event is set.

    Returns
    -------
    threading.Event
        Event set from a timer thread.
    """
    event = threading.Event()
    timer = threading.Timer(seconds, event.set)
    timer.daemon = True
    timer.start()
    return event


def test_stop_before_acquisition_reads_nothing(lockin, driver):
    """A stop requested beforehand ends acquisition before settling or recording."""
    history = spy_calls(driver, ["settling_delay", "start"])
    stop = threading.Event()
    stop.set()
    with pytest.raises(MeasurementStopped):
        lockin.acquire(1.0, stop=stop)
    assert history == []


def test_stop_ends_a_long_settling_wait_promptly(lockin, driver):
    """A stop during a 150 s settling wait ends it without reading samples."""
    lockin.low_pass_filter = RCFilter(30.0, 1)
    history = spy_calls(driver, ["start", "measure_multiple"])
    started = time.perf_counter()
    with pytest.raises(MeasurementStopped):
        lockin.acquire(stop=stop_after(0.1))
    assert time.perf_counter() - started < 5.0
    assert history == []


def test_stop_ends_buffer_recording_and_pauses_storage(lockin, driver):
    """A stop while the buffer fills pauses storage and returns no record."""
    lockin.sample_rate = 1.0
    history = spy_calls(driver, ["start", "pause"])
    started = time.perf_counter()
    with pytest.raises(MeasurementStopped):
        lockin.acquire(1000.0, settling_time_constants=0, stop=stop_after(0.1))
    assert time.perf_counter() - started < 5.0
    assert ("start",) in history
    assert history[-1] == ("pause",)


def test_stop_ends_custom_auto_range_during_settling(lockin, driver):
    """A stop during custom ranging ends the candidate settling wait."""
    lockin.low_pass_filter = RCFilter(30.0, 1)
    lockin.auto_range_mode = "custom"
    history = spy_calls(driver, ["settling_delay"])
    started = time.perf_counter()
    with pytest.raises(MeasurementStopped):
        lockin.auto_range(stop=stop_after(0.1))
    assert time.perf_counter() - started < 5.0
    assert len(history) == 1
