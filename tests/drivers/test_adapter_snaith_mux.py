"""Snaith multiplexer selector adapter against the native virtual driver."""

from typing import cast

import pytest
from snaith_mux import FirmwareError

from eqe.instruments.adapters.snaith_mux import (
    SnaithMuxDeviceSelector,
    SnaithMuxResource,
    VirtualSnaithMuxResource,
)
from tests.support.drivers import spy_calls


@pytest.fixture
def resource():
    """Provide a disconnected virtual controller with slots A and B installed.

    Returns
    -------
    VirtualSnaithMuxResource
        Resource owning the native virtual driver.
    """
    resource = VirtualSnaithMuxResource(
        "mux.example", port=4321, timeout=2.5, slots=("A", "B")
    )
    yield resource
    resource.disconnect()


def selector(resource, mapping):
    """Create a selector over the resource with a logical route mapping.

    Parameters
    ----------
    resource : SnaithMuxResource
        Borrowed controller resource.
    mapping : mapping
        Logical slot -> device number -> native (slot, pixel) routes.

    Returns
    -------
    SnaithMuxDeviceSelector
        Adapter performing no I/O at construction.
    """
    return SnaithMuxDeviceSelector("mux", resource, mapping=mapping)


def test_resource_construction_is_passive_and_connect_applies_options(resource):
    """Construct without I/O and pass the configured timeout to the driver."""
    assert not resource.connected
    assert resource.driver_id == "virtual_snaith_mux"
    resource.connect()
    assert resource.connected
    assert resource.driver.timeout == 2.5
    resource.disconnect()
    assert not resource.connected


def test_hardware_resource_construction_is_passive():
    """The physical resource validates fields and opens no socket."""
    hardware = SnaithMuxResource("mux.example", port=4321, timeout=2.5)
    assert not hardware.connected
    assert hardware.driver_id == "snaith_mux"
    with pytest.raises(ValueError):
        SnaithMuxResource("mux example")


def test_reset_is_explicitly_unsupported(resource):
    """The firmware has no reset command."""
    with pytest.raises(NotImplementedError):
        resource.reset()


@pytest.mark.parametrize(
    "invalid", [("a", 1), ("AA", 1), ("A", 0), ("A", True), ("A", 3)]
)
def test_selection_is_validated_before_io(resource, invalid):
    """Reject malformed and unmapped logical selections without commands."""
    resource.connect()
    history = spy_calls(resource.driver, ["deselect_all", "select_pixel"])
    mux = selector(resource, {"A": {1: ("A", 1), 2: ("A", 2)}})
    with pytest.raises((TypeError, ValueError)):
        mux.selection = invalid
    with pytest.raises(TypeError):
        mux.validate_selection("0:0")
    assert history == []


def test_selection_deselects_first_and_getter_derives_native_state(resource):
    """Issue all-off first, then read the selection back from native state."""
    mux = selector(resource, {"B": {1: ("A", 3)}})
    resource.connect()
    mux.initialize()
    history = spy_calls(resource.driver, ["deselect_all", "select_pixel"])
    mux.selection = ("B", 1)
    assert history == [("deselect_all",), ("select_pixel", "A", 3)]
    assert resource.driver.commanded_selection == ("A", 3)
    assert mux.selection == ("B", 1)


def test_all_off_and_unknown_native_selection_raise(resource):
    """Do not report a selection when native state is unknown, off, or unmapped."""
    mux = selector(resource, {"A": {1: ("A", 1)}})
    resource.connect()
    with pytest.raises(RuntimeError):
        _ = mux.selection
    resource.driver.deselect_all()
    with pytest.raises(RuntimeError):
        _ = mux.selection
    resource.driver.select_pixel("B", 8)
    with pytest.raises(RuntimeError, match="No logical"):
        _ = mux.selection


def test_native_selection_failure_invalidates_connection(resource):
    """A firmware rejection disconnects, and no selection is reported."""
    mux = selector(resource, {"A": {1: ("C", 1)}})
    resource.connect()
    with pytest.raises(FirmwareError):
        mux.selection = ("A", 1)
    assert not resource.connected
    with pytest.raises(RuntimeError, match="disconnected"):
        _ = mux.selection


def test_cleanup_deselects_when_connected_and_is_safe_when_disconnected(resource):
    """Deselect the borrowed controller without closing it."""
    mux = selector(resource, {"A": {1: ("A", 1)}})
    mux.cleanup()
    resource.connect()
    mux.selection = ("A", 1)
    mux.cleanup()
    assert resource.driver.commanded_selection == (None, 0)
    assert resource.connected


def test_mapping_accepts_toml_keys_and_is_copied(resource):
    """Normalize TOML keys and keep route configuration immutable."""
    mapping: dict[object, object] = {
        "A": {"1": ["A", 1], "2": ["A", 2]},
        "B": {"1": ["C", 3]},
    }
    mux = selector(resource, mapping)
    slot_mapping = cast(dict[str, object], mapping["A"])
    cast(list[object], slot_mapping["1"])[1] = 2
    with pytest.raises(TypeError):
        cast(dict[int, tuple[str, int]], mux._mapping["A"])[1] = ("A", 2)
    assert mux._mapping["A"][1] == ("A", 1)
    assert mux.validate_selection(("B", 1)) == ("B", 1)


@pytest.mark.parametrize(
    "mapping",
    [
        {"a": {1: ("A", 1)}},
        {"A": {1: ("A", 1), 2: ("A", 1)}},
        {"A": {1: ("I", 1)}},
        {"A": {1: ("A", 0)}},
        {"A": {1: ("A", 9)}},
        {"A": {}},
        {},
    ],
)
def test_mapping_rejects_unsupported_or_ambiguous_routes(resource, mapping):
    """Reject bad logical keys, duplicate targets, and unaddressable routes."""
    with pytest.raises(ValueError):
        selector(resource, mapping)
