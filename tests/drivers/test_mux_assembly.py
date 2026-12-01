"""Configuration dispatch and session ownership for Snaith mux selection."""

from dataclasses import replace

import pytest

from eqe.instruments import InstrumentSession, Mode, Resource, build_instruments
from eqe.instruments.adapters import snaith_mux
from eqe.instruments.config import ResourceConfig
from eqe.instruments.factories import create_device_selector
from tests.support.configuration import selector_config
from tests.support.drivers import spy_calls


def virtual_selector_config():
    """Return the selector installation switched to the virtual controller.

    Returns
    -------
    SystemConfig
        The selector_config mapping on a virtual controller with slots A and B.
    """
    config = selector_config()
    item = replace(
        config.instruments["device_selector"],
        driver="virtual_snaith_mux",
        mode=Mode.VIRTUAL,
    )
    controller = ResourceConfig(
        "virtual_snaith_mux", {"host": "virtual", "slots": ["A", "B"]}
    )
    return replace(
        config,
        instruments={"device_selector": item},
        resources={"device_selector": controller},
    )


def test_hardware_selector_builds_without_connecting():
    """The role factory constructs the TCP resource from host-based properties."""
    setup = build_instruments(selector_config())
    mux = setup.device_selector
    assert isinstance(mux, snaith_mux.SnaithMuxDeviceSelector)
    assert type(mux.resource) is snaith_mux.SnaithMuxResource
    assert mux.resource is setup.resources["device_selector"]
    assert not mux.resource.connected
    assert mux.attributes["selection"].dtype is tuple


def test_session_selects_pixels_then_deselects_before_disconnecting():
    """Selection is explicit; shutdown acknowledges all-off before closing."""
    setup = build_instruments(virtual_selector_config())
    mux = setup.device_selector
    assert isinstance(mux, snaith_mux.SnaithMuxDeviceSelector)
    assert type(mux.resource) is snaith_mux.VirtualSnaithMuxResource
    assert setup.contains_simulation
    with InstrumentSession(setup):
        history = spy_calls(mux.resource.driver, ["deselect_all", "disconnect"])
        mux.selection = ("A", 1)
        assert mux.selection == ("A", 1)
        mux.selection = ("B", 2)
        assert mux.selection == ("B", 2)
        assert mux.resource.driver.commanded_selection == ("B", 2)
    assert history[-2:] == [("deselect_all",), ("disconnect",)]
    assert not mux.resource.connected


@pytest.mark.parametrize(
    "selection", [("a", 1), ("AA", 1), (1, 1), ("A", 0), ("A", True), ("C", 1)]
)
def test_logical_selection_rejects_invalid_or_unmapped_selections(selection):
    """Validate slot letters, positive devices, and configured routes."""
    mux = build_instruments(selector_config()).device_selector
    assert mux is not None
    with pytest.raises((TypeError, ValueError)):
        mux.validate_selection(selection)


def test_hardware_dispatch_rejects_a_cached_virtual_resource():
    """A resource with a different driver identifier cannot be borrowed."""
    config = selector_config()
    cache: dict[str, Resource] = {
        "device_selector": snaith_mux.VirtualSnaithMuxResource("virtual")
    }
    with pytest.raises(TypeError, match="expected resource SnaithMuxResource"):
        create_device_selector(
            "mux",
            config.instruments["device_selector"],
            config.resources["device_selector"],
            resources=cache,
        )
