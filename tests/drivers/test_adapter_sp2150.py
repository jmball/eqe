"""Acton SP-2150 monochromator adapter against the native virtual driver."""

import pytest

from eqe.instruments.adapters.sp2150 import SP2150Monochromator, VirtualSP2150Resource
from eqe.instruments.config import Mode
from tests.support.assertions import assert_borrowed_resource
from tests.support.drivers import spy_writes

POSITIONS = ("wavelength", "grating", "filter")


@pytest.fixture
def resource():
    """Provide a disconnected virtual SP-2150 resource, disconnected afterwards.

    Returns
    -------
    VirtualSP2150Resource
        Resource owning the native virtual driver.
    """
    resource = VirtualSP2150Resource("virtual-sp2150")
    yield resource
    resource.disconnect()


@pytest.fixture
def adapter(resource):
    """Create an adapter with grating and filter thresholds, without I/O.

    Parameters
    ----------
    resource : VirtualSP2150Resource
        Borrowed resource.

    Returns
    -------
    SP2150Monochromator
        Adapter with gratings split at 400/700 nm and filters at 500 nm.
    """
    adapter = SP2150Monochromator(
        "mono",
        resource,
        mode=Mode.VIRTUAL,
        grating_thresholds=(400.0, 700.0),
        filter_thresholds=(500.0,),
    )
    assert_borrowed_resource(adapter, resource)
    return adapter


@pytest.fixture
def writes(resource):
    """Connect the resource and record native position writes.

    Parameters
    ----------
    resource : VirtualSP2150Resource
        Resource to connect.

    Returns
    -------
    list of tuple
        Ordered (property, value) writes reaching the native driver.
    """
    resource.connect()
    return spy_writes(resource.driver, POSITIONS)


def test_constructor_does_not_connect(adapter, resource):
    """Construction validates installation data without I/O."""
    assert not resource.connected
    assert adapter.mode is Mode.VIRTUAL


def test_initialization_requires_connection_and_does_not_write(adapter, resource):
    """Initialization checks the shared resource but applies no settings."""
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.initialize()
    resource.connect()
    history = spy_writes(resource.driver, POSITIONS)
    adapter.initialize()
    assert history == []


def test_wavelength_selects_positions_then_moves(adapter, writes):
    """Wavelength assignment selects grating and filter before moving."""
    adapter.wavelength = 600.0
    assert writes == [("grating", 2), ("filter", 2), ("wavelength", 600.0)]
    assert adapter.wavelength == 600.0
    assert adapter.grating == 2
    assert adapter.filter == 2


def test_threshold_equality_selects_lower_position(adapter, writes):
    """A request exactly at a boundary remains on the lower position."""
    adapter.wavelength = 500.0
    assert writes == [("grating", 2), ("filter", 1), ("wavelength", 500.0)]


def test_explicit_positions_forward_to_driver(adapter, writes):
    """Explicit grating and filter writes pass through unchanged."""
    adapter.grating = 3
    adapter.filter = 4
    assert writes == [("grating", 3), ("filter", 4)]


def test_disconnected_access_fails_without_queuing(adapter, resource):
    """Disconnected settings access fails and does not queue writes."""
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.wavelength = 550.0
    with pytest.raises(RuntimeError, match="not connected"):
        _ = adapter.grating
    resource.connect()
    assert adapter.wavelength == 0.0


def test_invalid_wavelength_fails_before_driver_access(adapter, writes):
    """Invalid wavelength values do not make any native changes."""
    with pytest.raises(ValueError):
        adapter.wavelength = -1.0
    assert writes == []


@pytest.mark.parametrize("thresholds", [(500.0, 400.0), (float("inf"),), (-1.0,)])
def test_invalid_boundaries_are_rejected_at_construction(resource, thresholds):
    """Thresholds must be finite, nonnegative, and strictly increasing."""
    with pytest.raises(ValueError):
        SP2150Monochromator("mono", resource, grating_thresholds=thresholds)
