"""Tests for the resource-free direct device selector."""

from collections.abc import Mapping
from typing import Any, cast

import pytest

from eqe.instruments import InstrumentSession, Mode, build_instruments
from eqe.instruments.adapters.direct import DirectDeviceSelector
from eqe.instruments.config import parse_config


def direct_config(mapping: object) -> dict[str, Any]:
    """Return raw configuration with only a direct device selector.

    Parameters
    ----------
    mapping : object
        Value for the selector's mapping property.

    Returns
    -------
    dict
        Decoded TOML-like configuration.
    """
    return {
        "instruments": {
            "device_selector": {
                "driver": "direct",
                "mode": "hardware",
                "properties": {"mapping": mapping},
            }
        }
    }


class DirectSelectorTests:
    """Check mapping validation, selection, and assembly without hardware."""

    def test_selects_only_mapped_devices_without_io(self) -> None:
        """Record mapped selections and reject everything else before storing."""
        selector = DirectDeviceSelector("mux", mapping={"A": [3, 1, 2]})
        assert selector.resource is None
        assert selector.mode is Mode.HARDWARE
        with pytest.raises(RuntimeError, match="No DUT selection"):
            _ = selector.selection
        selector.selection = ("A", 2)
        assert selector.selection == ("A", 2)
        for value in (("A", 4), ("B", 1)):
            with pytest.raises(ValueError, match="configured mapping"):
                selector.selection = value
        with pytest.raises(TypeError):
            selector.selection = cast(tuple[str, int], ("A", "1"))
        assert selector.selection == ("A", 2)
        selector.cleanup()
        with pytest.raises(RuntimeError):
            _ = selector.selection

    @pytest.mark.parametrize(
        ("mapping", "error"),
        [
            ({}, ValueError),
            ({"A": []}, ValueError),
            ({"a": [1]}, ValueError),
            ({"AB": [1]}, ValueError),
            ({"A": [0]}, ValueError),
            ({"A": [1, 1]}, ValueError),
            ({"A": [True]}, TypeError),
            ({"A": "12"}, TypeError),
            ({"A": {1: ["A", 1]}}, TypeError),
            ([["A", [1]]], TypeError),
        ],
    )
    def test_rejects_invalid_mappings(
        self, mapping: object, error: type[Exception]
    ) -> None:
        """Validate the mapping during construction, without I/O.

        Parameters
        ----------
        mapping : object
            Invalid mapping candidate.
        error : type
            Expected exception type.
        """
        with pytest.raises(error):
            DirectDeviceSelector("mux", mapping=cast(Mapping[object, object], mapping))

    def test_assembles_as_device_selector_without_resource(self) -> None:
        """Infer the role, build without drivers, and run a session lifecycle."""
        config = parse_config(direct_config({"A": [1, 2, 3, 4, 5, 6]}))
        assert config.roles == {"device_selector": "device_selector"}
        instruments = build_instruments(config)
        assert instruments.resources == {}
        selector = instruments.device_selector
        assert isinstance(selector, DirectDeviceSelector)
        with InstrumentSession(instruments):
            selector.selection = ("A", 6)
            assert selector.selection == ("A", 6)

    def test_rejects_a_resource_reference(self) -> None:
        """The direct selector has nothing to connect to."""
        raw = direct_config({"A": [1]})
        raw["resources"] = {"mux": {"driver": "snaith_mux"}}
        raw["instruments"]["device_selector"]["resource"] = "mux"
        with pytest.raises(ValueError, match="takes no resource"):
            build_instruments(parse_config(raw))
