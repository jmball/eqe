"""Hardware-free example of manually assembling custom adapters from TOML.

The adapters below are demonstration-only implementations, not production
drivers or simulation models. Production adapter dispatch is demonstrated in
docs/concrete-adapters.md.
"""

from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from typing import cast

from eqe.instruments import (
    CurrentToVoltageConverter,
    Instruments,
    InstrumentSession,
    LEDDriver,
    Mode,
    Resource,
    instrument_attribute,
    load_config,
    validate_fields,
)


class DemoResource(Resource):
    """Connection state for demo channels; performs no I/O."""

    def __init__(self):
        """Create disconnected in-memory resource state without performing I/O."""
        self.connected = False

    def connect(self) -> None:
        """Mark the demonstration resource connected."""
        self.connected = True

    def disconnect(self) -> None:
        """Mark the demonstration resource disconnected."""
        self.connected = False


class DemoLED(LEDDriver):
    """Independent in-memory channel borrowing a shared DemoResource."""

    def __init__(self, name: str, mode: Mode, channel: int, resource: DemoResource):
        """Create an in-memory LED channel borrowing its shared resource.

        Parameters
        ----------
        name : str
            Instrument name.
        mode : Mode
            Operating mode supplied by configuration.
        channel : int
            One-based channel number on the shared controller.
        resource : Resource
            Shared controller resource; this output does not own it.
        """
        self.channel = channel
        self._current = 0.0
        self._enabled = False
        super().__init__(name, mode, resource=resource)

    @property
    def resource(self) -> DemoResource:
        """Return the shared demonstration controller without transferring ownership.

        Returns
        -------
        DemoResource
            Borrowed controller connected and disconnected by the session.
        """
        return cast(DemoResource, super().resource)

    @instrument_attribute(float, unit="A", minimum=0.0)
    def current(self) -> float:
        """Return the configured output current.

        Returns
        -------
        float
            Current in amperes.
        """
        return self._current

    @current.setter
    def current(self, value: float) -> None:
        """Set the output current in amperes.

        Parameters
        ----------
        value : float
            Requested current in amperes.
        """
        if not self.resource.connected:
            raise RuntimeError("Demo controller is disconnected")
        self._current = value

    @instrument_attribute(bool)
    def enabled(self) -> bool:
        """Return whether this demo output is enabled.

        Returns
        -------
        bool
            True if enabled, otherwise False.
        """
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        """Set whether this demo output is enabled.

        Parameters
        ----------
        value : bool
            Whether to enable the output.
        """
        if not self.resource.connected:
            raise RuntimeError("Demo controller is disconnected")
        self._enabled = value

    def initialize(self) -> None:
        """Require the shared resource to be connected before use.

        Raises
        ------
        RuntimeError
            If the resource has not been connected.
        """
        if not self.resource.connected:
            raise RuntimeError("Demo resource was not connected")


class PassiveConverter(CurrentToVoltageConverter):
    """Fixed-gain installation example; it neither measures nor models current."""

    def __init__(self, name: str, mode: Mode, gain: float):
        """Create a passive demo converter with its installation gain.

        Parameters
        ----------
        name : str
            Instrument name.
        mode : Mode
            Operating mode supplied by configuration.
        gain : float
            Fixed conversion gain in volts per ampere.
        """
        self._gain = gain
        super().__init__(name, mode)

    @instrument_attribute(float, unit="V/A", minimum=0.0)
    def gain(self) -> float:
        """Return the fixed current-to-voltage conversion gain.

        Returns
        -------
        float
            Gain in volts per ampere.
        """
        return self._gain

    def initialize(self) -> None:
        """Initialize the passive adapter; no hardware action is required."""
        pass


def validate_channel(properties: Mapping[str, object]) -> int:
    """Validate a one-based demo channel before connecting the resource.

    Parameters
    ----------
    properties : Mapping[str, object]
        LED properties parsed from configuration.

    Returns
    -------
    int
        Validated one-based channel number.

    Raises
    ------
    ValueError
        If the channel property is missing, has the wrong type, or is below 1.
    """
    validate_fields(properties, {"channel": int})
    channel = cast(int, properties["channel"])
    if channel < 1:
        raise ValueError("channel must be at least 1")
    return channel


def validate_gain(properties: Mapping[str, object]) -> float:
    """Validate finite, positive fixed gain installation data.

    Parameters
    ----------
    properties : Mapping[str, object]
        Converter properties parsed from configuration.

    Returns
    -------
    float
        Validated gain in V/A.

    Raises
    ------
    ValueError
        If the gain property is missing, has the wrong type, or is not finite
        and positive.
    """
    validate_fields(properties, {"fixed_gain_v_per_a": float})
    gain = cast(float, properties["fixed_gain_v_per_a"])
    if not isfinite(gain) or gain <= 0.0:
        raise ValueError("fixed_gain_v_per_a must be finite and positive")
    return gain


def main() -> None:
    """Build the selected outputs, connect the demo resource, and apply settings."""
    config = load_config(Path(__file__).with_name("instruments.toml"))
    # Validate every installation property before creating or connecting anything.
    resource_config = config.resources["demo_controller"]
    validate_fields(resource_config.properties, {}, {})
    blue_config = config.instruments["blue"]
    white_config = config.instruments["white"]
    converter_config = config.instruments["passive_converter"]
    blue_channel = validate_channel(blue_config.properties)
    white_channel = validate_channel(white_config.properties)
    converter_gain = validate_gain(converter_config.properties)

    resource = DemoResource()
    blue = DemoLED("blue", blue_config.mode, blue_channel, resource)
    white = DemoLED("white", white_config.mode, white_channel, resource)
    converter = PassiveConverter(
        "passive_converter", converter_config.mode, converter_gain
    )
    # Defaults and overrides remain inputs until explicitly assigned below.
    settings = {
        "blue": {**blue_config.defaults, "current": 0.02},
        "white": dict(white_config.defaults),
        "passive_converter": dict(converter_config.defaults),
    }
    instruments = Instruments(
        adapters={"blue": blue, "white": white, "passive_converter": converter},
        resources={"demo_controller": resource},
        roles=dict(config.roles),
        led_drivers={"blue": blue, "white": white},
        requested=settings,
    )

    with InstrumentSession(instruments):
        # Apply ordinary input values explicitly; setters validate and write them.
        for name, led in instruments.led_drivers.items():
            settings = instruments.settings[name]
            demo_led = cast(DemoLED, led)
            demo_led.current = cast(float, settings["current"])
            demo_led.enabled = cast(bool, settings["enabled"])
            print(f"{name}: channel={demo_led.channel}, current={demo_led.current} A")

        converter = instruments.current_to_voltage_converter
        if converter is not None:
            demo_converter = cast(PassiveConverter, converter)
            print(f"Installed converter gain: {demo_converter.gain} V/A")


if __name__ == "__main__":
    main()
