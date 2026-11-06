"""Hardware-free example of assembling named instruments from TOML.

The adapters below are demonstration/test implementations only. They are not
production hardware drivers or simulation models.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import cast

from eqe.instruments import (
    CurrentToVoltageConverter,
    InstrumentSession,
    LEDDriver,
    Mode,
    Registries,
    Resource,
    ResourceRegistry,
    build_instruments,
    instrument_attribute,
    load_config,
    validate_fields,
)


@dataclass(frozen=True)
class DemoResourceConfig:
    """Validated configuration for the demonstration controller.

    This controller has no configurable properties.
    """


@dataclass(frozen=True)
class DemoLEDConfig:
    """One demo output's installation channel.

    Parameters
    ----------
    channel : int
        One-based channel number on the shared controller.
    """

    channel: int


@dataclass(frozen=True)
class DemoConverterConfig:
    """Fixed gain installed on the demonstration passive converter.

    Parameters
    ----------
    fixed_gain_v_per_a : float
        Fixed current-to-voltage conversion gain in volts per ampere.
    """

    fixed_gain_v_per_a: float


class DemoResource(Resource):
    """Connection state for demo channels; performs no I/O."""

    def __init__(self, config: DemoResourceConfig):
        """Create disconnected in-memory resource state without performing I/O.

        Parameters
        ----------
        config : DemoResourceConfig
            Validated resource configuration.
        """
        self.connected = False

    def connect(self) -> None:
        """Mark the demonstration resource connected."""
        self.connected = True

    def disconnect(self) -> None:
        """Mark the demonstration resource disconnected."""
        self.connected = False


class DemoLED(LEDDriver):
    """Independent in-memory channel borrowing a shared DemoResource."""

    def __init__(
        self, name: str, mode: Mode, config: DemoLEDConfig, resource: Resource
    ):
        """Create an in-memory LED channel borrowing its shared resource.

        Parameters
        ----------
        name : str
            Instrument name.
        mode : Mode
            Operating mode assigned by the registry.
        config : DemoLEDConfig
            Validated channel configuration.
        resource : Resource
            Shared controller resource; this output does not own it.
        """
        self.channel = config.channel
        self.resource = cast(DemoResource, resource)
        self._current = 0.0
        self._enabled = False
        super().__init__(name, mode)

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

    def __init__(self, name: str, mode: Mode, config: DemoConverterConfig):
        """Create a passive demo converter with its installation gain.

        Parameters
        ----------
        name : str
            Instrument name.
        mode : Mode
            Operating mode assigned by the registry.
        config : DemoConverterConfig
            Validated fixed-gain configuration.
        """
        self._gain = config.fixed_gain_v_per_a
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


def validate_demo_resource(properties: Mapping[str, object]) -> DemoResourceConfig:
    """Validate that the demonstration resource has no supplied properties.

    Parameters
    ----------
    properties : Mapping[str, object]
        Resource properties parsed from configuration.

    Returns
    -------
    DemoResourceConfig
        Empty validated configuration.

    Raises
    ------
    ValueError
        If an unexpected property is present.
    """
    validate_fields(properties, {}, {})
    return DemoResourceConfig()


def validate_demo_led(properties: Mapping[str, object]) -> DemoLEDConfig:
    """Validate a one-based demo channel before constructing an adapter.

    Parameters
    ----------
    properties : Mapping[str, object]
        LED properties parsed from configuration.

    Returns
    -------
    DemoLEDConfig
        Validated channel configuration.

    Raises
    ------
    ValueError
        If the channel property is missing, has the wrong type, or is below 1.
    """
    validate_fields(properties, {"channel": int})
    channel = cast(int, properties["channel"])
    if channel < 1:
        raise ValueError("channel must be at least 1")
    return DemoLEDConfig(channel)


def validate_demo_converter(properties: Mapping[str, object]) -> DemoConverterConfig:
    """Validate finite, positive fixed gain installation data.

    Parameters
    ----------
    properties : Mapping[str, object]
        Converter properties parsed from configuration.

    Returns
    -------
    DemoConverterConfig
        Validated gain configuration in V/A.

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
    return DemoConverterConfig(gain)


def make_registries() -> Registries:
    """Create registries for demonstration resources and instrument adapters.

    Returns
    -------
    Registries
        Registry collection containing the demo resource, LED, and passive converter
        factories.
    """
    registries = Registries(resources=ResourceRegistry())
    registries.resources.register(
        "demo_resource",
        validate=validate_demo_resource,
        create=DemoResource,
    )
    registries.led_drivers.register(
        "demo_led",
        mode=Mode.VIRTUAL,
        validate=validate_demo_led,
        create=lambda name, mode, config, resource: DemoLED(
            name, mode, config, cast(Resource, resource)
        ),
        resource_type=DemoResource,
        channel=lambda config: config.channel,
    )
    registries.current_to_voltage_converter.register(
        "demo_passive_converter",
        mode=Mode.VIRTUAL,
        validate=validate_demo_converter,
        create=lambda name, mode, config, resource: PassiveConverter(
            name, mode, config
        ),
    )
    return registries


def main() -> None:
    """Build the selected outputs, connect the demo resource, and apply settings."""
    config = load_config(Path(__file__).with_name("instruments.toml"))
    instruments = build_instruments(
        config,
        make_registries(),
        led_driver_names=("blue", "white"),
        overrides={"blue": {"current": 0.02}},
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
