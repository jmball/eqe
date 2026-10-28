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
    TIA,
    InstrumentSession,
    LEDOutput,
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
    """Validated configuration for the demonstration controller."""


@dataclass(frozen=True)
class DemoLEDConfig:
    """One demo output's installation channel."""

    channel: int


@dataclass(frozen=True)
class DemoTIAConfig:
    """Fixed gain installed on the demonstration passive TIA."""

    fixed_gain_v_per_a: float


class DemoResource(Resource):
    """Connection state for demo channels; performs no I/O."""

    def __init__(self, config: DemoResourceConfig):
        self.connected = False

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False


class DemoLED(LEDOutput):
    """Independent in-memory channel borrowing a shared DemoResource."""

    def __init__(
        self, name: str, mode: Mode, config: DemoLEDConfig, resource: Resource
    ):
        self.channel = config.channel
        self.resource = cast(DemoResource, resource)
        self._current = 0.0
        self._enabled = False
        super().__init__(name, mode)

    @instrument_attribute(float, unit="A", minimum=0.0)
    def current(self) -> float:
        return self._current

    @current.setter
    def current(self, value: float) -> None:
        self._current = value

    @instrument_attribute(bool)
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = value

    def initialize(self) -> None:
        if not self.resource.connected:
            raise RuntimeError("Demo resource was not connected")


class PassiveTIA(TIA):
    """Fixed-gain installation example; it neither measures nor models current."""

    def __init__(self, name: str, mode: Mode, config: DemoTIAConfig):
        self._gain = config.fixed_gain_v_per_a
        super().__init__(name, mode)

    @instrument_attribute(float, unit="V/A", minimum=0.0)
    def gain(self) -> float:
        return self._gain

    def initialize(self) -> None:
        pass


def validate_demo_resource(properties: Mapping[str, object]) -> DemoResourceConfig:
    """Reject unexpected resource properties."""
    validate_fields(properties, {}, {})
    return DemoResourceConfig()


def validate_demo_led(properties: Mapping[str, object]) -> DemoLEDConfig:
    """Validate a one-based demo channel before constructing an adapter."""
    validate_fields(properties, {"channel": int})
    channel = cast(int, properties["channel"])
    if channel < 1:
        raise ValueError("channel must be at least 1")
    return DemoLEDConfig(channel)


def validate_demo_tia(properties: Mapping[str, object]) -> DemoTIAConfig:
    """Validate finite, positive fixed gain installation data."""
    validate_fields(properties, {"fixed_gain_v_per_a": float})
    gain = cast(float, properties["fixed_gain_v_per_a"])
    if not isfinite(gain) or gain <= 0.0:
        raise ValueError("fixed_gain_v_per_a must be finite and positive")
    return DemoTIAConfig(gain)


def make_registries() -> Registries:
    """Create explicit registries for the demo-only adapters."""
    registries = Registries(resources=ResourceRegistry())
    registries.resources.register(
        "demo_resource",
        validate=validate_demo_resource,
        create=DemoResource,
    )
    registries.leds.register(
        "demo_led",
        mode=Mode.VIRTUAL,
        validate=validate_demo_led,
        create=lambda name, mode, config, resource: DemoLED(
            name, mode, config, cast(Resource, resource)
        ),
        resource_type=DemoResource,
        channel=lambda config: config.channel,
    )
    registries.tia.register(
        "demo_passive_tia",
        mode=Mode.VIRTUAL,
        validate=validate_demo_tia,
        create=lambda name, mode, config, resource: PassiveTIA(name, mode, config),
    )
    return registries


def main() -> None:
    """Build the selected outputs, connect the demo resource, and apply settings."""
    config = load_config(Path(__file__).with_name("instruments.toml"))
    instruments = build_instruments(
        config,
        make_registries(),
        led_names=("blue", "white"),
        overrides={"blue": {"current": 0.02}},
    )

    with InstrumentSession(instruments):
        # Apply requested settings explicitly; assembly and session do not apply them.
        for name, led in instruments.leds.items():
            settings = instruments.settings[name]
            demo_led = cast(DemoLED, led)
            demo_led.current = cast(float, settings["current"])
            demo_led.enabled = cast(bool, settings["enabled"])
            print(f"{name}: channel={demo_led.channel}, current={demo_led.current} A")

        tia = instruments.tia
        if tia is not None:
            fixed_gain = instruments.settings["passive_tia"]["gain"]
            demo_tia = cast(PassiveTIA, tia)
            print(
                f"TIA gain requirement validated: {fixed_gain} V/A; actual gain={demo_tia.gain} V/A"
            )


if __name__ == "__main__":
    main()
