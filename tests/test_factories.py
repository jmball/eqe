"""Hardware-free tests for role factories, registries, and assembly."""

import unittest
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from eqe.instruments.assembly import Instruments, build_instruments
from eqe.instruments.attributes import instrument_attribute
from eqe.instruments.base import Resource
from eqe.instruments.config import InstrumentConfig, Mode, parse_config
from eqe.instruments.factories import (
    Registries,
    create_current_to_voltage_converter,
)
from eqe.instruments.roles import CurrentToVoltageConverter, LEDDriver


@dataclass(frozen=True)
class ConverterProperties:
    """Validated properties used to construct the fake current-to-voltage converter.

    Parameters
    ----------
    gain : float
        Initial current-to-voltage conversion gain in volts per ampere.
    """

    gain: float


@dataclass(frozen=True)
class ChannelProperties:
    """Validated channel selection for a fake LED output.

    Parameters
    ----------
    channel : int
        Physical channel identifier used for duplicate-assignment checks.
    """

    channel: int


class FakeResource(Resource):
    """Resource fake that tracks connection state and counts connection attempts."""

    def __init__(self):
        """Initialize an unconnected resource and clear its connection count."""
        self.connected = False
        self.connect_calls = 0

    def connect(self) -> None:
        """Mark the resource connected and count the connection attempt."""
        self.connected = True
        self.connect_calls += 1

    def disconnect(self) -> None:
        """Mark the resource disconnected."""
        self.connected = False


class WrongResource(Resource):
    """Resource fake used to exercise resource type validation."""

    def connect(self) -> None:
        """Implement the resource lifecycle interface without side effects."""
        pass

    def disconnect(self) -> None:
        """Implement the resource lifecycle interface without side effects."""
        pass


class FakeConverter(CurrentToVoltageConverter):
    """Converter fake that stores validated properties and initialization state."""

    def __init__(self, name, mode, properties, resource=None):
        """Store the adapter configuration without initializing or connecting it.

        Parameters
        ----------
        name : str
            Adapter name.
        mode : Mode
            Operating mode.
        properties : ConverterProperties
            Validated Converter properties.
        resource : Resource or None
            Optional backing resource.
        """
        super().__init__(name, mode)
        self.properties = properties
        self.resource = resource
        self._gain = properties.gain
        self.writes = []
        self.initialized = False

    @instrument_attribute(float, minimum=0.0)
    def gain(self) -> float:
        """Read the fake instrument gain.

        Returns
        -------
        float
            Current gain in volts per ampere.
        """
        return self._gain

    @gain.setter
    def gain(self, value: float) -> None:
        """Record and apply the gain setting.

        Parameters
        ----------
        value : float
            New gain value.
        """
        self.writes.append(value)
        self._gain = value

    def initialize(self) -> None:
        """Mark the fake adapter initialized without changing its settings."""
        self.initialized = True


class FakeLED(LEDDriver):
    """LED fake that retains its resource and initialization state."""

    def __init__(self, name, mode, properties, resource):
        """Store the adapter configuration without initializing it.

        Parameters
        ----------
        name : str
            Adapter name.
        mode : Mode
            Operating mode.
        properties : ChannelProperties
            Validated LED properties.
        resource : Resource
            Backing resource.
        """
        super().__init__(name, mode)
        self.properties = properties
        self.resource = resource
        self.initialized = False

    def initialize(self) -> None:
        """Mark the fake adapter initialized without changing its settings."""
        self.initialized = True


class FactoriesTests(unittest.TestCase):
    """Checks role factories, registries, and instrument assembly."""

    def setUp(self):
        """Create fresh driver registries for each test."""
        self.registries = Registries()

    @staticmethod
    def validate_converter(properties):
        """Validate and convert the fake converter gain property.

        Parameters
        ----------
        properties : Mapping[str, object]
            Driver properties expected to contain a positive numeric gain.

        Returns
        -------
        ConverterProperties
            Properties containing the gain as a float.

        Raises
        ------
        TypeError
            If gain is not numeric.
        ValueError
            If gain is missing or not positive.
        """
        if set(properties) != {"gain"}:
            raise ValueError("expected gain")
        gain = properties["gain"]
        if not isinstance(gain, (int, float)) or isinstance(gain, bool):
            raise TypeError("gain must be numeric")
        if gain <= 0:
            raise ValueError("gain must be positive")
        return ConverterProperties(float(gain))

    def register_converter(self, driver, mode, *, create=None):
        """Register a CurrentToVoltageConverter driver using this test case's property validator.

        Parameters
        ----------
        driver : str
            Driver name.
        mode : Mode
            Mode supported by the driver.
        create : callable or None
            Optional adapter constructor; defaults to the fake converter constructor.
        """
        self.registries.current_to_voltage_converter.register(
            driver,
            mode=mode,
            validate=self.validate_converter,
            create=create
            or (
                lambda name, mode, props, resource: FakeConverter(
                    name, mode, props, resource
                )
            ),
        )

    def config(
        self,
        driver="fake",
        mode=Mode.HARDWARE,
        properties=None,
        defaults=None,
        resource=None,
    ):
        """Create a configuration with convenient fake converter defaults.

        Parameters
        ----------
        driver : str
            Driver name.
        mode : Mode
            Instrument operating mode.
        properties : Mapping[str, object] or None
            Driver properties, defaulting to a one megaohm gain.
        defaults : Mapping[str, object] or None
            Instrument settings, defaulting to none.
        resource : str or None
            Optional resource reference.

        Returns
        -------
        InstrumentConfig
            Configuration populated with the supplied values.
        """
        return InstrumentConfig(
            driver, mode, properties or {"gain": 1e6}, defaults or {}, resource
        )

    @staticmethod
    def validate_channel(properties: Mapping[str, object]) -> ChannelProperties:
        """Validate and convert the fake LED channel property.

        Parameters
        ----------
        properties : Mapping[str, object]
            Driver properties expected to contain an integer channel.

        Returns
        -------
        ChannelProperties
            Validated channel selection.

        Raises
        ------
        TypeError
            If channel is not an integer.
        """
        channel = properties["channel"]
        if not isinstance(channel, int) or isinstance(channel, bool):
            raise TypeError("channel must be an integer")
        return ChannelProperties(channel)

    def test_factory_dispatches_role_and_separate_wrapper_is_callable(self):
        """Create the selected CurrentToVoltageConverter implementation without initializing it."""
        self.register_converter("fake", Mode.HARDWARE)
        config = self.config()
        adapter = create_current_to_voltage_converter(
            "current_to_voltage_converter",
            config,
            self.registries.current_to_voltage_converter,
        )
        self.assertIsInstance(adapter, CurrentToVoltageConverter)
        self.assertEqual(adapter.name, "current_to_voltage_converter")
        self.assertFalse(cast(FakeConverter, adapter).initialized)

    def test_rejects_wrong_return_type_name_and_mode(self):
        """Reject factories returning the wrong adapter type, identity, or mode."""
        self.register_converter(
            "wrong_type", Mode.HARDWARE, create=lambda *args: object()
        )
        with self.assertRaisesRegex(
            TypeError, "did not return CurrentToVoltageConverter"
        ):
            self.registries.current_to_voltage_converter.create(
                "current_to_voltage_converter", self.config("wrong_type")
            )

        self.register_converter(
            "wrong_name",
            Mode.HARDWARE,
            create=lambda name, mode, props, resource: FakeConverter(
                "other", mode, props
            ),
        )
        with self.assertRaisesRegex(ValueError, "inconsistent identity or mode"):
            self.registries.current_to_voltage_converter.create(
                "current_to_voltage_converter", self.config("wrong_name")
            )

        self.register_converter(
            "wrong_mode",
            Mode.HARDWARE,
            create=lambda name, mode, props, resource: FakeConverter(
                name, Mode.VIRTUAL, props
            ),
        )
        with self.assertRaisesRegex(ValueError, "inconsistent identity or mode"):
            self.registries.current_to_voltage_converter.create(
                "current_to_voltage_converter", self.config("wrong_mode")
            )

    def test_duplicate_registration_rejected(self):
        """Reject a duplicate driver registration for the same mode."""
        self.register_converter("fake", Mode.HARDWARE)
        with self.assertRaisesRegex(ValueError, "duplicate driver"):
            self.register_converter("fake", Mode.HARDWARE)

    def test_dependency_error_names_selected_driver_and_package(self):
        """Name the selected driver and missing package in dependency errors."""

        def validate(_properties):
            """Raise a missing-package error to exercise dependency reporting.

            Parameters
            ----------
            _properties : Mapping[str, object]
                Ignored installation properties passed by the registry.

            Raises
            ------
            ImportError
                Always raised with the missing optional package's name attached.
            """
            error = ImportError("missing")
            error.name = "optional-driver-package"
            raise error

        self.registries.current_to_voltage_converter.register(
            "optional",
            mode=Mode.HARDWARE,
            validate=validate,
            create=cast(Any, lambda *args: None),
        )
        with self.assertRaisesRegex(ImportError, "optional.*optional-driver-package"):
            self.registries.current_to_voltage_converter.create(
                "current_to_voltage_converter", self.config("optional")
            )

    def test_same_tia_pipeline_accepts_each_implementation_mode(self):
        """Run the CurrentToVoltageConverter registry pipeline for every instrument mode."""
        for mode in Mode:
            with self.subTest(mode=mode):
                registry = type(self.registries.current_to_voltage_converter)(
                    CurrentToVoltageConverter
                )
                registry.register(
                    "by_mode",
                    mode=mode,
                    validate=self.validate_converter,
                    create=lambda name, mode, props, resource: FakeConverter(
                        name, mode, props
                    ),
                )
                adapter = registry.create(
                    "current_to_voltage_converter", self.config("by_mode", mode)
                )
                self.assertIs(adapter.mode, mode)

    def test_property_validation_happens_before_construction(self):
        """Validate driver properties before invoking the adapter constructor."""
        created = []
        self.register_converter(
            "fake",
            Mode.HARDWARE,
            create=lambda *args: created.append(args),
        )
        with self.assertRaisesRegex(
            ValueError, "current_to_voltage_converter.properties: gain must be positive"
        ):
            self.registries.current_to_voltage_converter.create(
                "current_to_voltage_converter", self.config(properties={"gain": -1})
            )
        self.assertEqual(created, [])

    def test_resource_type_is_checked_and_driver_resource_requirement_enforced(self):
        """Check resource type and require configured resource references."""
        self.registries.current_to_voltage_converter.register(
            "resource_converter",
            mode=Mode.HARDWARE,
            validate=self.validate_converter,
            create=lambda name, mode, props, resource: FakeConverter(
                name, mode, props, resource
            ),
            resource_type=FakeResource,
        )
        config = self.config("resource_converter", resource="r")
        with self.assertRaisesRegex(TypeError, "expected resource FakeResource"):
            self.registries.current_to_voltage_converter.create(
                "current_to_voltage_converter", config, WrongResource()
            )
        with self.assertRaisesRegex(ValueError, "resource reference does not match"):
            self.registries.current_to_voltage_converter.prepare(
                "current_to_voltage_converter", self.config("resource_converter")
            )

    def test_assembly_rejects_resource_type_mismatch(self):
        """Reject assembly when a created resource has the wrong type."""
        self.registries.resources.register(
            "controller",
            validate=lambda props: dict(props),
            create=lambda props: FakeResource(),
        )
        self.registries.current_to_voltage_converter.register(
            "resource_converter",
            mode=Mode.HARDWARE,
            validate=self.validate_converter,
            create=lambda name, mode, props, resource: FakeConverter(
                name, mode, props, resource
            ),
            resource_type=WrongResource,
        )
        config = parse_config(
            {
                "resources": {"controller": {"driver": "controller"}},
                "instruments": {
                    "current_to_voltage_converter": {
                        "driver": "resource_converter",
                        "mode": "hardware",
                        "resource": "controller",
                        "properties": {"gain": 1e6},
                    }
                },
                "roles": {
                    "current_to_voltage_converter": "current_to_voltage_converter"
                },
            }
        )
        with self.assertRaisesRegex(TypeError, "expected resource WrongResource"):
            build_instruments(config, self.registries)

    def test_construction_does_not_connect_or_initialize(self):
        """Construct adapters without connecting, initializing, or writing settings."""
        self.register_converter("fake", Mode.HARDWARE)
        adapter = self.registries.current_to_voltage_converter.create(
            "current_to_voltage_converter", self.config()
        )
        fake_adapter = cast(FakeConverter, adapter)
        self.assertFalse(fake_adapter.initialized)
        self.assertEqual(fake_adapter.writes, [])

    def test_build_instruments_retains_inputs_without_writes_or_validation(
        self,
    ):
        """Merge ordinary configuration inputs without consulting hardware capabilities."""
        self.register_converter("fake", Mode.HARDWARE)
        config = parse_config(
            {
                "instruments": {
                    "current_to_voltage_converter": {
                        "driver": "fake",
                        "mode": "hardware",
                        "properties": {"gain": 2e6},
                        "defaults": {"gain": 3e6},
                    }
                },
                "roles": {
                    "current_to_voltage_converter": "current_to_voltage_converter"
                },
            }
        )
        assembled = build_instruments(
            config,
            self.registries,
            overrides={"current_to_voltage_converter": {"gain": 4e6}},
        )
        adapter = assembled.current_to_voltage_converter
        self.assertIsNotNone(adapter)
        fake_adapter = cast(FakeConverter, adapter)
        self.assertEqual(
            assembled.settings["current_to_voltage_converter"]["gain"], 4e6
        )
        self.assertEqual(fake_adapter.gain, 2e6)
        self.assertEqual(fake_adapter.writes, [])
        # Unsupported or invalid inputs do not become pending adapter state.
        assembled = build_instruments(
            config,
            self.registries,
            overrides={
                "current_to_voltage_converter": {"gain": "invalid", "unsupported": 7}
            },
        )
        self.assertEqual(
            assembled.settings["current_to_voltage_converter"]["gain"], "invalid"
        )
        self.assertEqual(
            assembled.settings["current_to_voltage_converter"]["unsupported"], 7
        )
        with self.assertRaises(TypeError):
            setattr(
                assembled.current_to_voltage_converter,
                "gain",
                assembled.settings["current_to_voltage_converter"]["gain"],
            )

        class FixedConverter(FakeConverter):
            """Converter fake exposing its installation gain without a connection."""

            @instrument_attribute(float)
            def gain(self) -> float:
                """Read the fixed current-to-voltage conversion gain.

                Returns
                -------
                float
                    Installed gain in volts per ampere.
                """
                return self._gain

        fixed = FixedConverter("fixed", Mode.HARDWARE, ConverterProperties(5.0))
        collection = Instruments({"fixed": fixed}, {}, {}, {}, {"fixed": {"gain": 4.0}})
        self.assertEqual(fixed.gain, 5.0)
        self.assertEqual(collection.settings["fixed"]["gain"], 4.0)
        with self.assertRaisesRegex(AttributeError, "read-only"):
            setattr(fixed, "gain", 4.0)

    def test_led_assembly_builds_shared_resource_once_and_only_selected_subset(self):
        """Build only selected LEDs while sharing a resource created once."""
        resource_calls = []
        self.registries.resources.register(
            "controller",
            validate=lambda props: dict(props),
            create=lambda props: resource_calls.append(props) or FakeResource(),
        )
        self.registries.led_drivers.register(
            "led_driver",
            mode=Mode.HARDWARE,
            validate=self.validate_channel,
            create=lambda name, mode, props, resource: FakeLED(
                name, mode, props, resource
            ),
            resource_type=FakeResource,
            channel=lambda props: props.channel,
        )
        config = parse_config(
            {
                "resources": {
                    "controller": {"driver": "controller"},
                    "unused": {"driver": "controller"},
                },
                "instruments": {
                    "red": {
                        "driver": "led_driver",
                        "mode": "hardware",
                        "resource": "controller",
                        "properties": {"channel": 1},
                    },
                    "blue": {
                        "driver": "led_driver",
                        "mode": "hardware",
                        "resource": "controller",
                        "properties": {"channel": 2},
                    },
                },
            }
        )
        assembled = build_instruments(
            config, self.registries, led_driver_names=["red", "blue"]
        )
        self.assertEqual(len(resource_calls), 1)
        red = cast(FakeLED, assembled.led_drivers["red"])
        blue = cast(FakeLED, assembled.led_drivers["blue"])
        self.assertIs(red.resource, blue.resource)
        self.assertEqual(set(assembled.resources), {"controller"})
        self.assertFalse(red.initialized)

    def test_unknown_selection_and_overrides_are_rejected(self):
        """Reject unknown selected instruments and overrides for unselected devices."""
        self.register_converter("fake", Mode.HARDWARE)
        config = parse_config(
            {
                "instruments": {
                    "current_to_voltage_converter": {
                        "driver": "fake",
                        "mode": "hardware",
                        "properties": {"gain": 1e6},
                    }
                },
                "roles": {
                    "current_to_voltage_converter": "current_to_voltage_converter"
                },
            }
        )
        with self.assertRaisesRegex(ValueError, "Unknown selected instrument"):
            build_instruments(config, self.registries, led_driver_names=["missing"])
        with self.assertRaisesRegex(ValueError, "Overrides reference unselected"):
            build_instruments(config, self.registries, overrides={"missing": {}})

    def test_duplicate_led_channels_rejected_even_for_distinct_driver_names(self):
        """Reject duplicate LED channels across different driver registrations."""
        self.registries.resources.register(
            "controller",
            validate=lambda props: dict(props),
            create=lambda props: FakeResource(),
        )
        for driver in ("led_one", "led_two"):
            self.registries.led_drivers.register(
                driver,
                mode=Mode.HARDWARE,
                validate=self.validate_channel,
                create=lambda name, mode, props, resource: FakeLED(
                    name, mode, props, resource
                ),
                resource_type=FakeResource,
                channel=lambda props: props.channel,
            )
        config = parse_config(
            {
                "resources": {"controller": {"driver": "controller"}},
                "instruments": {
                    "a": {
                        "driver": "led_one",
                        "mode": "hardware",
                        "resource": "controller",
                        "properties": {"channel": 1},
                    },
                    "b": {
                        "driver": "led_two",
                        "mode": "hardware",
                        "resource": "controller",
                        "properties": {"channel": 1},
                    },
                },
            }
        )
        with self.assertRaisesRegex(ValueError, "duplicate LED channel"):
            build_instruments(config, self.registries, led_driver_names=["a", "b"])


if __name__ == "__main__":
    unittest.main()
