"""Hardware-free tests for concrete adapter dispatch and assembly."""

import sys
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

from eqe.instruments.adapters import dp800, keithley2400, mc2000b, sp2150, sr830
from eqe.instruments.adapters.common import DriverResource
from eqe.instruments.adapters.dp800 import DP800LEDDriver, DP800Resource
from eqe.instruments.adapters.keithley2400 import Keithley2400Resource
from eqe.instruments.adapters.mc2000b import MC2000BResource
from eqe.instruments.adapters.sp2150 import SP2150Resource
from eqe.instruments.adapters.sr830 import SR830Resource
from eqe.instruments.assembly import build_instruments
from eqe.instruments.config import (
    InstrumentConfig,
    Mode,
    ResourceConfig,
    load_config,
    parse_config,
)
from eqe.instruments.factories import (
    create_chopper,
    create_current_to_voltage_converter,
    create_led_driver,
    create_lock_in_amplifier,
    create_monochromator,
)
from eqe.instruments.roles import (
    Chopper,
    CurrentToVoltageConverter,
    LEDDriver,
    LockInAmplifier,
    Monochromator,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = ROOT / "examples" / "hardware-instruments.toml"


class AdapterDispatchTests(unittest.TestCase):
    """Check selected role assembly, resource sharing, and deferred dependencies."""

    def setUp(self):
        """Load the documented hardware template."""
        self.config = load_config(EXAMPLE_CONFIG)

    def build(self, config=None, *, leds=("bias_light",), overrides=None):
        """Assemble the configured singular roles and selected LED outputs."""
        return build_instruments(
            config or self.config,
            led_driver_names=leds,
            overrides=overrides,
        )

    def replace_instrument(self, name, *, properties=None, resource=None, mode=None):
        """Return the example configuration with one instrument changed."""
        instruments = dict(self.config.instruments)
        item = instruments[name]
        changes = {}
        if properties is not None:
            changes["properties"] = properties
        if resource is not None:
            changes["resource"] = resource
        if mode is not None:
            changes["mode"] = mode
        instruments[name] = replace(item, **changes)
        return replace(self.config, instruments=instruments)

    def test_example_assembles_each_role_without_importing_or_connecting_drivers(self):
        """Construction chooses concrete adapters but makes no driver import or I/O."""
        with (
            patch.object(sr830, "_create_driver", side_effect=AssertionError),
            patch.object(sp2150, "_create_driver", side_effect=AssertionError),
            patch.object(dp800, "_create_driver", side_effect=AssertionError),
            patch.object(keithley2400, "_create_driver", side_effect=AssertionError),
            patch.object(mc2000b, "_create_driver", side_effect=AssertionError),
        ):
            instruments = self.build()

        self.assertEqual(
            set(instruments.resources),
            {"monochromator", "lock_in", "led_supply", "bias_source", "chopper"},
        )
        self.assertEqual(
            set(instruments.adapters),
            {"monochromator", "lock_in", "bias_light", "converter", "chopper"},
        )
        self.assertIsInstance(instruments.monochromator, Monochromator)
        self.assertIsInstance(instruments.lock_in_amplifier, LockInAmplifier)
        self.assertIsInstance(
            instruments.current_to_voltage_converter, CurrentToVoltageConverter
        )
        self.assertIsInstance(instruments.chopper, Chopper)
        self.assertIsInstance(instruments.led_drivers["bias_light"], LEDDriver)
        for name, expected in {
            "monochromator": SP2150Resource,
            "lock_in": SR830Resource,
            "led_supply": DP800Resource,
            "bias_source": Keithley2400Resource,
            "chopper": MC2000BResource,
        }.items():
            self.assertIs(type(instruments.resources[name]), expected)
            self.assertIsInstance(instruments.resources[name], DriverResource)
            self.assertFalse(instruments.resources[name].connected)
        self.assertEqual(instruments.led_drivers["bias_light"]._channel, 1)
        self.assertIs(
            instruments.adapters["bias_light"]._resource,
            instruments.resources["led_supply"],
        )

    def test_resource_connect_import_is_deferred_and_dependency_error_is_contextual(
        self,
    ):
        """A missing native package fails only when its selected resource connects."""
        instruments = self.build(leds=())
        with self.assertRaisesRegex(ImportError, r"SR830Resource.*eqe\[hardware\]"):
            with patch.object(
                sr830,
                "_create_driver",
                side_effect=ModuleNotFoundError("missing driver", name="srs_sr830"),
            ):
                instruments.resources["lock_in"].connect()
        self.assertFalse(instruments.resources["lock_in"].connected)

    def test_shared_led_supply_and_channel_checks(self):
        """Selected LED channels share one supply and cannot duplicate a channel."""
        config = parse_config(
            {
                "resources": {
                    "supply": {
                        "driver": "rigol_dp800",
                        "properties": {"resource_name": "fake"},
                    }
                },
                "instruments": {
                    "red": {
                        "driver": "rigol_dp800",
                        "mode": "hardware",
                        "resource": "supply",
                        "properties": {"channel": 1},
                    },
                    "blue": {
                        "driver": "rigol_dp800",
                        "mode": "hardware",
                        "resource": "supply",
                        "properties": {"channel": 2},
                    },
                    "unused": {
                        "driver": "rigol_dp800",
                        "mode": "hardware",
                        "resource": "supply",
                        "properties": {"channel": 3},
                    },
                },
            }
        )
        assembled = build_instruments(config, led_driver_names=("red", "blue"))
        self.assertEqual(set(assembled.resources), {"supply"})
        self.assertIs(
            cast(DP800LEDDriver, assembled.led_drivers["red"])._resource,
            cast(DP800LEDDriver, assembled.led_drivers["blue"])._resource,
        )
        duplicate = parse_config(
            {
                "resources": {
                    "supply": {
                        "driver": "rigol_dp800",
                        "properties": {"resource_name": "fake"},
                    }
                },
                "instruments": {
                    "red": {
                        "driver": "rigol_dp800",
                        "mode": "hardware",
                        "resource": "supply",
                        "properties": {"channel": 1},
                    },
                    "blue": {
                        "driver": "rigol_dp800",
                        "mode": "hardware",
                        "resource": "supply",
                        "properties": {"channel": 1},
                    },
                },
            }
        )
        with self.assertRaisesRegex(ValueError, "duplicate LED channel"):
            build_instruments(duplicate, led_driver_names=("red", "blue"))

    def test_configured_record_limit_and_raw_defaults_and_overrides(self):
        """Installation limits are enforced while defaults and overrides remain inputs."""
        config = self.replace_instrument(
            "lock_in", properties={"max_record_samples": 100}
        )
        config = replace(
            config,
            instruments={
                **config.instruments,
                "lock_in": replace(
                    config.instruments["lock_in"], defaults={"sample_rate": "raw"}
                ),
            },
        )
        assembled = self.build(
            config, overrides={"lock_in": {"sample_rate": "override"}}
        )
        self.assertEqual(assembled.lock_in_amplifier.max_record_samples, 100)
        self.assertEqual(assembled.settings["lock_in"], {"sample_rate": "override"})
        self.assertFalse(assembled.resources["lock_in"].connected)
        invalid = self.replace_instrument(
            "lock_in", properties={"max_record_samples": -1}
        )
        with self.assertRaisesRegex(ValueError, "max_record_samples"):
            self.build(invalid)

    def test_missing_resources_roles_selections_and_properties_fail_clearly(self):
        """Assembly rejects unresolved references, unknown selections, and invalid values."""
        missing = self.replace_instrument("lock_in", resource="absent")
        with self.assertRaisesRegex(ValueError, "unknown resource"):
            self.build(missing, leds=())
        with self.assertRaisesRegex(ValueError, "Unknown selected instrument"):
            build_instruments(self.config, led_driver_names=("absent",))
        with self.assertRaisesRegex(ValueError, "configured resource driver"):
            self.build(self.replace_instrument("converter", resource="led_supply"))
        bad_led = self.replace_instrument("bias_light", properties={"channel": "one"})
        with self.assertRaisesRegex(TypeError, "channel"):
            self.build(bad_led)

    def test_virtual_dispatch_requires_virtual_mode_and_virtual_resource(self):
        """A valid virtual lock-in uses its virtual resource class and mode."""
        config = parse_config(
            {
                "resources": {
                    "lock": {
                        "driver": "virtual_sr830",
                        "properties": {"resource_name": "sim"},
                    }
                },
                "instruments": {
                    "lock": {
                        "driver": "virtual_sr830",
                        "mode": "virtual",
                        "resource": "lock",
                    }
                },
                "roles": {"lock_in_amplifier": "lock"},
            }
        )
        assembled = build_instruments(config)
        assert assembled.lock_in_amplifier is not None
        self.assertEqual(assembled.lock_in_amplifier.mode.value, "virtual")
        self.assertTrue(assembled.contains_simulation)
        with self.assertRaisesRegex(ValueError, "requires mode 'virtual'"):
            build_instruments(
                parse_config(
                    {
                        "resources": {
                            "lock": {
                                "driver": "virtual_sr830",
                                "properties": {"resource_name": "sim"},
                            }
                        },
                        "instruments": {
                            "lock": {
                                "driver": "virtual_sr830",
                                "mode": "hardware",
                                "resource": "lock",
                            }
                        },
                        "roles": {"lock_in_amplifier": "lock"},
                    }
                )
            )

    def test_resources_import_native_classes_and_delegate_connection(self):
        """Role-selected resources import drivers and forward connection options."""
        cases = (
            ("srs_sr830", "sr830", "SR830", create_lock_in_amplifier, {}),
            ("acton_sp2150", "sp2150", "sp2150", create_monochromator, {}),
            ("rigol_dp800", "dp800", "DP800", create_led_driver, {"channel": 1}),
            (
                "thorlabs_mc2000b",
                "thorlabs_mc2000b",
                "MC2000B",
                create_chopper,
                {"optical_frequency_ratio": 1},
            ),
            (
                "keithley_2400",
                "keithley2400",
                "keithley2400",
                create_current_to_voltage_converter,
                {"shunt_resistance": 1000, "current_compliance": 1},
            ),
            (
                "virtual_sr830",
                "virtual_sr830",
                "VirtualSR830",
                create_lock_in_amplifier,
                {},
            ),
            ("virtual_sp2150", "virtual_sp2150", "sp2150", create_monochromator, {}),
            (
                "virtual_dp800",
                "virtual_dp800",
                "DP800",
                create_led_driver,
                {"channel": 1},
            ),
        )
        for identifier, module, symbol, factory, properties in cases:
            with self.subTest(driver=identifier):
                native = Mock()
                constructor = Mock(return_value=native)
                mode = (
                    Mode.VIRTUAL if identifier.startswith("virtual_") else Mode.HARDWARE
                )
                instrument = InstrumentConfig(
                    identifier, mode, properties, {}, "device"
                )
                resource_config = ResourceConfig(
                    identifier,
                    {
                        "resource_name": "fake",
                        "connect_options": {"timeout": 1500},
                    },
                )
                resources = {}
                with patch.dict(
                    sys.modules, {module: SimpleNamespace(**{symbol: constructor})}
                ):
                    factory("device", instrument, resource_config, resources=resources)
                    resource = resources["device"]
                    constructor.assert_not_called()
                    resource.connect()
                    constructor.assert_called_once_with()
                    native.connect.assert_called_once_with("fake", timeout=1500)
                    resource.disconnect()
                    native.disconnect.assert_called_once_with()

    def test_optional_hardware_dependencies_remain_github_extras(self):
        """Packaging keeps the five optional native drivers as remote dependencies."""
        with (ROOT / "pyproject.toml").open("rb") as file:
            dependencies = tomllib.load(file)["project"]["optional-dependencies"][
                "hardware"
            ]
        self.assertEqual(len(dependencies), 5)
        for dependency in dependencies:
            self.assertIn(" @ git+https://github.com/", dependency)
            self.assertNotIn("file:", dependency)
            self.assertNotIn("/workspaces/projects", dependency)


if __name__ == "__main__":
    unittest.main()
