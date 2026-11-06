"""Tests for lazy hardware driver registration and example assembly."""

import tomllib
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from eqe.instruments.adapters import registration
from eqe.instruments.adapters.common import DriverResource
from eqe.instruments.adapters.registration import (
    DP800Resource,
    Keithley2400Resource,
    MC2000BResource,
    SP2150Resource,
    SR830Resource,
    register_drivers,
)
from eqe.instruments.assembly import build_instruments
from eqe.instruments.config import load_config
from eqe.instruments.factories import Registries
from eqe.instruments.roles import (
    Chopper,
    CurrentToVoltageConverter,
    LEDDriver,
    LockInAmplifier,
    Monochromator,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = ROOT / "examples" / "hardware-instruments.toml"


class FakeInstalledDriver:
    """Record installed-driver connection arguments without hardware I/O."""

    def __init__(self, module_name, constructor_name, calls):
        """Remember the expected module and shared call log."""
        self.module_name = module_name
        self.constructor_name = constructor_name
        self.calls = calls

    def connect(self, resource_name, **options):
        """Record the VISA address and connection options."""
        self.calls.append(("connect", self.module_name, resource_name, options))

    def disconnect(self):
        """Record disconnection."""
        self.calls.append(("disconnect", self.module_name))


class AdapterRegistrationTests(unittest.TestCase):
    """Check configuration registration, validation, laziness, and sharing."""

    def setUp(self):
        """Load the canonical hardware configuration and register adapters."""
        self.config = load_config(EXAMPLE_CONFIG)
        self.registries = Registries()
        register_drivers(self.registries)

    def build(self, config=None):
        """Build the four configured roles and selected bias-light output."""
        return build_instruments(
            config or self.config,
            self.registries,
            led_driver_names=("bias_light",),
        )

    def replace_properties(self, name, properties, *, resource=None):
        """Return a configuration with one instrument's inputs replaced."""
        instruments = dict(self.config.instruments)
        current = instruments[name]
        changes = {"properties": properties}
        if resource is not None:
            changes["resource"] = resource
        instruments[name] = replace(current, **changes)
        return replace(self.config, instruments=instruments)

    def test_example_builds_five_logical_roles_without_import_or_connection(self):
        """Registration and assembly construct adapters without optional imports."""
        with patch.object(registration, "import_module") as importer:
            instruments = self.build()

        importer.assert_not_called()
        self.assertEqual(
            set(instruments.resources),
            {
                "monochromator",
                "lock_in",
                "led_supply",
                "bias_source",
                "chopper",
            },
        )
        self.assertEqual(
            set(instruments.adapters),
            {
                "monochromator",
                "lock_in",
                "bias_light",
                "converter",
                "chopper",
            },
        )
        self.assertEqual(set(instruments.led_drivers), {"bias_light"})
        self.assertIsInstance(instruments.monochromator, Monochromator)
        self.assertIsInstance(instruments.lock_in_amplifier, LockInAmplifier)
        self.assertIsInstance(
            instruments.current_to_voltage_converter, CurrentToVoltageConverter
        )
        self.assertIsInstance(instruments.chopper, Chopper)
        self.assertIsInstance(instruments.led_drivers["bias_light"], LEDDriver)
        self.assertIsInstance(instruments.resources["monochromator"], SP2150Resource)
        self.assertIsInstance(instruments.resources["lock_in"], SR830Resource)
        self.assertIsInstance(instruments.resources["led_supply"], DP800Resource)
        self.assertIsInstance(
            instruments.resources["bias_source"], Keithley2400Resource
        )
        self.assertIsInstance(instruments.resources["chopper"], MC2000BResource)
        for resource in instruments.resources.values():
            self.assertIsInstance(resource, DriverResource)
            self.assertFalse(resource.connected)
        self.assertIs(
            instruments.adapters["bias_light"]._resource,
            instruments.resources["led_supply"],
        )
        self.assertIs(
            instruments.adapters["converter"].resource,
            instruments.resources["bias_source"],
        )
        self.assertEqual(instruments.adapters["bias_light"]._channel, 1)

    def test_resource_driver_imports_expected_installed_symbols_only_on_connect(self):
        """Each resource loads its configured public symbol when connected."""
        instruments = self.build()
        calls = []
        modules = {
            "sp2150": ("sp2150", "sp2150"),
            "sr830": ("sr830", "SR830"),
            "dp800": ("dp800", "DP800"),
            "thorlabs_mc2000b": ("thorlabs_mc2000b", "MC2000B"),
            "keithley2400": ("keithley2400", "keithley2400"),
        }

        def import_fake(module_name):
            """Return a synthetic module exposing the expected constructor."""
            expected_module, symbol = modules[module_name]

            def construct():
                """Create a recorder representing the installed driver."""
                calls.append(("construct", expected_module, symbol))
                return FakeInstalledDriver(expected_module, symbol, calls)

            return SimpleNamespace(**{symbol: construct})

        with patch.object(
            registration, "import_module", side_effect=import_fake
        ) as importer:
            for resource in instruments.resources.values():
                resource.connect()

        self.assertEqual(importer.call_count, 5)
        self.assertEqual(
            set(call for call in calls if call[0] == "construct"),
            {
                ("construct", "sp2150", "sp2150"),
                ("construct", "sr830", "SR830"),
                ("construct", "dp800", "DP800"),
                ("construct", "keithley2400", "keithley2400"),
                ("construct", "thorlabs_mc2000b", "MC2000B"),
            },
        )
        by_resource = {
            "monochromator": ("sp2150", "ASRL1::INSTR"),
            "lock_in": ("sr830", "GPIB0::8::INSTR"),
            "led_supply": ("dp800", "TCPIP0::led-supply.example::INSTR"),
            "bias_source": ("keithley2400", "GPIB0::24::INSTR"),
            "chopper": ("thorlabs_mc2000b", "ASRL2::INSTR"),
        }
        connects = [call for call in calls if call[0] == "connect"]
        self.assertEqual(
            {(call[1], call[2], tuple(call[3].items())) for call in connects},
            {(module, address, ()) for module, address in by_resource.values()},
        )
        self.assertEqual(len(connects), 5)

    def test_unknown_properties_and_negative_installation_values_are_rejected(self):
        """Strict property schemas reject typos and nonpositive measurements."""
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            self.build(self.replace_properties("bias_light", {"channel": 1, "typo": 3}))
        with self.assertRaisesRegex(ValueError, "max_record_samples"):
            self.build(self.replace_properties("lock_in", {"max_record_samples": -1}))
        with self.assertRaisesRegex(ValueError, "shunt_resistance"):
            self.build(
                self.replace_properties(
                    "converter",
                    {"shunt_resistance": -100.0, "current_compliance": 0.01},
                )
            )
        with self.assertRaisesRegex(ValueError, "missing fields.*current_compliance"):
            self.build(
                self.replace_properties("converter", {"shunt_resistance": 1000.0})
            )

    def test_wrong_shared_resource_type_is_blocked(self):
        """The Keithley converter cannot borrow the DP800 LED supply resource."""
        config = self.replace_properties(
            "converter",
            {"shunt_resistance": 1000.0, "current_compliance": 0.01},
            resource="led_supply",
        )
        with self.assertRaisesRegex(
            TypeError, "expected resource Keithley2400Resource"
        ):
            self.build(config)

    def test_pyproject_declares_github_hardware_dependencies_without_local_paths(self):
        """The optional hardware extra refers to installed GitHub packages."""
        with (ROOT / "pyproject.toml").open("rb") as file:
            project = tomllib.load(file)
        dependencies = project["project"]["optional-dependencies"]["hardware"]
        self.assertEqual(len(dependencies), 5)
        for dependency in dependencies:
            with self.subTest(dependency=dependency):
                self.assertIn(" @ git+https://github.com/", dependency)
                self.assertNotIn("file:", dependency)
                self.assertNotIn("/workspaces/projects", dependency)
                self.assertNotIn("../", dependency)


if __name__ == "__main__":
    unittest.main()
