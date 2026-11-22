"""Hardware-free tests for explicit role and resource dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from eqe.instruments.adapters import mc2000b, sr830
from eqe.instruments.adapters.common import DriverResource
from eqe.instruments.adapters.dp800 import DP800Resource, VirtualDP800Resource
from eqe.instruments.adapters.keithley2400 import Keithley2400Resource
from eqe.instruments.adapters.mc2000b import MC2000BResource
from eqe.instruments.adapters.sp2150 import SP2150Resource, VirtualSP2150Resource
from eqe.instruments.adapters.sr830 import SR830Resource, VirtualSR830Resource
from eqe.instruments.assembly import build_instruments
from eqe.instruments.base import Resource
from eqe.instruments.config import InstrumentConfig, Mode, ResourceConfig, parse_config
from eqe.instruments.factories import (
    _shared_resource,
    create_chopper,
    create_current_to_voltage_converter,
    create_led_driver,
    create_lock_in_amplifier,
    create_monochromator,
)
from eqe.instruments.roles import LockInAmplifier
from tests.support.mc2000b import mock_native_package


def instrument(driver, mode=Mode.HARDWARE, properties=None, resource="resource"):
    """Create a compact instrument configuration for dispatch cases."""
    return InstrumentConfig(driver, mode, properties or {}, {}, resource)


def resource_config(driver):
    """Create an addressable resource configuration without connecting it."""
    return ResourceConfig(driver, {"resource_name": "fake-address"})


class NetworkControllerResource(Resource):
    """Represent a non-driver resource with its own connection schema."""

    driver_id = "network_controller"
    constructions = 0

    def __init__(self, host, port, device_id):
        """Validate network identity without opening a connection.

        Parameters
        ----------
        host : str
            Controller hostname or address.
        port : int
            Positive TCP port.
        device_id : str
            Controller-specific device identity.
        """
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a nonempty string")
        if isinstance(port, bool) or not isinstance(port, int) or port < 1:
            raise ValueError("port must be a positive integer")
        if not isinstance(device_id, str) or not device_id.strip():
            raise ValueError("device_id must be a nonempty string")
        type(self).constructions += 1
        self.host = host
        self.port = port
        self.device_id = device_id
        self.connected = False

    def connect(self):
        """Mark the resource connected without network activity."""
        self.connected = True

    def disconnect(self):
        """Mark the resource disconnected without network activity."""
        self.connected = False


class FactoryDispatchTests(unittest.TestCase):
    """Check role selection, resource compatibility, and construction limits."""

    def setUp(self):
        """Provide disconnected fake native metadata required by SR830 adapters."""
        metadata_driver = SimpleNamespace(buffer_capacity=97, harmonic_limits=(1, 123))
        self.driver_patches = (
            patch.object(sr830, "_create_driver", return_value=metadata_driver),
            patch.object(sr830, "_create_virtual_driver", return_value=metadata_driver),
        )
        for patcher in self.driver_patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        settings_patcher = patch.object(
            mc2000b, "_settings", return_value=mock_native_package()
        )
        settings_patcher.start()
        self.addCleanup(settings_patcher.stop)

    def test_role_factories_create_disconnected_resources_for_supported_ids(self):
        """Each supported implementation ID selects its resource in its role branch."""
        cases = (
            (create_lock_in_amplifier, "srs_sr830", SR830Resource, {}),
            (create_lock_in_amplifier, "virtual_sr830", VirtualSR830Resource, {}),
            (create_monochromator, "acton_sp2150", SP2150Resource, {}),
            (create_monochromator, "virtual_sp2150", VirtualSP2150Resource, {}),
            (create_led_driver, "rigol_dp800", DP800Resource, {"channel": 1}),
            (
                create_led_driver,
                "virtual_dp800",
                VirtualDP800Resource,
                {"channel": 1},
            ),
            (
                create_chopper,
                "thorlabs_mc2000b",
                MC2000BResource,
                {"optical_frequency_ratio": 1},
            ),
            (
                create_current_to_voltage_converter,
                "keithley_2400",
                Keithley2400Resource,
                {"shunt_resistance": 1000, "current_compliance": 1},
            ),
        )
        for factory, driver, expected_type, properties in cases:
            with self.subTest(driver=driver):
                cache = {}
                config = instrument(
                    driver,
                    Mode.VIRTUAL if driver.startswith("virtual_") else Mode.HARDWARE,
                    properties,
                )
                adapter = factory(
                    "test", config, resource_config(driver), resources=cache
                )
                resource = cache["resource"]
                self.assertIs(type(resource), expected_type)
                assert isinstance(resource, DriverResource)
                self.assertFalse(resource.connected)
                self.assertIsNotNone(adapter)

    def test_unknown_role_and_resource_driver_ids_are_rejected(self):
        """Role factories reject identifiers they do not implement."""
        with self.assertRaisesRegex(ValueError, "unknown LockInAmplifier driver"):
            create_lock_in_amplifier("lock", instrument("missing"))
        with self.assertRaisesRegex(ValueError, "unknown LockInAmplifier driver"):
            create_lock_in_amplifier(
                "lock", instrument("missing"), resource_config("missing")
            )

    def test_virtual_mode_and_resource_configuration_are_validated(self):
        """Resource-backed branches enforce mode, required fields, and driver match."""
        with self.assertRaisesRegex(ValueError, "requires mode 'virtual'"):
            create_lock_in_amplifier(
                "lock", instrument("virtual_sr830"), resource_config("virtual_sr830")
            )
        with self.assertRaisesRegex((TypeError, ValueError), "resource_name"):
            create_lock_in_amplifier(
                "lock",
                instrument("srs_sr830"),
                ResourceConfig("srs_sr830", {"resource_name": ""}),
            )
        with self.assertRaisesRegex(ValueError, "missing configuration"):
            create_lock_in_amplifier("lock", instrument("srs_sr830"))
        with self.assertRaisesRegex(ValueError, "requires a resource reference"):
            create_lock_in_amplifier(
                "lock",
                InstrumentConfig("srs_sr830", Mode.HARDWARE, {}, {}, None),
                resource_config("srs_sr830"),
            )
        with self.assertRaisesRegex(ValueError, "configured resource driver"):
            create_lock_in_amplifier(
                "lock", instrument("srs_sr830"), resource_config("acton_sp2150")
            )

    def test_cached_resource_type_and_shared_cache_are_checked(self):
        """Factories reuse compatible cached resources and reject incompatible entries."""
        cache = {}
        cfg = resource_config("srs_sr830")
        create_lock_in_amplifier(
            "first", instrument("srs_sr830", resource="shared"), cfg, resources=cache
        )
        shared_resource = cache["shared"]
        create_lock_in_amplifier(
            "second", instrument("srs_sr830", resource="shared"), cfg, resources=cache
        )
        self.assertIs(cache["shared"], shared_resource)
        with self.assertRaisesRegex(TypeError, "expected resource SR830Resource"):
            create_lock_in_amplifier(
                "third",
                instrument("srs_sr830", resource="shared"),
                cfg,
                resources={"shared": VirtualSR830Resource("wrong")},
            )

    def test_custom_resource_schema_uses_resource_driver_id_and_cache(self):
        """Custom resources use their schema and independent physical driver ID."""
        NetworkControllerResource.constructions = 0
        config = instrument("adapter_variant", resource="controller")
        resource_config = ResourceConfig(
            "network_controller",
            {"host": "controller.local", "port": 5025, "device_id": "sample"},
        )
        cache = {}
        first = _shared_resource(
            "adapter",
            config,
            resource_config,
            cache,
            NetworkControllerResource,
            Mode.HARDWARE,
        )
        second = _shared_resource(
            "adapter_variant",
            config,
            resource_config,
            cache,
            NetworkControllerResource,
            Mode.HARDWARE,
        )
        self.assertIs(first, second)
        self.assertIs(cache["controller"], first)
        self.assertEqual(NetworkControllerResource.constructions, 1)
        self.assertFalse(first.connected)
        self.assertEqual(
            (first.host, first.port, first.device_id),
            ("controller.local", 5025, "sample"),
        )

        mismatched = ResourceConfig("another_controller", resource_config.properties)
        with self.assertRaisesRegex(ValueError, "configured resource driver"):
            _shared_resource(
                "adapter",
                config,
                mismatched,
                {},
                NetworkControllerResource,
                Mode.HARDWARE,
            )

    def test_custom_resource_constructor_validates_each_property_without_io(self):
        """Every required custom resource field is checked during construction."""
        NetworkControllerResource.constructions = 0
        properties = {"host": "controller.local", "port": 5025, "device_id": "sample"}
        for key, invalid in (("host", ""), ("port", 0), ("device_id", "")):
            invalid_properties = {**properties, key: invalid}
            with (
                self.subTest(property=key),
                self.assertRaises(ValueError),
            ):
                NetworkControllerResource.from_properties(invalid_properties)
        self.assertEqual(NetworkControllerResource.constructions, 0)

    def test_installation_limits_are_validated_and_defaults_are_not_applied(self):
        """Lock-in limits validate at construction; configuration stays disconnected."""
        cache = {}
        adapter = create_lock_in_amplifier(
            "lock",
            instrument(
                "srs_sr830", properties={"max_record_samples": 100}, resource="lock"
            ),
            resource_config("srs_sr830"),
            resources=cache,
        )
        self.assertIsInstance(adapter, LockInAmplifier)
        self.assertEqual(adapter.max_record_samples, 100)
        self.assertFalse(cache["lock"].connected)
        with self.assertRaises((TypeError, ValueError)):
            create_lock_in_amplifier(
                "lock",
                instrument("srs_sr830", properties={"max_record_samples": -1}),
                resource_config("srs_sr830"),
            )
        with self.assertRaises(TypeError):
            create_led_driver(
                "led",
                instrument("rigol_dp800", properties={"channel": "1"}),
                resource_config("rigol_dp800"),
            )

    def test_build_uses_configured_led_names_by_default(self):
        """Select the configured three-channel LED group unless explicitly overridden."""
        config = parse_config(
            {
                "resources": {
                    "supply": {
                        "driver": "virtual_dp800",
                        "properties": {"resource_name": "virtual-supply"},
                    }
                },
                "instruments": {
                    f"led_{channel}": {
                        "mode": "virtual",
                        "resource": "supply",
                        "properties": {"channel": channel},
                    }
                    for channel in (1, 2, 3)
                },
                "roles": {"led_drivers": ["led_1", "led_2", "led_3"]},
            }
        )
        selected = build_instruments(config)
        self.assertEqual(set(selected.led_drivers), {"led_1", "led_2", "led_3"})
        self.assertEqual(len(selected.resources), 1)
        self.assertIs(
            selected.adapters["led_1"].resource,
            selected.adapters["led_3"].resource,
        )
        self.assertEqual(build_instruments(config, led_driver_names=()).led_drivers, {})


if __name__ == "__main__":
    unittest.main()
