"""Hardware-free tests for concrete adapter dispatch and assembly."""

import importlib
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest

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
from tests.support.configuration import hardware_config

ROOT = Path(__file__).resolve().parents[2]


class AdapterDispatchTests:
    """Check selected role assembly, resource sharing, and deferred dependencies."""

    def setup_method(self):
        """Create the repository-owned hardware installation fixture."""
        self.config = hardware_config()

    def build(self, config=None, *, leds=("bias_light",)):
        """Assemble the configured singular roles and selected LED outputs."""
        return build_instruments(
            config or self.config,
            led_driver_names=leds,
        )

    def replace_instrument(self, name, *, properties=None, resource=None, mode=None):
        """Return the fixture configuration with one instrument changed."""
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

    def test_fixture_assembles_roles_without_connecting_drivers(self):
        """Construction selects adapters and reads only SR830 native capabilities."""
        with (
            patch.object(sp2150, "_create_driver", side_effect=AssertionError),
            patch.object(dp800, "_create_driver", side_effect=AssertionError),
            patch.object(keithley2400, "_create_driver", side_effect=AssertionError),
            patch.object(mc2000b, "_create_driver", side_effect=AssertionError),
        ):
            instruments = self.build()

        assert set(instruments.resources) == {
            "monochromator",
            "lock_in",
            "led_supply",
            "bias_source",
            "chopper",
        }
        assert set(instruments.adapters) == {
            "monochromator",
            "lock_in",
            "bias_light",
            "converter",
            "chopper",
        }
        assert isinstance(instruments.monochromator, Monochromator)
        assert isinstance(instruments.lock_in_amplifier, LockInAmplifier)
        assert isinstance(
            instruments.current_to_voltage_converter, CurrentToVoltageConverter
        )
        assert isinstance(instruments.chopper, Chopper)
        assert isinstance(instruments.led_drivers["bias_light"], LEDDriver)
        for name, expected in {
            "monochromator": SP2150Resource,
            "lock_in": SR830Resource,
            "led_supply": DP800Resource,
            "bias_source": Keithley2400Resource,
            "chopper": MC2000BResource,
        }.items():
            assert type(instruments.resources[name]) is expected
            assert isinstance(instruments.resources[name], DriverResource)
            assert not instruments.resources[name].connected
        assert instruments.led_drivers["bias_light"]._channel == 1
        assert (
            instruments.adapters["bias_light"]._resource
            is instruments.resources["led_supply"]
        )

    def test_sr830_dependency_error_is_contextual_during_adapter_construction(
        self,
    ):
        """SR830 native metadata dependency failure retains installation guidance."""
        with pytest.raises(ImportError, match=r"SR830Resource.*eqe\[hardware\]"):
            with patch.object(
                sr830,
                "_create_driver",
                side_effect=ModuleNotFoundError("missing driver", name="srs_sr830"),
            ):
                self.build(leds=())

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
        assert set(assembled.resources) == {"supply"}
        assert (
            cast(DP800LEDDriver, assembled.led_drivers["red"])._resource
            is cast(DP800LEDDriver, assembled.led_drivers["blue"])._resource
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
        with pytest.raises(ValueError, match="duplicate LED channel"):
            build_instruments(duplicate, led_driver_names=("red", "blue"))

    def test_resource_reset_selection_and_configured_record_limit(self):
        """Assembly selects configured resources for reset and enforces installation limits."""
        config = self.replace_instrument(
            "lock_in", properties={"max_record_samples": 100}
        )
        config = replace(
            config,
            resources={
                **config.resources,
                "lock_in": replace(config.resources["lock_in"], reset=True),
            },
        )
        assembled = self.build(config)
        assert assembled.lock_in_amplifier.max_record_samples == 100
        assert set(assembled.reset_resources) == {
            "lock_in",
            "bias_source",
            "led_supply",
        }
        assert not assembled.resources["lock_in"].connected
        invalid = self.replace_instrument(
            "lock_in", properties={"max_record_samples": -1}
        )
        with pytest.raises(ValueError, match="max_record_samples"):
            self.build(invalid)

    def test_missing_resources_roles_selections_and_properties_fail_clearly(self):
        """Assembly rejects unresolved references, unknown selections, and invalid values."""
        missing = self.replace_instrument("lock_in", resource="absent")
        with pytest.raises(ValueError, match="unknown resource"):
            self.build(missing, leds=())
        with pytest.raises(ValueError, match="Unknown selected instrument"):
            build_instruments(self.config, led_driver_names=("absent",))
        with pytest.raises(ValueError, match="configured resource driver"):
            self.build(self.replace_instrument("converter", resource="led_supply"))
        bad_led = self.replace_instrument("bias_light", properties={"channel": "one"})
        with pytest.raises(TypeError, match="channel"):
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
            }
        )
        assembled = build_instruments(config)
        assert assembled.lock_in_amplifier is not None
        assert assembled.lock_in_amplifier.mode.value == "virtual"
        assert assembled.contains_simulation
        with pytest.raises(ValueError, match="requires mode 'virtual'"):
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
                    }
                )
            )

    @pytest.mark.parametrize(
        ("identifier", "native_class", "factory", "properties"),
        [
            ("srs_sr830", "sr830.SR830", create_lock_in_amplifier, {}),
            ("acton_sp2150", "sp2150.sp2150", create_monochromator, {}),
            ("rigol_dp800", "dp800.DP800", create_led_driver, {"channel": 1}),
            ("thorlabs_mc2000b", "thorlabs_mc2000b.MC2000B", create_chopper, {}),
            (
                "keithley_2400",
                "keithley2400.keithley2400",
                create_current_to_voltage_converter,
                {"shunt_resistance": 1000},
            ),
            (
                "virtual_sr830",
                "virtual_sr830.VirtualSR830",
                create_lock_in_amplifier,
                {},
            ),
            ("virtual_sp2150", "virtual_sp2150.sp2150", create_monochromator, {}),
            ("virtual_dp800", "virtual_dp800.DP800", create_led_driver, {"channel": 1}),
        ],
    )
    def test_resources_use_native_classes_and_delegate_connection(
        self, identifier, native_class, factory, properties
    ):
        """Resources construct the installed driver class and forward options."""
        mode = Mode.VIRTUAL if identifier.startswith("virtual_") else Mode.HARDWARE
        instrument = InstrumentConfig(identifier, mode, properties, "device")
        resource_config = ResourceConfig(
            identifier,
            {"resource_name": "fake", "connect_options": {"timeout": 1500}},
        )
        resources = {}
        factory("device", instrument, resource_config, resources=resources)
        resource = resources["device"]
        module_name, class_name = native_class.rsplit(".", 1)
        expected = getattr(importlib.import_module(module_name), class_name)
        # Only the SR830 adapter reads native metadata during construction.
        assert (resource._driver is not None) == identifier.endswith("sr830")
        native = resource.native_driver
        assert isinstance(native, expected)
        with (
            patch.object(native, "connect") as connect,
            patch.object(native, "disconnect") as disconnect,
        ):
            resource.connect()
            connect.assert_called_once_with("fake", timeout=1500)
            resource.disconnect()
            disconnect.assert_called_once_with()

    def test_optional_hardware_dependencies_remain_github_extras(self):
        """Packaging keeps the six optional native drivers as remote dependencies."""
        with (ROOT / "pyproject.toml").open("rb") as file:
            dependencies = tomllib.load(file)["project"]["optional-dependencies"][
                "hardware"
            ]
        assert len(dependencies) == 6
        for dependency in dependencies:
            assert " @ git+https://github.com/" in dependency
            assert "file:" not in dependency
            assert "/workspaces/projects" not in dependency
