"""Integration checks against the installed hardware-driver distributions.

These tests execute the native public driver classes and EQE adapters over a
recording VISA resource. They never open a physical instrument.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import sys
import unittest
from platform import python_version
from types import SimpleNamespace
from unittest.mock import patch

from packaging.specifiers import SpecifierSet
from packaging.version import Version
from pyvisa.constants import InterfaceType

from tests.integration.support import EchoedChopperVisa, FakeSocket, FakeVisa


class InstalledDriverTests(unittest.TestCase):
    """Check public driver imports, metadata, and adapter delegation."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the installed public classes required by this CI job."""
        cls.sp_module = importlib.import_module("sp2150")
        cls.sr_module = importlib.import_module("sr830")
        cls.dp_module = importlib.import_module("dp800")
        cls.mc_module = importlib.import_module("thorlabs_mc2000b")
        cls.kt_module = importlib.import_module("keithley2400")
        cls.mux_module = importlib.import_module("snaith_mux")

    def test_installed_distributions_expose_native_public_classes(self) -> None:
        """Verify all hardware extras are installed and export expected APIs."""
        packages = importlib.metadata.packages_distributions()
        for package in (
            "sp2150",
            "sr830",
            "dp800",
            "thorlabs_mc2000b",
            "keithley2400",
            "snaith_mux",
        ):
            with self.subTest(package=package):
                self.assertTrue(
                    packages.get(package), f"No distribution owns {package}"
                )
                for distribution_name in packages[package]:
                    requires_python = importlib.metadata.metadata(
                        distribution_name
                    ).get("Requires-Python")
                    if requires_python:
                        self.assertTrue(
                            Version(python_version()) in SpecifierSet(requires_python),
                            f"{distribution_name} does not declare support for "
                            f"Python {sys.version_info.major}.{sys.version_info.minor}: "
                            f"{requires_python}",
                        )
        self.assertTrue(callable(self.sp_module.sp2150))
        self.assertTrue(callable(self.sr_module.SR830))
        self.assertTrue(callable(self.dp_module.DP800))
        self.assertTrue(callable(self.mc_module.MC2000B))
        self.assertTrue(callable(self.kt_module.keithley2400))
        self.assertTrue(callable(self.mux_module.SnaithMux))
        self.assertTrue(tuple(self.sr_module.settings.SampleRate))
        self.assertEqual(
            tuple(member.name for member in self.sr_module.settings.ReferenceTrigger),
            ("ZERO_CROSSING", "TTL_RISING_EDGE", "TTL_FALLING_EDGE"),
        )
        self.assertEqual(
            tuple(member.name for member in self.sr_module.settings.LineNotchFilter),
            ("OFF", "LINE", "SECOND_HARMONIC", "BOTH"),
        )
        self.assertTrue(callable(self.sr_module.SR830.get_aux_in))
        self.assertTrue(tuple(self.mc_module.Blade))
        self.assertTrue(self.mux_module.PIXEL_MASKS)

    def test_snaith_mux_adapter_uses_native_tcp_driver(self) -> None:
        """Exercise native connection, routed writes, and cleanup over a fake socket."""
        from eqe.instruments.adapters.snaith_mux import (
            SnaithMuxDeviceSelector,
            SnaithMuxResource,
        )

        fake_socket = FakeSocket()
        native_transport = importlib.import_module("snaith_mux.snaith_mux")
        with patch.object(
            native_transport.socket,
            "create_connection",
            return_value=fake_socket,
        ) as create_connection:
            resource = SnaithMuxResource("192.0.2.1", port=23, timeout=5)
            adapter = SnaithMuxDeviceSelector(
                "mux",
                resource,
                mapping={
                    "A": {"1": ["A", 1], "2": ["A", 2]},
                    "B": {"1": ["B", 1], "2": ["B", 2]},
                },
            )
            resource.connect()
            self.assertIsInstance(resource.native_driver, self.mux_module.SnaithMux)
            self.assertTrue(resource.connected)
            adapter.initialize()
            adapter.selection = ("A", 1)
            self.assertEqual(adapter.selection, ("A", 1))
            adapter.selection = ("B", 2)
            self.assertEqual(adapter.selection, ("B", 2))
            adapter.cleanup()

        create_connection.assert_called_once()
        self.assertEqual(
            fake_socket.commands,
            [b"s\r\n", b"sA00259\r\n", b"s\r\n", b"sB00515\r\n", b"s\r\n"],
        )
        self.assertFalse(fake_socket.closed)
        self.assertTrue(resource.connected)
        resource.disconnect()
        self.assertTrue(fake_socket.closed)

    def test_snaith_mux_native_error_marks_resource_disconnected(self) -> None:
        """Propagate native controller errors and avoid cleanup retries."""
        from eqe.instruments.adapters.snaith_mux import (
            SnaithMuxDeviceSelector,
            SnaithMuxResource,
        )

        fake_socket = FakeSocket([b"ERROR"])
        native_transport = importlib.import_module("snaith_mux.snaith_mux")
        with patch.object(
            native_transport.socket,
            "create_connection",
            return_value=fake_socket,
        ):
            resource = SnaithMuxResource("192.0.2.1")
            adapter = SnaithMuxDeviceSelector(
                "mux",
                resource,
                mapping={"A": {"1": ["A", 1]}},
            )
            resource.connect()
            with self.assertRaises(self.mux_module.ProtocolError):
                adapter.selection = ("A", 1)
            self.assertFalse(resource.connected)
            with self.assertRaises(RuntimeError):
                _ = adapter.selection
            before_cleanup = list(fake_socket.commands)
            adapter.cleanup()
            self.assertEqual(fake_socket.commands, before_cleanup)
            self.assertTrue(fake_socket.closed)

    def test_sp2150_adapter_calls_native_commands_over_fake_visa(self) -> None:
        """Exercise the real SP-2150 connect path and wavelength setter."""
        from eqe.instruments.adapters.sp2150 import SP2150Monochromator, SP2150Resource

        visa = FakeVisa(lambda command: "ok\r\n")
        resource = SP2150Resource(
            "ASRL1::INSTR", connect_options={"resource_manager": visa.manager}
        )
        resource.connect()
        adapter = SP2150Monochromator("mono", resource, grating_thresholds=(500,))
        adapter.wavelength = 600
        self.assertEqual(
            [command for kind, command in visa.commands if kind == "query"],
            ["NO-ECHO", "2 GRATING", "1 FILTER", "600.0 GOTO"],
        )
        resource.disconnect()

    def test_mc2000b_adapter_uses_native_enum_metadata_and_commands(self) -> None:
        """Exercise native connection identity and an adapter frequency write."""
        from eqe.instruments.adapters.mc2000b import MC2000BChopper, MC2000BResource

        def response(command: str) -> str:
            """Answer this test's native protocol queries.

            Parameters
            ----------
            command : str
                Query emitted by the installed native driver.

            Returns
            -------
            str
                Deterministic response supplied by this repository's test.
            """
            return {
                "id?": "MC2000B",
                "blade?": "6",
                "ref?": "0",
                "output?": "2",
            }.get(command, "")

        visa = EchoedChopperVisa(response)
        resource = MC2000BResource(
            "ASRL1::INSTR", connect_options={"resource_manager": visa.manager}
        )
        resource.connect()
        adapter = MC2000BChopper("chopper", resource)
        adapter.frequency = 10
        self.assertIn(("write", "freq=10"), visa.commands)
        with self.assertRaises(ValueError):
            adapter.frequency = 10.5
        self.assertNotIn(("write", "freq=10.5"), visa.commands)
        resource.disconnect()

    def test_rigol_adapter_uses_native_channel_protocol(self) -> None:
        """Exercise a DP800 channel command through its native driver method."""
        from eqe.instruments.adapters.dp800 import DP800LEDDriver, DP800Resource

        def response(command: str) -> str:
            """Answer this test's native protocol queries.

            Parameters
            ----------
            command : str
                Query emitted by the installed native driver.

            Returns
            -------
            str
                Deterministic response supplied by this repository's test.
            """
            if command in (":OUTP:OVP? CH1", ":OUTP:OCP? CH1"):
                return "ON"
            if command == ":OUTP:OVP:VAL? CH1":
                return "5.5"
            if command == ":OUTP:OCP:VAL? CH1":
                return "0.025"
            if command == ":SYST:ERR?":
                return '0,"No error"'
            if command == "*IDN?":
                return "RIGOL TECHNOLOGIES,DP832,TEST,1.0"
            if command.endswith("CURR? MIN"):
                return "0"
            if command.endswith("CURR? MAX"):
                return "3"
            return "0"

        visa = FakeVisa(response)
        resource = DP800Resource(
            "USB::INSTR", connect_options={"resource_manager": visa.manager}
        )
        resource.connect()
        adapter = DP800LEDDriver("led", resource, channel=1)
        adapter.initialize()
        adapter.overvoltage_limit = 5.5
        adapter.overcurrent_limit = 0.025
        self.assertEqual(adapter.overvoltage_limit, 5.5)
        self.assertEqual(adapter.overcurrent_limit, 0.025)
        self.assertLess(
            visa.commands.index(("write", ":OUTP:OVP:VAL CH1,5.5")),
            visa.commands.index(("write", ":OUTP:OVP CH1,ON")),
        )
        self.assertLess(
            visa.commands.index(("write", ":OUTP:OCP:VAL CH1,0.025")),
            visa.commands.index(("write", ":OUTP:OCP CH1,ON")),
        )
        adapter.current = 0.25
        self.assertIn(("write", ":SOUR1:CURR 0.25"), visa.commands)
        resource.disconnect()

    def test_keithley_adapter_uses_native_completion_and_bias_commands(self) -> None:
        """Exercise fixed-voltage initialization and bias through native APIs."""
        from eqe.instruments.adapters.keithley2400 import (
            Keithley2400Converter,
            Keithley2400Resource,
        )

        def response(command: str) -> str:
            """Answer this test's native protocol queries.

            Parameters
            ----------
            command : str
                Query emitted by the installed native driver.

            Returns
            -------
            str
                Deterministic response supplied by this repository's test.
            """
            if command == "*OPC?":
                return "1"
            if command == ":SENS:CURR:RANG:AUTO?":
                return "0"
            if command == ":SENS:CURR:RANG?":
                return "0.0105"
            if command == ":OUTP:STAT?":
                return "0"
            if command in (":SOUR:FUNC?",):
                return "VOLT"
            if command == ":SOUR:VOLT:MODE?":
                return "FIX"
            return "0,No error"

        visa = FakeVisa(response)
        resource = Keithley2400Resource(
            "GPIB0::1::INSTR", connect_options={"resource_manager": visa.manager}
        )
        resource.connect()
        adapter = Keithley2400Converter("smu", resource, shunt_resistance=100)
        adapter.initialize()
        adapter.current_compliance = 0.01
        adapter.current_range = 0.01
        self.assertEqual(adapter.current_range, 0.0105)
        range_writes = [
            command
            for kind, command in visa.commands
            if kind == "write" and command.startswith(":SENS:CURR:RANG")
        ]
        self.assertEqual(range_writes[0], ":SENS:CURR:RANG:AUTO OFF")
        self.assertTrue(range_writes[1].startswith(":SENS:CURR:RANG "))
        self.assertEqual(float(range_writes[1].split()[-1]), 0.01)
        adapter.bias = 0.5
        self.assertTrue(
            any(command.startswith(":SOUR:VOLT:LEV ") for _, command in visa.commands)
        )
        resource.disconnect()

    def test_sr830_adapter_uses_public_native_sample_rate_choices(self) -> None:
        """Exercise native status checks while assigning a declared sample rate."""
        from eqe.instruments.adapters.sr830 import SR830LockInAmplifier, SR830Resource

        def response(command: str) -> str:
            """Answer this test's native protocol queries.

            Parameters
            ----------
            command : str
                Query emitted by the installed native driver.

            Returns
            -------
            str
                Deterministic response supplied by this repository's test.
            """
            if command == "SNAP? 1,2":
                return "0.125,-0.25"
            if command == "FREQ?":
                return "10"
            return "0"

        visa = FakeVisa(response)
        visa.manager.resource_info.return_value = SimpleNamespace(
            interface_type=InterfaceType.gpib
        )
        visa.resource.interface_type = InterfaceType.gpib
        resource = SR830Resource(
            "GPIB0::8::INSTR",
            connect_options={
                "resource_manager": visa.manager,
                "output_interface": 1,
            },
        )
        native = resource.native_driver
        adapter = SR830LockInAmplifier("lia", resource)
        resource.connect()
        adapter.sample_rate = adapter.sample_rates[0]
        acquisition = adapter.acquire(settling_time_constants=0)
        self.assertTrue(
            any(command.startswith("SRAT ") for _, command in visa.commands)
        )
        self.assertEqual(tuple(acquisition.x), (0.125,))
        self.assertEqual(tuple(acquisition.y), (-0.25,))
        self.assertIsInstance(native, self.sr_module.SR830)
        resource.disconnect()

    def test_sr830_buffered_acquisition_uses_native_transfers(self) -> None:
        """Retain complete X/Y records transferred by the installed native driver."""
        from eqe.instruments.adapters.sr830 import SR830LockInAmplifier, SR830Resource

        responses = {
            "FREQ?": "100",
            "HARM?": "1",
            "SRAT?": "6",
            "SPTS?": "3",
            "TRCA? 1,0,3": "0.125,0.25,0.5",
            "TRCA? 2,0,3": "-0.125,-0.25,-0.5",
        }
        visa = FakeVisa(lambda command: responses.get(command, "0"))
        visa.manager.resource_info.return_value = SimpleNamespace(
            interface_type=InterfaceType.gpib
        )
        resource = SR830Resource(
            "GPIB0::8::INSTR", connect_options={"resource_manager": visa.manager}
        )
        adapter = SR830LockInAmplifier("lia", resource)
        resource.connect()
        try:
            adapter.sample_rate = 4.0
            record = adapter.acquire(0.51, settling_time_constants=0)
            self.assertEqual(tuple(record.x), (0.125, 0.25, 0.5))
            self.assertEqual(tuple(record.y), (-0.125, -0.25, -0.5))
            self.assertEqual(tuple(record.time), (0.0, 0.25, 0.5))
            self.assertIn(("write", "REST"), visa.commands)
        finally:
            adapter.cleanup()
            resource.disconnect()

    def test_sr830_autorange_delegates_completion_timeout_to_native_driver(
        self,
    ) -> None:
        """Forward the budget, propagate timeout, and leave VISA timing to the SDK."""
        from eqe.instruments.adapters.sr830 import SR830LockInAmplifier, SR830Resource

        visa = FakeVisa()
        visa.manager.resource_info.return_value = SimpleNamespace(
            interface_type=InterfaceType.gpib
        )
        visa.resource.read_stb.return_value = int(
            self.sr_module.SerialPollFlag.NO_COMMAND_IN_PROGRESS
        )
        resource = SR830Resource(
            "GPIB0::8::INSTR", connect_options={"resource_manager": visa.manager}
        )
        adapter = SR830LockInAmplifier("lia", resource)
        resource.connect()
        try:
            previous_timeout = visa.resource.timeout
            visa.resource.read_stb.reset_mock()
            adapter.auto_range(timeout=3.25)
            self.assertEqual(visa.commands.count(("write", "AGAN")), 1)
            self.assertEqual(visa.resource.read_stb.call_count, 1)
            self.assertEqual(visa.resource.timeout, previous_timeout)

            before_invalid = list(visa.commands)
            with self.assertRaises(ValueError):
                adapter.auto_range(timeout=0)
            self.assertEqual(visa.commands, before_invalid)

            visa.resource.read_stb.return_value = 0
            with self.assertRaises(TimeoutError):
                adapter.auto_range(timeout=0.001)
            self.assertEqual(visa.commands.count(("write", "AGAN")), 2)
            self.assertEqual(visa.resource.timeout, previous_timeout)
        finally:
            resource.disconnect()


if __name__ == "__main__":
    unittest.main()
