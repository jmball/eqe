"""Integration checks against the installed hardware-driver distributions.

These tests execute the native public driver classes and EQE adapters over a
recording VISA resource. They never open a physical instrument.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import sys
from platform import python_version
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from pyvisa.constants import InterfaceType

from tests.drivers.integration.support import EchoedChopperVisa, FakeSocket, FakeVisa


class InstalledDriverTests:
    """Check public driver imports, metadata, and adapter delegation."""

    @classmethod
    def setup_class(cls) -> None:
        """Load the installed public classes required by this CI job."""
        cls.sp_module = importlib.import_module("sp2150")
        cls.sr_module = importlib.import_module("sr830")
        cls.dp_module = importlib.import_module("dp800")
        cls.mc_module = importlib.import_module("thorlabs_mc2000b")
        cls.kt_module = importlib.import_module("keithley2400")
        cls.mux_module = importlib.import_module("snaith_mux")

    def test_installed_distributions_expose_native_public_classes(
        self, subtests
    ) -> None:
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
            with subtests.test(package=package):
                assert packages.get(package), f"No distribution owns {package}"
                for distribution_name in packages[package]:
                    requires_python = importlib.metadata.metadata(
                        distribution_name
                    ).get("Requires-Python")
                    if requires_python:
                        assert Version(python_version()) in SpecifierSet(
                            requires_python
                        ), (
                            f"{distribution_name} does not declare support for "
                            f"Python {sys.version_info.major}.{sys.version_info.minor}: "
                            f"{requires_python}"
                        )
        assert callable(self.sp_module.sp2150)
        assert callable(self.sr_module.SR830)
        assert callable(self.dp_module.DP800)
        assert callable(self.mc_module.MC2000B)
        assert callable(self.kt_module.keithley2400)
        assert callable(self.mux_module.SnaithMux)
        assert tuple(self.sr_module.settings.SampleRate)
        assert tuple(
            member.name for member in self.sr_module.settings.ReferenceTrigger
        ) == ("ZERO_CROSSING", "TTL_RISING_EDGE", "TTL_FALLING_EDGE")
        assert tuple(
            member.name for member in self.sr_module.settings.LineNotchFilter
        ) == ("OFF", "LINE", "SECOND_HARMONIC", "BOTH")
        assert callable(self.sr_module.SR830.get_aux_in)
        assert tuple(self.mc_module.Blade)
        assert "A" in self.mux_module.SLOTS
        assert 8 in self.mux_module.PIXELS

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
            assert isinstance(resource.native_driver, self.mux_module.SnaithMux)
            assert resource.connected
            adapter.initialize()
            adapter.selection = ("A", 1)
            assert adapter.selection == ("A", 1)
            adapter.selection = ("B", 2)
            assert adapter.selection == ("B", 2)
            adapter.cleanup()

        create_connection.assert_called_once()
        assert fake_socket.commands == [
            b"s\r\n",
            b"sa1\r\n",
            b"s\r\n",
            b"sb2\r\n",
            b"s\r\n",
        ]
        assert not fake_socket.closed
        assert resource.connected
        resource.disconnect()
        assert fake_socket.closed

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
            with pytest.raises(self.mux_module.ProtocolError):
                adapter.selection = ("A", 1)
            assert not resource.connected
            with pytest.raises(RuntimeError):
                _ = adapter.selection
            before_cleanup = list(fake_socket.commands)
            adapter.cleanup()
            assert fake_socket.commands == before_cleanup
            assert fake_socket.closed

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
        assert [command for kind, command in visa.commands if kind == "query"] == [
            "NO-ECHO",
            "2 GRATING",
            "1 FILTER",
            "600.0 GOTO",
        ]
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
        assert ("write", "freq=10") in visa.commands
        with pytest.raises(ValueError):
            adapter.frequency = 10.5
        assert ("write", "freq=10.5") not in visa.commands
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
            # The driver checks each setpoint against instrument-reported bounds.
            if command.endswith("MIN"):
                return "0"
            if command.endswith("MAX"):
                return "100"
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
        assert adapter.overvoltage_limit == 5.5
        assert adapter.overcurrent_limit == 0.025
        assert visa.commands.index(
            ("write", ":OUTP:OVP:VAL CH1,5.5")
        ) < visa.commands.index(("write", ":OUTP:OVP CH1,ON"))
        assert visa.commands.index(
            ("write", ":OUTP:OCP:VAL CH1,0.025")
        ) < visa.commands.index(("write", ":OUTP:OCP CH1,ON"))
        adapter.current = 0.25
        assert ("write", ":SOUR1:CURR 0.25") in visa.commands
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
            if command == ":SENS:CURR:PROT:RSYN?":
                return "1"
            if command == ":SENS:CURR:PROT? MIN":
                return "1E-8"
            if command == ":SENS:CURR:PROT? MAX":
                return "1.05"
            return "0,No error"

        visa = FakeVisa(response)
        resource = Keithley2400Resource(
            "GPIB0::1::INSTR", connect_options={"resource_manager": visa.manager}
        )
        resource.connect()
        adapter = Keithley2400Converter("smu", resource, shunt_resistance=100)
        adapter.initialize()
        writes = [command for kind, command in visa.commands if kind == "write"]
        assert ":SENS:CURR:RANG:AUTO OFF" in writes
        assert ":SENS:CURR:PROT:RSYN ON" in writes
        assert adapter.attributes["current_compliance"].maximum == 1.05
        visa.commands.clear()
        adapter.current_compliance = 0.01
        assert adapter.current_range == 0.0105
        writes = [
            command
            for kind, command in visa.commands
            if kind == "write" and command.startswith(":SENS:CURR:")
        ]
        # Range first: compliance below 0.1% of the present range is rejected.
        assert writes[0] == ":SENS:CURR:RANG:AUTO OFF"
        assert writes[1].startswith(":SENS:CURR:RANG ")
        assert float(writes[1].split()[-1]) == 0.01
        assert writes[2].startswith(":SENS:CURR:PROT ")
        assert float(writes[2].split()[-1]) == 0.01
        adapter.bias = 0.5
        assert any(
            command.startswith(":SOUR:VOLT:LEV ") for _, command in visa.commands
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
        assert any(command.startswith("SRAT ") for _, command in visa.commands)
        assert tuple(acquisition.x) == (0.125,)
        assert tuple(acquisition.y) == (-0.25,)
        assert isinstance(native, self.sr_module.SR830)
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
            assert tuple(record.x) == (0.125, 0.25, 0.5)
            assert tuple(record.y) == (-0.125, -0.25, -0.5)
            assert tuple(record.time) == (0.0, 0.25, 0.5)
            assert ("write", "REST") in visa.commands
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
            assert visa.commands.count(("write", "AGAN")) == 1
            assert visa.resource.read_stb.call_count == 1
            assert visa.resource.timeout == previous_timeout

            before_invalid = list(visa.commands)
            with pytest.raises(ValueError):
                adapter.auto_range(timeout=0)
            assert visa.commands == before_invalid

            visa.resource.read_stb.return_value = 0
            with pytest.raises(TimeoutError):
                adapter.auto_range(timeout=0.001)
            assert visa.commands.count(("write", "AGAN")) == 2
            assert visa.resource.timeout == previous_timeout
        finally:
            resource.disconnect()
