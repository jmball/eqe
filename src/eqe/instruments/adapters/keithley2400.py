"""DUT voltage bias with a Keithley 2400 and an external current-sensing shunt."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from ..attributes import instrument_attribute
from ..config import Mode
from ..filters import positive_number
from ..roles import CurrentToVoltageConverter
from .common import DriverResource

if TYPE_CHECKING:
    from keithley2400 import keithley2400, virtual_keithley2400


class Keithley2400Converter(CurrentToVoltageConverter):
    """Present an external shunt's gain and the SMU's independent DUT bias controls.

    Force terminals span the DUT and shunt in series; sense terminals span the
    DUT. With remote sensing enabled, voltage regulation compensates the shunt
    drop. The lock-in measures across the shunt. Gain is the configured effective
    resistance in ohms (V/A), including loading where relevant, not an SMU gain.
    The caller is responsible for wiring polarity and shunt frequency response.
    Initialization requires the output off and selects fixed voltage sourcing
    and high-impedance output-off behavior. It never enables bias or changes its
    programmed value. Assign current_compliance and current_range explicitly
    after connection before enabling bias; current_range also disables
    measurement autoranging. The range is independent of the source current
    limit.

    Parameters
    ----------
    name : str
        Logical instrument name.
    resource : DriverResource
        Borrowed resource containing an installed hardware or virtual Keithley driver.
    shunt_resistance : float
        Positive effective conversion resistance in ohms, fixed at construction.
    mode : Mode, optional
        Hardware implementation mode by default.
    """

    def __init__(
        self,
        name: str,
        resource: DriverResource[keithley2400 | virtual_keithley2400],
        *,
        shunt_resistance: float,
        mode: Mode = Mode.HARDWARE,
    ):
        self._gain = positive_number(shunt_resistance, "shunt_resistance")
        super().__init__(name, mode, resource=resource)

    @property
    def resource(self) -> DriverResource[keithley2400 | virtual_keithley2400]:
        """Return the typed shared Keithley resource.

        Returns
        -------
        DriverResource
            Shared resource containing the hardware or virtual SMU driver.
        """
        return cast(
            DriverResource["keithley2400 | virtual_keithley2400"], super().resource
        )

    def _complete(self) -> None:
        """Wait for preceding commands and propagate native SCPI errors."""
        driver = self.resource.driver
        if not driver.wait_complete():
            raise RuntimeError("Keithley did not confirm operation completion")
        driver.check_errors()

    def initialize(self) -> None:
        """Require bias off and configure fixed voltage sourcing without enabling it."""
        driver = self.resource.driver
        if driver.output_enabled:
            raise RuntimeError(
                "Disable Keithley output before initializing the converter"
            )
        driver.output_off_mode = "HIMP"
        driver.source_function = "VOLT"
        driver.source_voltage_mode = "FIX"
        self._complete()

    @instrument_attribute(float, unit="A")
    def current_compliance(self) -> float:
        """Return the native source current compliance in amperes.

        Returns
        -------
        float
            Configured current limit in amperes.
        """
        return self.resource.driver.current_compliance

    @current_compliance.setter
    def current_compliance(self, value: float) -> None:
        """Set the positive finite source current limit while connected.

        Parameters
        ----------
        value : float
            Source current compliance in amperes.
        """
        requested = positive_number(value, "current_compliance")
        driver = self.resource.driver
        driver.current_compliance = requested
        self._complete()

    @instrument_attribute(float, unit="V/A")
    def gain(self) -> float:
        """Return the fixed shunt conversion gain without requiring connection.

        Returns
        -------
        float
            Effective shunt resistance in volts per ampere.
        """
        return self._gain

    @instrument_attribute(float, unit="A")
    def current_range(self) -> float:
        """Return the native fixed current measurement range in amperes.

        The driver reports the actual supported range, which may differ from
        the requested value after native range quantization.

        Returns
        -------
        float
            Actual current measurement range in amperes.
        """
        return self.resource.driver.sense_current_range

    @current_range.setter
    def current_range(self, value: float) -> None:
        """Set a fixed current measurement range and disable autoranging.

        Assigning this setting disables current autoranging, independently of
        current compliance. The native driver may select a supported range
        larger than the requested value.

        Parameters
        ----------
        value : float
            Positive finite requested measurement range in amperes.
        """
        requested = positive_number(value, "current_range")
        driver = self.resource.driver
        driver.sense_current_auto_range = False
        driver.sense_current_range = requested
        self._complete()
        if driver.sense_current_auto_range:
            raise RuntimeError("Keithley current autoranging remained enabled")

    @instrument_attribute(float, unit="V")
    def bias(self) -> float:
        """Read the programmed voltage bias, which is retained while disabled.

        Returns
        -------
        float
            Programmed DUT voltage in volts; actual regulation requires remote sense.
        """
        return self.resource.driver.source_voltage_level

    @bias.setter
    def bias(self, value: float) -> None:
        """Program voltage bias without enabling the source.

        Parameters
        ----------
        value : float
            Requested DUT bias in volts.
        """
        driver = self.resource.driver
        if not driver.source_function.startswith(
            "VOLT"
        ) or not driver.source_voltage_mode.startswith("FIX"):
            raise RuntimeError(
                "Initialize fixed voltage sourcing before assigning bias"
            )
        driver.source_voltage_level = value
        self._complete()

    @instrument_attribute(bool)
    def remote_sense(self) -> bool:
        """Read whether bias regulation senses voltage at the DUT terminals.

        Returns
        -------
        bool
            True for four-wire remote sensing.
        """
        return self.resource.driver.remote_sense

    @remote_sense.setter
    def remote_sense(self, value: bool) -> None:
        """Select local or remote voltage sensing.

        Parameters
        ----------
        value : bool
            Enable remote DUT voltage sensing when True.
        """
        self.resource.driver.remote_sense = value
        self._complete()

    @instrument_attribute(bool)
    def bias_enabled(self) -> bool:
        """Read whether the source applies the programmed bias.

        Returns
        -------
        bool
            True when the voltage output is enabled.
        """
        return self.resource.driver.output_enabled

    @bias_enabled.setter
    def bias_enabled(self, value: bool) -> None:
        """Apply bias or open the output without replacing bias with zero volts.

        Parameters
        ----------
        value : bool
            True applies the programmed voltage; False selects high impedance.
        """
        driver = self.resource.driver
        if value:
            if not driver.source_function.startswith(
                "VOLT"
            ) or not driver.source_voltage_mode.startswith("FIX"):
                raise RuntimeError(
                    "Initialize fixed voltage sourcing before enabling bias"
                )
        driver.output_off_mode = "HIMP"
        driver.output_enabled = value
        self._complete()

    def cleanup(self) -> None:
        """Attempt zero bias followed by high-impedance output-off while connected."""
        if self.resource.connected:
            super().cleanup()


def _create_driver() -> keithley2400:
    """Import the installed Keithley 2400 driver and construct it without connecting.

    Returns
    -------
    object
        Disconnected native driver; its resource owns the connection lifecycle.
    """
    from keithley2400 import keithley2400

    return keithley2400()


def _create_virtual_driver() -> virtual_keithley2400:
    """Import and construct the public virtual Keithley driver on demand.

    Returns
    -------
    object
        Unconnected virtual driver owned by its resource.
    """
    from keithley2400 import virtual_keithley2400

    return virtual_keithley2400()


class Keithley2400Resource(DriverResource["keithley2400"]):
    """Own the native Keithley 2400 driver connection used by this module's adapter.

    Parameters
    ----------
    resource_name : str
        VISA resource address or alias.
    connect_options : mapping, optional
        Native connection keyword arguments; no settings are applied here.
    """

    driver_id = "keithley_2400"

    def __init__(
        self, resource_name: str, *, connect_options: Mapping[str, Any] | None = None
    ):
        super().__init__(
            resource_name,
            driver_factory=_create_driver,
            connect_options=connect_options,
        )

    def reset(self) -> None:
        """Restore SMU defaults, wait for completion, and propagate SCPI errors.

        This can change output and source settings shared through this resource.
        Reinitialize the converter and reapply experiment settings afterward.
        """
        self.driver.reset()
        if not self.driver.wait_complete():
            raise RuntimeError("Keithley did not confirm reset completion")
        self.driver.check_errors()


class VirtualKeithley2400Resource(DriverResource["virtual_keithley2400"]):
    """Own a virtual Keithley 2400 driver with the same connection schema.

    Parameters
    ----------
    resource_name : str
        Resource name accepted by the virtual driver's connect method.
    connect_options : mapping, optional
        Native connection keyword arguments; no settings are applied here.
    """

    driver_id = "virtual_keithley_2400"

    def __init__(
        self, resource_name: str, *, connect_options: Mapping[str, Any] | None = None
    ):
        super().__init__(
            resource_name,
            driver_factory=_create_virtual_driver,
            connect_options=connect_options,
        )

    def reset(self) -> None:
        """Restore virtual SMU defaults and verify operation completion."""
        self.driver.reset()
        if not self.driver.wait_complete():
            raise RuntimeError("Keithley did not confirm reset completion")
        self.driver.check_errors()
